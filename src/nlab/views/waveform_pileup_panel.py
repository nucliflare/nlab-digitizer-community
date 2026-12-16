"""Offline pile-up map, original-frame navigation and session annotations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nlab.analysis.waveform_pileup import (
    Detection,
    PileupResult,
    PileupSource,
    PileupThresholds,
    compute_pileup,
    pileup_density,
    write_pileup_csv,
)
from nlab.views import theme
from nlab.views.background_task import BackgroundTask
from nlab.views.plot_viewbox import ModifierZoomViewBox, show_frame_axes, style_plot_widget
from nlab.views.waveform_cluster_selection import WaveformClusterSelection


class WaveformPileupPanel(QWidget):
    """Scan independently of live acquisition and the PSD histogram worker."""

    def __init__(
        self, source: Callable[[], PileupSource | str], waveform: pg.PlotItem, parent: QWidget,
    ) -> None:
        super().__init__(parent)
        self.setProperty("nlabHelpTopic", "waveform-pileup")
        self._get_source = source
        self._task = BackgroundTask(self)
        self._zoom_task = BackgroundTask(self)
        self._export = BackgroundTask(self)
        self.source: PileupSource | None = None
        self.result: PileupResult | None = None
        self.selected: np.ndarray | None = None
        self._tags: dict[int, dict[str, np.ndarray]] = {}
        self._current = -1
        self._active = False
        self.markers = []
        for label, color, position in (("P1", "#027ab3", 0.9), ("P2", "#ac3b97", 0.75)):
            marker = pg.InfiniteLine(
                angle=90, movable=False, pen=pg.mkPen(color, width=2, style=Qt.PenStyle.DashLine),
                label=label, labelOpts={"position": position, "color": color, "movable": False},
            )
            marker.hide()
            marker.setZValue(15)
            waveform.addItem(marker, ignoreBounds=True)
            self.markers.append(marker)

        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        layout.addLayout(controls)

        def field(label: str, suffix: str, default: float, maximum: float,
                  tip: str) -> QDoubleSpinBox:
            spin = QDoubleSpinBox(self)
            spin.setDecimals(2)
            spin.setRange(0, maximum)
            spin.setValue(default)
            spin.setSuffix(suffix)
            spin.setKeyboardTracking(False)
            spin.setToolTip(tip)
            spin.valueChanged.connect(self.clear)
            controls.addWidget(QLabel(label, self))
            controls.addWidget(spin)
            return spin

        defaults = PileupThresholds()
        self.delay = field("Min Δt", " ns", defaults.delay_ns, 1e9,
                           "Minimum peak-to-peak separation, at whole sample resolution.")
        self.ratio = field("Min A₂/A₁", " %", defaults.ratio * 100, 1000,
                           "Minimum rise from the valley, as a percentage of the first peak.")
        self.sigma = field("Noise", " σ", defaults.noise_sigma, 100,
                           "Require both peak height and prominence above this multiple "
                           "of the per-frame baseline RMS.")
        self.floor = field("Floor", " ADC", defaults.minimum_adc, 65535,
                           "Minimum absolute height and prominence even on a flat baseline.")
        self.floor.setMinimum(0.01)
        self.run_button = QPushButton("Detect", self)
        self.run_button.setToolTip(
            "Scan the applied PSD selection or use Event stride and Maximum events for "
            "the channel. P1 must peak inside Short. P2 must peak and fall before Long ends."
        )
        self.run_button.clicked.connect(self._run)
        controls.addWidget(self.run_button)
        self.gates_button = QPushButton("Set gates from frame", self)
        self.gates_button.setToolTip(
            "Replace the shared PSD gates using the first rise in this frame. "
            "Assumes quiet initial samples. Long extends to the end of the frame. "
            "Clear any applied PSD selection first."
        )
        controls.addWidget(self.gates_button)
        controls.addStretch()
        self.zoom = QPushButton("Zoom to region", self)
        self.zoom.setToolTip("Apply a region, then zoom and rebin the original pairs inside it.")
        self.zoom.clicked.connect(self._zoom_to_region)
        controls.addWidget(self.zoom)
        self.reset = QPushButton("Full map", self)
        self.reset.clicked.connect(self._full_map)
        controls.addWidget(self.reset)
        self.status = QLabel(self)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        widget = pg.PlotWidget(self, viewBox=ModifierZoomViewBox())
        style_plot_widget(widget)
        layout.addWidget(widget, 1)
        self.plot = widget.getPlotItem()
        show_frame_axes(self.plot)
        self.plot.setLabel("bottom", "Peak separation Δt", units="ns")
        self.plot.setLabel("left", "A₂ / A₁")
        for side in ("bottom", "top", "left", "right"):
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setColorMap(theme.persistence_colormap())
        self.plot.addItem(self.image)
        self.inset = pg.ImageItem(axisOrder="row-major")
        self.inset.setColorMap(theme.persistence_colormap())
        self.plot.addItem(self.inset, ignoreBounds=True)
        self.selection = WaveformClusterSelection(self.plot, self, pileup=True)
        self.selection.selection_changed.connect(self._selection_changed)
        layout.addWidget(self.selection)
        self.detail = QLabel(self)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        tags = QHBoxLayout()
        layout.addLayout(tags)
        tags.addWidget(QLabel("Manual tag", self))
        self.tag = QComboBox(self)
        self.tag.setEditable(True)
        self.tag.setMinimumContentsLength(18)
        self.tag.addItems(["Confirmed", "Rejected", "Review", ""])
        self.tag.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.tag.setToolTip(
            "Choose a label or type your own. Apply an empty label to remove a tag. "
            "Labels survive rescans of this file until you close it. Export to keep them."
        )
        tags.addWidget(self.tag)
        self.tag_frame = QPushButton("Tag frame", self)
        self.tag_group = QPushButton("Tag selection", self)
        self.tag_frame.clicked.connect(lambda: self._tag(False))
        self.tag_group.clicked.connect(lambda: self._tag(True))
        tags.addWidget(self.tag_frame)
        tags.addWidget(self.tag_group)
        self.annotation = QLabel(self)
        self.annotation.setWordWrap(True)
        tags.addWidget(self.annotation, 1)
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setToolTip(
            "Save every frame in the current scan with its detection, manual tag and settings."
        )
        self.export_button.clicked.connect(self._choose_export)
        tags.addWidget(self.export_button)
        self.clear()

    def clear(self) -> None:
        self._task.cancel()
        self._zoom_task.cancel()
        self.zoom.setEnabled(False)
        self.reset.setEnabled(False)
        self.inset.clear()
        self.run_button.setText("Detect")
        self.source = self.result = None
        self.image.clear()
        if not self._export.busy:
            self.annotation.clear()
            self.annotation.setToolTip("")
        self.selection.invalidate()
        self.status.setText("Detect pairs in the PSD selection or, without a selection, "
                            "in the channel using Event stride and Maximum events.")
        self.set_current_frame(self._current)

    def close_file(self) -> None:
        self._tags.clear()
        self.clear()
        self.annotation.clear()
        self.set_current_frame(-1)

    def thresholds(self) -> PileupThresholds:
        return PileupThresholds(self.delay.value(), self.ratio.value() / 100,
                                self.sigma.value(), self.floor.value())

    def _run(self) -> None:
        if self._task.busy:
            self.clear()
            self.status.setText("Detection cancelled.")
            return
        self.clear()
        source = self._get_source()
        if isinstance(source, str):
            self.status.setText(source)
            return
        self.source = source
        limits = self.thresholds()
        self.run_button.setText("Cancel")
        self.status.setText(f"Scanning {len(source.frames):,} waveforms…")
        self._task.start(lambda stop: compute_pileup(source, limits, stop.is_set),
                         self._display, self._failed)

    def _failed(self, message: str) -> None:
        self.clear()
        self.status.setText(message)

    def _display(self, result: PileupResult) -> None:
        self.run_button.setText("Detect")
        self.result = result
        self._show_tag_count()
        counts = np.bincount(result.events["tag"], minlength=len(Detection))
        maximum = int(result.density.max())
        scope = "Channel" if isinstance(result.source.frames, range) else "PSD selection"
        gates = result.source.settings
        notice = ""
        if gates.baseline_end - gates.baseline_start == 1 and result.thresholds.noise_sigma:
            notice = ("Warning — one baseline sample gives zero RMS. Only Floor is active. "
                      "Widen the baseline or use Set gates from frame.\n")
        self.status.setText(
            f"{notice}{scope} · {len(result.events):,} frames · "
            f"{len(result.pair_frames):,} pairs · "
            f"{counts[Detection.SINGLE]:,} single · {counts[Detection.NO_PRIMARY]:,} no primary · "
            f"{counts[Detection.TOO_SHORT]:,} short · log, max {maximum:,}/bin"
        )
        self.selection.set_events(result.pair_frames, result.delay_ns, result.ratio)
        if maximum:
            self.image.setImage(np.log1p(result.density), autoLevels=False,
                                levels=(0, np.log1p(maximum)))
            self.image.setRect(QRectF(*result.extent))
            self.reset.setEnabled(True)
            self._full_map()
        else:
            self.selection.status.setText("No pairs. Check Short, Long, polarity and thresholds.")
        self.set_current_frame(self._current)

    def _selection_changed(self, frames: object) -> None:
        self.selected = frames if isinstance(frames, np.ndarray) else None
        self.tag_group.setEnabled(self.selected is not None and bool(len(self.selected)))
        self.zoom.setEnabled(self.tag_group.isEnabled() and self.selection.apply_button.isEnabled())
        self._zoom_task.cancel()
        self.set_current_frame(self._current)

    def _full_map(self) -> None:
        self._zoom_task.cancel()
        self.inset.clear()
        if self.result is not None:
            self.plot.setRange(QRectF(*self.result.extent), padding=0.025)

    def _zoom_to_region(self) -> None:
        result = self.result
        if result is None or not self.zoom.isEnabled():
            return
        vertices = self.selection.region_vertices()
        x0, y0 = vertices.min(axis=0)
        x1, y1 = vertices.max(axis=0)
        bounds = (x0, x1, y0, y1)

        def display(data: tuple[np.ndarray, tuple[float, float, float, float]]) -> None:
            counts, rect = data
            self.inset.setImage(np.log1p(counts), autoLevels=False,
                                levels=(0, np.log1p(result.density.max())))
            self.inset.setRect(QRectF(*rect))
            self.plot.setRange(QRectF(*rect), padding=0.025)

        self._zoom_task.start(
            lambda _: pileup_density(
                result.delay_ns, result.ratio, result.source.period_ns, bounds,
            ),
            display, self.selection.status.setText,
        )

    def set_active(self, active: bool) -> None:
        self._active = active
        self.set_current_frame(self._current)

    def set_current_frame(self, frame: int) -> None:
        self._current = frame
        self.selection.set_current_frame(frame)
        self.detail.clear()
        self.tag_frame.setEnabled(False)
        self.tag_group.setEnabled(self.selected is not None and bool(len(self.selected)))
        self.export_button.setEnabled(self.result is not None and not self._export.busy)
        for marker in self.markers:
            marker.hide()
        if self.result is None:
            return
        if self._active and self.selected is not None and not len(self.selected):
            self.selection.set_current_frame(-1)
            self.detail.setText("No pairs in this region. Resize it or clear the selection.")
            return
        events, source = self.result.events, self.result.source
        # Use the compact IDs so stepping a single frame never needs to
        # copy an unaligned field of the structured result.
        if isinstance(source.frames, range):
            pos = source.frames.index(frame) if frame in source.frames else len(events)
        else:
            pos = int(np.searchsorted(source.frames, frame))
        if pos == len(events) or events["frame"][pos] != frame:
            self.detail.setText(f"Frame {frame} is outside this scan.")
            return
        row = events[pos]
        self.tag_frame.setEnabled(True)
        info = [f"Frame {frame}", Detection(row["tag"]).name.lower().replace("_", " ")]
        for i, marker in enumerate(self.markers, 1):
            sample = row[f"p{i}"]
            if sample >= 0:
                marker.setPos(sample * source.period_ns)
                marker.setVisible(self._active)
                info.append(f"A{i} {row[f'a{i}']:g} ADC")
        if row["p2"] >= 0:
            dt = (row["p2"] - row["p1"]) * source.period_ns
            info.extend((f"Δt {dt:g} ns", f"A₂/A₁ {row['a2'] / row['a1']:.4g}"))
        for label, frames in self._tags.get(source.source, {}).items():
            idx = int(np.searchsorted(frames, frame))
            if idx < len(frames) and frames[idx] == frame:
                info.append(f"Tag {label}")
                break
        self.detail.setText("  ·  ".join(info))

    def _tag(self, group: bool) -> None:
        if self.result is None:
            return
        frames = self.selected if group else np.array([self._current], dtype=np.int64)
        if frames is None or not len(frames):
            return
        tags = self._tags.setdefault(self.result.source.source, {})
        label = self.tag.currentText().strip()
        for name, ids in list(tags.items()):
            # Replace arrays so an export already running retains a stable snapshot.
            remaining = np.setdiff1d(ids, frames, assume_unique=True)
            if len(remaining):
                tags[name] = remaining
            else:
                del tags[name]
        if label:
            tags[label] = np.union1d(tags.get(label, np.empty(0, dtype=np.int64)), frames)
        self._show_tag_count()
        self.set_current_frame(self._current)

    def _show_tag_count(self) -> None:
        if self.result is None or self._export.busy:
            return
        tags = self._tags.get(self.result.source.source, {})
        self.annotation.setToolTip("")
        count = sum(map(len, tags.values()))
        self.annotation.setText(f"{count:,} tagged on channel · session only" if tags else "")

    def _choose_export(self) -> None:
        result = self.result
        if result is None or self._export.busy:
            return
        path = result.source.index.path
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export pile-up analysis", str(path.with_name(path.stem + "_pileup.csv")),
            "CSV files (*.csv)",
        )
        if not filename:
            return
        labels = self._tags.get(result.source.source, {}).copy()
        self.export_button.setEnabled(False)
        self.annotation.setText("Exporting…")
        self._export.start(
            lambda stop: write_pileup_csv(Path(filename), result, labels, stop.is_set),
            lambda saved: self._export_finished("CSV saved", str(saved)),
            lambda error: self._export_finished("Export failed", error),
        )

    def _export_finished(self, message: str, detail: str) -> None:
        self.export_button.setEnabled(self.result is not None)
        self.annotation.setText(message)
        self.annotation.setToolTip(detail)
