"""Reanalyze saved channel pairs without opening or reconfiguring hardware."""

from __future__ import annotations

from dataclasses import asdict, replace
from decimal import ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QRectF, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from nlab.analysis.coincidence import HISTOGRAM_BINS, CoincidenceSettings
from nlab.analysis.coincidence_matrix import (
    MatrixMode,
    display_matrix,
    export_coincidence_matrix,
    matrix_channel_edges,
    matrix_projections,
    select_matrix,
)
from nlab.analysis.offline_coincidence import (
    CapturePair,
    OfflineResult,
    analyze_pair,
    load_pair,
    time_q,
)
from nlab.hardware.digitizer.iio_listmode import TIME_Q_PER_NS
from nlab.views import theme
from nlab.views.app_events import application_event_hub
from nlab.views.background_task import BackgroundTask
from nlab.views.numeric_controls import keep_enter_in_fields
from nlab.views.plot_viewbox import NLabPlotWidget, is_histogram_log_shortcut, show_frame_axes
from nlab.views.responsive_layout import scroll_column
from nlab.views.window_flags import make_tool_window

_COLORS = ("#1f77b4", "#d28b38")
_RULES = ("AND", "OR", "XOR", "CH0 AND NOT CH1", "CH1 AND NOT CH0")


def _timing(minimum: float = -1_000_000) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setDecimals(6)
    spin.setRange(minimum, 1_000_000)
    spin.setSuffix(" ns")
    return spin


def _label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class OfflineCoincidenceDialog(QDialog):
    """Reusable modeless workspace, with separate recorded and edited settings."""

    _progress = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        make_tool_window(self)
        self.setWindowTitle("Coincidence Offline Workbench")
        self.resize(1250, 800)
        self._job = BackgroundTask(self)
        self._export = BackgroundTask(self)
        self._generation = 0
        self.pair: CapturePair | None = None
        self.analysis_result: OfflineResult | None = None
        self._plots: list[NLabPlotWidget] = []
        root = QHBoxLayout(self)
        left = QWidget()
        left.setMinimumWidth(296)
        controls = QVBoxLayout(left)
        self.open_session = QPushButton("Open session YAML…")
        self.open_files = QPushButton("Open two channel files…")
        self.open_session.clicked.connect(self._choose_session)
        self.open_files.clicked.connect(self._choose_files)
        controls.addWidget(self.open_session)
        controls.addWidget(self.open_files)
        self.source = _label("Choose a session or two channel files.")
        controls.addWidget(self.source)
        self.options = QGroupBox("Reanalysis")
        form = QFormLayout(self.options)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.rule = QComboBox()
        self.rule.addItems(_RULES)
        self.fine = QCheckBox("CFD fine (62.5 ps bins)")
        self.filter_zc = QCheckBox("Skip CFD events with zero ZC offset")
        self.fit_y0 = QCheckBox("Fit Gaussian Y0 offset")
        self.low, self.high, self.delay = _timing(), _timing(), _timing()
        form.addRow("Logic", self.rule)
        form.addRow(self.fine)
        form.addRow(self.filter_zc)
        form.addRow(self.fit_y0)
        form.addRow("Lower Δt", self.low)
        form.addRow("Upper Δt", self.high)
        form.addRow("CH1−CH0 calibration", self.delay)
        self.delay.setToolTip("Subtracted from the recorded CH1 − CH0 delay.")
        self.rois: list[tuple[QCheckBox, QSpinBox, QSpinBox]] = []
        for i in range(2):
            box = QCheckBox(f"CH{i} ROI")
            low, high = QSpinBox(), QSpinBox()
            row = QHBoxLayout()
            for field in (low, high):
                field.setRange(0, HISTOGRAM_BINS - 1)
                field.setEnabled(False)
                row.addWidget(field)
                box.toggled.connect(field.setEnabled)
            self.rois.append((box, low, high))
            form.addRow(box, row)
        self.sidebands = QCheckBox("Random sidebands")
        self.gap = _timing(0)
        form.addRow(self.sidebands)
        form.addRow("Sideband gap", self.gap)
        self.reset = QPushButton("Restore recorded settings")
        form.addRow(self.reset)
        controls.addWidget(self.options)
        controls.addStretch()
        scroll = scroll_column("offlineCoincidenceControls", left)
        scroll.setMinimumWidth(330)
        scroll.setMaximumWidth(375)
        root.addWidget(scroll)
        right = QVBoxLayout()
        root.addLayout(right, 1)
        buttons = QHBoxLayout()
        self.run_button = QPushButton("Recalculate")
        theme.set_button_role(self.run_button, "start")
        self.cancel_button = QPushButton("Cancel")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.progress, 1)
        right.addLayout(buttons)
        self.status = _label("Offline • no hardware connection required")
        right.addWidget(self.status)
        self.tabs = QTabWidget()
        right.addWidget(self.tabs, 1)
        timing = QWidget()
        self.tabs.addTab(timing, "Timing and spectra")
        layout = QVBoxLayout(timing)
        self.delay_curve = self._curve(layout, "Signed CH1 − CH0 delay", "Δt (ns)", "#7353a6")
        self.fit_curve = self._plots[0].plot(
            pen=pg.mkPen("#b00020", width=2, style=Qt.PenStyle.DashLine)
        )
        self.energy_curves = [
            self._curve(layout, f"Accepted CH{i} events", "MCA channel", color)
            for i, color in enumerate(_COLORS)
        ]
        self._plots[0].getPlotItem().ctrl.logYCheck.toggled.connect(self._draw_fit)
        self._build_matrix()
        self.summary = _label()
        right.addWidget(self.summary)
        self.run_button.clicked.connect(self.recalculate)
        self.cancel_button.clicked.connect(self.cancel)
        self.reset.clicked.connect(self.restore)
        self._progress.connect(self._set_progress, Qt.ConnectionType.QueuedConnection)
        self.finished.connect(self.cancel)
        self.rule.currentIndexChanged.connect(self._refresh)
        for check in self.options.findChildren(QCheckBox):
            check.toggled.connect(self._refresh)
        for spin in self.options.findChildren(QSpinBox):
            spin.valueChanged.connect(self._changed)
        for number in self.options.findChildren(QDoubleSpinBox):
            number.valueChanged.connect(self._changed)
        self._set_busy(False)
        keep_enter_in_fields(self)
        hub = application_event_hub()
        if hub is not None:
            hub.register(self, self._shortcut, events=(QEvent.Type.KeyPress,))

    def _curve(self, layout: QVBoxLayout, title: str, axis: str, color: str) -> Any:
        plot = NLabPlotWidget(count_axis=True)
        plot.configure_count_axis()
        plot.setBackground(theme.colors().plot_background)
        plot.setTitle(title)
        plot.setLabel("left", "Counts")
        plot.setLabel("bottom", axis)
        plot.showGrid(x=True, y=True, alpha=0.2)
        plot.setToolTip("Hover here and press L to toggle logarithmic counts.")
        show_frame_axes(plot)
        self._plots.append(plot)
        layout.addWidget(plot, 1)
        return plot.plot(pen=pg.mkPen(color, width=1.5), stepMode="center")

    def _shortcut(self, _watched: QObject, event: QEvent) -> bool:
        if self.isVisible() and is_histogram_log_shortcut(event):
            for plot in self._plots:
                if plot.isVisible() and plot.underMouse():
                    plot.set_count_log_y(not plot.getAxis("left").logMode)
                    return True
        return False

    def _build_matrix(self) -> None:
        page = QWidget()
        self.tabs.addTab(page, "Energy matrix")
        layout = QVBoxLayout(page)
        bar = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItem("Prompt", "prompt")
        self.mode.addItem("Random", "random")
        self.mode.addItem("Prompt − scaled random", "corrected")
        self.log_color = QCheckBox("Log intensity")
        self.save = QPushButton("Export matrix…")
        for field in (self.mode, self.log_color, self.save):
            bar.addWidget(field)
        layout.addLayout(bar)
        matrix = NLabPlotWidget()
        matrix.setBackground(theme.colors().plot_background)
        matrix.setLabel("bottom", "CH0 MCA channel")
        matrix.setLabel("left", "CH1 MCA channel")
        layout.addWidget(matrix, 3)
        self.image = pg.ImageItem(axisOrder="row-major")
        matrix.addItem(self.image)
        self.color = pg.ColorBarItem(values=(0.0, 1.0), interactive=False)
        self.color.setImageItem(self.image, insert_in=matrix.getPlotItem())
        self.gates: list[pg.LinearRegionItem] = []
        for axis in ("vertical", "horizontal"):
            region = pg.LinearRegionItem(
                values=(0, HISTOGRAM_BINS), bounds=(0, HISTOGRAM_BINS),
                orientation=axis, **theme.region_style(),
            )
            matrix.addItem(region, ignoreBounds=True)
            region.sigRegionChangeFinished.connect(self._draw_matrix)
            self.gates.append(region)
        self.projections = [
            self._curve(layout, f"CH{i} projection gated by CH{1-i}", "MCA channel", color)
            for i, color in enumerate(_COLORS)
        ]
        self.mode.currentIndexChanged.connect(self._draw_matrix)
        self.log_color.toggled.connect(self._draw_matrix)
        self.save.clicked.connect(self._save_matrix)
        self.tabs.currentChanged.connect(self._draw_matrix)

    def _choose_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open coincidence session", "", "Session YAML (*.yaml *.yml)"
        )
        if path:
            self.open_pair(Path(path))

    def _choose_files(self) -> None:
        paths: list[Path] = []
        for i in range(2):
            name, _ = QFileDialog.getOpenFileName(
                self, f"Open CH{i} list-mode file",
                str(paths[0].parent) if paths else "",
                "List-mode captures (*.bin *.h5 *.hdf5 *.root)",
            )
            if not name:
                return
            paths.append(Path(name))
        self.open_pair(paths[0], paths[1])

    def open_pair(self, first: Path, second: Path | None = None) -> None:
        self.cancel()
        self.status.setText("Checking capture metadata…")
        self._set_busy(True)
        self._job.start(lambda _: load_pair(first, second), self._loaded, self._failed)

    def _loaded(self, pair: CapturePair) -> None:
        self.pair = pair
        self.analysis_result = None
        self.summary.clear()
        for curve in (self.delay_curve, self.fit_curve, *self.energy_curves, *self.projections):
            curve.clear()
        self.image.clear()
        self.tabs.setCurrentIndex(0)
        self.tabs.setTabEnabled(1, False)
        self.source.setText(
            "\n".join(f"CH{i} • {p.name}\n{pair.records[i]:,} records"
                      for i, p in enumerate(pair.files))
            + ("\n" + "\n".join(pair.warnings) if pair.warnings else "")
        )
        self.restore()
        self._set_busy(False)
        self.recalculate()

    def restore(self) -> None:
        if self.pair is None:
            return
        s = self.pair.recorded
        self.rule.setCurrentText(_RULES[3] if s.not_ch1 else _RULES[4] if s.not_ch0 else s.operator)
        self.fine.setChecked(s.fine_timing)
        self.filter_zc.setChecked(s.filter_zero_zc_offset)
        self.fit_y0.setChecked(s.fit_y0)
        self.low.setValue(s.low_ns)
        self.high.setValue(s.high_ns)
        # Keep exact 1/8192 ns bounds when Qt rounds displayed values to six decimals.
        self._displayed_bounds = (self.low.value(), self.high.value())
        self.delay.setValue(s.channel_delay_ns)
        self.sidebands.setChecked(s.random_sidebands)
        self.gap.setValue(s.random_sideband_gap_q / TIME_Q_PER_NS)
        for roi, (box, low, high) in zip((s.roi_ch0, s.roi_ch1), self.rois, strict=True):
            box.setChecked(roi is not None)
            low.setValue(roi[0] if roi else 0)
            high.setValue(roi[1] if roi else HISTOGRAM_BINS - 1)
        self._refresh()

    def _refresh(self) -> None:
        pairs = self.rule.currentIndex() == 0
        self.sidebands.setEnabled(pairs)
        self.gap.setEnabled(pairs and self.sidebands.isChecked())
        self.fit_y0.setEnabled(pairs and self.fine.isChecked())
        self.filter_zc.setEnabled(self.fine.isChecked())
        self._changed()

    def _changed(self) -> None:
        if self.analysis_result is not None and not self._job.busy:
            self.status.setText("Settings edited. Recalculate to update the displayed result.")

    def _set_busy(self, busy: bool) -> None:
        self.options.setEnabled(not busy and self.pair is not None)
        self.run_button.setEnabled(self.options.isEnabled())
        self.cancel_button.setEnabled(busy)
        self.open_session.setEnabled(not busy)
        self.open_files.setEnabled(not busy)
        self.progress.setVisible(busy)
        if busy:
            self.progress.setValue(0)

    @Slot(int, int)
    def _set_progress(self, generation: int, percent: int) -> None:
        if self._generation == generation:
            self.progress.setValue(percent)

    def cancel(self) -> None:
        self._generation += 1
        if self._job.busy:
            self._job.cancel()
            self._set_busy(False)
            self.status.setText("Cancelled. Existing plots retain their previous settings.")

    def _failed(self, message: str) -> None:
        self._set_busy(False)
        if self.analysis_result is not None:
            message += " Previous result retained."
        self.status.setText(message)

    def _settings(self, pair: CapturePair) -> CoincidenceSettings:
        def roi(index: int) -> tuple[int, int] | None:
            box, low, high = self.rois[index]
            if not box.isChecked():
                return None
            if low.value() > high.value():
                raise ValueError(f"CH{index} ROI is reversed")
            return low.value(), high.value()

        rule = self.rule.currentIndex()
        low, high = self._displayed_bounds
        return replace(
            pair.recorded,
            operator=self.rule.currentText() if rule < 3 else "AND",
            not_ch0=rule == 4, not_ch1=rule == 3,
            low_q=(pair.recorded.low_q if self.low.value() == low
                   else time_q(self.low.value(), ROUND_CEILING)),
            high_q=(pair.recorded.high_q if self.high.value() == high
                    else time_q(self.high.value(), ROUND_FLOOR)),
            channel_delay_q=time_q(self.delay.value()),
            fine_timing=self.fine.isChecked(),
            filter_zero_zc_offset=self.fine.isChecked() and self.filter_zc.isChecked(),
            fit_y0=self.fit_y0.isChecked(),
            roi_ch0=roi(0), roi_ch1=roi(1),
            random_sidebands=rule == 0 and self.sidebands.isChecked(),
            random_sideband_gap_q=time_q(self.gap.value()),
        )

    def recalculate(self) -> None:
        pair = self.pair
        if pair is None or self._job.busy:
            return
        try:
            settings = self._settings(pair)
        except ValueError as exc:
            self._failed(str(exc))
            return
        self._generation += 1
        generation = self._generation
        self._set_busy(True)
        self.status.setText("Analyzing all recorded events…")
        emit = self._progress.emit
        self._job.start(
            lambda stop: analyze_pair(
                pair, settings, cancelled=stop.is_set,
                progress=lambda value: emit(generation, value),
            ),
            self._display, self._failed,
        )

    def _display(self, result: OfflineResult) -> None:
        self.analysis_result = result
        self._set_busy(False)
        s, snap = result.settings, result.snapshot
        pairs = s.operator == "AND" and not (s.not_ch0 or s.not_ch1)
        self.tabs.setTabEnabled(1, pairs)
        if pairs:
            self._plots[0].setTitle("Signed CH1 − CH0 delay")
            self._plots[0].setLabel("bottom", "Δt (ns)")
            self.delay_curve.setData(
                s.low_ns + np.arange(len(snap.delay_counts) + 1) * s.bin_width_ns,
                snap.delay_counts,
            )
        else:
            self.tabs.setCurrentIndex(0)
            self._plots[0].setTitle("Accepted events • last 600 seconds")
            self._plots[0].setLabel("bottom", "Elapsed time (s)")
            if len(snap.rate_seconds):
                self.delay_curve.setData(
                    np.append(snap.rate_seconds, snap.rate_seconds[-1] + 1), snap.rate_counts
                )
            else:
                self.delay_curve.clear()
        for curve, values in zip(
            self.energy_curves, (snap.energy_ch0, snap.energy_ch1), strict=True
        ):
            curve.setData(np.arange(len(values) + 1), values)
        self._draw_fit()
        self._draw_matrix()
        self.status.setText(
            f"Offline • {snap.pairs:,} pairs • random {snap.random_pairs:,} • "
            f"CH0 {snap.accepted_ch0:,} • CH1 {snap.accepted_ch1:,}"
        )
        text = (
            f"ROI rejects {snap.outside_roi:,} • CFD skipped {snap.cfd_skipped:,} • "
            f"zero ZC skipped CH0/CH1 {snap.zero_offset_rejected[0]:,}/"
            f"{snap.zero_offset_rejected[1]:,} • zero timestamps {snap.zero_timestamps:,}"
        )
        fit = result.fit
        if fit is not None:
            width = (
                f"{fit.fwhm_ns * 1000:.1f} ± {fit.fwhm_uncertainty_ns * 1000:.1f} ps"
                if fit.width_resolved else f"< {fit.fwhm_upper_limit_ns * 1000:.1f} ps"
            )
            text += (
                f"\nCenter {fit.center_ns:+.4f} ns • FWHM {width} • "
                f"Y0 {fit.background_per_bin:.3g} • χ²ν {fit.reduced_chi_square:.2f}"
            )
            if fit.reduced_chi_square > 3:
                text += " • poor Gaussian fit"
        elif pairs and s.fine_timing:
            text += "\nNo qualified Gaussian fit. Check CFD validity, gates and statistics."
        self.summary.setText(text)

    def _draw_fit(self) -> None:
        fit = self.analysis_result.fit if self.analysis_result else None
        if fit is None:
            self.fit_curve.clear()
            return
        x = fit.envelope_delays()
        y = fit.envelope(x)
        if self._plots[0].getAxis("left").logMode:
            x, y = x[y >= 0.5], y[y >= 0.5]
        self.fit_curve.setData(x, y)

    def _draw_matrix(self) -> None:
        if self.analysis_result is None or self.tabs.currentIndex() != 1:
            return
        snap = self.analysis_result.snapshot
        mode = cast(MatrixMode, self.mode.currentData())
        counts = select_matrix(
            snap.prompt_matrix, snap.random_matrix, mode,
            random_scale=self.analysis_result.settings.random_scale,
        )
        values = display_matrix(counts, logarithmic=self.log_color.isChecked())
        peak = max(1.0, float(np.max(np.abs(values))))
        signed = mode == "corrected"
        self.color.setColorMap(pg.colormap.get("CET-D1" if signed else "CET-L9"))
        self.image.setImage(values, autoLevels=False)
        self.color.setLevels((-peak if signed else 0.0, peak))
        self.image.setRect(QRectF(0, 0, HISTOGRAM_BINS, HISTOGRAM_BINS))
        projections = matrix_projections(
            counts, ch0_gate=self.gates[0].getRegion(), ch1_gate=self.gates[1].getRegion()
        )
        for curve, bins in zip(self.projections, projections, strict=True):
            curve.setData(matrix_channel_edges(), bins)

    def _save_matrix(self) -> None:
        result = self.analysis_result
        if result is None or self._export.busy:
            return
        filename, selected = QFileDialog.getSaveFileName(
            self, "Export offline matrix", str(result.pair.files[0].parent / "offline_matrix"),
            "HDF5 (*.h5);;ROOT (*.root)",
        )
        if not filename:
            return
        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix(".root" if "ROOT" in selected else ".h5")
        metadata = {
            "source": "offline_listmode", "session_id": result.pair.session_id,
            "files": [p.name for p in result.pair.files], "warnings": result.pair.warnings,
            "recorded": asdict(result.pair.recorded), "settings": asdict(result.settings),
            "time_q_per_ns": TIME_Q_PER_NS,
            "projection_gates": [list(g.getRegion()) for g in self.gates],
            "timing_fit": asdict(result.fit) if result.fit else None,
        }
        self._export.start(
            lambda _: export_coincidence_matrix(
                path, prompt=result.snapshot.prompt_matrix, random=result.snapshot.random_matrix,
                random_scale=result.settings.random_scale, metadata=metadata,
            ),
            lambda _: self.status.setText(f"Matrix saved to {path}"),
            lambda error: self.status.setText(f"Matrix export failed: {error}"),
        )
