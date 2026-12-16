"""Plot controls for offline waveform populations, separate from the editable gate view."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from nlab.analysis.waveform_file import WaveformFileIndex
from nlab.analysis.waveform_population import (
    MAX_OVERLAY,
    Alignment,
    PopulationMode,
    PopulationRequest,
    PopulationResult,
    compute_population,
)
from nlab.analysis.waveform_psd import WaveformPsdSettings
from nlab.views import theme
from nlab.views.background_task import BackgroundTask
from nlab.views.plot_viewbox import (
    ModifierZoomViewBox,
    follow_waveform_drawing,
    show_frame_axes,
    style_plot_widget,
)
from nlab.views.time_axis import time_axis_scale


@dataclass(frozen=True)
class PopulationSource:
    index: WaveformFileIndex
    channel: int
    settings: WaveformPsdSettings
    period: float
    current: int
    selected: np.ndarray | None


class WaveformPopulationPanel(QWidget):
    """Keep Single's raw time axis, gates and zoom independent of aligned data."""

    group_opened = Signal()

    def __init__(self, single: pg.PlotWidget, parent: QWidget) -> None:
        super().__init__(parent)
        # Single keeps the workbench's own gate help and plot position.
        self._source: PopulationSource | None = None
        self._task = BackgroundTask(self)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._calculate)
        self._single = single
        self._reset_range = True
        self._scope = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Waveform view", self))
        self.mode = QComboBox(self)
        for label in ("Single", "Overlay", "Persistence", "Statistics"):
            self.mode.addItem(label, label.lower())
        self.mode.setEnabled(False)
        self.mode.setToolTip(
            "Single edits gates. Group views use the active PSD selection or the current "
            "file channel. Return to Single to stop a calculation."
        )
        toolbar.addWidget(self.mode)
        self.controls = QWidget(self)
        options = QHBoxLayout(self.controls)
        options.setContentsMargins(0, 0, 0, 0)
        self.events = QSpinBox(self)
        self.events.setRange(1, MAX_OVERLAY)
        self.events.setValue(50)
        self.events.setKeyboardTracking(False)
        self.events.setToolTip(
            "Start at the displayed event, then take consecutive matches or source frames. "
            "Stop at the end without wrapping. Overlay highlights the first usable trace."
        )
        options.addWidget(QLabel("Events", self))
        options.addWidget(self.events)
        self.all_events = QCheckBox("All", self)
        self.all_events.setToolTip(
            "Use the entire selected cluster, or every frame on this channel without a "
            "selection. Exact statistics on large files can require several passes."
        )
        options.addWidget(self.all_events)
        options.addSpacing(6)
        options.addWidget(QLabel("Align", self))
        self.alignment = QComboBox(self)
        for label, key in (("Frame start", "frame"), ("Peak", "peak"),
                           ("CFD (fraction)", "fraction"), ("Trigger (level)", "threshold")):
            self.alignment.addItem(label, key)
        self.alignment.setToolTip(
            "Peak uses the maximum inside Short. CFD interpolates the last rising crossing "
            "of a fraction of that peak. Trigger uses the first rising crossing of a fixed "
            "level above the corrected baseline. Both are software estimates. "
            "Choose Frame start to keep the original sample positions."
        )
        options.addWidget(self.alignment)
        self.fraction = QSpinBox(self)
        self.fraction.setRange(1, 99)
        self.fraction.setValue(50)
        self.fraction.setSuffix(" %")
        self.fraction.setKeyboardTracking(False)
        options.addWidget(self.fraction)
        self.threshold = QSpinBox(self)
        self.threshold.setRange(1, 65535)
        self.threshold.setValue(100)
        self.threshold.setSuffix(" ADC")
        self.threshold.setToolTip("Positive magnitude after baseline and polarity correction.")
        self.threshold.setKeyboardTracking(False)
        options.addWidget(self.threshold)
        toolbar.addWidget(self.controls)
        self.status = QLabel(self)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(self.status, 1)
        self.stack = QStackedWidget(self)
        self.stack.addWidget(single)
        self._build_plot()
        self.message = QLabel(self)
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stack.addWidget(self.message)
        layout.addWidget(self.stack, 1)
        layout.addLayout(toolbar)
        for control in (self.mode, self.controls, self.widget, self.message, self.status):
            control.setProperty("nlabHelpTopic", "waveform-clusters")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.alignment.currentIndexChanged.connect(self._options_changed)
        self.all_events.toggled.connect(self._options_changed)
        for spin in (self.events, self.fraction, self.threshold):
            spin.valueChanged.connect(self._options_changed)
        self._mode_changed()

    def _build_plot(self) -> None:
        self.widget = pg.PlotWidget(self, viewBox=ModifierZoomViewBox())
        style_plot_widget(self.widget)
        self.stack.addWidget(self.widget)
        self.plot = self.widget.getPlotItem()
        show_frame_axes(self.plot)
        self.plot.showGrid(x=True, y=True, alpha=0.18)
        self.plot.setLabel("left", "Pulse amplitude", units="ADC")
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        for side in ("bottom", "top"):
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        self.plot.getViewBox().sigXRangeChanged.connect(self._time_axis)
        self.legend = self.plot.addLegend(offset=(-10, -10))
        self.mean = self.plot.plot(pen=pg.mkPen("#0075c9", width=2), name="Mean")
        self.median = self.plot.plot(pen=pg.mkPen("#ef821c", width=2), name="Median")
        edge = pg.mkPen(33, 155, 176, 190)
        self.p10 = self.plot.plot(pen=edge, name="P10–P90")
        self.p90 = self.plot.plot(pen=edge)
        for curve in (self.mean, self.median, self.p10, self.p90):
            follow_waveform_drawing(curve)
        self.band = pg.FillBetweenItem(self.p10, self.p90, brush=pg.mkBrush(20, 167, 196, 60))
        self.plot.addItem(self.band)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setColorMap(theme.persistence_colormap())
        self.plot.addItem(self.image)
        self.zero = pg.InfiniteLine(
            pos=0, angle=90, movable=False,
            pen=pg.mkPen(theme.colors().plot_ink, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self.zero, ignoreBounds=True)
        self.overlays: list[pg.PlotDataItem] = []
        self._clear_plot()

    def _time_axis(self, *_args: object) -> None:
        low, high = self.plot.viewRange()[0]
        scale = time_axis_scale(high - low)
        label = "Time" if self.alignment.currentData() == "frame" else "Relative time"
        bottom = self.plot.getAxis("bottom")
        if bottom.labelUnits != scale.unit or bottom.labelText != label:
            bottom.setLabel(label, units=scale.unit)
        for side in ("bottom", "top"):
            self.plot.getAxis(side).setScale(1.0 / scale.ns_per_unit)

    def reset_zoom(self) -> None:
        if self.mode.currentData() == "single":
            self._single.getPlotItem().autoRange()
        else:
            self.plot.autoRange()

    def show_single(self) -> None:
        self.mode.setCurrentIndex(0)

    def _whole(self) -> bool:
        return self.mode.currentData() in ("statistics", "persistence") and (
            self.all_events.isChecked()
        )

    def _mode_changed(self) -> None:
        mode = self.mode.currentData()
        single = mode == "single"
        self.controls.setVisible(not single)
        self.all_events.setVisible(mode in ("statistics", "persistence"))
        with QSignalBlocker(self.events):
            self.events.setMaximum(MAX_OVERLAY if mode == "overlay" else 2_147_483_647)
        if not single:
            self.group_opened.emit()
        self._options_changed()

    def _options_changed(self) -> None:
        self.events.setEnabled(not self._whole())
        self.fraction.setVisible(self.alignment.currentData() == "fraction")
        self.threshold.setVisible(self.alignment.currentData() == "threshold")
        self._reset_range = True
        self._refresh()

    def set_source(self, source: PopulationSource | None) -> None:
        old, self._source = self._source, source
        if source is None:
            self.show_single()
            self.mode.setEnabled(False)
            self._refresh()
            return
        self.mode.setEnabled(True)
        if (old is not None and old.selected is source.selected
                and old.index is source.index and old.channel == source.channel):
            # All stays valid while stepping between matches in the same cluster.
            same_window = self._whole() or old.current == source.current
            if same_window and old.settings == source.settings and old.period == source.period:
                return
            if old.period != source.period:
                self._reset_range = True
        else:
            with QSignalBlocker(self.all_events):
                self.all_events.setChecked(source.selected is not None)
            self.events.setEnabled(not self._whole())
            self._reset_range = True
        self._refresh()

    def _refresh(self) -> None:
        self._timer.stop()
        self._task.cancel()
        if self.stack.currentWidget() is self.widget:
            self._clear_plot()
        self.status.clear()
        self.status.setToolTip("")
        if self.mode.currentData() == "single" or self._source is None:
            self.stack.setCurrentWidget(self._single)
            return
        self.stack.setCurrentWidget(self.message)
        self.message.setText("Preparing waveforms…")
        self._timer.start(25 if self.mode.currentData() == "overlay" else 90)

    def _calculate(self) -> None:
        source = self._source
        if source is None or self.mode.currentData() == "single":
            return
        selected = source.selected
        if selected is None:
            frames: range | np.ndarray = range(source.index.channels[source.channel].frame_count)
            start = source.current
            label = "Frames"
        else:
            frames = selected
            start = int(np.searchsorted(frames, source.current))
            label = "Cluster"
        if self._whole():
            start, end = 0, len(frames)
        else:
            end = min(start + self.events.value(), len(frames))
        # Match numbers start at one, the source Frame control at zero.
        base = 0 if selected is None else 1
        self._scope = f"{label} {start + base:,}–{end - 1 + base:,} of {len(frames):,}"
        self.status.setText(self._scope)
        request = PopulationRequest(
            source.index, source.channel, frames[start:end], source.settings,
            cast(PopulationMode, self.mode.currentData()),
            cast(Alignment, self.alignment.currentData()),
            self.fraction.value() / 100, self.threshold.value(),
        )
        self.message.setText(
            f"Processing {end - start:,} waveforms… Switch to Single to cancel."
        )
        self._task.start(
            lambda cancel: compute_population(request, cancel.is_set),
            self._display, self.message.setText,
        )

    def _clear_plot(self) -> None:
        self.legend.hide()
        self.image.clear()
        self.image.hide()
        self.zero.hide()
        self.band.hide()
        for curve in (self.mean, self.median, self.p10, self.p90, *self.overlays):
            if curve.isVisible():
                curve.clear()
                curve.hide()

    def _display(self, result: PopulationResult) -> None:
        source = self._source
        if source is None:
            return
        period = source.period
        times = (result.first + np.arange(result.width)) * period
        note = self._scope
        if result.too_short or result.unresolved:
            note = (f"{result.count:,} used · {result.too_short:,} short · "
                    f"{result.unresolved:,} unaligned")
        self.zero.setVisible(self.alignment.currentData() != "frame")
        if result.traces is not None:
            self._overlay(times, result.traces)
        elif result.density is not None:
            assert result.amplitude_range is not None
            low, high = result.amplitude_range
            maximum = int(result.density.max())
            self.image.setImage(
                np.log1p(result.density), autoLevels=False, levels=(0, np.log1p(maximum)),
            )
            self.image.setRect(QRectF(
                times[0] - period / 2, low, result.width * period, high - low,
            ))
            self.image.show()
            note += f" · log, max {maximum:,}/bin"
        else:
            for curve, values in ((self.p10, result.lower), (self.p90, result.upper),
                                  (self.mean, result.mean), (self.median, result.median)):
                curve.setData(times, values)
                curve.show()
            self.band.show()
            self.legend.show()
        self.status.setText(note)
        self.status.setToolTip(
            f"{self._scope} · {result.count:,} used · {result.too_short:,} short · "
            f"{result.unresolved:,} unaligned. Per-event baseline removed, polarity corrected."
        )
        self.stack.setCurrentWidget(self.widget)
        self._time_axis()
        if self._reset_range:
            self.plot.autoRange()
            self._reset_range = False

    def _overlay(self, times: np.ndarray, traces: np.ndarray) -> None:
        while len(self.overlays) < len(traces):
            first = not self.overlays
            pen = pg.mkPen("#ef821c", width=1.6) if first else pg.mkPen(0, 142, 205, 85)
            curve = self.plot.plot(pen=pen)
            if first:
                curve.setZValue(2)
            follow_waveform_drawing(curve)
            self.overlays.append(curve)
        for curve, values in zip(self.overlays, traces, strict=False):
            curve.setData(times, values)
            curve.show()
