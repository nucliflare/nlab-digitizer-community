from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QRectF, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QKeyEvent, QShowEvent
from PySide6.QtWidgets import QWidget

from nlab.analysis.dose_calibration import PsdDoseCalibrationSnapshot
from nlab.analysis.psd import PsdAccumulator
from nlab.hardware.digitizer.dma import McaEventBuffer
from nlab.hardware.digitizer.iio_listmode import concatenate_events
from nlab.ui.ui_psd_view import Ui_PSDView
from nlab.views.app_events import application_event_hub
from nlab.views.image_display import transparent_sparse_bins
from nlab.views.panel_status import PanelStatus
from nlab.views.plot_viewbox import show_frame_axes, style_plot_widget
from nlab.views.psd_fom_widget import PsdFomWidget
from nlab.views.responsive_layout import configure_psd_layout

log = logging.getLogger(__name__)

_DISPLAY_INTERVAL_MS = 100
_LARGE_RENDER_INTERVAL_MS = 200
_PREVIEW_LIMIT = 1024 * 512


def _preview_peaks(matrix: np.ndarray) -> np.ndarray:
    """Reduce only the live image. Preserve peaks and exact full-domain bin edges."""
    # Adjacent comparisons avoid a large float image and keep singletons
    # transparent even if several of them share a displayed pixel.
    for axis, limit in ((0, 1024), (1, 256)):
        while matrix.shape[axis] > limit and matrix.shape[axis] % 2 == 0:
            if axis == 0:
                matrix = np.maximum(matrix[::2], matrix[1::2])
            else:
                matrix = np.maximum(matrix[:, ::2], matrix[:, 1::2])
    return matrix


_MATRIX_COLUMN_LEFT_AXIS_WIDTH = 84


class PSDController(QWidget):
    """Live PSD matrix and projections for one MCA channel.

    The controller drains decoded event batches already produced by the MCA
    DMA worker. It never owns an IIO context or DMA buffer, so plotting cannot
    alter the stop/drain/close sequence in the hardware backend.
    """

    def __init__(
        self,
        event_buffer: McaEventBuffer,
        channel: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._event_buffer = event_buffer
        self._channel = channel
        self._capturing = False
        self._capture_failed = False
        self._capture_note = "Waiting for DMA with Charge Comparison enabled."
        self._last_dropped_records = 0
        self._energy_log_y = False
        self._session_replay_batches: list[np.ndarray] | None = None
        self._session_replay_previous_settings: dict[str, object] | None = None
        self._session_replay_timer_was_active = False
        self._session_replay_reconfigure: Callable[[PsdAccumulator], None] | None = None
        self._session_replay_render_pending = False
        self._live_render_pending = False

        self.ui = Ui_PSDView()
        self.ui.setupUi(self)
        self.ui.comboMatrixScale.setItemData(0, "log")
        self.ui.comboMatrixScale.setItemData(1, "linear")
        self.status = PanelStatus(self, self._capture_note)
        configure_psd_layout(self, self.ui)
        self._accumulator = self._make_accumulator()
        self._setup_plots()
        self._connect_signals()
        event_hub = application_event_hub()
        if event_hub is not None:
            event_hub.register(self, self.eventFilter, events=(QEvent.Type.KeyPress,))

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._paint_pending_live)
        self._timer = QTimer(self)
        self._timer.setInterval(_DISPLAY_INTERVAL_MS)
        self._timer.timeout.connect(self.process_pending_events)
        self._timer.start()
        self._reset_display_ranges()
        self._render()

    def _make_accumulator(self) -> PsdAccumulator:
        return PsdAccumulator(
            energy_bins=self.ui.spinEnergyBins.value(),
            ratio_bins=self.ui.spinRatioBins.value(),
            energy_right_shift=self.ui.spinEnergyShift.value(),
            ratio_range=(self.ui.spinRatioMin.value(), self.ui.spinRatioMax.value()),
        )

    def _setup_plots(self) -> None:
        for widget in (self.ui.plotPsd, self.ui.plotRatio, self.ui.plotEnergy):
            style_plot_widget(widget)

        self._psd_plot = self.ui.plotPsd.getPlotItem()
        show_frame_axes(self._psd_plot)
        self._psd_plot.getViewBox().setDefaultPadding(0.0)
        self._psd_plot.setLabel("bottom", "Trapezoid energy", units="raw")
        self._psd_plot.setLabel("left", "1 - charge / trapezoid")
        self._psd_image = pg.ImageItem(axisOrder="row-major")
        self._psd_image.setLookupTable(pg.colormap.get("CET-L9").getLookupTable())
        self._psd_plot.addItem(self._psd_image)

        self._cut_line = pg.InfiniteLine(
            angle=0,
            movable=True,
            bounds=self._accumulator.ratio_range,
            pen=pg.mkPen("#e63946", width=2),
            hoverPen=pg.mkPen("#ff6b6b", width=3),
        )
        self._cut_line.setPos(self.ui.spinCut.value())
        self._psd_plot.addItem(self._cut_line)

        self._energy_roi = pg.LinearRegionItem(
            values=(0.0, self._accumulator.energy_range[1] / 4.0),
            orientation="vertical",
            bounds=self._accumulator.energy_range,
            brush=pg.mkBrush(80, 140, 220, 35),
        )
        self._psd_plot.addItem(self._energy_roi)

        self._ratio_plot = self.ui.plotRatio.getPlotItem()
        show_frame_axes(self._ratio_plot)
        self._ratio_plot.showGrid(x=True, y=True, alpha=0.2)
        self._ratio_plot.setLabel("bottom", "Counts")
        self._ratio_plot.setLabel("left", "PSD ratio")
        self._ratio_curve = self._ratio_plot.plot(pen=pg.mkPen("#6a4c93", width=1.5))
        self._ratio_cut_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen("#e63946", width=1.5),
        )
        self._ratio_plot.addItem(self._ratio_cut_line)

        self._energy_plot = self.ui.plotEnergy.getPlotItem()
        show_frame_axes(self._energy_plot)
        self._energy_plot.showGrid(x=True, y=True, alpha=0.2)
        self._energy_plot.setLabel("bottom", "Trapezoid energy", units="raw")
        self._energy_plot.setLabel("left", "Counts")
        self._energy_plot.addLegend(offset=(10, 10))
        # The energy projection shares the matrix's X range: equal left axis
        # widths (and zero-width frame axes on the right) keep their view boxes
        # the same width. The ratio projection likewise matches the matrix's
        # top frame axis and bottom axis height.
        for plot in (self._psd_plot, self._energy_plot):
            plot.getAxis("left").setWidth(_MATRIX_COLUMN_LEFT_AXIS_WIDTH)
        self.ui.plotEnergy.setToolTip(
            "Hover here and press L to toggle logarithmic Y scale. "
            "Shift+wheel zooms X; Ctrl+wheel zooms Y."
        )
        self._below_curve = self._energy_plot.plot(
            pen=pg.mkPen("#277da1", width=1.5), name="Below cut"
        )
        self._above_curve = self._energy_plot.plot(
            pen=pg.mkPen("#f8961e", width=1.5), name="Above cut"
        )

        # The Designer form keeps the generated UI simple. Re-place the energy
        # spectrum here so the shared fit panel occupies the requested lower-right
        # cell beside it.
        self.ui.plotsLayout.removeWidget(self.ui.plotEnergy)
        self.ui.plotsLayout.addWidget(self.ui.plotEnergy, 1, 0, 1, 1)
        self._fom_widget = PsdFomWidget(self._ratio_plot, self)
        self._fom_widget.setObjectName("psdFomWidget")
        self._fom_widget.set_ratio_range(self._accumulator.ratio_range)
        self.ui.plotsLayout.addWidget(self._fom_widget, 1, 1, 1, 1)

    def _connect_signals(self) -> None:
        for spinbox in (
            self.ui.spinEnergyBins,
            self.ui.spinRatioBins,
            self.ui.spinEnergyShift,
            self.ui.spinRatioMin,
            self.ui.spinRatioMax,
        ):
            spinbox.editingFinished.connect(self._on_analysis_settings_changed)
        self.ui.spinCut.valueChanged.connect(self._on_cut_spin_changed)
        self.ui.btnClear.clicked.connect(self.clear)
        self.ui.comboMatrixScale.currentIndexChanged.connect(self._render_image)
        self._cut_line.sigPositionChanged.connect(self._on_cut_line_changed)
        self._energy_roi.sigRegionChangeFinished.connect(self._render_projections)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Handle the local log shortcut without stealing a global key."""
        # Key-press handler on the application event hub (nlab.views.app_events).
        if event.type() != QEvent.Type.KeyPress:
            return False
        if (
            self.isVisible()
            and self.ui.plotEnergy.underMouse()
            and isinstance(event, QKeyEvent)
            and event.key() == Qt.Key.Key_L
            and event.modifiers()
            in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier)
            and not event.isAutoRepeat()
        ):
            self.set_energy_log_y(not self._energy_log_y)
            return True
        return super().eventFilter(watched, event)

    def set_energy_log_y(self, enabled: bool) -> None:
        """Set logarithmic Y display on the bottom energy histogram."""
        self._energy_log_y = bool(enabled)
        self._energy_plot.setLogMode(y=self._energy_log_y)

    def begin_capture(self, enabled: bool, note: str = "") -> None:
        """Reset the live view and declare whether this capture feeds PSD."""
        self._event_buffer.clear()
        self._accumulator.reset()
        self._last_dropped_records = 0
        self._capturing = enabled
        self._capture_failed = False
        self._fom_widget.clear_fit()
        self._capture_note = note or (
            "Recording live PSD."
            if enabled
            else "PSD inactive: enable Charge Comparison before starting DMA."
        )
        self._render()

    def finish_capture(self) -> None:
        """Consume the DMA tail and mark the current matrix complete."""
        self.process_pending_events()
        self._finish_preview()
        if (self._accumulator.statistics.received or self._last_dropped_records) and (
            not self._capture_failed
        ):
            self._capture_note = (
                "Partial PSD (display drops). Check the raw capture separately."
                if self._last_dropped_records else "Capture complete."
            )
        self._update_status()

    def _finish_preview(self) -> None:
        large = self._large_live_matrix()
        self._capturing = False
        if large:
            self._preview_timer.stop()
            self._live_render_pending = True
            self._paint_pending_live()

    def set_capture_error(self, message: str) -> None:
        self._finish_preview()
        self._capture_failed = True
        self._capture_note = f"DMA error: {message}"
        self._update_status()

    def clear(self) -> None:
        self._event_buffer.clear()
        self._accumulator.reset()
        self._last_dropped_records = 0
        self._fom_widget.clear_fit()
        self._render()

    @property
    def channel(self) -> int:
        return self._channel

    def dose_calibration_snapshot(self) -> PsdDoseCalibrationSnapshot:
        """Return cumulative below/above-cut totals for the full view and ROI."""
        cut = float(self.ui.spinCut.value())
        below, above = self._accumulator.energy_projections(cut)
        roi = tuple(sorted(float(value) for value in self._energy_roi.getRegion()))
        edges = self._accumulator.energy_edges
        first = int(
            np.clip(
                np.searchsorted(edges, roi[0], side="right") - 1,
                0,
                self._accumulator.energy_bins,
            )
        )
        last = int(
            np.clip(
                np.searchsorted(edges, roi[1], side="left"),
                0,
                self._accumulator.energy_bins,
            )
        )
        return PsdDoseCalibrationSnapshot(
            cut=cut,
            roi=(roi[0], roi[1]),
            below_cut_total_counts=int(np.sum(below, dtype=np.uint64)),
            above_cut_total_counts=int(np.sum(above, dtype=np.uint64)),
            below_cut_roi_counts=int(np.sum(below[first:last], dtype=np.uint64)),
            above_cut_roi_counts=int(np.sum(above[first:last], dtype=np.uint64)),
        )

    def process_pending_events(self) -> None:
        if self._session_replay_batches is not None:
            return
        batches, dropped_records = self._event_buffer.drain()
        self._last_dropped_records = dropped_records
        if not batches:
            self._update_status()
            return
        try:
            # Histogram counts are additive: one 2-D histogram over every
            # pending event replaces a full dense-matrix add per 1024-event
            # batch, which dominated at high rates or large bin counts.
            events = concatenate_events(batches)
            self._accumulator.add_events(events)
        except (TypeError, ValueError):
            log.exception("PSD ch%d: failed to analyze a DMA event batch", self._channel)
            self._capture_failed = True
            self._capture_note = "Partial PSD (analysis error). Raw DMA recording continues."
        self._live_render_pending = True
        if self.isVisible() and self._large_live_matrix():
            if not self._preview_timer.isActive():
                self._preview_timer.start(_LARGE_RENDER_INTERVAL_MS)
        elif self.isVisible():
            self._render()
            return
        self._update_status()

    def _large_live_matrix(self) -> bool:
        return self._capturing and self._accumulator.matrix.size > _PREVIEW_LIMIT

    def _paint_pending_live(self) -> None:
        if self._live_render_pending and self.isVisible():
            self._render()

    def _on_analysis_settings_changed(self) -> None:
        ratio_range = (self.ui.spinRatioMin.value(), self.ui.spinRatioMax.value())
        if ratio_range[0] >= ratio_range[1]:
            self.status.setText("Ratio minimum must be smaller than ratio maximum.")
            return
        accumulator = self._accumulator
        if (
            accumulator.energy_bins == self.ui.spinEnergyBins.value()
            and accumulator.ratio_bins == self.ui.spinRatioBins.value()
            and accumulator.energy_right_shift == self.ui.spinEnergyShift.value()
            and accumulator.ratio_range == ratio_range
        ):
            return
        # Keep the selected population in plot coordinates. Only a narrower
        # domain may clamp the cut/ROI; editing a bin count must not reseed them.
        cut = self.ui.spinCut.value()
        energy_roi = self._energy_roi.getRegion()
        self._event_buffer.clear()
        self._accumulator = self._make_accumulator()
        self._last_dropped_records = 0
        with QSignalBlocker(self.ui.spinCut):
            self.ui.spinCut.setRange(*ratio_range)
            self.ui.spinCut.setValue(float(np.clip(cut, *ratio_range)))
        with QSignalBlocker(self._cut_line):
            self._cut_line.setBounds(ratio_range)
            self._cut_line.setPos(self.ui.spinCut.value())
        with QSignalBlocker(self._energy_roi):
            self._energy_roi.setBounds(self._accumulator.energy_range)
            self._energy_roi.setRegion(tuple(np.clip(energy_roi, *self._accumulator.energy_range)))
        self._fom_widget.set_ratio_range(self._accumulator.ratio_range)
        if self._session_replay_reconfigure is not None:
            self._session_replay_reconfigure(self._make_accumulator())
        elif self._session_replay_batches is not None:
            try:
                for events in self._session_replay_batches:
                    self._accumulator.add_events(events)
            except (TypeError, ValueError):
                log.exception("PSD ch%d: session replay analysis failed", self._channel)
                self._capture_note = "Session replay analysis failed."
        if (
            self._accumulator.energy_range != accumulator.energy_range
            or self._accumulator.ratio_range != accumulator.ratio_range
        ):
            self._reset_display_ranges()
        self._render()

    def begin_session_replay(
        self,
        events: np.ndarray | None = None,
        settings: object = None,
    ) -> None:
        """Prepare progressive PSD accumulation from recorded event batches."""
        self._session_replay_previous_settings = self.configuration_settings()
        self._session_replay_timer_was_active = self._timer.isActive()
        self._timer.stop()
        self._event_buffer.clear()
        if isinstance(settings, dict):
            self.apply_configuration_settings(settings)
        self._session_replay_batches = []
        self._accumulator = self._make_accumulator()
        self._last_dropped_records = 0
        self._capturing = False
        self._capture_failed = False
        self._capture_note = "Session replay: waiting for recorded events."
        if events is not None:
            self.display_session_replay_events(events)
        self._reset_display_ranges()
        self._render()

    def display_session_replay_events(self, events: np.ndarray) -> None:
        """Add one captured DMA batch to the replay PSD accumulator."""
        if self._session_replay_batches is None:
            return
        copied = np.asarray(events).reshape(-1).copy()
        self._session_replay_batches.append(copied)
        try:
            self._accumulator.add_events(copied)
        except (TypeError, ValueError):
            self._capture_note = "Session replay analysis failed."
            raise
        self._capture_note = "Session replay in progress."
        self._render()

    def finish_session_replay(self) -> None:
        if self._session_replay_batches is None:
            return
        self._capture_note = "Session replay complete; final PSD is held."
        self._update_status()

    def session_replay_accumulator(self) -> PsdAccumulator:
        """Return a fresh configured accumulator for exclusive worker ownership."""
        return self._make_accumulator()

    def use_session_replay_worker(self, reconfigure: Callable[[PsdAccumulator], None]) -> None:
        self._session_replay_reconfigure = reconfigure

    def display_session_replay_snapshot(
        self, accumulator: PsdAccumulator, complete: bool,
    ) -> None:
        if self._session_replay_batches is None:
            return
        # A settings edit can race an already-published snapshot. Do not restore
        # the old bins/ranges while the worker re-analyzes the retained batches.
        if not accumulator.same_configuration(self._accumulator):
            return
        self._accumulator = accumulator
        self._capture_note = (
            "Session replay complete; final PSD is held."
            if complete else "Session replay in progress."
        )
        self._session_replay_render_pending = True
        if self.isVisible():
            self._render()
            self._session_replay_render_pending = False
        else:
            self._update_status()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        if self._session_replay_render_pending or self._live_render_pending:
            self._render()
            self._session_replay_render_pending = False
            self._live_render_pending = False

    def end_session_replay(self) -> None:
        """Remove replay products and restore the pre-replay analysis controls."""
        if self._session_replay_batches is None:
            return
        previous = self._session_replay_previous_settings
        restart_timer = self._session_replay_timer_was_active
        self._session_replay_reconfigure = None
        self._session_replay_render_pending = False
        self._session_replay_batches = None
        self._session_replay_previous_settings = None
        self._session_replay_timer_was_active = False
        if previous is not None:
            self.apply_configuration_settings(previous)
        else:
            self._accumulator = self._make_accumulator()
            self._render()
        self._capture_note = "Waiting for DMA with Charge Comparison enabled."
        self._update_status()
        if restart_timer:
            self._timer.start()

    def _on_cut_spin_changed(self, value: float) -> None:
        self._cut_line.blockSignals(True)
        self._cut_line.setPos(value)
        self._cut_line.blockSignals(False)
        self._ratio_cut_line.setPos(value)
        self._render_projections()

    def _on_cut_line_changed(self) -> None:
        value = float(np.clip(self._cut_line.value(), *self._accumulator.ratio_range))
        self.ui.spinCut.setValue(value)

    def _render(self) -> None:
        self._preview_timer.stop()
        self._live_render_pending = False
        self._render_image()
        self._render_projections()
        self._update_status()

    def _render_image(self) -> None:
        """Change density colors without rebinning or touching projections/fits."""
        counts = self._accumulator.matrix
        matrix = (_preview_peaks(counts) if self._large_live_matrix() else counts).T
        displayed = transparent_sparse_bins(matrix, matrix)
        if self.ui.comboMatrixScale.currentData() == "log":
            np.log1p(displayed, out=displayed)
        # Hidden counts (0 and 1) never exceed the minimum colour scale.
        high = max(1.0, float(np.nanmax(displayed, initial=0.0)))
        self._psd_image.setImage(displayed, autoLevels=False, levels=(0.0, high))
        energy_low, energy_high = self._accumulator.energy_range
        ratio_low, ratio_high = self._accumulator.ratio_range
        self._psd_image.setRect(
            QRectF(energy_low, ratio_low, energy_high - energy_low, ratio_high - ratio_low)
        )

    def _render_projections(self) -> None:
        cut = self.ui.spinCut.value()
        below, above = self._accumulator.energy_projections(cut)
        energy = self._accumulator.energy_centers
        self._below_curve.setData(energy, below)
        self._above_curve.setData(energy, above)

        ratio_counts = self._accumulator.ratio_projection(self._energy_roi.getRegion())
        self._ratio_curve.setData(ratio_counts, self._accumulator.ratio_centers)
        self._fom_widget.set_projection(self._accumulator.ratio_centers, ratio_counts)
        self._ratio_cut_line.setPos(cut)

    def _update_status(self) -> None:
        stats = self._accumulator.statistics
        state = self._capture_note
        if self._capturing and not self._capture_failed:
            state = "Recording (peak preview)" if self._large_live_matrix() else "Recording"
            if self._last_dropped_records:
                state += " • Partial PSD"
        self.status.setText(
            f"{state}  Accepted: {stats.accepted:,}/{stats.received:,}; "
            f"zero energy: {stats.zero_total:,}; outside view: {stats.outside_range:,}; "
            f"display drops: {self._last_dropped_records:,}."
        )

    def _reset_display_ranges(self) -> None:
        self._ratio_plot.setYRange(*self._accumulator.ratio_range, padding=0.0)
        self._energy_plot.setXRange(*self._accumulator.energy_range, padding=0.0)
        self._psd_plot.setRange(
            xRange=self._accumulator.energy_range,
            yRange=self._accumulator.ratio_range,
            padding=0.0,
        )

    def reset_zoom(self) -> None:
        self._reset_display_ranges()
        self._ratio_plot.autoRange()
        self._ratio_plot.setYRange(*self._accumulator.ratio_range, padding=0.0)
        self._energy_plot.autoRange()
        self._energy_plot.setXRange(*self._accumulator.energy_range, padding=0.0)
        self._psd_plot.setRange(
            xRange=self._accumulator.energy_range,
            yRange=self._accumulator.ratio_range,
            padding=0.0,
        )

    def configuration_settings(self) -> dict[str, object]:
        return {
            "energy_bins": self.ui.spinEnergyBins.value(),
            "ratio_bins": self.ui.spinRatioBins.value(),
            "energy_right_shift": self.ui.spinEnergyShift.value(),
            "ratio_range": [self.ui.spinRatioMin.value(), self.ui.spinRatioMax.value()],
            "ratio_cut": self.ui.spinCut.value(),
            "energy_roi": [float(value) for value in self._energy_roi.getRegion()],
            "energy_log_y": self._energy_log_y,
            "matrix_scale": self.ui.comboMatrixScale.currentData(),
            "fom_fit_roi": [float(value) for value in self._fom_widget.fit_region.getRegion()],
            "fom_centroid_seeds": [float(line.value()) for line in self._fom_widget.centroid_lines],
            "fom_guides_visible": self._fom_widget.guides_checkbox.isChecked(),
            "fom_fit_mode": self._fom_widget.mode_combo.currentData(),
            "fom_use_background": self._fom_widget.background_checkbox.isChecked(),
            "fom_peak_rois": [list(map(float, region.getRegion()))
                              for region in self._fom_widget.peak_regions],
            "fom_continuous": self._fom_widget.continuous_checkbox.isChecked(),
        }

    def apply_configuration_settings(self, settings: object) -> None:
        if not isinstance(settings, dict):
            return
        controls = (
            self.ui.spinEnergyBins,
            self.ui.spinRatioBins,
            self.ui.spinEnergyShift,
            self.ui.spinRatioMin,
            self.ui.spinRatioMax,
            self.ui.spinCut,
            self.ui.comboMatrixScale,
        )
        for control in controls:
            control.blockSignals(True)
        try:
            self.ui.spinEnergyBins.setValue(
                int(settings.get("energy_bins", self.ui.spinEnergyBins.value()))
            )
            self.ui.spinRatioBins.setValue(
                int(settings.get("ratio_bins", self.ui.spinRatioBins.value()))
            )
            self.ui.spinEnergyShift.setValue(
                int(settings.get("energy_right_shift", self.ui.spinEnergyShift.value()))
            )
            ratio_range = settings.get("ratio_range")
            if isinstance(ratio_range, list) and len(ratio_range) == 2:
                self.ui.spinRatioMin.setValue(float(ratio_range[0]))
                self.ui.spinRatioMax.setValue(float(ratio_range[1]))
            scale_index = self.ui.comboMatrixScale.findData(
                settings.get("matrix_scale", "log")
            )
            self.ui.comboMatrixScale.setCurrentIndex(max(0, scale_index))
        finally:
            for control in controls:
                control.blockSignals(False)
        self._on_analysis_settings_changed()
        # Restore an explicit cut only after its new range has been installed;
        # the previous spinbox bounds may not include the saved value.
        if "ratio_cut" in settings:
            self.ui.spinCut.setValue(float(settings["ratio_cut"]))
        self._on_cut_spin_changed(self.ui.spinCut.value())
        energy_roi = settings.get("energy_roi")
        if isinstance(energy_roi, list) and len(energy_roi) == 2:
            self._energy_roi.setRegion((float(energy_roi[0]), float(energy_roi[1])))
        fom_fit_roi = settings.get("fom_fit_roi")
        if isinstance(fom_fit_roi, list) and len(fom_fit_roi) == 2:
            self._fom_widget.fit_region.setRegion((float(fom_fit_roi[0]), float(fom_fit_roi[1])))
        if "fom_fit_mode" in settings:
            mode_index = self._fom_widget.mode_combo.findData(settings["fom_fit_mode"])
            if mode_index >= 0:
                self._fom_widget.mode_combo.setCurrentIndex(mode_index)
        peak_rois = settings.get("fom_peak_rois")
        if isinstance(peak_rois, list) and len(peak_rois) == 2:
            for region, limits in zip(self._fom_widget.peak_regions, peak_rois, strict=True):
                if isinstance(limits, list) and len(limits) == 2:
                    region.setRegion(tuple(map(float, limits)))
        if "fom_use_background" in settings:
            self._fom_widget.background_checkbox.setChecked(bool(settings["fom_use_background"]))
        if "fom_continuous" in settings:
            self._fom_widget.continuous_checkbox.setChecked(bool(settings["fom_continuous"]))
        fom_centroid_seeds = settings.get("fom_centroid_seeds")
        if isinstance(fom_centroid_seeds, list) and len(fom_centroid_seeds) == 2:
            for line, value in zip(
                self._fom_widget.centroid_lines,
                fom_centroid_seeds,
                strict=True,
            ):
                line.setPos(float(value))
        self._fom_widget.guides_checkbox.setChecked(
            bool(settings.get("fom_guides_visible", self._fom_widget.guides_checkbox.isChecked()))
        )
        self.set_energy_log_y(bool(settings.get("energy_log_y", self._energy_log_y)))
        self._render()

    def stop_processing(self) -> None:
        self._preview_timer.stop()
        self._timer.stop()
        event_hub = application_event_hub()
        if event_hub is not None:
            event_hub.unregister(self)
