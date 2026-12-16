"""Two-channel, software-synchronized MCA coincidence measurement view."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from nlab.analysis.coincidence import (
    COINCIDENCE_MATRIX_BINS,
    HISTOGRAM_BINS,
    CoincidenceAnalyzer,
    CoincidencePeakFit,
    CoincidenceSettings,
    CoincidenceSnapshot,
    fit_coincidence_peak,
)
from nlab.analysis.coincidence_matrix import (
    MatrixMode,
    display_matrix,
    export_coincidence_matrix,
    matrix_channel_edges,
    matrix_projections,
    select_matrix,
)
from nlab.analysis.timing_quality import TimingReference, comparable_peak, timing_quality
from nlab.controllers.global_controller import GlobalController
from nlab.controllers.mca_controller import MCAController
from nlab.hardware.digitizer.digitizer import Digitizer
from nlab.hardware.digitizer.dma import IIOMcaDmaStreamer, McaEventBuffer
from nlab.hardware.digitizer.iio_listmode import TIME_Q_PER_NS, VDPP_ZC_CALC_SCHEMA
from nlab.hardware.digitizer.mca_capture import McaDmaOutputMode
from nlab.utils.recording_paths import measurement_folder
from nlab.utils.settings_io import write_configuration
from nlab.views import theme
from nlab.views.app_events import application_event_hub
from nlab.views.background_task import BackgroundTask
from nlab.views.energy_axis import CalibratedEnergyAxis
from nlab.views.image_display import transparent_sparse_bins
from nlab.views.panel_status import PanelStatus
from nlab.views.plot_viewbox import (
    ModifierZoomViewBox,
    NLabPlotWidget,
    is_histogram_log_shortcut,
    show_frame_axes,
)
from nlab.views.responsive_layout import scroll_column
from nlab.workers.coincidence_worker import CoincidenceAnalysisThread

if TYPE_CHECKING:
    from nlab.session.replay import CoincidenceReplaySource

log = logging.getLogger(__name__)


class CoincidenceState(StrEnum):
    """Paired-session lifecycle; values are recorded in the session manifest."""

    IDLE = "idle"
    ARMING = "arming"  # both readers arming; shared START still LOW
    RUNNING = "running"  # shared START asserted
    STOPPING = "stopping"  # START lowered; both streams draining


def _ns_to_q(value: float, rounding: str) -> int:
    """Convert a displayed decimal-ns value to the contract's exact time grid."""
    scaled = Decimal(str(value)) * TIME_Q_PER_NS
    return int(scaled.to_integral_value(rounding=rounding))


@dataclass(frozen=True)
class _ReplayExport:
    """The session replay that produced a held snapshot, as its export records it."""

    source: CoincidenceReplaySource | None
    settings: CoincidenceSettings
    timing_fit: CoincidencePeakFit | None
    complete: bool

    @property
    def file_stem(self) -> str:
        name = self.source.path.stem if self.source is not None else ""
        return f"coincidence_replay_{name}_matrix" if name else "coincidence_replay_matrix"


class CoincidenceController(QWidget):
    """Own both MCA DMA sessions and the shared start until both are drained."""

    session_state = Signal(str, object)

    def __init__(
        self,
        devices: list[Digitizer],
        mca_views: list[MCAController],
        global_view: GlobalController,
        parent: QWidget | None = None,
        *,
        channel_labels: list[str] | None = None,
        filter_zero_zc_offset: bool = False,
        fit_y0: bool = True,
    ) -> None:
        super().__init__(parent)
        if len(devices) < 2 or len(mca_views) < 2:
            raise ValueError("coincidence requires two MCA channels")
        self._devices = devices[:2]
        self._mca_views = mca_views[:2]
        self._global_view = global_view
        self._channel_labels = tuple(channel_labels or ("CH0", "CH1"))
        if len(self._channel_labels) != 2:
            raise ValueError("channel_labels must contain two entries")
        self._sync = devices[0].mca.sync
        self._state = CoincidenceState.IDLE
        self._replay_hardware_interlocked = False
        self._run_error: str | None = None
        self._session_id: str | None = None
        self._session_manifest: Path | None = None
        self._run_mode = McaDmaOutputMode.BINARY
        self._files: tuple[Path | None, Path | None] = (None, None)
        self._buffers: tuple[McaEventBuffer, McaEventBuffer] | None = None
        self._analysis: CoincidenceAnalysisThread | None = None
        self._last_rendered_snapshot: CoincidenceSnapshot | None = None
        self._timing_fit: CoincidencePeakFit | None = None
        self._last_peak: TimingReference | None = None
        self._reference_peak: TimingReference | None = None
        self._run_controls: tuple[tuple[float, ...], ...] = ()
        self._ready: set[int] = set()
        self._finished: set[int] = set()
        self._prior_ext: tuple[bool, bool] | None = None
        self._prior_source: int | None = None
        self._prior_dma_check: tuple[bool, bool] | None = None
        self._filter_zero_zc_offset = filter_zero_zc_offset
        self._fit_y0 = fit_y0
        self._deferred_fit_y0: bool | None = None
        self._current_settings = CoincidenceSettings()
        # Settings the measurement's analysis used; the controls may change later.
        self._run_settings = CoincidenceSettings()
        # Manifest recorded when the last measurement finished; exports add to it.
        self._finished_manifest: dict[str, object] | None = None
        # Replay that produced _last_rendered_snapshot; None for the measurement.
        self._held_replay: _ReplayExport | None = None
        self._session_replay_source: CoincidenceReplaySource | None = None
        self._session_replay_complete = False
        self._session_replay_previous_settings: dict[str, object] | None = None
        self._session_replay_timer_was_active = False
        self._session_replay_analyzer: CoincidenceAnalyzer | None = None
        self._session_replay_pending: tuple[
            CoincidenceSnapshot, CoincidencePeakFit | None,
        ] | None = None
        self._analysis_epochs: list[dict[str, object]] = []
        self._firmware_identity_snapshot: list[dict[str, object]] = []
        self._matrix_exports: list[str] = []
        self._export_task = BackgroundTask(self)
        self._timing_pending = False
        self._matrix_pending = False
        self._build_ui()
        self._connect_signals()
        self._display_timer = QTimer(self)
        self._display_timer.setInterval(100)
        self._display_timer.timeout.connect(self._render_tick)
        self._display_timer.start()
        self._arm_timer = QTimer(self)
        self._arm_timer.setSingleShot(True)
        self._arm_timer.timeout.connect(
            lambda: self._begin_stop("Timed out waiting for both DMA readers")
        )
        self._finish_timer = QTimer(self)
        self._finish_timer.setInterval(50)
        self._finish_timer.timeout.connect(self._finish_if_ready)
        self.refresh_dma_output_settings()
        self._update_rule()
        self._render_roi_labels()
        hub = application_event_hub()
        if hub is not None:
            hub.register(self, self._handle_log_shortcut, events=(QEvent.Type.KeyPress,))

    def _handle_log_shortcut(self, _watched: QObject, event: QEvent) -> bool:
        if not is_histogram_log_shortcut(event) or not self.isVisible():
            return False
        for plot in self._count_plots:
            if plot.isVisible() and plot.underMouse():
                plot.set_count_log_y(not plot.getAxis("left").logMode)
                return True
        return False

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        splitter = QSplitter()
        root.addWidget(splitter)
        controls = QWidget()
        controls.setMinimumWidth(285)
        controls.setMaximumWidth(380)
        left = QVBoxLayout(controls)
        # Scroll the settings column: its seven groups are taller than the
        # 125%-scaled 1080p work area and would otherwise set the window height.
        splitter.addWidget(scroll_column("coincidenceControlScroll", controls))

        run_box = QGroupBox("Synchronized acquisition")
        run_layout = QVBoxLayout(run_box)
        self._run_layout = run_layout
        self._digitizer_selector_widget: QWidget | None = None
        buttons = QHBoxLayout()
        self.btnStart = QPushButton("Start coincidence")
        self.btnStop = QPushButton("Stop")
        self.btnStart.setCheckable(True)
        self.btnStop.setCheckable(True)
        theme.set_button_role(self.btnStart, "start")
        theme.set_button_role(self.btnStop, "stop")
        self.btnStop.setEnabled(False)
        buttons.addWidget(self.btnStart)
        buttons.addWidget(self.btnStop)
        run_layout.addLayout(buttons)
        self.duration = QSpinBox()
        self.duration.setRange(0, 86_400)
        self.duration.setSuffix(" s")
        self.duration.setToolTip("Common MCA acquisition limit; 0 runs until stopped.")
        run_layout.addWidget(QLabel("Duration:"))
        run_layout.addWidget(self.duration)
        self.status = PanelStatus(self, "Ready; both MCA channels must be idle.")
        hardware_pair = QLabel(" + ".join(self._channel_labels))
        hardware_pair.setToolTip(
            "Both coincidence channels belong to this physical digitizer. "
            "Cross-digitizer synchronization is not enabled."
        )
        run_layout.addWidget(hardware_pair)
        left.addWidget(run_box)

        gate_box = QGroupBox("Energy gates")
        gate_box.setToolTip(
            "A hidden MCA ROI means the full energy range. Gates use raw MCA "
            "histogram channels, not calibrated energy values."
        )
        gate_layout = QVBoxLayout(gate_box)
        self.use_roi = (QCheckBox("Use CH0 MCA ROI"), QCheckBox("Use CH1 MCA ROI"))
        self.roi_label = (QLabel(), QLabel())
        for check, label in zip(self.use_roi, self.roi_label, strict=True):
            check.setChecked(True)
            gate_layout.addWidget(check)
            gate_layout.addWidget(label)
        left.addWidget(gate_box)

        logic_box = QGroupBox("Event logic")
        logic_form = QFormLayout(logic_box)
        self.operator = QComboBox()
        self.operator.addItems(["AND", "OR", "XOR"])
        self.not_ch0 = QCheckBox("NOT CH0 (veto)")
        self.not_ch1 = QCheckBox("NOT CH1 (veto)")
        self.expression = QLabel()
        self.expression.setWordWrap(True)
        logic_form.addRow("Operator:", self.operator)
        logic_form.addRow(self.not_ch0)
        logic_form.addRow(self.not_ch1)
        logic_form.addRow(self.expression)
        left.addWidget(logic_box)

        self.timing_box = QGroupBox("Timing")
        timing_form = QFormLayout(self.timing_box)
        self.timing_mode = QComboBox()
        self.timing_mode.addItem("Coarse (8 ns)", "coarse")
        self.timing_mode.addItem("CFD fine (62.5 ps bins)", "cfd")
        self.timing_mode.setToolTip(
            "CFD mode follows the selected profile: 8 ns coarse ticks plus an unsigned "
            "2 ns/sample offset and signed Q2.14 fractional-sample interpolation."
        )
        timing_form.addRow("Precision:", self.timing_mode)
        self.low = QDoubleSpinBox()
        self.high = QDoubleSpinBox()
        for spin in (self.low, self.high):
            spin.setDecimals(3)
            spin.setGroupSeparatorShown(False)
            spin.setRange(-1_000.0, 1_000.0)
            spin.setSingleStep(1.0)
            spin.setSuffix(" ns")
        self.low.setValue(-48.0)
        self.high.setValue(48.0)
        self.offset = QDoubleSpinBox()
        self.offset.setDecimals(3)
        self.offset.setGroupSeparatorShown(False)
        self.offset.setRange(-100_000.0, 100_000.0)
        self.offset.setSingleStep(0.1)
        self.offset.setSuffix(" ns")
        self.offset.setToolTip(
            "Measured CH1-minus-CH0 delay for a simultaneous common input. "
            "This value is subtracted from raw CH1-minus-CH0 differences."
        )
        timing_form.addRow("Lower Δt:", self.low)
        timing_form.addRow("Upper Δt:", self.high)
        timing_form.addRow("CH1−CH0 calibration:", self.offset)
        self.timing_hint = QLabel(self.timing_box)
        self.timing_hint.setVisible(False)
        left.addWidget(self.timing_box)

        matrix_box = QGroupBox("Coincidence matrix")
        matrix_form = QFormLayout(matrix_box)
        self.random_sidebands = QCheckBox("Random sidebands")
        self.random_sidebands.setChecked(True)
        self.random_sidebands.setToolTip(
            "Accumulate two delayed windows, each the width of the prompt timing gate."
        )
        self.random_gap = QDoubleSpinBox()
        self.random_gap.setDecimals(0)
        self.random_gap.setGroupSeparatorShown(False)
        self.random_gap.setRange(0.0, 100_000.0)
        self.random_gap.setSingleStep(1.0)
        self.random_gap.setSuffix(" ns")
        self.random_gap.setToolTip(
            "Separation between the prompt gate and each equal-width delayed sideband."
        )
        matrix_form.addRow(self.random_sidebands)
        matrix_form.addRow("Sideband gap:", self.random_gap)
        matrix_box.setToolTip(
            f"Fixed {COINCIDENCE_MATRIX_BINS}x{COINCIDENCE_MATRIX_BINS} matrix; "
            "each bin spans 32 raw MCA channels."
        )
        left.addWidget(matrix_box)

        output_box = QGroupBox("Raw DMA recording")
        output_box.setToolTip(
            "Each run records both complete raw streams in the selected MCA DMA "
            "format. ROI and event logic affect only live analysis."
        )
        output_layout = QVBoxLayout(output_box)
        self.output_label = QLabel()
        self.output_label.setWordWrap(True)
        self.output_label.setToolTip(
            "Change the destination and output format in General Settings."
        )
        output_layout.addWidget(self.output_label)
        left.addWidget(output_box)
        left.addStretch(1)

        self.result_tabs = QTabWidget()
        plots = QWidget()
        plot_layout = QVBoxLayout(plots)
        self.delay_plot, self.delay_curve = self._plot(
            "Signed CH1 − CH0 delay", "Δt", "ns", "#7353a6"
        )
        self.delay_fit_curve = self.delay_plot.plot(
            pen=pg.mkPen("#b00020", width=2, style=Qt.PenStyle.DashLine)
        )
        self.energy_plot0, self.energy_curve0 = self._plot(
            "Accepted CH0 events", "MCA channel", None, "#1f77b4"
        )
        self.energy_plot1, self.energy_curve1 = self._plot(
            "Accepted CH1 events", "MCA channel", None, "#d28b38"
        )
        self._roi_regions = (
            self._add_roi_region(self.energy_plot0),
            self._add_roi_region(self.energy_plot1),
        )
        self._count_plots = (self.delay_plot, self.energy_plot0, self.energy_plot1)
        for plot in self._count_plots:
            plot.configure_count_axis()
            plot.setToolTip("Hover here and press L to toggle logarithmic counts.")
            plot_layout.addWidget(plot, 1)
        self.delay_plot.getPlotItem().ctrl.logYCheck.toggled.connect(self._draw_timing_curve)
        self.counts_label = QLabel("Pairs: 0  •  CH0: 0  •  CH1: 0")
        self.counts_label.setWordWrap(True)
        plot_layout.addWidget(self.counts_label)
        self.timing_fit_label = QLabel("Timing fit: waiting for CFD data")
        self.timing_fit_label.setToolTip(
            "A Gaussian core fit is available for qualified CFD fine-timing data. "
            "Its window follows the peak width; a peak narrower than half a "
            "62.5 ps bin is reported with an FWHM upper limit."
        )
        self.timing_fit_label.setWordWrap(True)
        plot_layout.addWidget(self.timing_fit_label)
        self.result_tabs.addTab(plots, "Timing and spectra")

        matrix_page = QWidget()
        matrix_layout = QVBoxLayout(matrix_page)
        matrix_toolbar = QHBoxLayout()
        self.matrix_mode = QComboBox()
        self.matrix_mode.addItem("Prompt", "prompt")
        self.matrix_mode.addItem("Delayed random", "random")
        self.matrix_mode.addItem("Prompt - scaled random", "corrected")
        self.matrix_scale = QComboBox()
        self.matrix_scale.addItem("Linear", "linear")
        self.matrix_scale.addItem("Log", "log")
        self.btnExportMatrix = QPushButton("Export matrix...")
        self.btnExportMatrix.setEnabled(False)
        matrix_toolbar.addWidget(QLabel("Data:"))
        matrix_toolbar.addWidget(self.matrix_mode)
        matrix_toolbar.addWidget(QLabel("Scale:"))
        matrix_toolbar.addWidget(self.matrix_scale)
        matrix_toolbar.addStretch(1)
        matrix_toolbar.addWidget(self.btnExportMatrix)
        matrix_layout.addLayout(matrix_toolbar)

        self._matrix_energy_axes = (
            CalibratedEnergyAxis("top"),
            CalibratedEnergyAxis("right"),
        )
        self.matrix_plot = pg.PlotWidget(
            viewBox=ModifierZoomViewBox(),
            axisItems={
                "top": self._matrix_energy_axes[0],
                "right": self._matrix_energy_axes[1],
            },
        )
        self.matrix_plot.setBackground(theme.colors().plot_background)
        self.matrix_plot.setTitle("Coincident CH0-CH1 energy matrix")
        self.matrix_plot.setLabel("bottom", "CH0 MCA channel")
        self.matrix_plot.setLabel("left", "CH1 MCA channel")
        self.matrix_plot.showAxis("top")
        self.matrix_plot.showAxis("right")
        self.matrix_plot.showGrid(x=True, y=True, alpha=0.15)
        self.matrix_plot.getViewBox().setDefaultPadding(0.0)
        self.matrix_image = pg.ImageItem(axisOrder="row-major")
        self.matrix_image.setRect(QRectF(0.0, 0.0, HISTOGRAM_BINS, HISTOGRAM_BINS))
        self.matrix_plot.addItem(self.matrix_image)
        self.matrix_colorbar = pg.ColorBarItem(
            values=(0.0, 1.0),
            colorMap=pg.colormap.get("CET-L9"),
            label="Counts",
            interactive=False,
        )
        self.matrix_colorbar.setImageItem(
            self.matrix_image,
            insert_in=self.matrix_plot.getPlotItem(),
        )
        self.matrix_plot.setXRange(0.0, HISTOGRAM_BINS, padding=0.0)
        self.matrix_plot.setYRange(0.0, HISTOGRAM_BINS, padding=0.0)

        roi_defaults = tuple(
            view.coincidence_roi() or (0, HISTOGRAM_BINS - 1) for view in self._mca_views
        )
        self.matrix_gate_ch0 = pg.LinearRegionItem(
            values=(roi_defaults[0][0], roi_defaults[0][1] + 1),
            orientation="vertical",
            bounds=(0, HISTOGRAM_BINS),
            movable=True,
        )
        self.matrix_gate_ch1 = pg.LinearRegionItem(
            values=(roi_defaults[1][0], roi_defaults[1][1] + 1),
            orientation="horizontal",
            bounds=(0, HISTOGRAM_BINS),
            movable=True,
        )
        self._style_matrix_gate(self.matrix_gate_ch0, "#1f77b4")
        self._style_matrix_gate(self.matrix_gate_ch1, "#d28b38")
        self.matrix_plot.addItem(self.matrix_gate_ch0, ignoreBounds=True)
        self.matrix_plot.addItem(self.matrix_gate_ch1, ignoreBounds=True)
        matrix_layout.addWidget(self.matrix_plot, 4)

        self.matrix_projection0_plot, self.matrix_projection0_curve = self._plot(
            "CH0 projection for the CH1 matrix gate", "CH0 MCA channel", None, "#1f77b4"
        )
        self.matrix_projection1_plot, self.matrix_projection1_curve = self._plot(
            "CH1 projection for the CH0 matrix gate", "CH1 MCA channel", None, "#d28b38"
        )
        matrix_layout.addWidget(self.matrix_projection0_plot, 1)
        matrix_layout.addWidget(self.matrix_projection1_plot, 1)
        self.matrix_status = QLabel("Matrix ready for CH0 AND CH1 analysis")
        self.matrix_status.setToolTip(
            "The energy matrix is available for ordinary CH0 AND CH1 coincidence analysis."
        )
        self.matrix_status.setWordWrap(True)
        matrix_layout.addWidget(self.matrix_status)
        self._matrix_tab_index = self.result_tabs.addTab(matrix_page, "Energy matrix")

        results = QWidget()
        results_layout = QVBoxLayout(results)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.addWidget(self.result_tabs, 1)
        self.quality_label = QLabel()
        self.quality_label.setWordWrap(True)
        self.quality_label.setTextFormat(Qt.TextFormat.PlainText)
        self.quality_label.hide()
        results_layout.addWidget(self.quality_label)
        splitter.addWidget(results)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        self._refresh_matrix_axes()

    def set_digitizer_selector_widget(self, widget: QWidget | None) -> None:
        """Place the owning workspace's board selector in the run controls."""
        current = self._digitizer_selector_widget
        if current is widget:
            return
        if current is not None:
            self._run_layout.removeWidget(current)
            current.hide()
            current.setParent(None)
        self._digitizer_selector_widget = widget
        if widget is not None:
            self._run_layout.insertWidget(0, widget)
            widget.show()

    @staticmethod
    def _plot(title: str, axis: str, unit: str | None, color: str) -> tuple[NLabPlotWidget, Any]:
        plot = NLabPlotWidget(count_axis=True)
        plot.setBackground(theme.colors().plot_background)
        plot.setTitle(title)
        plot.setLabel("left", "Counts")
        plot.setLabel("bottom", axis, units=unit)
        plot.showGrid(x=True, y=True, alpha=0.2)
        show_frame_axes(plot)
        curve = plot.plot(pen=pg.mkPen(color, width=1.5), stepMode="center")
        return plot, curve

    @staticmethod
    def _add_roi_region(plot: Any) -> pg.LinearRegionItem:
        region = pg.LinearRegionItem(values=(0, 1), movable=False, **theme.region_style())
        region.setZValue(5)
        plot.addItem(region, ignoreBounds=True)
        region.setVisible(False)
        return region

    @staticmethod
    def _style_roi_region(region: pg.LinearRegionItem, color: str, active: bool) -> None:
        shade = pg.mkColor(color)
        shade.setAlpha(36 if active else 10)
        region.setBrush(pg.mkBrush(shade))
        boundary = pg.mkColor(color)
        boundary.setAlpha(185 if active else 90)
        pen = pg.mkPen(boundary, width=1.5, style=Qt.PenStyle.DashLine)
        for line in region.lines:
            line.setPen(pen)

    @staticmethod
    def _style_matrix_gate(region: pg.LinearRegionItem, color: str) -> None:
        shade = pg.mkColor(color)
        shade.setAlpha(18)
        region.setBrush(pg.mkBrush(shade))
        boundary = pg.mkColor(color)
        boundary.setAlpha(210)
        for line in region.lines:
            line.setPen(pg.mkPen(boundary, width=1.5, style=Qt.PenStyle.DashLine))

    def _refresh_matrix_axes(self, *_args: object) -> None:
        for axis, view in zip(self._matrix_energy_axes, self._mca_views, strict=True):
            calibration = getattr(view, "energy_calibration", None)
            stale_method = getattr(view, "energy_calibration_is_stale", None)
            stale = bool(stale_method()) if callable(stale_method) else False
            binning_index = int(getattr(view, "coincidence_energy_bin", 0))
            axis.set_calibration(
                calibration,
                binning_index=binning_index,
                stale=stale,
            )

    def _matrix_calibration_metadata(self) -> dict[str, object]:
        result: dict[str, object] = {}
        for channel, view in enumerate(self._mca_views):
            calibration = getattr(view, "energy_calibration", None)
            stale_method = getattr(view, "energy_calibration_is_stale", None)
            result[f"ch{channel}"] = (
                {
                    "definition": calibration.to_dict(),
                    "binning_index": int(getattr(view, "coincidence_energy_bin", 0)),
                    "stale": bool(stale_method()) if callable(stale_method) else False,
                }
                if calibration is not None
                else None
            )
        return result

    def _clear_matrix(self, message: str) -> None:
        self._timing_pending = False
        self._matrix_pending = False
        self.matrix_image.clear()
        self.matrix_projection0_curve.setData([], [])
        self.matrix_projection1_curve.setData([], [])
        self.matrix_status.setText(message)
        self.btnExportMatrix.setEnabled(False)

    def _render_matrix(self, snapshot: object | None = None) -> None:
        if not isinstance(snapshot, CoincidenceSnapshot):
            snapshot = self._last_rendered_snapshot
        if snapshot is None:
            return
        settings = self._current_settings
        pair_mode = settings.operator == "AND" and not (settings.not_ch0 or settings.not_ch1)
        if not pair_mode:
            self._clear_matrix("Energy matrices require ordinary CH0 AND CH1 pair analysis.")
            return

        mode = cast(MatrixMode, str(self.matrix_mode.currentData()))
        values = select_matrix(
            snapshot.prompt_matrix,
            snapshot.random_matrix,
            mode,
            random_scale=settings.random_scale,
        )
        logarithmic = self.matrix_scale.currentData() == "log"
        displayed = display_matrix(values, logarithmic=logarithmic)
        image = transparent_sparse_bins(displayed, values)
        corrected = mode == "corrected"
        color_map = pg.colormap.get("CET-D1" if corrected else "CET-L9")
        self.matrix_image.setImage(image, autoLevels=False)
        self.matrix_image.setRect(QRectF(0.0, 0.0, HISTOGRAM_BINS, HISTOGRAM_BINS))
        if corrected:
            maximum = float(np.max(np.abs(displayed))) if displayed.size else 0.0
            maximum = max(maximum, 1.0)
            levels = (-maximum, maximum)
        else:
            maximum = float(np.max(displayed)) if displayed.size else 0.0
            levels = (0.0, max(maximum, 1.0))
        self.matrix_colorbar.setColorMap(color_map)
        self.matrix_colorbar.setLevels(levels)
        self.matrix_colorbar.axis.setLabel(
            text="Signed log10(1 + |count|)" if logarithmic else "Counts"
        )

        ch0_region = self.matrix_gate_ch0.getRegion()
        ch1_region = self.matrix_gate_ch1.getRegion()
        gate0 = (float(ch0_region[0]), float(ch0_region[1]))
        gate1 = (float(ch1_region[0]), float(ch1_region[1]))
        projection0, projection1 = matrix_projections(
            values,
            ch0_gate=gate0,
            ch1_gate=gate1,
        )
        edges = matrix_channel_edges()
        self.matrix_projection0_curve.setData(edges, projection0)
        self.matrix_projection1_curve.setData(edges, projection1)
        scale_description = "signed log10(1 + |count|)" if logarithmic else "linear counts"
        completeness = "Live provisional" if self._is_live else "Drained"
        matrix_detail = (
            f"{completeness} {COINCIDENCE_MATRIX_BINS}x{COINCIDENCE_MATRIX_BINS} {mode} matrix; "
            f"prompt pairs {snapshot.pairs:,}; delayed-random pairs {snapshot.random_pairs:,}; "
            f"random scale {settings.random_scale:g}; display {scale_description}. "
            f"CH0 gate {min(gate0):.0f}-{max(gate0):.0f}; "
            f"CH1 gate {min(gate1):.0f}-{max(gate1):.0f} raw MCA channels."
        )
        self.matrix_status.setText(
            f"{completeness} {mode} matrix • {snapshot.pairs:,} prompt pairs • "
            f"random scale {settings.random_scale:g}"
        )
        self.matrix_status.setToolTip(matrix_detail)
        self.btnExportMatrix.setEnabled(True)

    def _export_matrix(self) -> None:
        if self._export_task.busy:
            self.status.setText("A matrix export is already in progress.")
            return
        session_id = self._session_id
        snapshot, replay = self._last_rendered_snapshot, self._held_replay
        if snapshot is None and self._analysis is not None:
            snapshot, replay = self._analysis.result()[0], None
        if snapshot is None:
            self.status.setText("No coincidence matrix is available to export.")
            return
        # Describe the snapshot's own source now: the run may finish, or the
        # replay end, while the save dialog is open.
        if replay is not None:
            stem = replay.file_stem
            random_scale = replay.settings.random_scale
            metadata = self._replay_export_metadata(replay)
        else:
            stem = f"coincidence_{self._session_id or 'matrix'}_matrix"
            random_scale = self._run_settings.random_scale
            metadata = self._measurement_export_metadata()
        folder = measurement_folder()
        filename, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export coincidence matrix",
            str(folder / f"{stem}.h5"),
            "HDF5 matrix (*.h5);;ROOT matrix (*.root)",
        )
        if not filename:
            return
        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix(".root" if "ROOT" in selected_filter else ".h5")
        metadata["matrix_display"] = {
            "mode": self.matrix_mode.currentData(),
            "scale": self.matrix_scale.currentData(),
            "ch0_projection_gate": list(self.matrix_gate_ch0.getRegion()),
            "ch1_projection_gate": list(self.matrix_gate_ch1.getRegion()),
        }

        def saved(_result: object) -> None:
            if replay is not None:
                self.status.setText(f"Coincidence replay matrix exported to {path}")
                return
            # A different acquisition can start during the save dialog or file write.
            if self._session_id != session_id:
                self.status.setText(f"Previous measurement matrix exported to {path}")
                return
            self._matrix_exports.append(str(path))
            if self._session_manifest is not None:
                try:
                    write_configuration(self._session_manifest, self._session_record())
                except OSError as exc:
                    self.status.setText(f"Matrix saved to {path}. Manifest update failed: {exc}")
                    return
            self.status.setText(f"Coincidence matrix exported to {path}")

        self.status.setText("Exporting coincidence matrix…")
        self._export_task.start(
            lambda _: export_coincidence_matrix(
                path, prompt=snapshot.prompt_matrix, random=snapshot.random_matrix,
                random_scale=random_scale, metadata=metadata,
            ),
            saved, lambda error: self.status.setText(f"Matrix export failed: {error}"),
        )

    def _session_record(self) -> dict[str, object]:
        """The session YAML of the current or last measurement, with its exports."""
        if self._finished_manifest is None:
            return self._manifest(status=self._state.value)
        # A finished run's record is final; an export only adds its own path.
        return {**self._finished_manifest, "matrix_exports": list(self._matrix_exports)}

    def _measurement_export_metadata(self) -> dict[str, object]:
        if self._finished_manifest is None:
            # Results stay provisional until both streams have stopped and drained.
            return self._manifest(status="live_provisional")
        return {
            **self._session_record(),
            # Like matrix_display: the calibration labelling the exported axes.
            "energy_calibration": self._matrix_calibration_metadata(),
        }

    def _replay_export_metadata(self, replay: _ReplayExport) -> dict[str, object]:
        source = replay.source
        if not replay.complete:
            status = "replay_provisional"
        else:
            status = source.status if source is not None else "unknown"
        return {
            "kind": "two_channel_coincidence_session_replay",
            "session_id": source.session_id if source is not None else None,
            "status": status,
            "error": source.error if source is not None else None,
            "session_replay": source.metadata() if source is not None else None,
            "analysis": self._describe(replay.settings),
            "timing_fit": asdict(replay.timing_fit) if replay.timing_fit is not None else None,
            "energy_calibration": self._matrix_calibration_metadata(),
        }

    def _connect_signals(self) -> None:
        self.btnStart.clicked.connect(self.start)
        self.btnStop.clicked.connect(lambda: self._begin_stop(None))
        self.timing_mode.currentIndexChanged.connect(self._analysis_settings_changed)
        self.random_sidebands.toggled.connect(self._analysis_settings_changed)
        self.random_sidebands.toggled.connect(self.random_gap.setEnabled)
        self.random_gap.valueChanged.connect(self._analysis_settings_changed)
        self.result_tabs.currentChanged.connect(self._result_tab_changed)
        self.matrix_mode.currentIndexChanged.connect(self._render_matrix)
        self.matrix_scale.currentIndexChanged.connect(self._render_matrix)
        self.matrix_gate_ch0.sigRegionChanged.connect(self._render_matrix)
        self.matrix_gate_ch1.sigRegionChanged.connect(self._render_matrix)
        self.btnExportMatrix.clicked.connect(self._export_matrix)
        self.operator.currentTextChanged.connect(self._update_rule)
        self.not_ch0.toggled.connect(lambda checked: self._on_not_changed(0, checked))
        self.not_ch1.toggled.connect(lambda checked: self._on_not_changed(1, checked))
        for control in (*self.use_roi, self.low, self.high, self.offset):
            if isinstance(control, QCheckBox):
                control.toggled.connect(self._analysis_settings_changed)
            else:
                control.valueChanged.connect(self._analysis_settings_changed)
        for channel, mca in enumerate(self._mca_views):
            mca.ui.cbCfdEnable.toggled.connect(self._analysis_settings_changed)
            mca.roi_changed.connect(self._analysis_settings_changed)
            mca.roi_preview_changed.connect(self._render_roi_labels)
            mca.coincidence_ready.connect(self._on_channel_ready)
            mca.coincidence_finished.connect(self._on_channel_finished)
            mca.coincidence_error.connect(self._on_channel_error)
            mca.coincidence_stop_requested.connect(lambda ch=channel: self._begin_stop(None))
            calibration_changed = getattr(mca, "energy_calibration_changed", None)
            if calibration_changed is not None:
                calibration_changed.connect(self._refresh_matrix_axes)
            binning_control = getattr(mca.ui, "comboBinning", None)
            if binning_control is not None:
                binning_control.currentIndexChanged.connect(self._refresh_matrix_axes)

    def _on_not_changed(self, channel: int, checked: bool) -> None:
        if checked:
            other = self.not_ch1 if channel == 0 else self.not_ch0
            other.setChecked(False)
        self._update_rule()

    def _update_rule(self, *_args: object) -> None:
        is_and = self.operator.currentText() == "AND"
        if not is_and:
            self.not_ch0.setChecked(False)
            self.not_ch1.setChecked(False)
        self.not_ch0.setEnabled(is_and)
        self.not_ch1.setEnabled(is_and)
        ch0 = "NOT CH0" if self.not_ch0.isChecked() else "CH0"
        ch1 = "NOT CH1" if self.not_ch1.isChecked() else "CH1"
        self.expression.setText(f"{ch0} {self.operator.currentText()} {ch1}")
        self.delay_plot.setTitle(
            "Signed CH1 − CH0 delay"
            if is_and and not (self.not_ch0.isChecked() or self.not_ch1.isChecked())
            else "Accepted events over elapsed time"
        )
        self.delay_plot.setLabel(
            "bottom",
            "Δt"
            if is_and and not (self.not_ch0.isChecked() or self.not_ch1.isChecked())
            else "Elapsed time",
            units="ns"
            if is_and and not (self.not_ch0.isChecked() or self.not_ch1.isChecked())
            else "s",
        )
        pair_mode = is_and and not (self.not_ch0.isChecked() or self.not_ch1.isChecked())
        self.result_tabs.setTabEnabled(self._matrix_tab_index, pair_mode)
        self._analysis_settings_changed()

    def set_filter_zero_zc_offset(self, enabled: bool) -> None:
        """Apply the global CFD cut without disturbing held results or replay."""
        if enabled == self._filter_zero_zc_offset:
            return
        self._filter_zero_zc_offset = enabled
        if self._is_live and self._run_settings.fine_timing:
            self._analysis_settings_changed()

    def set_fit_y0(self, enabled: bool) -> None:
        """Refit the existing CFD histogram without starting a new analysis interval."""
        if self._state is CoincidenceState.STOPPING:
            # Let the worker publish the final fit using the model at STOP.
            self._deferred_fit_y0 = enabled
            return
        if enabled == self._fit_y0:
            return
        self._fit_y0 = enabled
        analysis = self._analysis
        settings = self._run_settings
        if (
            analysis is None
            or self._session_replay_analyzer is not None
            or self._held_replay is not None
            or not settings.fine_timing
            or settings.operator != "AND"
            or settings.not_ch0
            or settings.not_ch1
        ):
            return
        updated = replace(settings, fit_y0=enabled)
        if self._is_live:
            self._run_settings = updated
            # This model applies to all counts accumulated in the same interval.
            self._analysis_epochs[-1]["settings"] = self._describe(updated)
        elif replace(self._current_settings, fit_y0=enabled) != updated:
            # Other controls have already cleared the previous measurement.
            return
        self._current_settings = updated
        analysis.request_fit_y0(enabled)
        self._display_timing_fit(None, updated)
        if not self._is_live:
            QThreadPool.globalInstance().start(analysis.refit_drained)

    def _settings(self) -> CoincidenceSettings:
        low = self.low.value()
        high = self.high.value()
        channel_delay = self.offset.value()
        if low >= high:
            raise ValueError("Lower timing boundary must be below upper boundary")
        mode = self.timing_mode.currentData()
        cfd_ready = all(mca.ui.cbCfdEnable.isChecked() for mca in self._mca_views)
        if mode == "cfd" and not cfd_ready:
            raise ValueError("Enable CFD on both MCA channels for fine timing")
        fine_timing = mode == "cfd"
        rois = tuple(
            mca.coincidence_roi() if check.isChecked() else None
            for mca, check in zip(self._mca_views, self.use_roi, strict=True)
        )
        return CoincidenceSettings(
            operator=self.operator.currentText(),
            not_ch0=self.not_ch0.isChecked(),
            not_ch1=self.not_ch1.isChecked(),
            low_q=_ns_to_q(low, ROUND_CEILING),
            high_q=_ns_to_q(high, ROUND_FLOOR),
            channel_delay_q=_ns_to_q(channel_delay, ROUND_HALF_UP),
            roi_ch0=rois[0],
            roi_ch1=rois[1],
            energy_bin_ch0=self._mca_views[0].coincidence_energy_bin,
            energy_bin_ch1=self._mca_views[1].coincidence_energy_bin,
            fine_timing=fine_timing,
            filter_zero_zc_offset=fine_timing and self._filter_zero_zc_offset,
            fit_y0=self._fit_y0,
            random_sidebands=self.random_sidebands.isChecked(),
            random_sideband_gap_q=_ns_to_q(self.random_gap.value(), ROUND_HALF_UP),
            record_schema=VDPP_ZC_CALC_SCHEMA,
        )

    def _render_roi_labels(self) -> None:
        for channel, (mca, use, label, region, color) in enumerate(
            zip(
                self._mca_views,
                self.use_roi,
                self.roi_label,
                self._roi_regions,
                ("#1f77b4", "#d28b38"),
                strict=True,
            )
        ):
            roi = mca.coincidence_roi()
            if roi is None:
                region.setVisible(False)
                label.setText(f"CH{channel}: full MCA-channel range (MCA ROI hidden)")
                continue
            # The ROI is inclusive in MCA-bin coordinates; step histograms use
            # bin edges, so the right-hand boundary is the edge after high.
            region.setRegion((roi[0], roi[1] + 1))
            self._style_roi_region(region, color, use.isChecked())
            region.setVisible(True)
            state = "active gate" if use.isChecked() else "reference only; gate off"
            label.setText(f"CH{channel}: bins {roi[0]}–{roi[1]} ({state})")

    def _analysis_settings_changed(self, *_args: object) -> None:
        self.quality_label.hide()
        self._render_roi_labels()
        try:
            settings = self._settings()
        except ValueError as exc:
            self.status.setText(str(exc))
            self.delay_fit_curve.setData([], [])
            self._timing_fit = None
            self.timing_fit_label.setText("Gaussian core fit is unavailable.")
            self.timing_hint.setText(
                "The qualified VDPP Q2.14 profile is fixed. Fine timing requires CFD on "
                "both channels."
            )
            self.timing_box.setToolTip(self.timing_hint.text())
            return
        self._current_settings = settings
        mode_hint = (
            "CFD profile: unsigned 2 ns/sample offset plus signed Q2.14 interpolation; "
            f"{settings.bin_width_ns * 1_000:.1f} ps Δt bins. Invalid/PSD results are "
            "excluded and uint8-boundary pairs are reported without heuristic unwrapping."
            if settings.fine_timing
            else "Selected producer profile with coarse 8 ns timestamps."
        )
        self.timing_hint.setText(
            f"{mode_hint} Effective inclusive gate [{settings.low_ns:.6g}, "
            f"{settings.high_ns:.6g}] ns; subtracting CH1−CH0 calibration "
            f"{settings.channel_delay_ns:.6g} ns. Live results remain provisional "
            "until both streams stop and drain."
        )
        self.timing_box.setToolTip(self.timing_hint.text())
        if self._analysis is not None and self._session_replay_analyzer is None:
            # During a replay the held matrix stays the replayed one.
            self._last_rendered_snapshot = self._analysis.result()[0]
            self._held_replay = None
        if self._analysis is not None and self._is_live:
            self._run_settings = settings
            self._analysis_epochs.append(
                {"changed_utc": datetime.now(UTC).isoformat(), "settings": self._describe(settings)}
            )
            self._analysis.request_settings(settings)
            self.status.setText(
                "Analysis reset for updated coincidence settings. Raw recording continues."
            )
        self.delay_curve.setData([], [])
        self.delay_fit_curve.setData([], [])
        self._timing_fit = None
        self.timing_fit_label.setText(
            "Collecting data for a qualified Gaussian core fit."
            if settings.fine_timing
            else "Gaussian core fit requires CFD fine timing."
        )
        self.energy_curve0.setData([], [])
        self.energy_curve1.setData([], [])
        self._clear_matrix("Analysis settings changed; collecting a new coincidence matrix.")

    def refresh_dma_output_settings(self) -> None:
        mode = MCAController._output_mode()
        folder = str(measurement_folder())
        self.output_label.setText(
            f"{mode.value.upper()} • {folder}"
            if mode is not McaDmaOutputMode.ONLINE
            else "Online only • no files"
        )

    @staticmethod
    def _prepare_paths(
        session_id: str, mode: McaDmaOutputMode,
    ) -> tuple[tuple[Path | None, Path | None], Path | None]:
        """Choose a new run's channel files and manifest; claims nothing yet."""
        if mode is McaDmaOutputMode.ONLINE:
            return (None, None), None
        folder = measurement_folder()
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"coincidence_{session_id}"
        paths = (
            folder / f"{stem}_ch0{mode.extension}",
            folder / f"{stem}_ch1{mode.extension}",
        )
        manifest = folder / f"{stem}_session.yaml"
        if manifest.exists() or any(path.exists() for path in paths):
            raise FileExistsError("Coincidence output name already exists; retry Start")
        return paths, manifest

    def _manifest(self, *, status: str) -> dict[str, object]:
        return {
            "kind": "two_channel_coincidence_session",
            "session_id": self._session_id,
            "status": status,
            "format": self._run_mode.value,
            "files": {
                f"ch{ch}": str(path.name) if path is not None else None
                for ch, path in enumerate(self._files)
            },
            "analysis": self._describe(self._run_settings),
            "timing_fit": asdict(self._timing_fit) if self._timing_fit is not None else None,
            "analysis_epochs": self._analysis_epochs,
            "firmware_identity": self._firmware_identity_snapshot,
            "energy_calibration": self._matrix_calibration_metadata(),
            "matrix_exports": list(self._matrix_exports),
            "channels": (
                {
                    f"ch{channel}": {
                        "continuity": summary.continuity,
                        "records": summary.records,
                        "diagnostics": summary.diagnostics,
                        "error": summary.error,
                    }
                    for channel, view in enumerate(self._mca_views)
                    if (summary := view.coincidence_run_summary) is not None
                }
                if status != CoincidenceState.ARMING
                else {}
            ),
            "error": self._run_error,
        }

    def _firmware_identity(self) -> list[dict[str, object]]:
        """Capture producer/transport identity without inferring its event schema."""
        result: list[dict[str, object]] = []
        for channel, (device, view) in enumerate(zip(self._devices, self._mca_views, strict=True)):
            identity: dict[str, object] = {"channel_index": channel}
            for key, getter_name in (
                ("pulse_processor_hw_version", "get_hw_version"),
                ("pulse_processor_sw_version", "get_sw_version"),
                ("pulse_processor_id", "get_id_number"),
            ):
                getter = getattr(device.mca, getter_name, None)
                if not callable(getter):
                    continue
                try:
                    value = getter()
                except Exception:
                    log.debug("Could not read CH%d %s", channel, getter_name, exc_info=True)
                    continue
                if isinstance(value, (int, np.integer)):
                    identity[key] = int(value)
            streamer = device.mca_dma
            if isinstance(streamer, IIOMcaDmaStreamer):
                identity["listmode_transport"] = streamer.transport_identity()
            identity["cfd_enabled"] = bool(view.ui.cbCfdEnable.isChecked())
            result.append(identity)
        return result

    @staticmethod
    def _describe(settings: CoincidenceSettings) -> dict[str, object]:
        return {
            "record_schema": settings.record_schema,
            "operator": settings.operator,
            "not_ch0": settings.not_ch0,
            "not_ch1": settings.not_ch1,
            "window_ns": [settings.low_ns, settings.high_ns],
            "channel_delay_ch1_minus_ch0_ns": settings.channel_delay_ns,
            "channel_delay_operation": "raw_delta_ch1_minus_ch0 - channel_delay",
            "timing_source": settings.record_schema if settings.fine_timing else "coarse",
            "delta_t_bin_ns": settings.bin_width_ns,
            "filter_zero_zc_offset": settings.fine_timing and settings.filter_zero_zc_offset,
            "fit_y0": settings.fit_y0,
            "cfd_correction": (
                "8ns*timestamp + 2ns*(uint8(zc_offset) + int16(fine_raw)/16384)"
                if settings.fine_timing
                else None
            ),
            "offset_wrap_policy": "report uint8-boundary pairs; never infer an unwrap",
            "roi_bins": {"ch0": settings.roi_ch0, "ch1": settings.roi_ch1},
            "energy_bin": {"ch0": settings.energy_bin_ch0, "ch1": settings.energy_bin_ch1},
            "dma_energy_to_mca_channel": "selected_energy_raw >> 2 (capture-derived)",
            "pairing_policy": "all pairs inside inclusive calibrated gate",
            "coincidence_matrix": {
                "bins": [COINCIDENCE_MATRIX_BINS, COINCIDENCE_MATRIX_BINS],
                "axis_order": "rows=ch1, columns=ch0",
                "channels_per_bin": HISTOGRAM_BINS // COINCIDENCE_MATRIX_BINS,
                "random_sidebands": settings.random_sidebands,
                "random_sideband_gap_ns": settings.random_sideband_gap_q / TIME_Q_PER_NS,
                "random_sideband_count": 2 if settings.random_sidebands else 0,
                "random_scale": settings.random_scale,
            },
        }

    @property
    def _is_live(self) -> bool:
        """Readers are arming or capturing (results are still provisional)."""
        return self._state in {CoincidenceState.ARMING, CoincidenceState.RUNNING}

    def start(self) -> None:
        if self._replay_hardware_interlocked:
            return
        if self._state is not CoincidenceState.IDLE:
            return
        try:
            settings = self._settings()
            if settings.fine_timing and not all(
                device.mca.filters.cfd.get_enable() for device in self._devices
            ):
                raise RuntimeError("CFD fine timing requires hardware CFD enabled on both MCAs")
            self._current_settings = settings
            if any(mca.coincidence_busy for mca in self._mca_views):
                raise RuntimeError(
                    "Stop both existing MCA measurements before starting coincidence"
                )
            if any(not isinstance(device.mca_dma, IIOMcaDmaStreamer) for device in self._devices):
                raise RuntimeError("Both channels need IIO list-mode DMA")
            firmware_identity = self._firmware_identity()
            analysis_epochs: list[dict[str, object]] = [
                {"changed_utc": datetime.now(UTC).isoformat(), "settings": self._describe(settings)}
            ]
            session_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid4().hex[:6]
            mode = MCAController._output_mode()
            files, session_manifest = self._prepare_paths(session_id, mode)
            self._ready.clear()
            self._finished.clear()
            self._prior_ext = tuple(device.mca.get_ext_trig_enable() for device in self._devices)  # type: ignore[assignment]
            self._prior_dma_check = tuple(
                view.ui.cbDmaEnable.isChecked() for view in self._mca_views
            )  # type: ignore[assignment]
            self._prior_source = self._sync.get_trig_src()
            # Only now may the new run replace the last measurement's identity:
            # a blocked start leaves that measurement's matrix exportable as its own.
            self._session_id = session_id
            self._run_mode = mode
            self._files = files
            self._session_manifest = session_manifest
            self._firmware_identity_snapshot = firmware_identity
            self._analysis_epochs = analysis_epochs
            self._matrix_exports = []
            self._run_settings = settings
            self._run_error = None
            self._run_controls = tuple(view.timing_signature() for view in self._mca_views)
            self._reference_peak, self._last_peak = self._last_peak, None
            self.quality_label.hide()
            self._finished_manifest = None
            self._timing_fit = None
            self._clear_matrix("Collecting a new coincidence energy matrix.")
            self.delay_fit_curve.setData([], [])
            self.timing_fit_label.setText(
                "Collecting data for a qualified Gaussian core fit."
                if settings.fine_timing
                else "Gaussian core fit requires CFD fine timing."
            )
            self._state = CoincidenceState.ARMING
            for plot in self._count_plots:
                plot.set_live_counts(True)
            self.session_state.emit(
                "started",
                {
                    "session_id": self._session_id,
                    "settings": self._describe(settings),
                },
            )
            self.btnStart.setChecked(True)
            self.btnStart.setEnabled(False)
            self.btnStop.setChecked(False)
            self.btnStop.setEnabled(True)
            self._global_view.set_coincidence_locked(True)
            self.status.setText("Preparing shared software start…")
            # PetaLinux b08ad28 vdpp-sync-trigger.c: this is a level-sensitive
            # common start controller, not an IIO trigger provider.
            # Source writes require the gate off; keep LOW until *both* IIO
            # reader threads report buffer armed and pulse processor enabled.
            self._sync.set_enable(False)
            self._sync.set_sw_trig(0)
            self._sync.set_trig_src(0)
            for device, view in zip(self._devices, self._mca_views, strict=True):
                device.mca.stop()
                device.mca.set_ext_trig_enable(True)
                view.ui.cbExtTrigger.blockSignals(True)
                view.ui.cbExtTrigger.setChecked(True)
                view.ui.cbExtTrigger.blockSignals(False)
                view.ui.spinTimeLimit.setValue(self.duration.value())
            self._sync.set_enable(True)
            buffers = (McaEventBuffer(), McaEventBuffer())
            self._buffers = buffers
            self._analysis = CoincidenceAnalysisThread(*buffers, settings)
            self._last_rendered_snapshot = None
            self._held_replay = None
            self._analysis.start()
            metadata = self._manifest(status="arming")
            if self._session_manifest is not None:
                write_configuration(self._session_manifest, metadata)
            for channel, view in enumerate(self._mca_views):
                view.start_coincidence_capture(buffers[channel], self._files[channel], metadata)
            self._arm_timer.start(10_000)
            self.status.setText("Waiting for both DMA readers to arm…")
        except Exception as exc:
            log.exception("Could not start coincidence session")
            if self._state is CoincidenceState.IDLE:
                self.status.setText(f"Start blocked: {exc}")
            else:
                self._begin_stop(str(exc))

    def _on_channel_ready(self, channel: int) -> None:
        if self._state is not CoincidenceState.ARMING:
            return
        self._ready.add(channel)
        self.status.setText(f"DMA readers ready: {len(self._ready)}/2")
        if len(self._ready) != 2:
            return
        try:
            if (
                self._sync.get_trig_src() != 0
                or not self._sync.get_enable()
                or self._sync.get_sw_trig()
            ):
                raise RuntimeError("Shared software start is not gated LOW")
            for device in self._devices:
                if not device.mca.get_global_enable() or not device.mca.get_ext_trig_enable():
                    raise RuntimeError("An MCA was not fully armed for external start")
            self._sync.set_sw_trig(1)
            self._arm_timer.stop()
            self._state = CoincidenceState.RUNNING
            self.status.setText(
                "Both channels started together; live all-pairs results are provisional "
                "until both streams stop and drain."
            )
        except Exception as exc:
            log.exception("Coincidence shared start failed")
            self._begin_stop(str(exc))

    def _on_channel_error(self, channel: int, message: str) -> None:
        detail = f"CH{channel}: {message}"
        if self._state is CoincidenceState.STOPPING:
            self._run_error = f"{self._run_error}; {detail}" if self._run_error else detail
        else:
            self._begin_stop(detail)

    def _on_channel_finished(self, channel: int) -> None:
        self._finished.add(channel)
        if self._state is CoincidenceState.ARMING:
            self._begin_stop(f"CH{channel} DMA ended before synchronized start")
        elif self._state is CoincidenceState.RUNNING:
            # A configured time limit may stop one producer first. Its run
            # summary still decides whether the paired session is healthy.
            self._begin_stop(None)
        if self._state is CoincidenceState.STOPPING and len(self._finished) == 2:
            self._analysis_stop_after_dma()

    def _begin_stop(self, error: str | None) -> None:
        if not self._is_live:
            return
        self._state = CoincidenceState.STOPPING
        self.btnStop.setChecked(True)
        self._arm_timer.stop()
        if error is not None:
            self._run_error = error
        self.status.setText("Stopping both channels and draining DMA…")
        # Lower the selected software level; enable=0 would expose external
        # bypass and must not be used as a common STOP while cores are armed.
        operations: tuple[Callable[[], None], ...] = (
            lambda: self._sync.set_sw_trig(0),
        )
        for operation in operations:
            try:
                operation()
            except Exception as exc:
                self._run_error = f"{self._run_error or 'Stop'}; shared trigger: {exc}"
                log.exception("Could not disarm coincidence shared trigger")
        for channel, view in enumerate(self._mca_views):
            if view.coincidence_active:
                try:
                    view.stop_coincidence_capture()
                except Exception as exc:
                    self._run_error = f"{self._run_error or 'Stop'}; CH{channel}: {exc}"
                    log.exception("Could not stop coincidence CH%d", channel)
            else:
                self._finished.add(channel)
        if len(self._finished) == 2:
            self._analysis_stop_after_dma()

    def _analysis_stop_after_dma(self) -> None:
        if self._analysis is not None:
            self._analysis.request_stop()
        self._finish_timer.start()

    def _finish_if_ready(self) -> None:
        if self._analysis is not None and self._analysis.is_alive():
            return
        self._finish_timer.stop()
        if self._analysis is not None:
            _, analysis_error = self._analysis.result()
            if analysis_error is not None:
                self._run_error = f"{self._run_error or 'Analysis'}; {analysis_error}"
            pair_mode = self._current_settings.operator == "AND" and not (
                self._current_settings.not_ch0 or self._current_settings.not_ch1
            )
            if pair_mode:
                # The thread fitted the drained snapshot before it exited.
                self._display_timing_fit(self._analysis.timing_fit(), self._current_settings)
        for channel, view in enumerate(self._mca_views):
            summary = view.coincidence_run_summary
            if summary is None or summary.continuity != "verified":
                detail = (
                    f"CH{channel} continuity {summary.continuity if summary else 'unavailable'}"
                )
                self._run_error = f"{self._run_error}; {detail}" if self._run_error else detail
        for channel, device in enumerate(self._devices):
            try:
                device.mca.stop()
                if self._prior_ext is not None:
                    device.mca.set_ext_trig_enable(self._prior_ext[channel])
                    trigger_check = self._mca_views[channel].ui.cbExtTrigger
                    trigger_check.blockSignals(True)
                    trigger_check.setChecked(self._prior_ext[channel])
                    trigger_check.blockSignals(False)
                if self._prior_dma_check is not None:
                    checkbox = self._mca_views[channel].ui.cbDmaEnable
                    checkbox.blockSignals(True)
                    checkbox.setChecked(self._prior_dma_check[channel])
                    checkbox.blockSignals(False)
            except Exception as exc:
                self._run_error = f"{self._run_error or 'Cleanup'}; CH{channel}: {exc}"
                log.exception("Could not restore coincidence CH%d controls", channel)
        try:
            self._sync.set_enable(False)
            self._sync.set_sw_trig(0)
            if self._prior_source is not None:
                self._sync.set_trig_src(self._prior_source)
        except Exception as exc:
            self._run_error = f"{self._run_error or 'Cleanup'}; {exc}"
            log.exception("Coincidence cleanup could not restore shared trigger")
        self._global_view.set_coincidence_locked(False)
        manifest = self._manifest(status="failed" if self._run_error else "complete")
        if self._session_manifest is not None:
            try:
                write_configuration(self._session_manifest, manifest)
            except OSError as exc:
                self._run_error = f"{self._run_error or 'Manifest'}; {exc}"
                log.exception("Could not finish coincidence session manifest")
                manifest = self._manifest(status="failed")
        # The run's final record: later exports add their paths to it but never
        # rebuild it from controls or views that have changed since.
        self._finished_manifest = manifest
        self._state = CoincidenceState.IDLE
        for plot in self._count_plots:
            plot.set_live_counts(False)
        self._timing_pending = True
        # Always hold the drained result, even if STOP happened on another tab.
        self._render()
        if (
            not self._run_error and self._timing_fit is not None
            and comparable_peak(self._timing_fit)
        ):
            self._last_peak = TimingReference(
                self._run_settings, self._run_controls, self._timing_fit.center_ns,
            )
        self._buffers = None
        if self._deferred_fit_y0 is not None:
            self.set_fit_y0(self._deferred_fit_y0)
            self._deferred_fit_y0 = None
        self.btnStart.setChecked(False)
        self.btnStart.setEnabled(not self._replay_hardware_interlocked)
        self.btnStop.setChecked(True)
        self.btnStop.setEnabled(False)
        self.status.setText(
            f"Coincidence run failed: {self._run_error}"
            if self._run_error
            else "Coincidence run complete."
        )
        self.session_state.emit(
            "finished",
            {
                "session_id": self._session_id,
                "status": "failed" if self._run_error else "complete",
                "error": self._run_error,
            },
        )

    @staticmethod
    def _zc_filter_counts(
        snapshot: CoincidenceSnapshot, settings: CoincidenceSettings,
    ) -> str:
        if not (settings.fine_timing and settings.filter_zero_zc_offset):
            return ""
        ch0, ch1 = snapshot.zero_offset_rejected
        return f"ZC offset 0 skipped (CH0/CH1): {ch0:,}/{ch1:,}  •  "

    def _show_timing_quality(
        self, snapshot: CoincidenceSnapshot, settings: CoincidenceSettings,
        *, replay: bool = False,
    ) -> None:
        if not settings.fine_timing:
            self.quality_label.hide()
            return
        previous = self._reference_peak
        center = None
        if (
            not replay and not self._run_error and previous is not None
            and previous.settings == settings and previous.controls == self._run_controls
        ):
            center = previous.center_ns
        summary, warning = timing_quality(snapshot, settings, self._timing_fit, center)
        if not replay and self._run_error:
            warning = "Run failed. Check continuity before using these results."
        prefix = "Replay  ·  " if replay else ""
        message = prefix + summary + (f"  |  {warning}" if warning else "")
        if self.quality_label.text() != message:
            self.quality_label.setText(message)
        style = f"color: {theme.status_color(warning=True)};" if warning else ""
        if self.quality_label.styleSheet() != style:
            self.quality_label.setStyleSheet(style)
        counts = "   ".join(
            f"CH{ch} {snapshot.cfd_usable[ch]:,} / {snapshot.cfd_candidates[ch]:,}"
            for ch in (0, 1)
        )
        self.quality_label.setToolTip(
            f"{counts}\nValid CFD marker and interpolation after ROI, before the ZC offset cut. "
            "The denominator excludes START and zero timestamps. Paired is the fraction of "
            "remaining events with at least one prompt partner after all cuts, per channel. "
            "True pair efficiency requires a known pulse sequence.\n"
            "Low coverage means fewer than half of at least 100 events have a usable time."
        )
        if self.quality_label.isHidden():
            self.quality_label.show()

    def _render_tick(self) -> None:
        if self.isVisible() and self.result_tabs.currentIndex() != self._matrix_tab_index:
            self._render()
            return
        analysis = self._analysis
        if analysis is None:
            return
        snapshot, error = analysis.result()
        if error is not None and self._is_live:
            self._begin_stop(error)
        # Keep the held result, exports and fit current on hidden pages too.
        fit = analysis.timing_fit()
        if snapshot is not self._last_rendered_snapshot or fit is not self._timing_fit:
            if fit is not self._timing_fit:
                self._display_timing_fit(fit, self._current_settings)
            self._last_rendered_snapshot = snapshot
            self._held_replay = None
            self._timing_pending = True
            self._matrix_pending = True
        if self.isVisible() and self._matrix_pending:
            self._show_timing_quality(snapshot, self._run_settings)
            self._result_tab_changed(self.result_tabs.currentIndex())

    def _result_tab_changed(self, index: int) -> None:
        if index == self._matrix_tab_index and self._matrix_pending:
            self._render_matrix()
            self._matrix_pending = False

    def _draw_spectra(self, snapshot: CoincidenceSnapshot) -> None:
        for curve, values in (
            (self.energy_curve0, snapshot.energy_ch0),
            (self.energy_curve1, snapshot.energy_ch1),
        ):
            # A step curve only needs edges where the count changes. Keep
            # original bin coordinates and all counts in the export snapshot.
            edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
            curve.setData(edges, values[edges[:-1]])
        self._matrix_pending = self.result_tabs.currentIndex() != self._matrix_tab_index
        if not self._matrix_pending:
            self._render_matrix(snapshot)

    def _render(self) -> None:
        analysis = self._analysis
        if analysis is None:
            return
        snapshot, error = analysis.result()
        timing_fit = analysis.timing_fit()
        if error is not None and self._is_live:
            self._begin_stop(error)
        if (
            not self._timing_pending
            and snapshot is self._last_rendered_snapshot
            and timing_fit is self._timing_fit
        ):
            return
        self._timing_pending = False
        try:
            settings = self._settings()
        except ValueError:
            return
        pair_mode = settings.operator == "AND" and not (settings.not_ch0 or settings.not_ch1)
        if pair_mode:
            left_ns = settings.low_ns
            self.delay_curve.setData(
                left_ns + np.arange(len(snapshot.delay_counts) + 1) * settings.bin_width_ns,
                snapshot.delay_counts,
            )
            # Fitted on the analysis thread (CoincidenceAnalysisThread.timing_fit).
            self._display_timing_fit(timing_fit, settings)
        else:
            self.delay_fit_curve.setData([], [])
            self._timing_fit = None
            self.timing_fit_label.setText(
                "Gaussian core fit is available only for ordinary CH0 AND CH1 timing."
            )
            if len(snapshot.rate_seconds):
                edges = np.append(snapshot.rate_seconds, snapshot.rate_seconds[-1] + 1)
                self.delay_curve.setData(edges, snapshot.rate_counts)
            else:
                self.delay_curve.setData([], [])
        self._draw_spectra(snapshot)
        self._show_timing_quality(snapshot, self._run_settings)
        completeness = "Live provisional" if self._is_live else "Drained"
        self.counts_label.setText(
            f"Random sideband pairs: {snapshot.random_pairs:,} | "
            f"{completeness}  •  Pairs: {snapshot.pairs:,}  •  "
            f"{self._zc_filter_counts(snapshot, self._run_settings)}"
            f"CH0 participants: {snapshot.accepted_ch0:,}  •  "
            f"CH1 participants: {snapshot.accepted_ch1:,}  •  Multi-partner anchors: "
            f"{snapshot.ambiguous:,}  •  "
            f"Zero timestamps: {snapshot.zero_timestamps:,}  •  "
            f"CFD valid: {snapshot.cfd_valid:,}  •  "
            f"PSD ZC valid: {snapshot.psd_zc_valid:,}  •  "
            f"CFD skipped: {snapshot.cfd_skipped:,}  •  "
            f"Fine out of range: {snapshot.fine_out_of_range:,}  •  "
            f"Offset-boundary pairs: {snapshot.offset_boundary_pairs:,}  •  "
            f"ROI rejects: {snapshot.outside_roi:,}  •  "
            f"Energy beyond plot: {snapshot.energy_overflow:,}"
        )
        self._last_rendered_snapshot = snapshot
        self._held_replay = None

    def _render_session_snapshot(
        self,
        snapshot: CoincidenceSnapshot,
        settings: CoincidenceSettings,
        *,
        calculate_fit: bool = True,
        timing_fit: CoincidencePeakFit | None = None,
    ) -> None:
        pair_mode = settings.operator == "AND" and not (settings.not_ch0 or settings.not_ch1)
        if pair_mode:
            self.delay_curve.setData(
                settings.low_ns
                + np.arange(len(snapshot.delay_counts) + 1) * settings.bin_width_ns,
                snapshot.delay_counts,
            )
            if calculate_fit:
                self._render_timing_fit(snapshot, settings)
            else:
                self._display_timing_fit(timing_fit, settings)
        else:
            self.delay_fit_curve.setData([], [])
            self._timing_fit = None
            self.timing_fit_label.setText(
                "Gaussian core fit is available only for ordinary CH0 AND CH1 timing."
            )
            if len(snapshot.rate_seconds):
                edges = np.append(snapshot.rate_seconds, snapshot.rate_seconds[-1] + 1)
                self.delay_curve.setData(edges, snapshot.rate_counts)
            else:
                self.delay_curve.setData([], [])
        analyzer = self._session_replay_analyzer
        self._hold_replay_snapshot(
            snapshot,
            analyzer.settings if analyzer is not None else settings,
            self._timing_fit,
        )
        self._draw_spectra(snapshot)
        self._show_timing_quality(snapshot, settings, replay=True)
        self.counts_label.setText(
            f"Session replay | pairs: {snapshot.pairs:,} | "
            f"{self._zc_filter_counts(snapshot, settings)}"
            f"random pairs: {snapshot.random_pairs:,} | "
            f"CH0 participants: {snapshot.accepted_ch0:,} | "
            f"CH1 participants: {snapshot.accepted_ch1:,} | "
            f"ROI rejects: {snapshot.outside_roi:,}"
        )

    def _hold_replay_snapshot(
        self,
        snapshot: CoincidenceSnapshot,
        settings: CoincidenceSettings,
        timing_fit: CoincidencePeakFit | None,
    ) -> None:
        """Hold a replayed snapshot with the replay that an export must name."""
        self._last_rendered_snapshot = snapshot
        self._held_replay = _ReplayExport(
            source=self._session_replay_source,
            settings=settings,
            timing_fit=timing_fit,
            complete=self._session_replay_complete,
        )

    def begin_session_replay(
        self,
        settings: CoincidenceSettings,
        display_settings: object = None,
        *,
        source: CoincidenceReplaySource | None = None,
    ) -> None:
        """Prepare progressive coincidence analysis from recorded batches.

        *source* identifies the replayed session; matrix exports record it and
        never the measurement last run in this window.
        """
        if self.active:
            raise RuntimeError("stop coincidence acquisition before replay")
        self._session_replay_previous_settings = self.configuration_settings()
        self._session_replay_timer_was_active = self._display_timer.isActive()
        self._display_timer.stop()
        if isinstance(display_settings, dict):
            self.apply_configuration_settings(display_settings)

        self._session_replay_analyzer = CoincidenceAnalyzer(settings)
        self._session_replay_source = source
        self._session_replay_complete = False
        self._current_settings = settings
        self._render_session_snapshot(self._session_replay_analyzer.snapshot(), settings)
        self.status.setText("Session coincidence replay is waiting for recorded events.")

    def display_session_replay_events(self, channel: int, events: np.ndarray) -> None:
        """Feed one captured channel batch through the live coincidence analyzer."""
        analyzer = self._session_replay_analyzer
        if analyzer is None:
            return
        analyzer.add_batch(channel, events)
        self._render_session_snapshot(analyzer.snapshot(), self._current_settings)
        self.status.setText("Session coincidence replay in progress.")

    def finish_session_replay(self) -> None:
        analyzer = self._session_replay_analyzer
        if analyzer is None:
            return
        analyzer.finish()
        self._session_replay_complete = True
        self._render_session_snapshot(analyzer.snapshot(), self._current_settings)
        self.status.setText("Session coincidence replay complete; recorded result is held.")

    def display_session_replay_snapshot(
        self, snapshot: CoincidenceSnapshot, timing_fit: CoincidencePeakFit | None,
        complete: bool,
    ) -> None:
        """Hold the worker's latest state; hidden plots need no painting or fit."""
        if self._session_replay_analyzer is None:
            return
        self._session_replay_complete = complete
        self._hold_replay_snapshot(snapshot, self._session_replay_analyzer.settings, timing_fit)
        self._session_replay_pending = (snapshot, timing_fit)
        if self.isVisible():
            self._paint_pending_replay_snapshot()
        self.status.setText(
            "Session coincidence replay complete; recorded result is held."
            if complete else "Session coincidence replay in progress."
        )

    def _paint_pending_replay_snapshot(self) -> None:
        pending, self._session_replay_pending = self._session_replay_pending, None
        if pending is not None and self._session_replay_analyzer is not None:
            self._render_session_snapshot(
                pending[0], self._session_replay_analyzer.settings,
                calculate_fit=False, timing_fit=pending[1],
            )

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self._paint_pending_replay_snapshot()

    def end_session_replay(self) -> None:
        """Restore the pre-replay coincidence controls and live renderer."""
        previous = self._session_replay_previous_settings
        if previous is None:
            return
        restart_timer = self._session_replay_timer_was_active
        self._session_replay_analyzer = None
        self._session_replay_source = None
        self._session_replay_complete = False
        self._session_replay_pending = None
        self._session_replay_previous_settings = None
        self._session_replay_timer_was_active = False
        self.apply_configuration_settings(previous)
        self.status.setText("Coincidence replay unloaded.")
        if restart_timer:
            self._display_timer.start()

    def _render_timing_fit(
        self,
        snapshot: CoincidenceSnapshot,
        settings: CoincidenceSettings,
    ) -> None:
        fit = fit_coincidence_peak(snapshot.delay_counts, settings)
        self._display_timing_fit(fit, settings)

    def _draw_timing_curve(self) -> None:
        fit = self._timing_fit
        if fit is None:
            return
        # Sample the existing fit finely enough to show a sub-bin core.
        x = fit.envelope_delays()
        y = fit.envelope(x)
        if self.delay_plot.getAxis("left").logMode:
            # Tiny Gaussian tails can stretch auto-range over hundreds of decades.
            visible = y >= 0.5
            x, y = x[visible], y[visible]
        self.delay_fit_curve.setData(x, y)

    def _display_timing_fit(
        self, fit: CoincidencePeakFit | None, settings: CoincidenceSettings,
    ) -> None:
        self._timing_fit = fit
        if fit is None:
            self.delay_fit_curve.setData([], [])
            self.timing_fit_label.setText(
                "Collecting data for a qualified Gaussian core fit (at least 100 pairs "
                "and a significant peak are required)."
                if settings.fine_timing
                else "Gaussian core fit requires CFD fine timing."
            )
            return

        self._draw_timing_curve()
        completeness = "Live provisional" if self._is_live else "Drained"
        quality = "non-Gaussian/poor fit" if fit.reduced_chi_square > 3.0 else "Gaussian-core fit"
        if fit.width_resolved:
            width = (
                f"FWHM {fit.fwhm_ns * 1_000:.0f} ± {fit.fwhm_uncertainty_ns * 1_000:.0f} ps"
            )
        else:
            width = (
                f"FWHM < {fit.fwhm_upper_limit_ns * 1_000:.0f} ps (narrower than the "
                f"{fit.bin_width_ns * 1_000:.1f} ps bins resolve)"
            )
        background = (
            f"Y0 = {fit.background_per_bin:.3g} counts/bin" if settings.fit_y0 else "Y0 fixed at 0"
        )
        self.timing_fit_label.setText(
            f"{completeness} {quality} • center {fit.center_ns:+.3f} ns • {width} • "
            f"fitted signal {fit.signal_counts:.0f} counts • {background} • "
            f"χ²ν={fit.reduced_chi_square:.2f}."
        )

    def configuration_settings(self) -> dict[str, object]:
        return {
            "operator": self.operator.currentText(),
            "not_ch0": self.not_ch0.isChecked(),
            "not_ch1": self.not_ch1.isChecked(),
            "use_roi": [control.isChecked() for control in self.use_roi],
            "window_ns": [self.low.value(), self.high.value()],
            "channel_delay_ch1_minus_ch0_ns": self.offset.value(),
            "record_schema": VDPP_ZC_CALC_SCHEMA,
            "timing_mode": self.timing_mode.currentData(),
            "duration_s": self.duration.value(),
            "matrix_random_sidebands": self.random_sidebands.isChecked(),
            "matrix_random_gap_ns": self.random_gap.value(),
            "matrix_display_mode": self.matrix_mode.currentData(),
            "matrix_scale": self.matrix_scale.currentData(),
            "histogram_log_y": [plot.getAxis("left").logMode for plot in self._count_plots],
            "matrix_projection_gates": {
                "ch0": list(self.matrix_gate_ch0.getRegion()),
                "ch1": list(self.matrix_gate_ch1.getRegion()),
            },
        }

    @property
    def active(self) -> bool:
        return self._state is not CoincidenceState.IDLE

    def set_replay_hardware_interlock(
        self, enabled: bool, *, resume_background: bool = True,
    ) -> None:
        self._replay_hardware_interlocked = bool(enabled)
        self.btnStart.setEnabled(not enabled and not self.active)
        self.duration.setEnabled(not enabled and not self.active)

    def apply_configuration_settings(self, settings: object) -> None:
        if not isinstance(settings, dict):
            return
        operator = str(settings.get("operator", "AND"))
        if operator in {"AND", "OR", "XOR"}:
            self.operator.setCurrentText(operator)
        if operator == "AND":
            self.not_ch0.setChecked(bool(settings.get("not_ch0", False)))
            self.not_ch1.setChecked(bool(settings.get("not_ch1", False)))
        roi = settings.get("use_roi")
        if isinstance(roi, list) and len(roi) == 2:
            for control, value in zip(self.use_roi, roi, strict=True):
                control.setChecked(bool(value))
        window = settings.get("window_ns")
        if isinstance(window, list) and len(window) == 2:
            self.low.setValue(float(window[0]))
            self.high.setValue(float(window[1]))
        if "channel_delay_ch1_minus_ch0_ns" in settings:
            self.offset.setValue(float(settings["channel_delay_ch1_minus_ch0_ns"]))
        else:
            # Legacy settings stored a value added to CH1. The contract stores
            # a measured CH1-minus-CH0 delay that is subtracted from raw delta.
            self.offset.setValue(-float(settings.get("offset_ch1_ns", 0)))
        timing_mode = str(settings.get("timing_mode", "coarse"))
        if timing_mode == "auto":
            timing_mode = "coarse"
        mode_index = self.timing_mode.findData(timing_mode)
        if mode_index >= 0:
            self.timing_mode.setCurrentIndex(mode_index)
        self.duration.setValue(int(settings.get("duration_s", 0)))
        self.random_sidebands.setChecked(bool(settings.get("matrix_random_sidebands", True)))
        self.random_gap.setValue(float(settings.get("matrix_random_gap_ns", 0.0)))
        matrix_mode = self.matrix_mode.findData(str(settings.get("matrix_display_mode", "prompt")))
        if matrix_mode >= 0:
            self.matrix_mode.setCurrentIndex(matrix_mode)
        log_y = settings.get("histogram_log_y")
        if isinstance(log_y, list) and len(log_y) == len(self._count_plots):
            for plot, enabled in zip(self._count_plots, log_y, strict=True):
                plot.set_count_log_y(bool(enabled))
        matrix_scale = self.matrix_scale.findData(str(settings.get("matrix_scale", "linear")))
        if matrix_scale >= 0:
            self.matrix_scale.setCurrentIndex(matrix_scale)
        gates = settings.get("matrix_projection_gates")
        if isinstance(gates, dict):
            for key, region in (("ch0", self.matrix_gate_ch0), ("ch1", self.matrix_gate_ch1)):
                values = gates.get(key)
                if isinstance(values, list) and len(values) == 2:
                    region.setRegion((float(values[0]), float(values[1])))

    def request_shutdown(self) -> None:
        """Gate off both producers before main-window worker teardown."""
        hub = application_event_hub()
        if hub is not None:
            hub.unregister(self)
        self._arm_timer.stop()
        self._finish_timer.stop()
        self._display_timer.stop()
        if self._is_live:
            self._begin_stop(None)

    def finish_shutdown_sync(self) -> None:
        """Called after both MCA DMA workers have been synchronously drained."""
        if self._analysis is not None:
            self._analysis.request_stop()
            self._analysis.join(timeout=10)
            if self._analysis.is_alive():
                log.error("Coincidence analysis did not finish before shutdown")
                return
        if self._state is CoincidenceState.STOPPING:
            self._finish_if_ready()
