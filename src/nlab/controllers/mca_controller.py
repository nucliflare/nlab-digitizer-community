from __future__ import annotations

import logging
import re
import textwrap
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum, auto
from pathlib import Path
from typing import Protocol

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSettings, QSignalBlocker, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QLabel,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QWidget,
)

from nlab import settings_keys
from nlab.acquisition_policy import MCA_FIXED_LOW_PASS_PRESET
from nlab.analysis.dose_calibration import McaDoseCalibrationSnapshot
from nlab.analysis.energy_calibration import (
    EnergyCalibration,
    FingerprintValue,
    SpectrumSnapshot,
)
from nlab.analysis.pulse_guidance import PulseProfile, mca_guidance
from nlab.controllers.measurement_series import (
    MeasurementSeries,
    owner_series,
    time_limit_required_message,
)
from nlab.hardware.digitizer.dma import IIOMcaDmaStreamer, McaEventBuffer
from nlab.hardware.digitizer.mca import (
    MCA_PARAMETER_SPECS,
    McaGateTiming,
    MCAParam,
    MultiChannelAnalyzer,
)
from nlab.hardware.digitizer.mca_capture import McaDmaOutputMode, McaRunSummary
from nlab.hardware.digitizer.scope import RangeSpec, range_spec
from nlab.ui.ui_mca_view import Ui_MCAView
from nlab.utils.recording_paths import (
    available_path,
    chosen_recording_path,
    measurement_folder,
    unique_recording_path,
)
from nlab.views import theme
from nlab.views.energy_axis import CalibratedEnergyAxis
from nlab.views.histogram_curve import StepHistogramCurve
from nlab.views.mca_roi_history_dialog import (
    DoubleClickableLinearRegionItem,
    McaRoiHistoryDialog,
)
from nlab.views.numeric_controls import normalize_numeric_control
from nlab.views.panel_status import PanelStatus
from nlab.views.plot_viewbox import (
    WAVEFORM_STEP_MODE,
    ModifierZoomViewBox,
    follow_waveform_drawing,
    show_frame_axes,
)
from nlab.views.responsive_layout import configure_mca_layout
from nlab.views.spec_binding import bind_double_spinbox, bind_slider, bind_spinbox
from nlab.views.time_axis import format_duration_ns, time_axis_scale
from nlab.workers.base_worker import pause_requests
from nlab.workers.dma_workers import IIOMcaDmaWorker
from nlab.workers.mca_worker import MCAReadback, MCAWorker
from nlab.workers.worker_thread import create_worker_thread, join_worker_thread

log = logging.getLogger(__name__)

_DEBUG_SIGNAL_NAMES = [
    "Input signal",
    "Trigger signal",
    "Trapezoid signal",
    "Trapezoid energy",
    "CFD signal",
    "CFD window",
    "Charge comparison window",
    "PSD ZC window",
    "Logic trigger",
]

_BINNING_LABELS = ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"]
_WINDOW_LABELS = ["8 ns", "16 ns", "32 ns", "64 ns", "128 ns", "256 ns", "512 ns"]
_TRIGGER_SOURCE_LABELS = ["Threshold", "CR-RC2", "CR2-RC2"]

# Hardware/network polling can run faster than Qt can repaint the two debug
# curves plus a 16384-bin histogram. Keep acquisition at the requested rate,
# but cap presentation so queued readback signals cannot starve mouse/keyboard
# events in the GUI thread. 15 Hz is still visually continuous and leaves a
# comfortable event-loop budget on the machine used for the live review.
_MAX_GUI_RENDER_HZ = 15

# The diagnostic memories publish one entry per 125 MHz datapath beat.  The
# board timebase is therefore 8 ns per displayed debug sample; see the
# PetaLinux project's user API, "Timebase" and "Diagnostic memories".
_DEBUG_SAMPLE_PERIOD_NS = 8
# The public MCA ABI2 API remains in native 2 ns ADC samples; only the
# timing editors and sliders use ns. Selectors and raw coefficients are unscaled.
_MCA_TIMING_PARAMETERS = frozenset({
    MCAParam.PRETRIGGER_SAMPLES, MCAParam.FRAME_SAMPLES,
    MCAParam.CRRC2_FDELAY, MCAParam.CFD_DELAY,
    MCAParam.CFD_TW_LOW, MCAParam.CFD_TW_HIGH,
    MCAParam.TRAPEZ_R, MCAParam.TRAPEZ_M, MCAParam.TRAPEZ_E,
    MCAParam.CC_TIME, MCAParam.PSD_ZC_LOW, MCAParam.PSD_ZC_HIGH,
})


class CoincidenceRole(Enum):
    """This MCA's part in a paired coincidence session."""

    NONE = auto()
    ACTIVE = auto()  # owned by the coincidence coordinator, capturing
    STOPPING = auto()  # coordinator requested stop; tail still draining


def _coincidence_role(owner: object) -> CoincidenceRole:
    """Tolerates lightweight owners (unbound calls) that never joined a session."""
    role = getattr(owner, "_coincidence_role", CoincidenceRole.NONE)
    assert isinstance(role, CoincidenceRole)
    return role


def _mca_widget_spec(parameter: MCAParam) -> RangeSpec:
    """Spec in widget units: timing fields are edited in ns (2 ns per sample)."""
    spec = range_spec(MCA_PARAMETER_SPECS, parameter)
    return spec.scaled(2) if parameter in _MCA_TIMING_PARAMETERS else spec
_THRESHOLD_MARKER_COLOR = "#a66f6f"
_PRETRIGGER_MARKER_COLOR = "#648b71"
# A series core name must be free for every file a run can write.
_SERIES_SUFFIXES = (
    *(mode.extension for mode in McaDmaOutputMode if mode.extension),
    ".yaml",
    ".run.json",
)

_MCA_CONTROL_TOOLTIPS = {
    "comboPulsePolarity": "Selects whether pulses are expected to be negative or positive.",
    "comboBaseline": "Selects the time window used to estimate the signal baseline.",
    "comboDebug1": (
        "Selects the internal signal captured in diagnostic waveform bank 1. "
        "Can be changed during acquisition, including DMA, without restarting accumulation."
    ),
    "comboDebug2": (
        "Selects the internal signal captured in diagnostic waveform bank 2. "
        "Can be changed during acquisition, including DMA, without restarting accumulation."
    ),
    "spinPileupWindow": "Sets the interval in which a second pulse is classified as pile-up.",
    "comboBinning": "Sets the histogram energy-bin width; larger factors combine more codes.",
    "spinTimeLimit": "Sets the acquisition duration in seconds; 0 runs until stopped.",
    "spinRefreshRate": (
        "Sets the requested rate for waveform, spectrum, and statistics updates. "
        "Plots refresh at most 15 times per second; faster polling is used only "
        "while a session recording captures every readback."
    ),
    "spinTriggerLevel": "Sets the raw signal threshold used by the selected trigger source.",
    "spinFrameSamples": 'Diagnostic window length in nanoseconds.',
    "spinPretrigger": 'Diagnostic pretrigger offset in nanoseconds.',
    "comboTriggerSource": "Selects threshold, CR-RC2, or CR2-RC2 pulse triggering.",
    "spinEdgeDetCoeff": "Sets the legacy edge-detector coefficient when supported by hardware.",
    "spinCrrc2Cdelay": 'C-stage exponent e=0..6; averaging window = 8 * 2^e ns.',
    "spinCrrc2Fdelay": 'F-stage delay in nanoseconds.',
    "spinCrrc2Reciprocal": (
        "Sets the raw unsigned 16-bit CR-RC2 1/C coefficient. "
        "Its numerical scale is firmware-specific; it is independent of C delay."
    ),
    "spinCrrc2Pzc": "Sets the raw pole-zero correction coefficient for CR-RC2 shaping.",
    "spinCfdFactor": "Sets the constant-fraction multiplier used to form the CFD signal.",
    "spinCfdDelay": "Sets the CFD signal delay in nanoseconds.",
    "spinCfdTwLow": "Sets the lower CFD time-walk boundary in nanoseconds.",
    "spinCfdTwHigh": "Sets the upper CFD time-walk boundary in nanoseconds.",
    "spinTrapR": "Sets the trapezoidal-filter rise time in nanoseconds.",
    "spinTrapM": "Sets the trapezoidal-filter flat-top time in nanoseconds.",
    "spinTrapT": "Sets the ABI2 raw unsigned 32-bit trapezoid beta coefficient.",
    "spinTrapE": "Sets the trapezoidal-filter energy sampling time in nanoseconds.",
    "comboTrapFt": "Selects the trapezoidal filter's flat-top window duration.",
    "spinCcTime": "Sets the charge-comparison integration time in nanoseconds.",
    "comboPsdZcMode": "Selects hardware mode 0 or 1 for PSD zero-crossing analysis.",
    "spinPsdZcLow": "Sets the lower PSD zero-crossing boundary in nanoseconds.",
    "spinPsdZcHigh": "Sets the upper PSD zero-crossing boundary in nanoseconds.",
}


class _PsdCaptureSink(Protocol):
    def begin_capture(self, enabled: bool, note: str = "") -> None: ...

    def finish_capture(self) -> None: ...

    def set_capture_error(self, message: str) -> None: ...


@dataclass(frozen=True)
class _DebugOffsetDragState:
    traces: tuple[tuple[np.ndarray, np.ndarray] | None, ...]
    offset_ns: int


class MCAController(QWidget):
    """View + controller for a single MultiChannelAnalyzer channel."""

    roi_changed = Signal()
    connection_lost = Signal(str)
    """The board connection was lost; carries the transport error message."""
    roi_preview_changed = Signal()
    coincidence_ready = Signal(int)
    coincidence_finished = Signal(int)
    coincidence_error = Signal(int, str)
    coincidence_stop_requested = Signal()
    energy_calibration_changed = Signal(int, object)
    session_readback = Signal(int, object)
    measurement_active_changed = Signal(bool)

    def __init__(
        self,
        mca: MultiChannelAnalyzer,
        mca_dma: IIOMcaDmaStreamer | None = None,
        channel: int = 0,
        parent: QWidget | None = None,
        event_buffer: McaEventBuffer | None = None,
        psd_capture: _PsdCaptureSink | None = None,
        measurement_configuration: Callable[[], dict[str, object]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._mca = mca
        self._mca_dma = mca_dma
        self._channel = channel
        self._psd_capture = psd_capture
        self._measurement_configuration = measurement_configuration
        self.ui = Ui_MCAView()
        self.ui.setupUi(self)
        self.status = PanelStatus(self)
        self._responsive_layout = configure_mca_layout(self, self.ui)
        self._apply_control_tooltips()
        self._pulse_profile: PulseProfile | None = None
        self.quality_label = QLabel()
        self.guidance_label = QLabel()
        for label in (self.quality_label, self.guidance_label):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
            label.hide()
            self.ui.plotColumn.addWidget(label)
        self.quality_label.setStyleSheet(f"color: {theme.status_color(warning=True)};")
        self.measurement_active_changed.connect(self._reset_quality_on_start)
        for label in (self.ui.lblDeadTime, self.ui.lblDeadTimePercent):
            label.setToolTip(
                "A zero pulse dead-time counter does not establish lossless acquisition. "
                "Check run continuity and compare counts against a known source."
            )

        self._worker: MCAWorker | None = None
        self._worker_thread: QThread | None = None

        self._dma_worker: IIOMcaDmaWorker | None = None
        self._dma_thread: QThread | None = None
        self._dma_filepath: Path | None = None
        self._connection_lost = False
        self._measurement_active = False
        self._event_buffer = event_buffer or McaEventBuffer()
        self._session_capture_enabled = False
        self._replay_hardware_interlocked = False
        self._session_replay_active = False
        self._psd_capture_enabled = False
        self._active_dma_mode = McaDmaOutputMode.BINARY
        self._dma_summary: McaRunSummary | None = None
        self._dma_error: str | None = None
        self._dma_started_monotonic = 0.0
        self._coincidence_buffer: McaEventBuffer | None = None
        self._coincidence_metadata: dict[str, object] | None = None
        self._coincidence_role = CoincidenceRole.NONE
        # Spectrum CSV of the current series run, written when that run ends.
        self._series_spectrum_path: Path | None = None
        self._series = MeasurementSeries(
            self,
            spinbox=self.ui.spinSeriesRuns,
            label=self.ui.labelSeriesRuns,
            name=f"MCA ch{channel}",
            is_idle=self._series_idle,
            start_run=self._start_series_run,
        )

        self._last_histogram: np.ndarray | None = None
        self._display_histogram: np.ndarray | None = None
        self._differential_histogram_enabled = False
        self._differential_reference_histogram: np.ndarray | None = None
        self._differential_reference_elapsed_s = 0.0
        self._display_interval_s = 0.0
        self._roi_history_dialog: McaRoiHistoryDialog | None = None
        self._last_elapsed_s: float = 0.0
        self._energy_calibration: EnergyCalibration | None = None
        self._pending_readback: MCAReadback | None = None
        self._latest_readback: MCAReadback | None = None
        self._dose_epoch_ns = 0
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._render_pending_readback)
        self._threshold_drag_start: int | None = None
        self._pretrigger_line_drag: _DebugOffsetDragState | None = None
        # Frame length the debug time axis was last built for; renders skip
        # the axis/label/tooltip rebuild while it is unchanged.
        self._debug_axis_frame_ns: int | None = None

        self._populate_combos()
        self._apply_parameter_specs()
        self._disarm_before_initialization()
        self._send_defaults()
        self._load_hardware_state()
        self._setup_debug_plot()
        self._setup_histogram_plot()
        self._connect_signals()
        self.ui.btnStop.setEnabled(False)
        self.refresh_dma_output_settings()

    @property
    def channel(self) -> int:
        return self._channel

    @property
    def measurement_active(self) -> bool:
        """Last lifecycle-confirmed live acquisition state, not a hardware query."""
        return bool(getattr(self, "_measurement_active", False))

    def _set_measurement_active(self, active: bool) -> None:
        if getattr(self, "_measurement_active", False) != active:
            self._measurement_active = active
            signal = getattr(self, "measurement_active_changed", None)
            if signal is not None:
                signal.emit(active)

    @property
    def channel_label(self) -> str:
        """Human-readable physical channel label supplied by the workspace."""
        return getattr(self, "display_channel_label", f"CH{self._channel}")

    def set_replay_hardware_interlock(
        self, enabled: bool, *, resume_background: bool = True,
    ) -> None:
        """Stop acquisition and block every MCA hardware-setting surface."""
        enabled = bool(enabled)
        if enabled == self._replay_hardware_interlocked:
            return
        self._replay_hardware_interlocked = enabled
        if enabled:
            self.set_auto_setup_profile(None)
        if enabled and (series := owner_series(self)) is not None:
            series.cancel()
        if enabled and (
            self._worker is not None
            or self._dma_worker is not None
            or _coincidence_role(self) is not CoincidenceRole.NONE
        ):
            self._on_stop()
        for widget in (
            self.ui.groupMca,
            self.ui.groupMeasurement,
            self.ui.groupSignal,
            self.ui.tabFilters,
            self.ui.btnClearSpectrum,
        ):
            widget.setEnabled(not enabled)
        self._debug_threshold_line.setMovable(not enabled)
        self._debug_pretrigger_line.setMovable(not enabled)
        if not enabled:
            self._set_controls_enabled(self._dma_worker is None)
            self.ui.btnStart.setEnabled(
                self._worker is None
                and self._dma_worker is None
                and _coincidence_role(self) is CoincidenceRole.NONE
            )
            self.ui.btnStop.setEnabled(
                self._worker is not None
                or self._dma_worker is not None
                or _coincidence_role(self) is not CoincidenceRole.NONE
            )
            self.refresh_dma_output_settings()

    # ------------------------------------------------------------------
    # Combo population
    # ------------------------------------------------------------------

    def _apply_control_tooltips(self) -> None:
        for object_name, tooltip in _MCA_CONTROL_TOOLTIPS.items():
            getattr(self.ui, object_name).setToolTip(tooltip)

    def _populate_combos(self) -> None:
        self.ui.comboPulsePolarity.clear()
        self.ui.comboPulsePolarity.addItems(["Negative", "Positive"])
        self.ui.comboBaseline.clear()
        self.ui.comboBaseline.addItems(_WINDOW_LABELS)

        self.ui.comboDebug1.clear()
        self.ui.comboDebug2.clear()
        for selector in self._mca.get_debug_signal_selectors():
            if not 0 <= selector < len(_DEBUG_SIGNAL_NAMES):
                log.warning("Ignoring unknown MCA debug selector %d", selector)
                continue
            name = _DEBUG_SIGNAL_NAMES[selector]
            self.ui.comboDebug1.addItem(name, selector)
            self.ui.comboDebug2.addItem(name, selector)
        self.ui.comboDebug2.setCurrentIndex(self.ui.comboDebug2.findData(1))

        for label in _BINNING_LABELS:
            self.ui.comboBinning.addItem(label)

        self.ui.comboTriggerSource.clear()
        self.ui.comboTriggerSource.addItems(_TRIGGER_SOURCE_LABELS)
        self.ui.comboTrapFt.addItems(_WINDOW_LABELS)
        self.ui.comboPsdZcMode.clear()
        names = {0: "CR-RC2", 1: "CR-RC", 2: "Trapezoid"}
        for mode in self._mca.filters.psd_zc.available_modes():
            self.ui.comboPsdZcMode.addItem(names[mode], mode)

    # ------------------------------------------------------------------
    # Hardware range application
    # ------------------------------------------------------------------

    def _apply_parameter_specs(self) -> None:
        """Drive every numerical hardware control from MCA specs.

        The specs mirror ``user-api.md`` and the deployed v101 IIO
        attributes. Keeping the form and validation layer tied to the same
        table prevents a widget from silently clamping a valid readback or
        offering a value the driver will reject.
        """
        pairs = (
            (MCAParam.TRIGGER_LEVEL, self.ui.spinTriggerLevel, self.ui.sliderTriggerLevel),
            (MCAParam.PRETRIGGER_SAMPLES, self.ui.spinPretrigger, self.ui.sliderPretrigger),
            (MCAParam.FRAME_SAMPLES, self.ui.spinFrameSamples, self.ui.sliderFrameSamples),
            (MCAParam.CRRC2_CDELAY, self.ui.spinCrrc2Cdelay, self.ui.sliderCrrc2Cdelay),
            (MCAParam.CRRC2_FDELAY, self.ui.spinCrrc2Fdelay, self.ui.sliderCrrc2Fdelay),
            (MCAParam.CRRC2_PZC, self.ui.spinCrrc2Pzc, self.ui.sliderCrrc2Pzc),
            (MCAParam.CRRC2_RECIPROCAL, self.ui.spinCrrc2Reciprocal, self.ui.sliderCrrc2Reciprocal),
            (MCAParam.CFD_DELAY, self.ui.spinCfdDelay, self.ui.sliderCfdDelay),
            (MCAParam.TRAPEZ_R, self.ui.spinTrapR, self.ui.sliderTrapR),
            (MCAParam.TRAPEZ_M, self.ui.spinTrapM, self.ui.sliderTrapM),
            (MCAParam.TRAPEZ_E, self.ui.spinTrapE, self.ui.sliderTrapE),
        )
        for parameter, spinbox, slider in pairs:
            spec = _mca_widget_spec(parameter)
            bind_spinbox(spinbox, spec)
            bind_slider(slider, spec, page_step=True)

        singles = (
            (MCAParam.PILEUP_WINDOW, self.ui.spinPileupWindow),
            (MCAParam.TIME_LIMIT, self.ui.spinTimeLimit),
            (MCAParam.CFD_TW_LOW, self.ui.spinCfdTwLow),
            (MCAParam.CFD_TW_HIGH, self.ui.spinCfdTwHigh),
            (MCAParam.CC_TIME, self.ui.spinCcTime),
            (MCAParam.PSD_ZC_LOW, self.ui.spinPsdZcLow),
            (MCAParam.PSD_ZC_HIGH, self.ui.spinPsdZcHigh),
        )
        for parameter, spinbox in singles:
            bind_spinbox(spinbox, _mca_widget_spec(parameter))

        for parameter, double_spinbox in (
            (MCAParam.CFD_FACTOR, self.ui.spinCfdFactor),
            (MCAParam.TRAPEZ_T, self.ui.spinTrapT),
            (MCAParam.EDGE_DET_COEFF, self.ui.spinEdgeDetCoeff),
        ):
            spec = range_spec(MCA_PARAMETER_SPECS, parameter)
            # Integer-step coefficients have a hardware grid; float ones do not.
            bind_double_spinbox(double_spinbox, spec, snap_to_step=isinstance(spec.step, int))

        for control in (
            self.ui.spinPretrigger,
            self.ui.spinFrameSamples,
            self.ui.spinCrrc2Fdelay,
            self.ui.spinCfdDelay,
            self.ui.spinCfdTwLow,
            self.ui.spinCfdTwHigh,
            self.ui.spinTrapR,
            self.ui.spinTrapM,
            self.ui.spinTrapE,
            self.ui.spinCcTime,
            self.ui.spinPsdZcLow,
            self.ui.spinPsdZcHigh,
        ):
            control.setSuffix(" ns")
        # Keep runtime-generated UI modules made before the form update correct.
        self.ui.labelTrapT.setText("Beta (raw):")
        self.ui.spinTrapT.setSuffix("")
        self.ui.spinCrrc2Cdelay.setSuffix(" (exponent)")
        self.ui.spinCrrc2Cdelay.setToolTip("C-stage averaging window = 8 * 2^exponent ns (0..6).")
        self.ui.spinTrapT.setToolTip("ABI2 raw u32 beta coefficient; no time-law adapter.")
        self.ui.groupSignal.setToolTip(
            "MCA timing fields use nanoseconds; hardware ADC samples are 2 ns each."
        )
        self._dc_bypass = self.ui.cbDcBlockerBypass
        self._dc_bypass.setToolTip(
            "1 bypasses the DC blocker; 0 enables it. MCA path only; "
            "Scope is raw ADC before these filters."
        )
        self._dc_bypass.setEnabled(self._mca.dc_blocker_supported())
        if self._mca.dc_blocker_supported():
            self._dc_bypass.setChecked(self._mca.get_dc_blocker_bypass())
        self._dc_bypass.toggled.connect(
            lambda value: self._commit_hardware_setting(
                lambda: self._mca.set_dc_blocker_bypass(value)
            )
        )

        reciprocal_available = bool(self._mca.filters.crrc2.supports_reciprocal_raw())
        # Current PetaLinux has no editable 1/C ABI; omit its entire row.
        self.ui.formCrRc2.setRowVisible(self.ui.labelCrrc2Reciprocal, reciprocal_available)
        for reciprocal_control in (
            self.ui.labelCrrc2Reciprocal,
            self.ui.spinCrrc2Reciprocal,
            self.ui.sliderCrrc2Reciprocal,
        ):
            reciprocal_control.setEnabled(reciprocal_available)
            if not reciprocal_available:
                reciprocal_control.setToolTip(
                    "This driver does not expose an editable 1/C coefficient."
                )

        # There is no edge-detector-coefficient attribute in the current
        # IIO pulse processor. Hide the legacy-only compatibility control so
        # its in-memory shadow cannot be mistaken for hardware readback.
        edge_backed = self._mca.edge_det_coeff_is_hardware_backed()
        self.ui.labelEdgeDetCoeff.setVisible(edge_backed)
        self.ui.spinEdgeDetCoeff.setVisible(edge_backed)


    @staticmethod
    def _snap_integer_control(
        spinbox: QSpinBox | QDoubleSpinBox,
        value: int | float | None = None,
    ) -> None:
        """Select the nearest supported integer hardware setting."""
        normalize_numeric_control(spinbox, value, snap_to_step=True)

    # ------------------------------------------------------------------
    # Write defaults to hardware, then read back
    # ------------------------------------------------------------------

    def _disarm_before_initialization(self) -> None:
        """Clear a stale enable gate before writing configuration defaults.

        ``measurement_in_progress`` is not the ownership gate: an MCA armed
        for an external trigger can report false there while ``enable`` is
        still one. Per vdpp-pulse-processor.c's pp_enable_store(), writing
        enable=0 is always accepted, including after a previous GUI crashed.
        """
        self._mca.stop()
        log.debug("MCA ch%d: startup enable gate cleared", self._channel)

    def _send_defaults(self) -> None:
        self._mca.prepare_configuration()
        specs = MCA_PARAMETER_SPECS

        # Signal
        self._mca.set_trigger_level(int(specs[MCAParam.TRIGGER_LEVEL].default))
        self._mca.set_pulse_polarity(int(specs[MCAParam.PULSE_POLARITY].default))
        self._mca.set_baseline_window(int(specs[MCAParam.BASELINE_WINDOW].default))
        self._mca.set_pretrigger_samples(int(specs[MCAParam.PRETRIGGER_SAMPLES].default))
        self._mca.set_frame_samples(int(specs[MCAParam.FRAME_SAMPLES].default))
        self._mca.set_trg_source(int(specs[MCAParam.TRG_SOURCE].default))
        self._mca.set_ext_trig_enable(bool(specs[MCAParam.EXT_TRIG_ENABLE].default))
        self._mca.set_edge_det_coeff(int(specs[MCAParam.EDGE_DET_COEFF].default))

        # Acquisition
        self._mca.set_energy_bin(int(specs[MCAParam.ENERGY_BIN].default))
        self._mca.set_pileup_window(int(specs[MCAParam.PILEUP_WINDOW].default))
        self._mca.set_time_limit(int(specs[MCAParam.TIME_LIMIT].default))

        # Debug signal routing
        self._mca.set_mem1_sig_select(int(specs[MCAParam.MEM1_SIG_SELECT].default))
        self._mca.set_mem2_sig_select(int(specs[MCAParam.MEM2_SIG_SELECT].default))

        # CR-RC2 / LP filter
        # Application policy: every channel starts with the fixed 70 MHz response.
        self._mca.filters.lp.set_preset(MCA_FIXED_LOW_PASS_PRESET)
        self._mca.filters.crrc2.set_Cdelay(int(specs[MCAParam.CRRC2_CDELAY].default))
        if self._mca.filters.crrc2.supports_reciprocal_raw():
            self._mca.filters.crrc2.set_reciprocal_raw(
                int(specs[MCAParam.CRRC2_RECIPROCAL].default)
            )
        self._mca.filters.crrc2.set_Fdelay(int(specs[MCAParam.CRRC2_FDELAY].default))
        self._mca.filters.crrc2.set_pzc_coeff(int(specs[MCAParam.CRRC2_PZC].default))

        # CFD
        self._mca.filters.cfd.set_enable(bool(specs[MCAParam.CFD_ENABLE].default))
        self._mca.filters.cfd.set_factor(float(specs[MCAParam.CFD_FACTOR].default))
        self._mca.filters.cfd.set_delay(int(specs[MCAParam.CFD_DELAY].default))
        self._mca.filters.cfd.set_time_window_low(int(specs[MCAParam.CFD_TW_LOW].default))
        self._mca.filters.cfd.set_time_window_high(int(specs[MCAParam.CFD_TW_HIGH].default))

        # Trapezoid
        self._mca.filters.trapezoid.set_enable(bool(specs[MCAParam.TRAPEZ_ENABLE].default))
        self._mca.filters.trapezoid.set_R(int(specs[MCAParam.TRAPEZ_R].default))
        self._mca.filters.trapezoid.set_M(int(specs[MCAParam.TRAPEZ_M].default))
        self._mca.filters.trapezoid.set_T(int(specs[MCAParam.TRAPEZ_T].default))
        self._mca.filters.trapezoid.set_E(int(specs[MCAParam.TRAPEZ_E].default))
        self._mca.filters.trapezoid.set_FT(int(specs[MCAParam.TRAPEZ_FT].default))

        # Charge comparison (PSD)
        self._mca.filters.charge_comparison.set_enable(bool(specs[MCAParam.CC_ENABLE].default))
        self._mca.filters.charge_comparison.set_time(int(specs[MCAParam.CC_TIME].default))

        # PSD zero-crossing
        self._mca.filters.psd_zc.set_enable(bool(specs[MCAParam.PSD_ZC_ENABLE].default))
        self._mca.filters.psd_zc.set_mode(int(specs[MCAParam.PSD_ZC_MODE].default))
        self._mca.filters.psd_zc.set_time_window_low(int(specs[MCAParam.PSD_ZC_LOW].default))
        self._mca.filters.psd_zc.set_time_window_high(int(specs[MCAParam.PSD_ZC_HIGH].default))

        log.info("MCA ch%d: channel defaults sent to hardware", self._channel)

    def _pileup_window_maximum(self) -> int:
        """The driver's pileup_window_raw_max, or the field bound if unknown.

        HW101 SW103024/SW103025 refuse more than 31 pile-ups (PetaLinux
        03f312d) with ERANGE on the attribute write. Runs during construction,
        so an unreadable contract keeps the field bound instead of raising.
        """
        field_max = int(range_spec(MCA_PARAMETER_SPECS, MCAParam.PILEUP_WINDOW).max_val)
        try:
            limit = self._mca.pileup_limits().window_raw_max
        except ValueError:
            return field_max
        return limit if type(limit) is int and 0 < limit <= field_max else field_max

    def _frame_minimum_ns(self) -> int:
        """The driver's frame floor in ns, or the spec bound if unknown.

        Drivers since PetaLinux a866a13 report frame_samples_min and refuse
        shorter windows with ERANGE; the spec already holds their 16-sample
        floor. Runs during construction, so an unreadable contract keeps
        the spec bound instead of raising.
        """
        spec_min = int(_mca_widget_spec(MCAParam.FRAME_SAMPLES).min_val)
        try:
            floor = self._mca.frame_samples_min()
        except ValueError:
            return spec_min
        return max(2 * floor, spec_min) if type(floor) is int else spec_min

    def _load_hardware_state(self) -> None:
        if self._mca.dc_blocker_supported():
            with QSignalBlocker(self._dc_bypass):
                self._dc_bypass.setChecked(self._mca.get_dc_blocker_bypass())
        self.ui.spinTriggerLevel.setValue(self._mca.get_trigger_level())
        self.ui.sliderTriggerLevel.setValue(self._mca.get_trigger_level())
        self.ui.comboPulsePolarity.setCurrentIndex(self._mca.get_pulse_polarity())
        self.ui.comboBaseline.setCurrentIndex(self._mca.get_baseline_window())
        self.ui.spinPretrigger.setValue(self._mca.get_pretrigger_samples() * 2)
        self.ui.sliderPretrigger.setValue(self._mca.get_pretrigger_samples() * 2)
        frame_minimum = self._frame_minimum_ns()
        self.ui.spinFrameSamples.setMinimum(frame_minimum)
        self.ui.sliderFrameSamples.setMinimum(frame_minimum)
        self.ui.spinFrameSamples.setValue(self._mca.get_frame_samples() * 2)
        self.ui.sliderFrameSamples.setValue(self._mca.get_frame_samples() * 2)
        self.ui.comboBinning.setCurrentIndex(self._mca.get_energy_bin())
        self.ui.spinPileupWindow.setMaximum(self._pileup_window_maximum())
        self.ui.spinPileupWindow.setValue(self._mca.get_pileup_window())
        self.ui.spinTimeLimit.setValue(self._mca.get_time_limit())
        self.ui.comboTriggerSource.setCurrentIndex(self._mca.get_trg_source())
        self.ui.cbExtTrigger.setChecked(self._mca.get_ext_trig_enable())
        self.ui.comboDebug1.setCurrentIndex(
            self.ui.comboDebug1.findData(self._mca.get_mem1_sig_select())
        )
        self.ui.comboDebug2.setCurrentIndex(
            self.ui.comboDebug2.findData(self._mca.get_mem2_sig_select())
        )
        self.ui.spinEdgeDetCoeff.setValue(self._mca.get_edge_det_coeff())

        # CR-RC2 (LP preset is write-only on the device, no readback)
        self.ui.spinCrrc2Cdelay.setValue(self._mca.filters.crrc2.get_Cdelay())
        self.ui.sliderCrrc2Cdelay.setValue(self._mca.filters.crrc2.get_Cdelay())
        if self._mca.filters.crrc2.supports_reciprocal_raw():
            reciprocal = self._mca.filters.crrc2.get_reciprocal_raw()
            self.ui.spinCrrc2Reciprocal.setValue(reciprocal)
            self.ui.sliderCrrc2Reciprocal.setValue(reciprocal)
        self.ui.spinCrrc2Fdelay.setValue(self._mca.filters.crrc2.get_Fdelay() * 2)
        self.ui.sliderCrrc2Fdelay.setValue(self._mca.filters.crrc2.get_Fdelay() * 2)
        self.ui.spinCrrc2Pzc.setValue(self._mca.filters.crrc2.get_pzc_coeff())
        self.ui.sliderCrrc2Pzc.setValue(self._mca.filters.crrc2.get_pzc_coeff())

        # CFD
        self.ui.cbCfdEnable.setChecked(self._mca.filters.cfd.get_enable())
        self.ui.spinCfdFactor.setValue(self._mca.filters.cfd.get_factor())
        self.ui.spinCfdDelay.setValue(self._mca.filters.cfd.get_delay() * 2)
        self.ui.sliderCfdDelay.setValue(self._mca.filters.cfd.get_delay() * 2)
        self.ui.spinCfdTwLow.setValue(self._mca.filters.cfd.get_time_window_low() * 2)
        self.ui.spinCfdTwHigh.setValue(self._mca.filters.cfd.get_time_window_high() * 2)
        self._update_cfd_window_warning()

        # Trapezoid
        self.ui.cbTrapezEnable.setChecked(self._mca.filters.trapezoid.get_enable())
        self.ui.spinTrapR.setValue(self._mca.filters.trapezoid.get_R() * 2)
        self.ui.sliderTrapR.setValue(self._mca.filters.trapezoid.get_R() * 2)
        self.ui.spinTrapM.setValue(self._mca.filters.trapezoid.get_M() * 2)
        self.ui.sliderTrapM.setValue(self._mca.filters.trapezoid.get_M() * 2)
        self.ui.spinTrapT.setValue(self._mca.filters.trapezoid.get_T())
        self.ui.spinTrapE.setValue(self._mca.filters.trapezoid.get_E() * 2)
        self.ui.sliderTrapE.setValue(self._mca.filters.trapezoid.get_E() * 2)
        self.ui.comboTrapFt.setCurrentIndex(self._mca.filters.trapezoid.get_FT())

        # Charge comparison (PSD)
        self.ui.cbCcEnable.setChecked(self._mca.filters.charge_comparison.get_enable())
        self.ui.spinCcTime.setValue(self._mca.filters.charge_comparison.get_time() * 2)

        # PSD zero-crossing
        self.ui.cbPsdZcEnable.setChecked(self._mca.filters.psd_zc.get_enable())
        self.ui.comboPsdZcMode.setCurrentIndex(
            self.ui.comboPsdZcMode.findData(self._mca.filters.psd_zc.get_mode())
        )
        self.ui.spinPsdZcLow.setValue(self._mca.filters.psd_zc.get_time_window_low() * 2)
        self.ui.spinPsdZcHigh.setValue(self._mca.filters.psd_zc.get_time_window_high() * 2)
        self._refresh_guidance()

        log.info("MCA ch%d: hardware state loaded into UI", self._channel)

    # ------------------------------------------------------------------
    # Enable/disable parameter controls during DMA
    # ------------------------------------------------------------------

    def _set_controls_enabled(self, enabled: bool) -> None:
        available = not (
            getattr(self, "_replay_hardware_interlocked", False)
            or getattr(self, "_connection_lost", False)
        )
        enabled = enabled and available and not self._mca.recovery_required() and not (
            self._dma_worker is not None or self._dma_thread is not None
        )
        if not enabled:
            self._cancel_debug_marker_drags()
        # Debug selectors are viewer muxes, writable even while DMA owns MCA.
        # Keep their parent enabled and lock measurement settings individually.
        self.ui.groupMca.setEnabled(available)
        for widget in (
            self.ui.comboPulsePolarity,
            self.ui.comboBaseline,
            self.ui.spinPileupWindow,
            self.ui.comboBinning,
            self.ui.cbExtTrigger,
        ):
            widget.setEnabled(enabled)
        # DMA selection now belongs to Measurement rather than groupMca;
        # preserve its acquisition/replay and coincidence interlocks explicitly.
        self.ui.cbDmaEnable.setEnabled(
            enabled and not _coincidence_role(self) is not CoincidenceRole.NONE
            and not self.measurement_active and self._worker is None
        )
        self.ui.groupSignal.setEnabled(enabled)
        self.ui.tabFilters.setEnabled(enabled)
        self.ui.spinTimeLimit.setEnabled(enabled)
        self.ui.spinRefreshRate.setEnabled(enabled)
        self._debug_threshold_line.setMovable(enabled)
        self._debug_pretrigger_line.setMovable(enabled)
        self._sync_recovery_controls()

    def _sync_recovery_controls(self) -> None:
        required = self._mca.recovery_required()
        button = getattr(self.ui, "btnRecover", None)
        if button is not None:
            button.setVisible(required)
            button.setEnabled(
                required and self._dma_worker is None and self._dma_thread is None
                and not self._replay_hardware_interlocked and not self._connection_lost
            )
        if required:
            self.ui.btnStart.setEnabled(False)

    def _on_acknowledge_recovery(self) -> None:
        if self._replay_hardware_interlocked or self._connection_lost:
            return
        try:
            self._mca.acknowledge_dma_recovery()
        except Exception as exc:
            self.status.setText(f"Recovery blocked: {exc}")
        else:
            self._set_controls_enabled(True)
            self.ui.btnStart.setEnabled(True)
            self.status.setText(
                "Recovery acknowledged; final histogram completion remains unverified"
            )
        self._sync_recovery_controls()

    def _check_stopped_health(self) -> None:
        if self._dma_worker is not None:
            return
        try:
            self._mca.ensure_stopped()
        except Exception as exc:
            self.status.setText(f"Stopped state unverified: {exc}")
        self._sync_recovery_controls()

    def refresh_dma_output_settings(self) -> None:
        """Reflect the application-wide output choice in this channel view."""
        online = MCAController._output_mode() is McaDmaOutputMode.ONLINE
        self.ui.btnDmaFile.setEnabled(
            not getattr(self, "_replay_hardware_interlocked", False)
            and not online
            and self._dma_worker is None
        )
        if hasattr(self.ui.btnDmaFile, "setToolTip"):
            self.ui.btnDmaFile.setToolTip(
                "Online-only mode does not create a measurement file."
                if online
                else (
                    "Optionally choose the next measurement file; "
                    "otherwise a name is generated."
                )
            )
        if online:
            self._dma_filepath = None

    # ------------------------------------------------------------------
    # Debug plot (scope-like, two curves)
    # ------------------------------------------------------------------

    def _setup_debug_plot(self) -> None:
        layout = pg.GraphicsLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        self.ui.plotDebug.setCentralItem(layout)
        self.ui.plotDebug.setBackground(theme.colors().plot_background)

        layout.addLabel("Amplitude", angle=-90)
        self._debug_plot = layout.addPlot(viewBox=ModifierZoomViewBox())
        show_frame_axes(self._debug_plot)
        self._debug_plot.showGrid(x=True, y=True, alpha=0.2)
        self._debug_plot.addLegend(offset=(-10, -10))
        layout.nextRow()
        self._debug_time_axis_label = layout.addLabel("Time [ns]", col=1)

        self._debug1_curve = self._debug_plot.plot(
            pen=pg.mkPen("#00bfff", width=1),
            name="Debug 1",
        )
        self._debug2_curve = self._debug_plot.plot(
            pen=pg.mkPen("#ff8c00", width=1),
            name="Debug 2",
        )
        follow_waveform_drawing(self._debug1_curve)
        follow_waveform_drawing(self._debug2_curve)
        self._debug_cc_guide = pg.PlotDataItem(
            pen=pg.mkPen(theme.colors().plot_ink, width=1.5, style=Qt.PenStyle.DashLine),
            stepMode=WAVEFORM_STEP_MODE,
        )
        self._debug_cc_guide.setZValue(5)
        self._debug_plot.addItem(self._debug_cc_guide, ignoreBounds=True)
        self._debug_cc_guide.hide()
        self._debug_cc_legend_visible = False
        self._debug_cc_user_visible = True
        self._debug_plot.legend.sigSampleClicked.connect(self._on_debug_legend_sample_clicked)
        self._debug_plot.getViewBox().sigYRangeChanged.connect(self._update_cc_integration_guide)
        self._setup_debug_markers()
        self._update_debug_time_axis()

    def _on_debug_legend_sample_clicked(self, item: pg.GraphicsObject) -> None:
        if item is self._debug_cc_guide:
            # pyqtgraph toggles the item before emitting sigSampleClicked.
            # Remember that explicit choice independently of CC availability.
            self._debug_cc_user_visible = self._debug_cc_guide.isVisible()
            self._update_cc_integration_guide()

    def _update_cc_integration_guide(self, *_args: object) -> None:
        """UI-only configured timing guide, not a measured FPGA gate trace.

        Its heights are fractions of the visible Y range, and ignoreBounds
        keeps this schematic from changing waveform auto-range. The short
        window starts at the signal/frame beginning, including pretrigger;
        the pretrigger marker is not its integration origin. The upper
        step is the remainder of the diagnostic window, not a claim that the
        hardware energy estimator integrates that exact interval.
        """
        curve = self._debug_cc_guide
        end = self.ui.spinFrameSamples.value()
        visible = self.ui.cbCcEnable.isChecked() and end > 0
        legend = self._debug_plot.legend
        if visible != self._debug_cc_legend_visible:
            if visible:
                legend.addItem(curve, "CC timing (lower: short; upper: remainder)")
            else:
                legend.removeItem(curve)
            self._debug_cc_legend_visible = visible
        # Availability controls the legend entry; a hidden guide must retain
        # that entry so the user can show it again. Polling, zoom and timing
        # edits must not override the legend's eye/visibility toggle.
        curve.setVisible(visible and self._debug_cc_user_visible)
        if not visible:
            curve.clear()
            return
        split = min(self.ui.spinCcTime.value(), end)
        low, high = self._debug_plot.getViewBox().viewRange()[1]
        span = high - low
        # Negative-going schematic: the short gate drops low, then steps up
        # for the remainder. Heights stay independent of raw pulse amplitude.
        levels = low + np.array([0.96, 0.04, 0.86, 0.96]) * span
        curve.setData(
            np.array([0, 0, split, end], dtype=float) / self._debug_time_scale.ns_per_unit,
            levels,
        )
        curve.setToolTip(
            f"Configured short-window guide: 0–{split} ns (pretrigger included).\n"
            f"Upper step: remaining diagnostic window, {split}–{end} ns.\n"
            "Heights are schematic, not ADC amplitude or a measured FPGA gate.\n"
            "The short window is clipped to the displayed window length."
        )

    def _setup_debug_markers(self) -> None:
        threshold_spec = MCA_PARAMETER_SPECS[MCAParam.TRIGGER_LEVEL]
        assert isinstance(threshold_spec, RangeSpec)
        self._debug_threshold_line = pg.InfiniteLine(
            pos=self.ui.spinTriggerLevel.value(),
            angle=0,
            movable=True,
            pen=pg.mkPen(_THRESHOLD_MARKER_COLOR, width=1.5, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen("#bd8b8b", width=2, style=Qt.PenStyle.DashLine),
            label="Threshold {value:.0f}",
            labelOpts={"color": _THRESHOLD_MARKER_COLOR, "position": 0.98},
        )
        self._debug_threshold_line.setBounds(
            (int(threshold_spec.min_val), int(threshold_spec.max_val))
        )
        self._debug_threshold_line.setZValue(10)
        self._debug_threshold_line.setToolTip("Drag to set the MCA trigger threshold")
        self._debug_plot.addItem(self._debug_threshold_line)

        self._debug_pretrigger_line = pg.InfiniteLine(
            pos=0,
            angle=90,
            movable=True,
            pen=pg.mkPen(_PRETRIGGER_MARKER_COLOR, width=1.5, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen("#7ea28a", width=2, style=Qt.PenStyle.DashLine),
            label="Pretrigger offset",
            labelOpts={"color": _PRETRIGGER_MARKER_COLOR, "position": 0.98},
        )
        self._debug_pretrigger_line.setZValue(10)
        self._debug_pretrigger_line.setToolTip("Drag to shift the MCA debug window offset")
        self._debug_plot.addItem(self._debug_pretrigger_line)

        self.ui.labelTriggerLevel.setStyleSheet(f"color: {_THRESHOLD_MARKER_COLOR};")
        self.ui.labelPretrigger.setText("Pretrigger offset:")
        self.ui.labelPretrigger.setStyleSheet(f"color: {_PRETRIGGER_MARKER_COLOR};")

    def _sync_debug_pretrigger_line(self) -> None:
        scale = self._debug_time_scale.ns_per_unit
        spin = self.ui.spinPretrigger
        line = self._debug_pretrigger_line
        line.blockSignals(True)
        try:
            line.setBounds((spin.minimum() / scale, spin.maximum() / scale))
            line.setValue(spin.value() / scale)
        finally:
            line.blockSignals(False)
        line.label.setFormat(f"Pretrigger offset {spin.value()} ns")
        self._update_cc_integration_guide()

    def _on_debug_threshold_line_changed(self) -> None:
        line = self._debug_threshold_line
        spin = self.ui.spinTriggerLevel
        if line.moving and self._threshold_drag_start is None:
            self._threshold_drag_start = spin.value()
        value = max(spin.minimum(), min(spin.maximum(), round(line.value())))
        spin.setValue(value)
        if line.value() != value:
            line.blockSignals(True)
            try:
                line.setValue(value)
            finally:
                line.blockSignals(False)

    def _on_debug_threshold_line_finished(self) -> None:
        original = self._threshold_drag_start
        self._threshold_drag_start = None
        if original is None:
            return
        value = self.ui.spinTriggerLevel.value()
        if not self._debug_threshold_line.movable or value == original:
            self.ui.spinTriggerLevel.setValue(original)
            return
        try:
            self._apply_hardware_setting(lambda: self._mca.set_trigger_level(value))
        except Exception as exc:
            log.exception("MCA ch%d: threshold marker update failed", self._channel)
            try:
                actual = self._mca.get_trigger_level()
                detail = ""
            except Exception:
                log.exception("MCA ch%d: threshold marker readback failed", self._channel)
                actual = original
                detail = "; hardware state unknown—reconnect"
            self.ui.spinTriggerLevel.setValue(actual)
            self.status.setText(f"Threshold update failed: {exc}{detail}")

    def _on_debug_pretrigger_line_changed(self) -> None:
        line = self._debug_pretrigger_line
        spin = self.ui.spinPretrigger
        if line.moving and self._pretrigger_line_drag is None:
            traces: list[tuple[np.ndarray, np.ndarray] | None] = []
            for curve in (self._debug1_curve, self._debug2_curve):
                x, y = curve.getData()
                traces.append(
                    (np.array(x, copy=True), np.array(y, copy=True))
                    if x is not None and y is not None else None
                )
            self._pretrigger_line_drag = _DebugOffsetDragState(
                traces=tuple(traces), offset_ns=spin.value()
            )
        target_ns = line.value() * self._debug_time_scale.ns_per_unit
        MCAController._snap_integer_control(spin, target_ns)
        self._sync_debug_pretrigger_line()
        state = self._pretrigger_line_drag
        if state is not None:
            # A larger pretrigger offset is previewed as a later trigger in
            # the window. This is a UI-only estimate until the next readback.
            shift = (spin.value() - state.offset_ns) / self._debug_time_scale.ns_per_unit
            for curve, trace in zip((self._debug1_curve, self._debug2_curve), state.traces):
                if trace is not None:
                    curve.setData(trace[0] + shift, trace[1])

    def _restore_debug_offset_traces(self, state: _DebugOffsetDragState) -> None:
        for curve, trace in zip((self._debug1_curve, self._debug2_curve), state.traces):
            if trace is not None:
                curve.setData(*trace)

    def _on_debug_pretrigger_line_finished(self) -> None:
        state = self._pretrigger_line_drag
        if state is None:
            return
        self._pretrigger_line_drag = None
        value = self.ui.spinPretrigger.value()
        if not self._debug_pretrigger_line.movable or value == state.offset_ns:
            self.ui.spinPretrigger.setValue(state.offset_ns)
            self._restore_debug_offset_traces(state)
            return
        try:
            # ABI2 accepts native samples on this field's four-sample grid.
            # The marker uses ns; reconfiguration writes while stopped.
            self._apply_hardware_setting(lambda: self._mca.set_pretrigger_samples(value // 2))
        except Exception as exc:
            log.exception("MCA ch%d: window-offset marker update failed", self._channel)
            try:
                actual = self._mca.get_pretrigger_samples() * 2
                detail = ""
            except Exception:
                log.exception("MCA ch%d: window-offset marker readback failed", self._channel)
                actual = state.offset_ns
                detail = "; hardware state unknown—reconnect"
            self.ui.spinPretrigger.setValue(actual)
            self.status.setText(f"Window offset update failed: {exc}{detail}")
        finally:
            self._restore_debug_offset_traces(state)

    def _cancel_debug_marker_drags(self) -> None:
        if self._threshold_drag_start is not None:
            self.ui.spinTriggerLevel.setValue(self._threshold_drag_start)
            self._threshold_drag_start = None
        state = self._pretrigger_line_drag
        if state is not None:
            self._pretrigger_line_drag = None
            self.ui.spinPretrigger.setValue(state.offset_ns)
            self._restore_debug_offset_traces(state)

    def _on_debug_frame_length_changed(self, frame_ns: int) -> None:
        self._cancel_debug_marker_drags()
        self._update_debug_time_axis(frame_ns)

    def _update_debug_time_axis(self, frame_ns: int | None = None) -> None:
        if frame_ns is None:
            frame_ns = self.ui.spinFrameSamples.value()
        self._debug_axis_frame_ns = frame_ns
        displayed_samples = frame_ns // _DEBUG_SAMPLE_PERIOD_NS
        duration_ns = displayed_samples * _DEBUG_SAMPLE_PERIOD_NS
        self._debug_time_scale = time_axis_scale(duration_ns)
        self._sync_debug_pretrigger_line()
        self._debug_time_axis_label.setText(
            f"Time [{self._debug_time_scale.unit}]  "
            f"({_DEBUG_SAMPLE_PERIOD_NS} ns/debug sample)"
        )
        if self._pretrigger_line_drag is None:
            for curve in (self._debug1_curve, self._debug2_curve):
                _, plotted_samples = curve.getData()
                if plotted_samples is None or len(plotted_samples) == 0:
                    continue
                plotted_samples = plotted_samples[:displayed_samples]
                plotted_time = (
                    np.arange(len(plotted_samples))
                    * _DEBUG_SAMPLE_PERIOD_NS
                    / self._debug_time_scale.ns_per_unit
                )
                curve.setData(plotted_time, plotted_samples)
        tip = (
            "Sets the diagnostic waveform capture-window length. "
            f"Debug sample period: {_DEBUG_SAMPLE_PERIOD_NS} ns "
            f"(125 MHz datapath). The current frame displays up to "
            f"{displayed_samples} debug samples ({format_duration_ns(duration_ns)})."
        )
        self.ui.spinFrameSamples.setToolTip(tip)

    # ------------------------------------------------------------------
    # Histogram plot (channels vs counts, with ROI)
    # ------------------------------------------------------------------

    def _setup_histogram_plot(self) -> None:
        layout = pg.GraphicsLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        self.ui.plotHistogram.setCentralItem(layout)
        self.ui.plotHistogram.setBackground(theme.colors().plot_background)
        self.ui.plotHistogram.setToolTip(
            "Hover here and press L to toggle logarithmic Y scale. "
            "Shift+wheel zooms X; Ctrl+wheel zooms Y."
        )

        self._histogram_y_label = layout.addLabel("Counts", angle=-90)
        self._energy_axis = CalibratedEnergyAxis("top")
        self._hist_plot = layout.addPlot(
            viewBox=ModifierZoomViewBox(),
            axisItems={"top": self._energy_axis},
        )
        show_frame_axes(self._hist_plot, "right")
        self._hist_plot.showAxis("top")  # Energy axis: values only when calibrated.
        self._hist_plot.showGrid(x=True, y=True, alpha=0.2)
        layout.nextRow()
        layout.addLabel("Channel", col=1)

        # Draws a min/max envelope per pixel column when zoomed out.
        self._hist_curve = StepHistogramCurve(pen=pg.mkPen("#1f77b4", width=1))
        self._hist_plot.addItem(self._hist_curve)

        self._roi = DoubleClickableLinearRegionItem(
            values=[100, 200], movable=True, **theme.region_style()
        )
        self._roi_dragging = False
        self._roi.setZValue(10)
        self._roi.setToolTip(
            "Drag to select MCA bins. Double-click to plot integrated counts over time."
        )
        self._hist_plot.addItem(self._roi)
        self._roi.setVisible(False)
        # This pyqtgraph version exposes no sigRegionChangeStarted. The first
        # sigRegionChanged event marks an active drag; unlike the old direct
        # connection, this handler only flips a flag and performs no ROI
        # calculations. sigRegionChangeFinished performs the one update.
        self._roi.sigRegionChanged.connect(self._on_roi_region_changed)
        self._roi.sigRegionChangeFinished.connect(self._on_roi_change_finished)
        self._roi.double_clicked.connect(self._open_roi_history)

    def _on_roi_region_changed(self) -> None:
        # Histogram readbacks can continue at up to 60 Hz while the mouse is
        # moving. _update_histogram() consults this flag so none of those
        # readbacks trigger ROI calculations during the drag either.
        self._roi_dragging = True
        if signal := getattr(self, "roi_preview_changed", None):
            signal.emit()

    def _on_roi_change_finished(self) -> None:
        self._roi_dragging = False
        self._update_roi_stats()
        MCAController._restart_roi_history_trace(self)
        if signal := getattr(self, "roi_changed", None):
            signal.emit()

    def set_roi_visible(self, visible: bool) -> None:
        """Show/hide the ROI selection tool and its stats panel."""
        self._roi.setVisible(visible)
        self.ui.roiStatsPanel.setVisible(visible)
        if not visible:
            self._roi_dragging = False
        if visible:
            self._update_roi_stats()
        self.roi_changed.emit()

    def _roi_bounds(self, n_bins: int) -> tuple[int, int]:
        left, right = self._roi.getRegion()
        low_bin, high_bin = sorted(
            (
                int(np.clip(round(left), 0, n_bins - 1)),
                int(np.clip(round(right), 0, n_bins - 1)),
            )
        )
        return low_bin, high_bin

    def _open_roi_history(self) -> None:
        dialog = self._roi_history_dialog
        if dialog is None:
            dialog = McaRoiHistoryDialog(self._channel, self)
            dialog.destroyed.connect(self._on_roi_history_destroyed)
            self._roi_history_dialog = dialog
        self._restart_roi_history_trace(reset=False)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_roi_history_destroyed(self, _object: object | None = None) -> None:
        self._roi_history_dialog = None

    def _append_roi_history_sample(self, histogram: np.ndarray) -> None:
        dialog = getattr(self, "_roi_history_dialog", None)
        if dialog is None or self._roi_dragging or len(histogram) == 0:
            return
        dialog.set_differential(self._differential_histogram_enabled)
        low_bin, high_bin = self._roi_bounds(len(histogram))
        dialog.set_region(low_bin, high_bin)
        integrated = int(
            np.sum(histogram[low_bin : high_bin + 1], dtype=np.uint64)
        )
        dialog.append_sample(self._last_elapsed_s, integrated)

    def _restart_roi_history_trace(self, *, reset: bool = True) -> None:
        dialog = getattr(self, "_roi_history_dialog", None)
        if dialog is None:
            return
        dialog.set_differential(self._differential_histogram_enabled)
        histogram = self._display_histogram
        if histogram is None and not self._differential_histogram_enabled:
            histogram = self._last_histogram
        n_bins = len(histogram) if histogram is not None and len(histogram) > 0 else 16_384
        low_bin, high_bin = self._roi_bounds(n_bins)
        dialog.set_region(low_bin, high_bin)
        if reset:
            dialog.clear_history()
        if histogram is not None and len(histogram) > 0:
            self._append_roi_history_sample(histogram)

    def _clear_roi_history(self) -> None:
        dialog = getattr(self, "_roi_history_dialog", None)
        if dialog is not None:
            dialog.clear_history()

    def timing_signature(self) -> tuple[float, ...]:
        """GUI settings for comparing two STARTs. No hardware reads during capture."""
        ui = self.ui
        return (
            ui.comboPulsePolarity.currentIndex(), ui.comboBaseline.currentIndex(),
            ui.comboTriggerSource.currentIndex(), ui.spinTriggerLevel.value(),
            ui.spinFrameSamples.value(), ui.spinPretrigger.value(), ui.spinPileupWindow.value(),
            ui.spinCrrc2Cdelay.value(), ui.spinCrrc2Fdelay.value(), ui.spinCrrc2Pzc.value(),
            ui.cbCfdEnable.isChecked(), ui.spinCfdFactor.value(), ui.spinCfdDelay.value(),
            ui.spinCfdTwLow.value(), ui.spinCfdTwHigh.value(), ui.cbPsdZcEnable.isChecked(),
        )

    def coincidence_roi(self) -> tuple[int, int] | None:
        """Return MCA histogram bins selected by the visible ROI, inclusive."""
        if not self._roi.isVisible():
            return None
        return self._roi_bounds(16_384)

    @property
    def coincidence_energy_bin(self) -> int:
        return self.ui.comboBinning.currentIndex()

    @property
    def coincidence_busy(self) -> bool:
        return self._dma_worker is not None or self._worker is not None

    @property
    def coincidence_active(self) -> bool:
        return _coincidence_role(self) is not CoincidenceRole.NONE

    @property
    def coincidence_run_summary(self) -> McaRunSummary | None:
        return self._dma_summary

    def start_coincidence_capture(
        self,
        event_buffer: McaEventBuffer,
        filepath: Path | None,
        metadata: dict[str, object],
    ) -> None:
        """Start this channel as one half of a coordinated IIO run."""
        if self._replay_hardware_interlocked:
            raise RuntimeError("exit session replay before starting coincidence")
        if self.coincidence_busy or _coincidence_role(self) is not CoincidenceRole.NONE:
            raise RuntimeError(f"MCA ch{self._channel} is already in use")
        if self._mca_dma is None:
            raise RuntimeError("coincidence requires IIO MCA list-mode DMA")
        if (series := owner_series(self)) is not None:
            series.cancel()  # The coincidence coordinator now owns this channel.
        event_buffer.clear()
        self._event_buffer.subscribe(event_buffer)
        self._coincidence_buffer = event_buffer
        self._coincidence_metadata = metadata
        self._coincidence_role = CoincidenceRole.ACTIVE
        self._dma_filepath = filepath
        self.ui.cbDmaEnable.setChecked(True)
        self.ui.cbDmaEnable.setEnabled(False)
        self.ui.btnStart.setEnabled(False)
        self.ui.btnDmaFile.setEnabled(False)
        try:
            self._start_with_dma()
        except Exception:
            if self._dma_thread is not None and self._dma_thread.isRunning():
                # A late setup error must leave ownership intact so the
                # paired-session coordinator can stop and drain this reader.
                raise
            self._event_buffer.unsubscribe(event_buffer)
            self._coincidence_buffer = None
            self._coincidence_metadata = None
            self._coincidence_role = CoincidenceRole.NONE
            self._set_controls_enabled(True)
            self.ui.cbDmaEnable.setEnabled(True)
            self.ui.btnStart.setEnabled(True)
            self.refresh_dma_output_settings()
            raise

    def stop_coincidence_capture(self) -> None:
        if _coincidence_role(self) is CoincidenceRole.NONE:
            return
        self._coincidence_role = CoincidenceRole.STOPPING
        self._on_stop()
        if self._dma_worker is None:
            self._end_coincidence_capture()
        else:
            # The worker still owns list_buffer_active while its tail drains.
            # Keep MCA configuration disabled until QThread.finished arrives.
            self._set_controls_enabled(False)
            self.ui.btnStart.setEnabled(False)
            self.ui.cbDmaEnable.setEnabled(False)
            self.ui.btnDmaFile.setEnabled(False)

    def _end_coincidence_capture(self) -> None:
        if _coincidence_role(self) is CoincidenceRole.NONE:
            return
        if self._coincidence_buffer is not None:
            self._event_buffer.unsubscribe(self._coincidence_buffer)
        self._coincidence_buffer = None
        self._coincidence_metadata = None
        self._coincidence_role = CoincidenceRole.NONE
        enabled = not (
            getattr(self, "_replay_hardware_interlocked", False)
            or getattr(self, "_connection_lost", False)
        )
        self._set_controls_enabled(enabled)
        self.ui.btnStart.setEnabled(enabled)
        self.ui.cbDmaEnable.setEnabled(enabled)
        self.refresh_dma_output_settings()
        self.coincidence_finished.emit(self._channel)

    def set_log_y(self, enabled: bool) -> None:
        """Toggle logarithmic Y-axis on the histogram plot."""
        self._hist_plot.setLogMode(y=enabled)

    def histogram_under_mouse(self) -> bool:
        """Return whether this visible histogram currently contains the pointer."""
        return self.isVisible() and self.ui.plotHistogram.underMouse()

    def reset_zoom(self) -> None:
        """Auto-range the debug and histogram plots."""
        self._debug_plot.autoRange()
        self._hist_plot.autoRange()

    def hardware_configuration_settings(self) -> dict[str, int]:
        """Record the fixed, write-only 70 MHz response for saved configuration."""
        return {"low_pass_preset": MCA_FIXED_LOW_PASS_PRESET}

    def configuration_settings(self) -> dict[str, object]:
        """Return controls that affect only GUI polling and presentation."""
        settings: dict[str, object] = {
            "refresh_rate_hz": self.ui.spinRefreshRate.value(),
            "roi": [float(value) for value in self._roi.getRegion()],
            "dma_enabled": self.ui.cbDmaEnable.isChecked(),
            "series_runs": self._series.runs(),
        }
        if self._energy_calibration is not None:
            settings["energy_calibration"] = self._energy_calibration.to_dict()
        return settings

    def apply_configuration_settings(self, settings: object) -> None:
        if not isinstance(settings, dict):
            return
        if "refresh_rate_hz" in settings:
            self.ui.spinRefreshRate.setValue(int(settings["refresh_rate_hz"]))
        if "dma_enabled" in settings:
            self.ui.cbDmaEnable.setChecked(bool(settings["dma_enabled"]))
        if "series_runs" in settings:
            self._series.set_runs(int(settings["series_runs"]))
        roi = settings.get("roi")
        if isinstance(roi, list) and len(roi) == 2:
            self._roi.setRegion((float(roi[0]), float(roi[1])))
            self.roi_changed.emit()
        if "energy_calibration" in settings:
            raw_calibration = settings.get("energy_calibration")
            if raw_calibration is None:
                self.clear_energy_calibration()
            else:
                try:
                    self.apply_energy_calibration(EnergyCalibration.from_dict(raw_calibration))
                except ValueError:
                    log.warning(
                        "MCA ch%d: ignored invalid saved energy calibration",
                        self._channel,
                        exc_info=True,
                    )

    @property
    def energy_calibration(self) -> EnergyCalibration | None:
        return self._energy_calibration

    def energy_calibration_fingerprint(self) -> dict[str, FingerprintValue]:
        """Describe settings that can change histogram energy-channel scaling."""
        return {
            "parameter_abi_version": 2,
            "parameter_units": "adc_samples",
            "binning": self.ui.comboBinning.currentIndex(),
            "pulse_polarity": self.ui.comboPulsePolarity.currentIndex(),
            "low_pass_preset": MCA_FIXED_LOW_PASS_PRESET,
            "trapezoid_enabled": self.ui.cbTrapezEnable.isChecked(),
            "trapezoid_r_samples": self.ui.spinTrapR.value() // 2,
            "trapezoid_m_samples": self.ui.spinTrapM.value() // 2,
            "trapezoid_beta_raw": float(self.ui.spinTrapT.value()),
            "trapezoid_start_offset_samples": self.ui.spinTrapE.value() // 2,
            "trapezoid_ft": self.ui.comboTrapFt.currentIndex(),
        }

    def spectrum_snapshot(self) -> SpectrumSnapshot:
        """Return an immutable copy of the latest accumulated MCA histogram."""
        if self._last_histogram is None or len(self._last_histogram) == 0:
            raise RuntimeError(f"MCA {self.channel_label} has no spectrum to copy")
        created = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        dead_time_s = (
            max(float(self._latest_readback.pulse_deadtime_ms), 0.0) / 1000.0
            if self._latest_readback is not None
            else None
        )
        live_time_s = (
            max(float(self._last_elapsed_s) - dead_time_s, 0.0)
            if dead_time_s is not None
            else None
        )
        instrument, detector = self._n42_export_identity()
        return SpectrumSnapshot.create(
            channel=self._channel,
            counts=self._last_histogram,
            label=f"MCA {self.channel_label} — {created}",
            elapsed_s=self._last_elapsed_s,
            live=self._worker is not None or self._dma_worker is not None,
            fingerprint=self.energy_calibration_fingerprint(),
            live_time_s=live_time_s,
            n42_instrument=instrument,
            n42_detector=detector,
        )

    def _n42_export_identity(self) -> tuple[dict[str, object], dict[str, object]]:
        """Return known instrument identity without guessing detector construction."""
        instrument: dict[str, object] = {
            "manufacturer": "Eastern Wall Technologies",
            "model": "Nuclear Lab Digitizer",
            "identifier": self.channel_label,
            "description": "Nuclear Lab Digitizer MCA",
            "class": "Other",
        }
        detector: dict[str, object] = {
            "name": self.channel_label,
            "category": "Other",
            "kind": "Other",
            "description": "Detector material and geometry not specified",
        }
        if self._measurement_configuration is None:
            return instrument, detector
        configuration = self._measurement_configuration()
        connection = configuration.get("connection")
        if not isinstance(connection, dict):
            return instrument, detector
        board_match = re.match(r"D(?P<board>\d+):", self.channel_label)
        digitizers = connection.get("digitizers")
        if board_match is None or not isinstance(digitizers, list):
            return instrument, detector
        board_index = int(board_match.group("board")) - 1
        if not 0 <= board_index < len(digitizers):
            return instrument, detector
        endpoint = digitizers[board_index]
        if not isinstance(endpoint, dict):
            return instrument, detector
        host = endpoint.get("ip")
        port = endpoint.get("port")
        if isinstance(host, str) and host:
            identifier = f"{self.channel_label}@{host}"
            if isinstance(port, int):
                identifier += f":{port}"
            instrument["identifier"] = identifier
        return instrument, detector

    def dose_calibration_snapshot(self) -> McaDoseCalibrationSnapshot | None:
        """Copy the latest MCA values needed by the dose calibration logger."""
        readback = self._latest_readback
        if readback is None or len(readback.histogram) == 0:
            return None
        read_at = getattr(readback, "histogram_read_at_ns", None)
        epoch = getattr(self, "_dose_epoch_ns", 0)
        if read_at is not None and read_at < epoch:
            return None
        histogram = np.asarray(readback.histogram, dtype=np.uint64).copy()
        roi = self._roi_bounds(len(histogram)) if self._roi.isVisible() else None
        return McaDoseCalibrationSnapshot(
            histogram=histogram,
            count_rate_raw=int(readback.count_rate),
            pulse_deadtime_ms=float(readback.pulse_deadtime_ms),
            acquisition_elapsed_s=float(readback.elapsed_time) / 10.0,
            read_at_ns=read_at,
            epoch=epoch,
            roi=roi,
        )

    def apply_energy_calibration(self, calibration: EnergyCalibration) -> None:
        self._energy_calibration = calibration
        self._refresh_energy_axis()
        self.energy_calibration_changed.emit(self._channel, calibration)
        log.info(
            "MCA ch%d: applied %s energy calibration, RMS residual %.4g %s",
            self._channel,
            calibration.model,
            calibration.rms_residual_kev,
            calibration.energy_unit,
        )

    def _check_gate_transfer_idle(self) -> None:
        if (self._connection_lost or self._replay_hardware_interlocked
                or self._session_replay_active or self._worker is not None
                or self._dma_worker is not None or self._worker_thread is not None
                or self._dma_thread is not None
                or _coincidence_role(self) is not CoincidenceRole.NONE
                or self.measurement_active):
            raise RuntimeError("Target MCA is busy, disconnected, or replay-interlocked")

    def gate_transfer_current(self) -> McaGateTiming:
        self._check_gate_transfer_idle()
        return self._mca.gate_timing()

    def apply_gate_timing(self, timing: McaGateTiming) -> None:
        """Explicit idle-only transfer; suppress widget-triggered duplicate writes."""
        self._check_gate_transfer_idle()
        try:
            self._mca.apply_gate_timing(timing)
        except Exception:
            try:
                self._refresh_gate_timing()
            except Exception:
                log.exception("MCA gate-transfer panel refresh failed")
            raise
        try:
            self._refresh_gate_timing()
        except Exception as exc:
            raise RuntimeError(
                "MCA timings written, but panel refresh failed; inspect settings"
            ) from exc
        log.info("MCA %s: applied candidate waveform timings %s", self.channel_label, timing)

    def _refresh_gate_timing(self) -> None:
        current = self._mca.gate_timing()
        widgets = (self.ui.spinPretrigger, self.ui.sliderPretrigger,
                   self.ui.spinFrameSamples, self.ui.sliderFrameSamples,
                   self.ui.spinCcTime, self.ui.cbCcEnable)
        with ExitStack() as stack:
            for widget in widgets:
                stack.enter_context(QSignalBlocker(widget))
            self.ui.spinPretrigger.setValue(current.pretrigger_ns)
            self.ui.sliderPretrigger.setValue(current.pretrigger_ns)
            self.ui.spinFrameSamples.setValue(current.frame_ns)
            self.ui.sliderFrameSamples.setValue(current.frame_ns)
            self.ui.spinCcTime.setValue(current.cc_time_ns)
            self.ui.cbCcEnable.setChecked(current.cc_enabled)
        self._update_debug_time_axis()

    def clear_energy_calibration(self) -> None:
        self._energy_calibration = None
        self._refresh_energy_axis()
        self.energy_calibration_changed.emit(self._channel, None)
        log.info("MCA ch%d: cleared energy calibration", self._channel)

    def energy_calibration_is_stale(self) -> bool:
        calibration = self._energy_calibration
        return bool(
            calibration is not None
            and not calibration.settings_compatible(
                self.energy_calibration_fingerprint(),
                allow_binning_rescale=True,
            )
        )

    def _calibrated_energy(self, channel: float | np.ndarray) -> float | np.ndarray:
        calibration = self._energy_calibration
        if calibration is None:
            raise RuntimeError("no MCA energy calibration is applied")
        return calibration.energy_at_binning(
            channel,
            self.ui.comboBinning.currentIndex(),
        )

    def _refresh_energy_axis(self, *_args: object) -> None:
        self._energy_axis.set_calibration(
            self._energy_calibration,
            binning_index=self.ui.comboBinning.currentIndex(),
            stale=self.energy_calibration_is_stale(),
        )
        if self._roi.isVisible() and not self._roi_dragging:
            self._update_roi_stats()

    # ------------------------------------------------------------------
    # ROI statistics (gross counts, peak centroid/FWHM estimate — no curve fit)
    # ------------------------------------------------------------------

    def _update_roi_stats(self) -> None:
        if not self._roi.isVisible():
            return
        if self._display_histogram is None or len(self._display_histogram) == 0:
            self.ui.lblRoiStats.setText("No histogram data yet.")
            return

        histogram = self._display_histogram
        n_bins = len(histogram)

        left, right = self._roi.getRegion()
        low_bin = int(np.clip(round(left), 0, n_bins - 1))
        high_bin = int(np.clip(round(right), 0, n_bins - 1))
        if high_bin < low_bin:
            low_bin, high_bin = high_bin, low_bin
        width = high_bin - low_bin + 1

        window = histogram[low_bin : high_bin + 1].astype(np.float64)
        bins = np.arange(low_bin, high_bin + 1, dtype=np.float64)

        gross_counts = float(window.sum())
        gross_unc = np.sqrt(gross_counts) if gross_counts > 0 else 0.0
        rel_unc_pct = (gross_unc / gross_counts * 100.0) if gross_counts > 0 else float("nan")

        differential = self._differential_histogram_enabled
        elapsed_s = self._display_interval_s if differential else self._last_elapsed_s
        if elapsed_s > 0:
            cps_line = f"  CPS:                {gross_counts / elapsed_s:.2f}"
        else:
            cps_line = "  CPS:                N/A (no live time)"

        if gross_counts > 0:
            max_idx_local = int(np.argmax(window))
            max_bin_pos = low_bin + max_idx_local
            max_bin_counts = window[max_idx_local]

            centroid = float((bins * window).sum() / gross_counts)
            variance = float((window * (bins - centroid) ** 2).sum() / gross_counts)
            sigma = np.sqrt(variance) if variance > 0 else 0.0
            fwhm = 2.3548 * sigma
            resolution_pct = (fwhm / centroid * 100.0) if centroid > 0 else float("nan")

            calibration = self._energy_calibration
            if calibration is not None:
                centroid_energy = float(self._calibrated_energy(centroid))
                fwhm_energy = abs(
                    float(self._calibrated_energy(centroid + fwhm / 2.0))
                    - float(self._calibrated_energy(centroid - fwhm / 2.0))
                )
                unit = calibration.energy_unit
                centroid_caption = (
                    "Centroid light:     " if unit == "keVee" else "Centroid energy:    "
                )
                calibrated_peak = (
                    f"\n  {centroid_caption}{centroid_energy:.3f} {unit}"
                    f"\n  Approx. FWHM:       {fwhm_energy:.3f} {unit}"
                )
            else:
                calibrated_peak = ""

            peak_lines = (
                f"  Max bin position:   {max_bin_pos}\n"
                f"  Max bin counts:     {max_bin_counts:.0f}\n"
                f"  Centroid:           {centroid:.2f}\n"
                f"  Weighted sigma:     {sigma:.2f}\n"
                f"  Approx. FWHM:       {fwhm:.2f}\n"
                f"  Approx. resolution: {resolution_pct:.2f} %"
                f"{calibrated_peak}"
            )
        else:
            peak_lines = "  No counts in ROI"

        calibration = self._energy_calibration
        range_caption = (
            "Light-output range: "
            if calibration is not None and calibration.energy_unit == "keVee"
            else "Energy range:       "
        )
        calibrated_range = (
            f"\n  {range_caption}{float(self._calibrated_energy(low_bin)):.3f}-"
            f"{float(self._calibrated_energy(high_bin)):.3f} {calibration.energy_unit}"
            if calibration is not None
            else ""
        )
        text = (
            f"ROI\n"
            f"  Left marker:        {low_bin}\n"
            f"  Right marker:       {high_bin}\n"
            f"  Width [bins]:       {width}\n"
            f"  Channel range:      {low_bin}-{high_bin}"
            f"{calibrated_range}\n"
            f"\n"
            f"Counts\n"
            f"  Gross counts:       {gross_counts:.0f}\n"
            f"  Gross uncertainty:  {gross_unc:.2f}\n"
            f"  Relative unc.:      {rel_unc_pct:.2f} %\n"
            f"{cps_line}\n"
            f"\n"
            f"Peak\n"
            f"{peak_lines}"
        )
        self.ui.lblRoiStats.setText(text)

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------

    def _on_pulse_polarity_changed(self, index: int) -> None:
        log.debug("MCA ch%d: polarity=%d", self._channel, index)
        self._commit_hardware_setting(lambda: self._mca.set_pulse_polarity(index))

    def _commit_hardware_setting(self, write: Callable[[], None]) -> None:
        """Surface rejected GUI edits without leaking exceptions out of Qt slots."""
        try:
            self._apply_hardware_setting(write)
        except Exception as exc:
            log.warning("MCA setting rejected: %s", exc)
            # Hydrate only after blocking signals, so rejected controls cannot
            # recursively write other settings during readback restoration.
            try:
                with ExitStack() as stack:
                    for widget in self.findChildren(QWidget):
                        stack.enter_context(QSignalBlocker(widget))
                    self._load_hardware_state()
            except Exception:
                log.warning("MCA readback after rejection failed", exc_info=True)
            self.status.setText(f"Setting not applied: {exc}. Inspect the current configuration.")

    def _on_debug_source_changed(self, bank: int, index: int) -> None:
        """Route a diagnostic bank without changing measurement lifetime."""
        if self._replay_hardware_interlocked or self._connection_lost:
            return
        combo = self.ui.comboDebug1 if bank == 1 else self.ui.comboDebug2
        source = combo.itemData(index)
        if source is None:
            return
        set_source = self._mca.set_mem1_sig_select if bank == 1 else self._mca.set_mem2_sig_select
        get_source = self._mca.get_mem1_sig_select if bank == 1 else self._mca.get_mem2_sig_select
        # PetaLinux 167e90f, vdpp-pulse-processor.c pp_field_store(): the
        # debug muxes bypass the acquisition/DMA busy check and invalidate only
        # the debug snapshot. Never use stop/write/restart for these selectors.
        try:
            set_source(int(source))
        except Exception as exc:
            log.exception("MCA ch%d: debug %d source update failed", self._channel, bank)
            detail = ""
            try:
                actual = get_source()
            except Exception:
                log.exception("MCA ch%d: debug %d source readback failed", self._channel, bank)
                detail = "; hardware state unknown; reconnect"
            else:
                with QSignalBlocker(combo):
                    combo.setCurrentIndex(combo.findData(actual))
            self.status.setText(f"Debug {bank} source update failed: {exc}{detail}")

    def _apply_hardware_setting(self, write: Callable[[], None]) -> None:
        """Apply a measurement edit, retaining replay/DMA interlocks.

        Non-DMA acquisition uses serialized stop/configure/start, including
        ABI2. Debug selectors use a separate live path without restarting
        accumulation. Failed writes stay stopped and are surfaced by the
        Qt commit hook.
        """
        if getattr(self, "_connection_lost", False):
            log.warning(
                "MCA ch%d: ignored configuration write after connection loss", self._channel
            )
            return
        if getattr(self, "_replay_hardware_interlocked", False):
            log.warning("MCA ch%d: ignored configuration write during replay", self._channel)
            return
        if self._dma_worker is not None or getattr(self, "_dma_thread", None) is not None:
            log.warning(
                "MCA ch%d: ignored configuration write while DMA is active",
                self._channel,
            )
            return
        if self._worker is None:
            write()
            return

        log.debug("MCA ch%d: pausing acquisition for live reconfiguration", self._channel)
        try:
            restarted = self._mca.reconfigure_while_running(write)
        except Exception:
            # Both widget and marker edits must leave a retryable UI if
            # the write fails before the poller first sees running=True.
            try:
                if not self._mca.get_global_enable():
                    self._on_stop()
            except Exception:
                log.warning("MCA state after rejected edit is unknown", exc_info=True)
            raise
        if restarted:
            self._dose_epoch_ns = time.monotonic_ns()
            # A fresh enable starts a new accumulation. Do not present the
            # previous run's spectrum/elapsed time as belonging to it while
            # the polling worker waits for its next readback.
            self._last_histogram = None
            self._display_histogram = None
            self._latest_readback = None
            MCAController._reset_histogram_difference_reference(self)
            MCAController._clear_roi_history(self)
            self._last_elapsed_s = 0.0
            self._hist_curve.setData([], [])

    @Slot(object)
    def set_auto_setup_profile(self, profile: PulseProfile | None) -> None:
        """Receive a survey from the matching Scope without changing any controls."""
        self._pulse_profile = (
            None if self._session_replay_active or self._replay_hardware_interlocked else profile
        )
        self._refresh_guidance()

    def _refresh_guidance(self) -> None:
        profile = self._pulse_profile
        if profile is None:
            self.guidance_label.clear()
            self.guidance_label.hide()
            return
        ui = self.ui
        advice = mca_guidance(
            profile, positive=ui.comboPulsePolarity.currentIndex() == 1,
            trigger_source=ui.comboTriggerSource.currentIndex(),
            f_delay_ns=ui.spinCrrc2Fdelay.value(), pzc=ui.spinCrrc2Pzc.value(),
            cfd_enabled=ui.cbCfdEnable.isChecked(), pretrigger_ns=ui.spinPretrigger.value(),
            low_ns=ui.spinCfdTwLow.value(), high_ns=ui.spinCfdTwHigh.value(),
            frame_ns=ui.spinFrameSamples.value(),
        )
        self.guidance_label.setText(f"Last Scope Auto Setup  ·  {advice}")
        self.guidance_label.setToolTip(
            f"{profile.summary()}\nSuggestions only. Stop acquisition before testing one change "
            "at a time. Repeat Auto Setup if the input changes."
        )
        self.guidance_label.show()

    def _update_cfd_window_warning(self) -> None:
        """Flag a CFD window that starts inside the pretrigger history.

        The window timer counts from the first frame beat, the fine-time
        counter from the trigger beat, so a crossing before the trigger
        locks a false offset 0 (PetaLinux cde5fe1 user-api.md, "CFD window
        must start at the trigger", P2). The driver deliberately does not
        enforce low >= pretrigger, so this only warns.
        """
        spin = self.ui.spinCfdTwLow
        early = (
            self.ui.cbCfdEnable.isChecked()
            and spin.value() < self.ui.spinPretrigger.value()
        )
        warning = theme.status_color(warning=True)
        spin.setStyleSheet(f"QSpinBox {{ color: {warning}; }}" if early else "")
        tooltip = _MCA_CONTROL_TOOLTIPS["spinCfdTwLow"]
        if early:
            tooltip += (
                "\n\nStarts before the trigger: set it to at least the pretrigger "
                f"({self.ui.spinPretrigger.value()} ns), or crossings in the "
                "pretrigger history are reported as offset 0."
            )
        elif self.ui.cbCfdEnable.isChecked() and spin.value() == self.ui.spinPretrigger.value():
            tooltip += (
                "\n\nFast pulses can lose CFD timing here. Check coverage in Coincidence "
                "and run Scope Auto Setup for guidance. Small pulses can benefit from this setting."
            )
        spin.setToolTip(tooltip)

    def _connect_signals(self) -> None:
        self.ui.btnRecover.clicked.connect(self._on_acknowledge_recovery)
        self.ui.comboPulsePolarity.currentIndexChanged.connect(self._on_pulse_polarity_changed)
        self.ui.comboBaseline.currentIndexChanged.connect(
            lambda i: self._commit_hardware_setting(lambda: self._mca.set_baseline_window(i))
        )
        self.ui.comboDebug1.currentIndexChanged.connect(
            lambda i: self._on_debug_source_changed(1, i)
        )
        self.ui.comboDebug2.currentIndexChanged.connect(
            lambda i: self._on_debug_source_changed(2, i)
        )
        self.ui.spinPileupWindow.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.set_pileup_window(self.ui.spinPileupWindow.value())
            )
        )
        self.ui.comboBinning.currentIndexChanged.connect(
            lambda i: self._commit_hardware_setting(lambda: self._mca.set_energy_bin(i))
        )
        self.ui.cbExtTrigger.toggled.connect(
            lambda value: self._commit_hardware_setting(
                lambda: self._mca.set_ext_trig_enable(value)
            )
        )

        self.ui.spinTimeLimit.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.set_time_limit(self.ui.spinTimeLimit.value())
            )
        )
        self.ui.btnStart.clicked.connect(self._on_start_clicked)
        self.ui.btnStop.clicked.connect(self._on_stop)
        self.ui.btnClearSpectrum.clicked.connect(self._on_clear_spectrum)
        self.ui.btnExportCsv.clicked.connect(self._on_export_csv)
        self.ui.btnDmaFile.clicked.connect(self._on_dma_file)
        self.ui.spinRefreshRate.valueChanged.connect(self._on_refresh_rate_changed)

        self._wire_slider_spinbox(
            self.ui.sliderTriggerLevel,
            self.ui.spinTriggerLevel,
            lambda v: self._mca.set_trigger_level(v),
        )
        self.ui.spinTriggerLevel.valueChanged.connect(self._debug_threshold_line.setValue)
        self._debug_threshold_line.sigPositionChanged.connect(self._on_debug_threshold_line_changed)
        self._debug_threshold_line.sigPositionChangeFinished.connect(
            self._on_debug_threshold_line_finished
        )
        self._wire_slider_spinbox(
            self.ui.sliderFrameSamples,
            self.ui.spinFrameSamples,
            lambda v: self._mca.set_frame_samples(v // 2),
        )
        self.ui.spinFrameSamples.valueChanged.connect(self._on_debug_frame_length_changed)
        self._wire_slider_spinbox(
            self.ui.sliderPretrigger,
            self.ui.spinPretrigger,
            lambda v: self._mca.set_pretrigger_samples(v // 2),
        )
        self.ui.spinPretrigger.valueChanged.connect(self._sync_debug_pretrigger_line)
        self._debug_pretrigger_line.sigPositionChanged.connect(
            self._on_debug_pretrigger_line_changed
        )
        self._debug_pretrigger_line.sigPositionChangeFinished.connect(
            self._on_debug_pretrigger_line_finished
        )
        self.ui.comboTriggerSource.currentIndexChanged.connect(
            lambda i: self._commit_hardware_setting(lambda: self._mca.set_trg_source(i))
        )
        self.ui.spinEdgeDetCoeff.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.set_edge_det_coeff(int(self.ui.spinEdgeDetCoeff.value()))
            )
        )

        self._wire_slider_spinbox(
            self.ui.sliderCrrc2Cdelay,
            self.ui.spinCrrc2Cdelay,
            lambda v: self._mca.filters.crrc2.set_Cdelay(v),
        )
        if self._mca.filters.crrc2.supports_reciprocal_raw():
            self._wire_slider_spinbox(
                self.ui.sliderCrrc2Reciprocal,
                self.ui.spinCrrc2Reciprocal,
                self._mca.filters.crrc2.set_reciprocal_raw,
            )
        self._wire_slider_spinbox(
            self.ui.sliderCrrc2Fdelay,
            self.ui.spinCrrc2Fdelay,
            lambda v: self._mca.filters.crrc2.set_Fdelay(v // 2),
        )
        self._wire_slider_spinbox(
            self.ui.sliderCrrc2Pzc,
            self.ui.spinCrrc2Pzc,
            lambda v: self._mca.filters.crrc2.set_pzc_coeff(v),
        )

        self.ui.cbCfdEnable.toggled.connect(
            lambda value: self._commit_hardware_setting(
                lambda: self._mca.filters.cfd.set_enable(value)
            )
        )
        for signal in (
            self.ui.cbCfdEnable.toggled,
            self.ui.spinCfdTwLow.valueChanged,
            self.ui.spinPretrigger.valueChanged,
        ):
            signal.connect(lambda *_: self._update_cfd_window_warning())
        for signal in (
            self.ui.comboPulsePolarity.currentIndexChanged,
            self.ui.comboTriggerSource.currentIndexChanged,
            self.ui.spinCrrc2Fdelay.valueChanged,
            self.ui.spinCrrc2Pzc.valueChanged,
            self.ui.cbCfdEnable.toggled,
            self.ui.spinPretrigger.valueChanged,
            self.ui.spinFrameSamples.valueChanged,
            self.ui.spinCfdTwLow.valueChanged,
            self.ui.spinCfdTwHigh.valueChanged,
        ):
            signal.connect(self._refresh_guidance)
        self.ui.spinCfdFactor.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.filters.cfd.set_factor(self.ui.spinCfdFactor.value())
            )
        )
        self._wire_slider_spinbox(
            self.ui.sliderCfdDelay,
            self.ui.spinCfdDelay,
            lambda v: self._mca.filters.cfd.set_delay(v // 2),
        )
        self.ui.spinCfdTwLow.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.filters.cfd.set_time_window_low(
                    self.ui.spinCfdTwLow.value() // 2
                )
            )
        )
        self.ui.spinCfdTwHigh.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.filters.cfd.set_time_window_high(
                    self.ui.spinCfdTwHigh.value() // 2
                )
            )
        )

        self.ui.cbTrapezEnable.toggled.connect(
            lambda value: self._commit_hardware_setting(
                lambda: self._mca.filters.trapezoid.set_enable(value)
            )
        )
        self._wire_slider_spinbox(
            self.ui.sliderTrapR,
            self.ui.spinTrapR,
            lambda v: self._mca.filters.trapezoid.set_R(v // 2),
        )
        self._wire_slider_spinbox(
            self.ui.sliderTrapM,
            self.ui.spinTrapM,
            lambda v: self._mca.filters.trapezoid.set_M(v // 2),
        )
        self.ui.spinTrapT.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.filters.trapezoid.set_T(int(self.ui.spinTrapT.value()))
            )
        )
        self._wire_slider_spinbox(
            self.ui.sliderTrapE,
            self.ui.spinTrapE,
            lambda v: self._mca.filters.trapezoid.set_E(v // 2),
        )
        self.ui.comboTrapFt.currentIndexChanged.connect(
            lambda i: self._commit_hardware_setting(lambda: self._mca.filters.trapezoid.set_FT(i))
        )

        # A calibration belongs to the energy-processing configuration used
        # for its source spectra. Mark its top axis stale as soon as any of
        # those controls changes; the raw channel axis remains authoritative.
        self.ui.comboPulsePolarity.currentIndexChanged.connect(self._refresh_energy_axis)
        self.ui.comboBinning.currentIndexChanged.connect(self._refresh_energy_axis)
        self.ui.cbTrapezEnable.toggled.connect(self._refresh_energy_axis)
        self.ui.spinTrapR.valueChanged.connect(self._refresh_energy_axis)
        self.ui.spinTrapM.valueChanged.connect(self._refresh_energy_axis)
        self.ui.spinTrapT.valueChanged.connect(self._refresh_energy_axis)
        self.ui.spinTrapE.valueChanged.connect(self._refresh_energy_axis)
        self.ui.comboTrapFt.currentIndexChanged.connect(self._refresh_energy_axis)

        self.ui.cbCcEnable.toggled.connect(
            lambda value: self._commit_hardware_setting(
                lambda: self._mca.filters.charge_comparison.set_enable(value)
            )
        )
        self.ui.cbCcEnable.toggled.connect(self._update_cc_integration_guide)
        self.ui.spinCcTime.valueChanged.connect(self._update_cc_integration_guide)
        self.ui.spinCcTime.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.filters.charge_comparison.set_time(
                    self.ui.spinCcTime.value() // 2
                )
            )
        )
        self.ui.cbPsdZcEnable.toggled.connect(
            lambda value: self._commit_hardware_setting(
                lambda: self._mca.filters.psd_zc.set_enable(value)
            )
        )
        self.ui.comboPsdZcMode.currentIndexChanged.connect(
            lambda i: self._commit_hardware_setting(
                lambda: self._mca.filters.psd_zc.set_mode(self.ui.comboPsdZcMode.itemData(i))
            )
        )
        self.ui.spinPsdZcLow.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.filters.psd_zc.set_time_window_low(
                    self.ui.spinPsdZcLow.value() // 2
                )
            )
        )
        self.ui.spinPsdZcHigh.editingFinished.connect(
            lambda: self._commit_hardware_setting(
                lambda: self._mca.filters.psd_zc.set_time_window_high(
                    self.ui.spinPsdZcHigh.value() // 2
                )
            )
        )

    def _wire_slider_spinbox(
        self,
        slider: QSlider,
        spinbox: QSpinBox,
        set_fn: object,
    ) -> None:
        slider.valueChanged.connect(spinbox.setValue)

        def on_spin_changed(v: int) -> None:
            slider.blockSignals(True)
            slider.setValue(v)
            slider.blockSignals(False)

        spinbox.valueChanged.connect(on_spin_changed)

        def commit() -> None:
            # Slider dragging can also land between hardware steps. Let the
            # valueChanged connection synchronize the corrected value to it.
            MCAController._snap_integer_control(spinbox)
            self._commit_hardware_setting(
                lambda: set_fn(spinbox.value())  # type: ignore[operator]
            )

        spinbox.editingFinished.connect(commit)
        slider.sliderReleased.connect(commit)

    # ------------------------------------------------------------------
    # Measurement series
    # ------------------------------------------------------------------

    def set_measurement_series_enabled(self, enabled: bool) -> None:
        """Apply Settings > Enable Series to this view."""
        self._series.set_enabled(enabled)

    def _on_start_clicked(self) -> None:
        """Operator Start: begins a series when Settings > Enable Series is on."""
        series = self._series
        if not series.begin(self.ui.spinTimeLimit.value()):
            self.ui.btnStart.setChecked(False)
            self.status.setText(time_limit_required_message(series.runs()))
            return
        try:
            self._on_start()
        finally:
            if series.active and self._series_idle():
                series.cancel()  # Start was declined and already reported why.

    def _series_idle(self) -> bool:
        """Polling and list-mode workers have exited; no coincidence owns the MCA."""
        return (
            self._worker is None
            and self._worker_thread is None
            and self._dma_worker is None
            and self._dma_thread is None
            and _coincidence_role(self) is CoincidenceRole.NONE
        )

    def _start_series_run(self) -> None:
        if self.ui.btnStart.isEnabled():
            self._on_start()

    def _take_series_base_path(self) -> Path:
        """Core name of one series: the chosen DMA file, or a new default."""
        chosen, self._dma_filepath = self._dma_filepath, None
        if chosen is not None:
            return chosen_recording_path(chosen)
        return unique_recording_path(
            f"ch{self._channel}",
            ".csv",
            sidecar_suffixes=_SERIES_SUFFIXES,
        )

    def _series_recording_base(self) -> Path | None:
        """This run's numbered core name; None outside a measurement series."""
        series = owner_series(self)
        if series is None:
            return None
        return series.recording_path(self._take_series_base_path)

    def _save_series_spectrum(self) -> bool:
        """Write the finished series run's spectrum; False when it could not be saved.

        The histogram is read again after the acquisition stopped, when the
        pulse processor publishes a stable snapshot; the last live readback
        may predate the end of the run. Without a stopped readout (for example
        an iiod build that cannot read the histogram attribute) the last live
        readback is written and labelled as such.
        """
        path = getattr(self, "_series_spectrum_path", None)
        if path is None:
            return True
        self._series_spectrum_path = None
        if getattr(self, "_connection_lost", False):
            log.warning("MCA ch%d: connection lost; spectrum %s not saved", self._channel, path)
            return False
        source = "stopped hardware readout"
        try:
            histogram: np.ndarray | None = np.asarray(self._mca.acquire_spectrum())
            elapsed_s = self._mca.statistics.get_elapsed_time() / 10.0
        except Exception:
            log.warning(
                "MCA ch%d: stopped spectrum readout failed; saving the last live readback",
                self._channel,
                exc_info=True,
            )
            histogram = self._last_histogram
            elapsed_s = self._last_elapsed_s
            source = "last live readback"
        if histogram is None or len(histogram) == 0:
            log.warning("MCA ch%d: no spectrum to save for %s", self._channel, path)
            self.status.setText("Series spectrum not saved: no spectrum was read")
            return False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._write_spectrum_csv(path, histogram, elapsed_s, source=source)
        except OSError as exc:
            log.error("MCA ch%d: could not save spectrum %s: %s", self._channel, path, exc)
            self.status.setText(f"Series spectrum not saved: {exc}")
            return False
        log.info("MCA ch%d: series spectrum saved to %s (%s)", self._channel, path, source)
        return True

    # ------------------------------------------------------------------
    # Measurement Start / Stop / Clear
    # ------------------------------------------------------------------

    def _on_start(self) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        if getattr(self, "_connection_lost", False):
            log.warning(
                "MCA ch%d: ignored Start after connection loss; reconnect required",
                self._channel,
            )
            return
        if self._dma_worker is not None or self._dma_thread is not None:
            log.warning(
                "MCA ch%d: ignored Start while the previous DMA worker is still closing",
                self._channel,
            )
            return
        self._cancel_debug_marker_drags()
        MCAController._reset_histogram_difference_reference(self)
        MCAController._clear_roi_history(self)
        self.ui.btnStart.setChecked(True)
        self.ui.btnStart.setEnabled(False)
        self.ui.btnStop.setChecked(False)
        self.ui.cbDmaEnable.setEnabled(False)
        self.ui.btnDmaFile.setEnabled(False)
        try:
            if self.ui.cbDmaEnable.isChecked() and self._mca_dma is not None:
                self._start_with_dma()
            else:
                self._start_polling_only()
        except Exception as exc:
            # Qt prints an uncaught slot exception and leaves Start disabled.
            # Restore a retryable, definitely-disarmed state instead.  The
            # driver accepts enable=0 even when a configuration write has
            # just failed with EBUSY.
            log.exception("MCA ch%d: measurement start failed", self._channel)
            if (series := owner_series(self)) is not None:
                series.cancel()
            self._series_spectrum_path = None
            MCAController._set_measurement_active(self, False)
            self._stop_worker()
            try:
                self._mca.stop()
            except Exception:
                log.warning(
                    "MCA ch%d: failed to disarm after start error",
                    self._channel,
                    exc_info=True,
                )
            self._set_controls_enabled(True)
            self.ui.btnStart.setChecked(False)
            self.ui.btnStart.setEnabled(True)
            self.ui.btnStop.setChecked(False)
            self.ui.btnStop.setEnabled(False)
            self.ui.cbDmaEnable.setEnabled(True)
            MCAController.refresh_dma_output_settings(self)
            self._finish_psd_capture()
            self.status.setText(f"Measurement start failed: {exc}")
            self._sync_recovery_controls()

    def _start_polling_only(self) -> None:
        # A completed timed measurement clears measurement_in_progress but
        # leaves the pulse processor's enable ownership gate asserted.  Clear
        # it unconditionally before writing measurement_time_raw, otherwise
        # pp_field_store() returns EBUSY on the next run.
        self._mca.stop()
        self._mca.set_time_limit(self.ui.spinTimeLimit.value())
        series_base = MCAController._series_recording_base(self)
        if series_base is not None:
            self._series_spectrum_path = available_path(series_base.with_suffix(".csv"))
        self._mca.start()
        MCAController._set_measurement_active(self, True)
        self._set_controls_enabled(True)
        self.ui.btnStop.setEnabled(True)
        self._start_worker()
        log.info(
            "MCA ch%d: measurement started (time_limit=%d s)",
            self._channel,
            self.ui.spinTimeLimit.value(),
        )

    def _on_stop(self) -> None:
        if _coincidence_role(self) is CoincidenceRole.ACTIVE:
            self.coincidence_stop_requested.emit()
            return
        if (series := owner_series(self)) is not None:
            series.stop_requested()
        self._cancel_debug_marker_drags()
        self.ui.btnStop.setChecked(True)

        if self._dma_worker is not None:
            log.debug("MCA ch%d: stopping with DMA", self._channel)
            poller = getattr(self, "_worker", None)
            final_read = poller is not None and poller.throttle_histogram
            if not final_read:
                self._stop_worker()
            # Set the worker's stop flag first so it cannot begin a new
            # steady-state refill after the final block. Then stop the pulse
            # processor; either the in-flight refill receives the padded
            # final frame or the streamer's close path performs the same stop
            # and one-second inactivity drain.
            try:
                self._dma_worker.stop()
                self._mca.stop()
            except Exception:
                if final_read:
                    self._stop_worker()
                raise
            if final_read and poller is not None:
                poller.request_final_readback.emit()
            self._set_controls_enabled(False)
        else:
            self._stop_worker()
            self._mca.stop()

        MCAController._set_measurement_active(self, False)
        if self._dma_worker is None:
            self._set_controls_enabled(True)
        self.ui.btnStart.setChecked(False)
        self.ui.btnStart.setEnabled(self._dma_worker is None)
        self.ui.btnStop.setEnabled(False)
        self.ui.cbDmaEnable.setEnabled(self._dma_worker is None)
        MCAController.refresh_dma_output_settings(self)
        log.info("MCA ch%d: measurement stopped", self._channel)
        self._check_stopped_health()
        if self._dma_worker is None:
            # A stopped series run keeps its spectrum; list mode saves on close.
            MCAController._save_series_spectrum(self)

    def _on_measurement_done(self) -> None:
        """Called when the hardware stops the measurement (time limit reached).

        The worker has already stopped its own timer before emitting this signal.
        The driver's measurement_in_progress bit is only status; reaching the
        time limit does not release the separate enable ownership gate.  Stop
        explicitly before making Start available again.
        """
        log.info("MCA ch%d: measurement completed by hardware (time limit)", self._channel)
        MCAController._set_measurement_active(self, False)
        if _coincidence_role(self) is CoincidenceRole.ACTIVE:
            self.coincidence_stop_requested.emit()
            return
        series = owner_series(self)
        if series is not None:
            series.mark_completed()
        if self._dma_worker is not None:
            # Match the manual-stop ordering: prevent another refill, then
            # release enable so the close path can drain the tail.
            self._dma_worker.stop()
            self._mca.stop()
            self._set_controls_enabled(False)
        else:
            self._mca.stop()
        self.ui.btnStart.setChecked(False)
        self.ui.btnStart.setEnabled(self._dma_worker is None)
        self.ui.btnStop.setChecked(True)
        self.ui.btnStop.setEnabled(False)
        self.ui.cbDmaEnable.setEnabled(self._dma_worker is None)
        MCAController.refresh_dma_output_settings(self)

        self._check_stopped_health()
        if self._dma_worker is None:
            # List-mode runs end in _on_dma_finished(), after the buffer closed.
            saved = MCAController._save_series_spectrum(self)
            if series is not None:
                series.run_ended(None if saved else "spectrum CSV not saved")

    def _on_clear_spectrum(self) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        self._mca.clear_spectrum()
        self._dose_epoch_ns = time.monotonic_ns()
        self._hist_curve.setData([], [])
        self._last_histogram = None
        self._display_histogram = None
        self._latest_readback = None
        MCAController._reset_histogram_difference_reference(self)
        MCAController._clear_roi_history(self)
        if self._roi.isVisible() and not self._roi_dragging:
            self._update_roi_stats()

    def _on_export_csv(self) -> None:
        if self._last_histogram is None or len(self._last_histogram) == 0:
            log.warning("MCA ch%d: no spectrum to export", self._channel)
            return

        default_dir = str(measurement_folder())
        ts = time.strftime("%Y%m%d_%H%M%S")
        default_name = f"{default_dir}/ch{self._channel}_spectrum_{ts}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Spectrum CSV",
            default_name,
            "CSV files (*.csv);;All files (*)",
        )
        if not path:
            return

        roi_lines = (
            self.ui.lblRoiStats.text().splitlines() if self._roi.isVisible() else []
        )
        self._write_spectrum_csv(
            Path(path), self._last_histogram, self._last_elapsed_s, roi_lines=roi_lines,
        )
        log.info("MCA ch%d: spectrum exported to %s", self._channel, path)

    def _write_spectrum_csv(
        self,
        path: Path,
        histogram: np.ndarray,
        elapsed_s: float,
        *,
        roi_lines: Sequence[str] = (),
        source: str | None = None,
    ) -> None:
        """Write the Export CSV format: comment header, then one row per channel."""
        with open(path, "w", newline="") as f:
            f.write(f"# MCA channel {self.channel_label} spectrum export\n")
            f.write(f"# elapsed_s={elapsed_s:.1f}\n")
            if source is not None:
                f.write(f"# source={source}\n")
            calibration = self._energy_calibration
            if calibration is not None:
                f.write(f"# energy_calibration_model={calibration.model}\n")
                f.write(
                    "# energy_calibration_coefficients_kev="
                    + ",".join(f"{value:.17g}" for value in calibration.coefficients_kev)
                    + "\n"
                )
            for line in roi_lines:
                f.write(f"# {line}\n")
            f.write("channel,energy_kev,counts\n" if calibration else "channel,counts\n")
            for ch, counts in enumerate(histogram):
                if calibration is None:
                    f.write(f"{ch},{int(counts)}\n")
                else:
                    energy = float(self._calibrated_energy(ch))
                    f.write(f"{ch},{energy:.12g},{int(counts)}\n")

    # ------------------------------------------------------------------
    # Polling worker lifecycle
    # ------------------------------------------------------------------

    def _effective_poll_interval_ms(self) -> int:
        """Poll no faster than plots render unless a session records every poll.

        Readbacks above _MAX_GUI_RENDER_HZ are coalesced away by _on_readback()
        and only the session recorder consumes them. Each poll costs ~12 IIO
        round trips (~12 ms on a LAN, measured live) and holds the shared MCA
        configuration lock for the histogram, delaying GUI writes, so the
        surplus is skipped while nothing records it.
        """
        requested_hz = self.ui.spinRefreshRate.value()
        if not getattr(self, "_session_capture_enabled", False):
            requested_hz = min(requested_hz, _MAX_GUI_RENDER_HZ)
        return 1000 // max(1, requested_hz)

    def _sync_worker_read_policy(self) -> None:
        """Tell the polling worker which optional reads have a consumer."""
        worker = getattr(self, "_worker", None)
        if worker is None:
            return
        recording = getattr(self, "_session_capture_enabled", False)
        worker.read_debug_waveforms = recording or self.ui.plotDebug.isVisible()
        worker.throttle_histogram = (
            getattr(self, "_dma_worker", None) is not None
            and not recording
            and not self.ui.plotHistogram.isVisible()
        )

    def _readbacks_paused(self) -> bool:
        return pause_requests(self).active

    def set_readbacks_paused(self, reason: str, paused: bool) -> None:
        """Pause or resume readback polling on behalf of *reason*.

        Used by Current captures: MCA polling (~12 IIO round trips per tick)
        shares the board's iiod with the capture stream, and live it cut
        Current periodic-sum coverage (256 samples, gap 0) from ~99% to
        ~92% with both MCAs polled at 15 Hz. Reasons are tracked separately
        so one channel's capture ending cannot resume polling another needs
        paused. The hardware measurement itself is never touched.
        """
        requests = pause_requests(self)
        if not requests.update(reason, paused):
            return
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.set_paused.emit(requests.active)
        log.info(
            "MCA ch%d: readbacks %s (%s)",
            self._channel, "paused" if requests.active else "resumed", reason,
        )
        if getattr(self, "_measurement_active", False):
            self.status.setText(
                "Readbacks paused during Current capture; the measurement continues."
                if requests.active else "Readbacks resumed."
            )

    def _start_worker(self) -> None:
        interval_ms = self._effective_poll_interval_ms()
        self._worker = MCAWorker(
            self._mca, interval_ms=interval_ms, paused=self._readbacks_paused(),
        )
        MCAController._sync_worker_read_policy(self)
        # _on_worker_finished() still uses the thread object; it deletes it.
        self._worker_thread = create_worker_thread(
            self, self._worker, on_finished=self._on_worker_finished,
            delete_thread_on_finish=False,
        )
        self._worker.readback.connect(self._on_readback)
        self._worker.statistics_only.connect(self._on_hidden_statistics)
        self._worker.error.connect(self._on_connection_lost)
        self._worker.measurement_done.connect(self._on_measurement_done)

        self._worker_thread.start()

    def _on_connection_lost(self, message: str) -> None:
        self._connection_lost = True
        if (series := owner_series(self)) is not None:
            series.cancel()
        self._series_spectrum_path = None
        MCAController._set_measurement_active(self, False)
        self.status.setText(
            f"Connection lost: {message}; use Connection -> Reconnect Device."
        )
        signal = getattr(self, "connection_lost", None)
        if signal is not None:
            signal.emit(message)

    def _stop_worker(self) -> None:
        if self._worker is not None:
            self._worker.request_stop.emit()

    @Slot()
    def _on_worker_finished(self, thread: QThread) -> None:
        if thread is not self._worker_thread:
            # Synchronous shutdown already reaped it, or polling restarted.
            return
        if not thread.wait(2000):
            log.error(
                "MCA ch%d: polling thread emitted finished but did not exit",
                self._channel,
            )
            QTimer.singleShot(100, lambda: self._on_worker_finished(thread))
            return

        worker = self._worker
        self._worker = None
        self._worker_thread = None
        log.info("MCA ch%d: polling worker exited", self._channel)
        thread.deleteLater()
        del worker

    def _on_refresh_rate_changed(self, value: int) -> None:
        del value  # the effective interval also depends on session capture
        if self._worker is not None:
            self._worker.change_interval.emit(self._effective_poll_interval_ms())

    def stop_worker_sync(self) -> None:
        """Blocking stop for use during application shutdown only."""
        worker = self._worker
        thread = self._worker_thread
        if worker is not None:
            try:
                worker.request_stop.emit()
            except RuntimeError:
                # thread.finished already deleted the worker; its queued
                # _on_worker_finished() has not run yet.
                log.debug("MCA ch%d: polling worker already finished", self._channel)
        if thread is not None:
            join_worker_thread(thread, label=f"MCA ch{self._channel} polling")
            try:
                thread.deleteLater()
            except RuntimeError:
                pass  # already deleted
        self._worker_thread = None
        self._worker = None

    # ------------------------------------------------------------------
    # DMA listmode recording
    # ------------------------------------------------------------------

    @staticmethod
    def _output_mode() -> McaDmaOutputMode:
        stored = str(
            QSettings().value(settings_keys.MCA_DMA_OUTPUT_MODE, McaDmaOutputMode.BINARY.value)
        )
        try:
            return McaDmaOutputMode(stored)
        except ValueError:
            log.warning("Unknown MCA DMA output mode %r; using binary", stored)
            return McaDmaOutputMode.BINARY

    @staticmethod
    def _sidecar_suffixes(mode: McaDmaOutputMode) -> tuple[str, ...]:
        """Files written next to a capture; a new capture must not reuse them."""
        if mode is McaDmaOutputMode.BINARY:
            return (".run.json", ".yaml", ".json")
        return (".run.json",)

    @staticmethod
    def _available_filepath(path: Path, *, binary_yaml: bool) -> Path:
        """Return a collision-free path without ever replacing a prior measurement."""
        mode = McaDmaOutputMode.BINARY if binary_yaml else McaDmaOutputMode.HDF5
        return available_path(path, sidecar_suffixes=MCAController._sidecar_suffixes(mode))

    def _generate_filepath(self, mode: McaDmaOutputMode) -> Path:
        filepath = unique_recording_path(
            f"ch{self._channel}", mode.extension,
            sidecar_suffixes=self._sidecar_suffixes(mode),
        )
        log.info("MCA DMA: auto-generated filepath: %s", filepath)
        return filepath

    def _on_dma_file(self) -> None:
        mode = self._output_mode()
        if mode is McaDmaOutputMode.ONLINE:
            self.status.setText("Online PSD mode does not create a file.")
            return
        default_dir = str(measurement_folder())
        filters = {
            McaDmaOutputMode.BINARY: "Binary NDMA files (*.bin)",
            McaDmaOutputMode.ROOT: "ROOT files (*.root)",
            McaDmaOutputMode.HDF5: "HDF5 files (*.h5)",
        }
        path, _ = QFileDialog.getSaveFileName(
            self,
            "MCA DMA File",
            default_dir,
            f"{filters[mode]};;All files (*)",
        )
        if path:
            selected = Path(path)
            if selected.suffix.lower() != mode.extension:
                selected = selected.with_suffix(mode.extension)
            self._dma_filepath = self._available_filepath(
                selected,
                binary_yaml=mode is McaDmaOutputMode.BINARY,
            )
            log.info("MCA DMA: user selected filepath: %s", self._dma_filepath)

    def _start_with_dma(self) -> None:
        from nlab.utils.settings_io import configuration_yaml

        if self._mca_dma is None:
            raise RuntimeError("IIO MCA list-mode DMA is unavailable")
        # Name a rejected setting combination before the chosen file is
        # consumed or a reader process starts.
        self._mca.validate_configuration()
        mode = self._output_mode()
        # Snapshot once before arm. Never look up producer attributes per batch.
        identity = self._mca_dma.transport_identity()
        selected = identity.get("qualified_record_schema")
        producer_schema = str(selected) if selected else None
        if not producer_schema:
            if mode is not McaDmaOutputMode.BINARY or self._psd_capture_enabled:
                raise RuntimeError(
                    "Unrecognized list-mode producer. Use binary recording with PSD disabled; "
                    "review the producer identity before selecting an event decoder."
                )
        self._active_dma_mode = mode
        self._dma_summary = None
        self._dma_error = None
        self._dma_started_monotonic = time.monotonic()
        series_base = MCAController._series_recording_base(self)
        if series_base is not None:
            # One numbered stem per run: list-mode file, sidecars and spectrum.
            filepath = None if mode is McaDmaOutputMode.ONLINE else available_path(
                series_base.with_suffix(mode.extension),
                sidecar_suffixes=(*MCAController._sidecar_suffixes(mode), ".csv"),
            )
            self._series_spectrum_path = (
                filepath.with_suffix(".csv")
                if filepath is not None
                else available_path(series_base.with_suffix(".csv"))
            )
        else:
            chosen = self._dma_filepath
            if chosen is not None and _coincidence_role(self) is CoincidenceRole.NONE:
                # The operator's file. A coincidence session names its own files.
                chosen = chosen_recording_path(
                    chosen, sidecar_suffixes=MCAController._sidecar_suffixes(mode)
                )
            filepath = None if mode is McaDmaOutputMode.ONLINE else (
                chosen or self._generate_filepath(mode)
            )
        if filepath is not None and filepath.suffix.lower() != mode.extension:
            filepath = self._available_filepath(
                filepath.with_suffix(mode.extension),
                binary_yaml=mode is McaDmaOutputMode.BINARY,
            )
        self._dma_filepath = None
        self._event_buffer.clear()
        log.debug(
            "MCA ch%d DMA [1/6]: creating worker, mode=%s, file=%s",
            self._channel,
            mode.value,
            filepath,
        )

        # Both the pulse-processor configuration path and lm_buffer_preenable
        # require enable=0.  This also recovers a stale timed acquisition
        # before set_time_limit() below touches measurement_time_raw.
        self._mca.stop()

        self._mca.set_time_limit(self.ui.spinTimeLimit.value())
        display_buffer = self._prepare_psd_capture()

        configuration = (
            self._measurement_configuration()
            if mode is not McaDmaOutputMode.ONLINE
            and self._measurement_configuration is not None
            else {}
        )
        if mode is not McaDmaOutputMode.ONLINE:
            measurement: dict[str, object] = {
                "kind": "mca_listmode",
                "producer_identity": identity,
                "channel": self._channel,
                "output_mode": mode.value,
                "started_utc": datetime.now(UTC).isoformat(),
            }
            if metadata := getattr(self, "_coincidence_metadata", None):
                measurement["coincidence"] = metadata
            configuration["measurement"] = measurement
            application = configuration.get("application")
            if isinstance(application, dict):
                channels = application.get("channels")
                if isinstance(channels, dict):
                    channel_settings = channels.get(str(self._channel))
                    if isinstance(channel_settings, dict):
                        mca_settings = channel_settings.get("mca")
                        if isinstance(mca_settings, dict):
                            mca_settings["dma_enabled"] = True
        embedded_configuration = configuration_yaml(configuration)
        if filepath is not None and mode is McaDmaOutputMode.BINARY:
            with filepath.with_suffix(".yaml").open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(embedded_configuration)

        # Pulse-processor fields are immutable while list_buffer_active is
        # set, so apply the duration before the worker's first read creates
        # and arms the lm_frame buffer.
        client_record_schema = producer_schema
        if metadata := getattr(self, "_coincidence_metadata", None):
            analysis = metadata.get("analysis")
            if isinstance(analysis, dict):
                schema = analysis.get("record_schema")
                if isinstance(schema, str):
                    client_record_schema = schema
        self._dma_worker = IIOMcaDmaWorker(
            streamer=self._mca_dma,
            filepath=filepath,
            event_buffer=display_buffer,
            output_mode=mode,
            configuration_yaml=embedded_configuration,
            channel=self._channel,
            client_record_schema=client_record_schema,
        )
        self._dma_thread = QThread(self)
        self._dma_worker.moveToThread(self._dma_thread)

        self._dma_thread.started.connect(self._dma_worker.run)
        self._dma_worker.ready.connect(self._on_dma_ready)
        self._dma_worker.progress.connect(self._on_dma_progress)
        self._dma_worker.connection_lost.connect(self._on_connection_lost)
        self._dma_worker.error.connect(self._on_dma_error)
        self._dma_worker.summary.connect(self._on_dma_summary)
        self._dma_worker.finished.connect(
            self._dma_thread.quit,
            Qt.ConnectionType.DirectConnection,
        )
        self._dma_thread.finished.connect(self._dma_worker.deleteLater)
        self._dma_thread.finished.connect(
            self._on_dma_finished,
            Qt.ConnectionType.QueuedConnection,
        )

        self._set_controls_enabled(False)
        if mode is McaDmaOutputMode.ONLINE:
            status = (
                "Arming IIO DMA (online coincidence, no file)..."
                if _coincidence_role(self) is not CoincidenceRole.NONE
                else (
                    "Arming IIO DMA (online PSD, no file)..."
                    if self._psd_capture_enabled
                    else "Arming IIO DMA (online-only: no file or PSD)..."
                )
            )
        else:
            status = f"Arming IIO DMA ({mode.value} file)..."
        self.status.setText(status)
        log.debug(
            "MCA ch%d DMA [2/6]: starting worker thread (IIO buffer arm)",
            self._channel,
        )
        self._dma_thread.start()
        log.info(
            "MCA DMA: worker started, waiting for IIO DMA arm, file=%s",
            filepath,
        )

    def _prepare_psd_capture(self) -> McaEventBuffer | None:
        """Select the event publisher needed by PSD, coincidence, or a session."""
        self._psd_capture_enabled = bool(
            self._psd_capture is not None and self.ui.cbCcEnable.isChecked()
        )
        if self._psd_capture is not None:
            self._psd_capture.begin_capture(
                self._psd_capture_enabled,
                (
                    "Recording live PSD."
                    if self._psd_capture_enabled
                    else "PSD inactive: enable Charge Comparison before starting DMA."
                ),
            )
        if self._psd_capture_enabled or getattr(self, "_session_capture_enabled", False):
            return self._event_buffer
        return getattr(self, "_coincidence_buffer", None)

    def set_session_capture_enabled(self, enabled: bool) -> bool:
        """Enable publication for future DMA runs; report current-run coverage."""
        current_run_observed = self._dma_worker is None or self._psd_capture_enabled
        self._session_capture_enabled = enabled
        # A session records every poll at the requested rate, including debug
        # banks; without one, polling falls back to the render-rate policy.
        if self._worker is not None:
            self._worker.change_interval.emit(self._effective_poll_interval_ms())
            MCAController._sync_worker_read_policy(self)
        return current_run_observed

    def _on_dma_ready(self) -> None:
        # The backend emits ready only after it has armed all kernel
        # blocks, entered the first blocking refill and written enable=1. A
        # GUI-thread mca.start() here would duplicate backend ownership.
        MCAController._set_measurement_active(self, True)
        log.debug(
            "MCA ch%d IIO DMA: buffer armed, reader active, measurement started",
            self._channel,
        )
        log.debug(
            "MCA ch%d DMA: starting polling worker (time_limit=%d s)",
            self._channel,
            self.ui.spinTimeLimit.value(),
        )
        self._start_worker()
        self.ui.btnStop.setEnabled(True)
        if self._active_dma_mode is McaDmaOutputMode.ONLINE:
            status = (
                "Streaming to coincidence (no file)..."
                if _coincidence_role(self) is not CoincidenceRole.NONE
                else (
                    "Streaming to PSD (no file)..."
                    if self._psd_capture_enabled
                    else "DMA active: no file or PSD; select a file format to save events."
                )
            )
        else:
            status = f"Recording {self._active_dma_mode.value} file..."
        self.status.setText(status)
        log.info("MCA ch%d: DMA + measurement started", self._channel)
        if _coincidence_role(self) is not CoincidenceRole.NONE:
            self.coincidence_ready.emit(self._channel)

    def _on_dma_progress(self, event_count: int) -> None:
        unit = "records"
        if self._active_dma_mode is McaDmaOutputMode.ONLINE:
            action = (
                "Coincidence stream (no file)"
                if _coincidence_role(self) is not CoincidenceRole.NONE
                else "PSD stream (no file)"
                if self._psd_capture_enabled
                else "DMA (no file or PSD)"
            )
        else:
            action = "Recording"
        elapsed = max(0.0, time.monotonic() - self._dma_started_monotonic)
        rate = f", {event_count / elapsed:,.0f} {unit}/s avg" if elapsed >= 0.5 else ""
        self.status.setText(f"{action}: {event_count:,} {unit}{rate}")

    def _on_dma_error(self, message: str) -> None:
        log.error("MCA DMA error: %s", message)
        self._dma_error = message
        self.status.setText(f"Error: {message}")
        if (series := owner_series(self)) is not None:
            series.cancel()
        if self._psd_capture is not None:
            self._psd_capture.set_capture_error(message)
        if _coincidence_role(self) is not CoincidenceRole.NONE:
            self.coincidence_error.emit(self._channel, message)

    def _on_dma_summary(self, summary: McaRunSummary) -> None:
        self._dma_summary = summary
        self.status.setText(summary.status_text())
        details = [
            f"Channel {summary.channel}; {summary.mode.value}; {summary.duration_s:.1f} s",
            f"Continuity: {summary.continuity}",
        ]
        details.extend(summary.diagnostic_lines())
        if summary.sidecar_path is not None and summary.metadata_error is None:
            details.append(f"Run summary: {summary.sidecar_path}")
        # A long path or server message can otherwise extend beyond the desktop.
        self.status.setToolTip("\n".join(
            textwrap.fill(line, width=64, break_on_hyphens=False) for line in details
        ))

    @Slot()
    def _on_dma_finished(self) -> None:
        thread = self._dma_thread
        if thread is None:
            return  # synchronous shutdown already reaped this worker
        if not thread.wait(2000):
            log.error(
                "MCA ch%d: DMA thread emitted finished but did not exit",
                self._channel,
            )
            QTimer.singleShot(100, self._on_dma_finished)
            return

        # Coincidence Stop closes both channels together, so keep each pair
        # of wrappers alive through PSD cleanup and the coincidence-finished
        # signal cascade. Releasing one from QThread.finished can otherwise
        # destroy a native QThread while it is still completing teardown.
        worker = self._dma_worker
        self._dma_worker = None
        self._dma_thread = None
        MCAController._set_measurement_active(self, False)
        log.info("MCA ch%d: DMA worker exited; restoring controls", self._channel)
        try:
            if self._dma_summary is None and self._dma_error is None:
                self.status.setText("Stopped (run health unavailable)")
            self._finish_psd_capture()
            if _coincidence_role(self) is not CoincidenceRole.NONE:
                if _coincidence_role(self) is CoincidenceRole.ACTIVE:
                    self.coincidence_stop_requested.emit()
                # The coordinator may have begun stopping during that emit.
                if _coincidence_role(self) is CoincidenceRole.STOPPING:
                    self._end_coincidence_capture()
            else:
                enabled = not (
                    getattr(self, "_replay_hardware_interlocked", False)
                    or getattr(self, "_connection_lost", False)
                )
                self._set_controls_enabled(enabled)
                self.ui.btnStart.setChecked(False)
                self.ui.btnStart.setEnabled(enabled)
                self.ui.btnStop.setChecked(False)
                self.ui.btnStop.setEnabled(False)
                self.ui.cbDmaEnable.setEnabled(enabled)
                # Stop-time refresh runs while _dma_worker still owns the
                # buffer and therefore deliberately keeps the file selector
                # locked. Re-evaluate it only after worker release and PSD
                # capture cleanup so file-backed output becomes selectable.
                MCAController.refresh_dma_output_settings(self)
                if getattr(self, "_connection_lost", False):
                    self.status.setText(
                        "Connection lost; use Connection -> Reconnect Device."
                    )
                # The list buffer is closed and its reader joined: save this
                # run's spectrum, then start the next series run, if any.
                saved = MCAController._save_series_spectrum(self)
                if (series := owner_series(self)) is not None:
                    series.run_ended(
                        self._dma_error
                        or ("connection lost" if self._connection_lost else None)
                        or (None if saved else "spectrum CSV not saved")
                    )
            log.info("MCA ch%d: DMA worker cleanup complete", self._channel)
            self._sync_recovery_controls()
        finally:
            thread.deleteLater()
            del worker

    def _finish_psd_capture(self) -> None:
        if self._psd_capture is not None:
            self._psd_capture.finish_capture()
        self._psd_capture_enabled = False

    def stop_dma_sync(self) -> None:
        """Blocking stop for use during application shutdown/reconnect only.

        Handles both halves of what the UI's own Stop button does (see
        _on_stop()): an in-progress DMA worker (if any), and -- regardless
        of whether DMA was involved -- the hardware measurement-enable bit
        itself, via mca.stop(). Mirrors the same
        fix in ScopeController.stop_dma_sync(): closing the app (or
        reconnecting) without clicking Stop first used to leave a
        measurement armed indefinitely, since nothing in the shutdown
        path called mca.stop() for that case.
        """
        if (series := owner_series(self)) is not None:
            series.cancel()
        self._series_spectrum_path = None
        worker = self._dma_worker
        thread = self._dma_thread
        if worker is not None:
            worker.stop()
            # Unblock a possibly empty partial frame so the worker can
            # receive the final padded block and run its drain/close.
            try:
                self._mca.stop()
            except Exception:
                log.warning(
                    "MCA ch%d: failed to stop before IIO DMA shutdown",
                    self._channel,
                    exc_info=True,
                )
        if thread is not None:
            if thread.wait(5000):
                thread.deleteLater()
                self._dma_thread = None
                self._dma_worker = None
            else:
                # QThread.terminate() would bypass stream_events()'s
                # drain/close and strand the native IIO buffer and its
                # ownership gates (AGENTS.md DMA invariant 6). Leave the
                # worker alive to finish its own cleanup, like
                # ScopeController.stop_dma_sync(); _on_dma_finished()
                # releases the wrappers once it exits.
                log.error(
                    "MCA ch%d: DMA thread did not stop within 5 seconds; "
                    "leaving it alive rather than bypassing buffer cleanup",
                    self._channel,
                )
        else:
            self._dma_worker = None

        self._ensure_disarmed()
        self._finish_psd_capture()
        self._end_coincidence_capture()

    def _ensure_disarmed(self) -> None:
        """Best-effort mca.stop() for shutdown or reconnect."""
        try:
            # Stop unconditionally. An externally armed channel may have
            # measurement_in_progress=0 while global enable remains one;
            # testing the former was what left hardware owned across restart.
            self._mca.stop()
        except Exception:
            log.warning("MCA ch%d: failed to disarm during shutdown", self._channel, exc_info=True)
        else:
            MCAController._set_measurement_active(self, False)

    # ------------------------------------------------------------------
    # Readback handling
    # ------------------------------------------------------------------

    @Slot(object)
    def _on_hidden_statistics(self, rb: MCAReadback) -> None:
        # Keep completion and counters at the requested polling cadence.
        self._sync_worker_read_policy()
        self._update_statistics(rb)

    @Slot(object)
    def _on_readback(self, rb: MCAReadback) -> None:
        """Coalesce worker readbacks instead of rendering every signal.

        This slot runs in the GUI thread. At 30 Hz, directly calling three
        PlotDataItem.setData() methods here kept Qt continuously busy with
        readback/paint events and starved ordinary clicks even though the
        plots themselves appeared current. Replacing the pending value is
        O(1); a single-shot timer renders only the newest snapshot at the
        capped presentation rate, so stale frames never form a queue.
        """
        # Session consumers receive every hardware poll, independently of the
        # deliberately throttled plot repaint below.
        signal = getattr(self, "session_readback", None)
        if signal is not None:
            signal.emit(self._channel, rb)
        # Piggyback on the poll cadence: start/stop debug_data reads when the
        # debug plot is shown or hidden (one tick of latency).
        MCAController._sync_worker_read_policy(self)
        self._latest_readback = rb
        self._pending_readback = rb
        if not self._render_timer.isActive():
            requested_hz = self.ui.spinRefreshRate.value()
            render_hz = min(requested_hz, _MAX_GUI_RENDER_HZ)
            self._render_timer.start(max(1, 1000 // render_hz))

    def begin_session_replay(self) -> None:
        """Prepare the normal MCA plots for progressive recorded readbacks."""
        self._session_replay_active = True
        self.set_auto_setup_profile(None)
        self.quality_label.clear()
        self.quality_label.hide()
        self._render_timer.stop()
        self._pending_readback = None
        self._latest_readback = None
        self._last_histogram = np.zeros(16_384, dtype=np.uint64)
        self._display_histogram = self._last_histogram.copy()
        self._differential_reference_histogram = self._last_histogram.copy()
        self._differential_reference_elapsed_s = 0.0
        self._display_interval_s = 0.0
        self._clear_roi_history()
        self._last_elapsed_s = 0.0
        self._hist_curve.setData(np.arange(16_385), self._display_histogram)
        for label in (
            self.ui.lblCountRate,
            self.ui.lblDeadTime,
            self.ui.lblElapsedTime,
            self.ui.lblEventsLost,
            self.ui.lblPulsePileup,
            self.ui.lblPulseOverrange,
            self.ui.lblEnergyOverrange,
            self.ui.lblEnergyEstErr,
            self.ui.lblThroughputErr,
        ):
            label.setText("0")
        self.ui.lblDeadTimePercent.setText("N/A")

    def display_session_replay_readback(self, readback: MCAReadback) -> None:
        """Render a captured poll without treating it as a new live sample."""
        if not self._session_replay_active:
            return
        self._pending_readback = readback
        self._render_pending_readback()

    def finish_session_replay(self) -> None:
        """Hold the final recorded MCA histogram at replay EOF."""
        self._render_pending_readback()

    def end_session_replay(self) -> None:
        self._session_replay_active = False
        self._pending_readback = None

    def _render_pending_readback(self) -> None:
        rb = self._pending_readback
        self._pending_readback = None
        if rb is None:
            return

        self._latest_readback = rb

        self._update_debug_plot(rb.debug1, rb.debug2)
        # Update elapsed time before ROI statistics, which are invoked from
        # _update_histogram(); the old ordering displayed CPS using the
        # previous readback's elapsed value.
        self._update_statistics(rb)
        self._update_histogram(rb.histogram)

    def _update_debug_plot(self, raw_debug1: np.ndarray, raw_debug2: np.ndarray) -> None:
        if self._pretrigger_line_drag is not None:
            return
        samples = self.ui.sliderFrameSamples.value()
        if samples != self._debug_axis_frame_ns:
            # Pretrigger and CC-guide changes have their own signal paths;
            # only a new frame length requires rebuilding the axis here.
            self._update_debug_time_axis(samples)
        if raw_debug1 is not None and len(raw_debug1) > 0:
            debug1 = raw_debug1[: samples // _DEBUG_SAMPLE_PERIOD_NS]
            t1 = (
                np.arange(len(debug1))
                * _DEBUG_SAMPLE_PERIOD_NS
                / self._debug_time_scale.ns_per_unit
            )
            self._debug1_curve.setData(t1, debug1)
        if raw_debug2 is not None and len(raw_debug2) > 0:
            debug2 = raw_debug2[: samples // _DEBUG_SAMPLE_PERIOD_NS]
            t2 = (
                np.arange(len(debug2))
                * _DEBUG_SAMPLE_PERIOD_NS
                / self._debug_time_scale.ns_per_unit
            )
            self._debug2_curve.setData(t2, debug2)

    def _update_histogram(self, histogram: np.ndarray) -> None:
        if histogram is None or len(histogram) == 0:
            return
        accumulated = np.asarray(histogram)
        reference = self._differential_reference_histogram
        reference_elapsed_s = self._differential_reference_elapsed_s
        self._last_histogram = accumulated

        if self._differential_histogram_enabled:
            current = np.asarray(accumulated, dtype=np.uint64)
            if reference is None or reference.shape != current.shape:
                displayed = current.copy()
                self._display_interval_s = max(self._last_elapsed_s, 0.0)
            else:
                previous = np.asarray(reference, dtype=np.uint64)
                displayed = np.zeros(current.shape, dtype=np.uint64)
                increasing = current >= previous
                np.subtract(current, previous, out=displayed, where=increasing)
                self._display_interval_s = max(
                    self._last_elapsed_s - reference_elapsed_s,
                    0.0,
                )
        else:
            displayed = accumulated
            self._display_interval_s = self._last_elapsed_s

        self._display_histogram = displayed
        self._differential_reference_histogram = accumulated.copy()
        self._differential_reference_elapsed_s = self._last_elapsed_s
        MCAController._append_roi_history_sample(self, displayed)
        channels = np.arange(len(displayed) + 1)
        self._hist_curve.setData(channels, displayed)
        if self._roi.isVisible() and not self._roi_dragging:
            self._update_roi_stats()

    def _reset_histogram_difference_reference(self) -> None:
        self._differential_reference_histogram = None
        self._differential_reference_elapsed_s = 0.0
        self._display_interval_s = 0.0

    def set_differential_histogram(self, differential: bool) -> None:
        """Select accumulated or per-refresh histogram presentation."""
        differential = bool(differential)
        mode_changed = differential != self._differential_histogram_enabled
        self._differential_histogram_enabled = differential
        self._histogram_y_label.setText("Counts / refresh" if differential else "Counts")
        accumulated = self._last_histogram
        if accumulated is None or len(accumulated) == 0:
            self._display_histogram = None
            MCAController._reset_histogram_difference_reference(self)
            self._hist_curve.setData([], [])
        else:
            self._differential_reference_histogram = accumulated.copy()
            self._differential_reference_elapsed_s = self._last_elapsed_s
            self._display_interval_s = 0.0 if differential else self._last_elapsed_s
            self._display_histogram = (
                np.zeros(accumulated.shape, dtype=np.uint64) if differential else accumulated
            )
            self._hist_curve.setData(
                np.arange(len(self._display_histogram) + 1),
                self._display_histogram,
            )
        if self._roi.isVisible() and not self._roi_dragging:
            self._update_roi_stats()
        if mode_changed:
            MCAController._restart_roi_history_trace(self)

    def _reset_quality_on_start(self, active: bool) -> None:
        if active:
            self._dose_epoch_ns = time.monotonic_ns()
            self.quality_label.clear()
            self.quality_label.hide()

    def _update_quality(self, rb: MCAReadback) -> None:
        # Flags from existing polls only. A nonzero counter cannot by itself
        # diagnose the cause (see QA c764901 findings D1, D4, D8, D15–17).
        issues: list[str] = []
        if rb.throughput_error or rb.events_lost:
            issues.append("Throughput error or event loss. Check stream continuity and rate")
        if rb.pulse_overrange or rb.energy_overrange:
            issues.append("Pulse or energy overrange. Check gain, baseline and energy scale")
        if rb.energy_estimation_error:
            issues.append("Energy errors. Check pulse spacing and frame length")
        if rb.pulse_pileup:
            issues.append("Pile-up recorded. Check pulse overlap and trigger shaping")
        prefix = "Replay" if self._session_replay_active else "MCA"
        message = f"{prefix}  ·  " + "  ·  ".join(issues) if issues else ""
        if message != self.quality_label.text():
            self.quality_label.setText(message)
            self.quality_label.setVisible(bool(message))

    def _update_statistics(self, rb: MCAReadback) -> None:
        self._last_elapsed_s = rb.elapsed_time / 10.0
        self.ui.lblCountRate.setText(str(rb.count_rate))
        self.ui.lblDeadTime.setText(f"{rb.pulse_deadtime_ms:.6f}")
        # Readback dead time is milliseconds; elapsed status is deciseconds.
        # Convert both to seconds before taking their ratio. Do not clamp an
        # inconsistent snapshot to 100% and hide a counter/unit problem.
        self.ui.lblDeadTimePercent.setText(
            f"{100.0 * (rb.pulse_deadtime_ms / 1000.0) / self._last_elapsed_s:.2f}"
            if self._last_elapsed_s > 0.0
            else "N/A"
        )
        self.ui.lblElapsedTime.setText(f"{rb.elapsed_time / 10:.1f}")
        self.ui.lblEventsLost.setText("N/A" if rb.events_lost is None else str(rb.events_lost))
        self.ui.lblPulsePileup.setText(str(rb.pulse_pileup))
        self.ui.lblPulseOverrange.setText(str(rb.pulse_overrange))
        self.ui.lblEnergyOverrange.setText(str(rb.energy_overrange))
        self.ui.lblEnergyEstErr.setText(str(rb.energy_estimation_error))
        self.ui.lblThroughputErr.setText(str(rb.throughput_error))
        self._update_quality(rb)
