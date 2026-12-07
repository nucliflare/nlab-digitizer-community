from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Mapping

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QWidget

from nlab.analysis.dose_calibration import PsuDoseCalibrationSnapshot
from nlab.hardware.digitizer.hv import HV_PARAMETER_SPECS, HVParam, HVSupply
from nlab.hardware.digitizer.scope import RangeSpec, choice_default, range_spec
from nlab.ui.ui_psu_view import Ui_PSUView
from nlab.views import theme
from nlab.views.panel_status import PanelStatus
from nlab.views.responsive_layout import configure_psu_layout
from nlab.views.spec_binding import bind_double_spinbox
from nlab.workers.base_worker import pause_requests
from nlab.workers.psu_worker import PSUReadback, PSUWorker
from nlab.workers.worker_thread import create_worker_thread, join_worker_thread

log = logging.getLogger(__name__)


def _range_spec(param: HVParam) -> RangeSpec:
    return range_spec(HV_PARAMETER_SPECS, param)


def _choice_default(param: HVParam) -> int:
    return choice_default(HV_PARAMETER_SPECS, param)


class PSUController(QWidget):
    """View + controller for a single channel's power supply (IDS subsystem).

    Loaded from ui_psu_view.ui.  Accepts an HVSupply instance which wraps
    the IDS IIO backend for SiPM/HV bias and temperature monitoring.
    """

    session_readback = Signal(object)
    connection_lost = Signal(str)
    """The board connection was lost; carries the transport error message."""

    def __init__(self, hv: HVSupply, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hv = hv
        self.status = PanelStatus(self)
        self._last_monitor_error = ""
        self.ui = Ui_PSUView()
        self.ui.setupUi(self)
        self._control_scroll = configure_psu_layout(self, self.ui)

        self._sipm_available = hv.sipm_available()
        self._set_sipm_controls_visible(self._sipm_available)

        self._ts: deque[float] = deque()
        self._voltages: deque[float] = deque()

        self._worker: PSUWorker | None = None
        self._worker_thread: QThread | None = None
        self._worker_stop_requested = False
        self._replay_hardware_interlocked = False
        self._session_replay_active = False
        self._replay_resume_monitoring = False
        self._latest_readback: PSUReadback | None = None

        self._setup_plot()
        self._apply_parameter_specs()
        self._send_defaults()
        self._load_hardware_state()
        self._connect_signals()

    def _set_sipm_controls_visible(self, visible: bool) -> None:
        """Show the SiPM groups; hidden groups take no space in the control column."""
        self.ui.groupSipm.setVisible(visible)
        self.ui.groupSipmCompens.setVisible(visible)

    # ------------------------------------------------------------------
    # Plot setup
    # ------------------------------------------------------------------

    def _setup_plot(self) -> None:
        self.ui.plotHvVoltage.setBackground(theme.colors().plot_background)
        self.ui.plotHvVoltage.showGrid(x=True, y=True, alpha=0.2)
        self.ui.plotHvVoltage.setLabel("left", "HV Voltage", units="V")
        self.ui.plotHvVoltage.setLabel("bottom", "Time", units="s")
        self._plot_curve = self.ui.plotHvVoltage.plot(pen=pg.mkPen("#e04040", width=2))

    # ------------------------------------------------------------------
    # Spec application — runs before signals are connected
    # ------------------------------------------------------------------

    def _apply_parameter_specs(self) -> None:
        def apply(spinbox: QDoubleSpinBox, spec: RangeSpec) -> None:
            # Physical HV/SiPM settings accept values between grid steps.
            bind_double_spinbox(spinbox, spec, snap_to_step=False)

        apply(self.ui.spinHvVoltage, _range_spec(HVParam.HV_VOLTAGE))
        apply(self.ui.spinHvCompensCt, _range_spec(HVParam.HV_COMPENS_CT))
        apply(self.ui.spinHvCompensTref, _range_spec(HVParam.HV_COMPENS_TREF))

        if self._sipm_available:
            apply(self.ui.spinSipmVoltage, _range_spec(HVParam.SIPM_VOLTAGE))
            apply(self.ui.spinSipmCompensCt, _range_spec(HVParam.SIPM_COMPENS_CT))
            apply(self.ui.spinSipmCompensTref, _range_spec(HVParam.SIPM_COMPENS_TREF))

    # ------------------------------------------------------------------
    # Write defaults to hardware, then read back
    # ------------------------------------------------------------------

    def _send_defaults(self) -> None:
        try:
            self.hv.set_hv_voltage(_range_spec(HVParam.HV_VOLTAGE).default)
            self.hv.set_hv_compens_ct(_range_spec(HVParam.HV_COMPENS_CT).default)
            self.hv.set_hv_compens_tref(_range_spec(HVParam.HV_COMPENS_TREF).default)
            self.hv.set_hv_compens_mode(_choice_default(HVParam.HV_COMPENS_MODE))
            self.hv.set_temp_digital_enable(_choice_default(HVParam.TEMP_DIGITAL_ENABLE))
            if self._sipm_available:
                self.hv.set_sipm_enable(_choice_default(HVParam.SIPM_ENABLE))
                self.hv.set_sipm_voltage(_range_spec(HVParam.SIPM_VOLTAGE).default)
                self.hv.set_sipm_compens_ct(_range_spec(HVParam.SIPM_COMPENS_CT).default)
                self.hv.set_sipm_compens_tref(_range_spec(HVParam.SIPM_COMPENS_TREF).default)
                self.hv.set_sipm_compens_mode(_choice_default(HVParam.SIPM_COMPENS_MODE))
        except Exception:
            log.exception("Failed to send HV defaults")

    def _load_hardware_state(self) -> None:
        try:
            hv_voltage = self.hv.get_hv_adc_voltage()
            hv_compens_output = self.hv.get_hv_compens_output()
            temp_analog = self.hv.get_temp_analog()
            temp_digital = self.hv.get_temp_digital()
            temp_digital_status = self.hv.get_temp_digital_status()
            ads_temp = self.hv.get_ads_temp()
            sipm_voltage: float | None = None
            sipm_current: float | None = None
            sipm_overload: int | None = None
            sipm_compens_output: float | None = None

            self.ui.spinHvVoltage.setValue(hv_voltage)
            self.ui.lblHvVoltage.setText(f"{hv_voltage:.1f}")
            self.ui.lblHvCompensOutput.setText(f"{hv_compens_output:.1f}")

            self.ui.lblTempAnalog.setText(f"{temp_analog:.1f}")
            self.ui.lblTempDigital.setText(f"{temp_digital:.1f}")
            self.ui.lblTempDigitalStatus.setText(str(temp_digital_status))
            self.ui.lblAdsTemp.setText(f"{ads_temp:.1f}")

            if self._sipm_available:
                sipm_voltage = self.hv.get_sipm_adc_voltage()
                sipm_current = self.hv.get_sipm_adc_current()
                sipm_overload = self.hv.get_sipm_overload()
                sipm_compens_output = self.hv.get_sipm_compens_output()
                self.ui.spinSipmVoltage.setValue(sipm_voltage)
                self.ui.lblSipmVoltage.setText(f"{sipm_voltage:.2f}")
                self.ui.lblSipmCurrent.setText(f"{sipm_current:.4f}")
                self.ui.lblSipmOverload.setText(str(sipm_overload))
                self.ui.lblSipmCompensOutput.setText(f"{sipm_compens_output:.2f}")
            self._latest_readback = PSUReadback(
                timestamp=0.0,
                hv_voltage=hv_voltage,
                hv_compens_output=hv_compens_output,
                temp_analog=temp_analog,
                temp_digital=temp_digital,
                temp_digital_status=temp_digital_status,
                ads_temp=ads_temp,
                sipm_voltage=sipm_voltage,
                sipm_current=sipm_current,
                sipm_overload=sipm_overload,
                sipm_compens_output=sipm_compens_output,
            )
        except Exception:
            log.exception("Failed to read initial HV state")

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        ui = self.ui
        hv = self.hv
        write = self._write_hv_setting
        if self._sipm_available:
            ui.cbSipmEnable.toggled.connect(
                lambda v: write(
                    "PSU: sipm_enable=%s", v, lambda on: hv.set_sipm_enable(int(on))
                )
            )
            ui.spinSipmVoltage.editingFinished.connect(self._on_sipm_voltage_changed)
            ui.comboSipmCompensMode.currentIndexChanged.connect(
                lambda i: write("PSU: sipm_compens_mode=%d", i, hv.set_sipm_compens_mode)
            )
            ui.spinSipmCompensCt.editingFinished.connect(
                lambda: write(
                    "PSU: sipm_compens_ct=%.4f",
                    ui.spinSipmCompensCt.value(),
                    hv.set_sipm_compens_ct,
                )
            )
            ui.spinSipmCompensTref.editingFinished.connect(
                lambda: write(
                    "PSU: sipm_compens_tref=%.2f",
                    ui.spinSipmCompensTref.value(),
                    hv.set_sipm_compens_tref,
                )
            )

        ui.spinHvVoltage.editingFinished.connect(self._on_hv_voltage_changed)

        ui.comboHvCompensMode.currentIndexChanged.connect(
            lambda i: write("PSU: hv_compens_mode=%d", i, hv.set_hv_compens_mode)
        )
        ui.spinHvCompensCt.editingFinished.connect(
            lambda: write(
                "PSU: hv_compens_ct=%.4f", ui.spinHvCompensCt.value(), hv.set_hv_compens_ct
            )
        )
        ui.spinHvCompensTref.editingFinished.connect(
            lambda: write(
                "PSU: hv_compens_tref=%.2f",
                ui.spinHvCompensTref.value(),
                hv.set_hv_compens_tref,
            )
        )

        ui.comboTempDigitalEnable.currentIndexChanged.connect(
            lambda i: write("PSU: temp_digital_enable=%d", i, hv.set_temp_digital_enable)
        )

        self.ui.btnStartMonitor.clicked.connect(self._on_start_monitor)
        self.ui.btnStopMonitor.clicked.connect(self._on_stop_monitor)
        self.ui.spinRefreshRate.valueChanged.connect(self._on_refresh_rate_changed)

    def _apply_hardware_write(self, write: Callable[[], object]) -> None:
        if self._replay_hardware_interlocked:
            return
        write()

    def _write_hv_setting[V](self, message: str, value: V, setter: Callable[[V], None]) -> None:
        """Log and apply one GUI-driven IDS write unless replay owns the hardware."""

        def write() -> None:
            log.debug(message, value)
            setter(value)

        self._apply_hardware_write(write)

    def set_replay_hardware_interlock(
        self,
        enabled: bool,
        *,
        resume_background: bool = True,
    ) -> None:
        enabled = bool(enabled)
        if enabled and not self._replay_hardware_interlocked:
            self._session_replay_active = True
            self._replay_resume_monitoring = self._worker_thread is not None
            self.stop_monitor_sync()
        self._replay_hardware_interlocked = enabled
        for widget in (
            self.ui.groupSipm,
            self.ui.groupSipmCompens,
            self.ui.groupHv,
            self.ui.groupHvCompens,
            self.ui.comboTempDigitalEnable,
        ):
            widget.setEnabled(not enabled)
        self.ui.btnStartMonitor.setEnabled(not enabled and self._worker_thread is None)
        self.ui.btnStopMonitor.setEnabled(not enabled and self._worker_thread is not None)
        if not enabled:
            self._session_replay_active = False
            resume = self._replay_resume_monitoring and resume_background
            self._replay_resume_monitoring = False
            if resume:
                QTimer.singleShot(0, self._on_start_monitor)

    # ------------------------------------------------------------------
    # Monitoring start / stop
    # ------------------------------------------------------------------

    def _on_start_monitor(self) -> None:
        if self._replay_hardware_interlocked:
            return
        self._ts.clear()
        self._voltages.clear()

        interval_ms = self.ui.spinRefreshRate.value()
        self._worker = PSUWorker(
            self.hv,
            read_sipm=self._sipm_available,
            interval_ms=interval_ms,
        )
        self._worker.set_initial_paused(pause_requests(self).active)
        self._worker_stop_requested = False
        self._worker_thread = create_worker_thread(
            self, self._worker, on_finished=self._on_monitor_finished,
        )
        self._worker.readback.connect(self._on_readback)
        self._worker.error.connect(self._on_monitor_error)

        self.ui.btnStartMonitor.setEnabled(False)
        self.ui.btnStopMonitor.setEnabled(True)
        self.status.setText("")
        self._worker_thread.start()
        log.info(
            "PSU: monitoring started (interval %d ms, sipm=%s)", interval_ms, self._sipm_available
        )

    def set_readbacks_paused(self, reason: str, paused: bool) -> None:
        """Pause or resume HV/temperature readback polling for *reason*.

        Readbacks only; HV setpoints and safety writes are never affected.
        """
        requests = pause_requests(self)
        if not requests.update(reason, paused):
            return
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.set_paused.emit(requests.active)
        log.info("PSU: readbacks %s (%s)", "paused" if requests.active else "resumed", reason)

    def _on_stop_monitor(self) -> None:
        self.request_monitor_stop()
        self.ui.btnStartMonitor.setEnabled(True)
        self.ui.btnStopMonitor.setEnabled(False)
        log.info("PSU: monitoring stop requested")

    def _on_monitor_error(self, message: str) -> None:
        self._last_monitor_error = message
        self.status.setText(f"PSU readback failed: {message}")

    def _on_monitor_finished(self, thread: QThread) -> None:
        if thread is not self._worker_thread:
            return  # an earlier monitor; a restarted one is running
        stopped_by_worker = not self._worker_stop_requested
        self._worker = None
        self._worker_thread = None
        self._worker_stop_requested = False
        if stopped_by_worker:
            # The worker only ends itself when the board connection is gone.
            self.ui.btnStartMonitor.setEnabled(True)
            self.ui.btnStopMonitor.setEnabled(False)
            self.status.setText(
                "PSU monitoring stopped: the connection to the board was lost. "
                "Use Connection → Reconnect Device to resume."
            )
            log.warning("PSU: monitoring stopped after the board connection was lost")
            self.connection_lost.emit(self._last_monitor_error or "PSU readback stopped")
            return
        log.info("PSU: monitoring stopped")

    def request_monitor_stop(self) -> None:
        """Ask the PSU monitor to stop without waiting for its QThread."""
        if self._worker_stop_requested:
            return
        self._worker_stop_requested = True
        worker = self._worker
        if worker is None:
            return
        try:
            worker.request_stop.emit()
        except RuntimeError:
            log.debug("PSU worker was already deleted during shutdown")

    def stop_monitor_sync(self) -> None:
        """Blocking stop for use during application shutdown only."""
        thread = self._worker_thread
        self.request_monitor_stop()
        join_worker_thread(thread, label="PSU monitor")
        self._worker_thread = None
        self._worker = None
        self._worker_stop_requested = False

    def _on_refresh_rate_changed(self, value: int) -> None:
        if self._worker is not None:
            self._worker.change_interval.emit(value)

    def _on_hv_voltage_changed(self) -> None:
        if self._replay_hardware_interlocked:
            return
        val = self.ui.spinHvVoltage.value()
        log.debug("PSU: hv_voltage=%.2f", val)
        self.hv.set_hv_voltage(val)
        if self._worker is None:
            readback = self.hv.get_hv_adc_voltage()
            self.ui.lblHvVoltage.setText(f"{readback:.1f}")
            log.debug("PSU: hv readback=%.1f", readback)

    def _on_sipm_voltage_changed(self) -> None:
        if self._replay_hardware_interlocked:
            return
        val = self.ui.spinSipmVoltage.value()
        log.debug("PSU: sipm_voltage=%.3f", val)
        self.hv.set_sipm_voltage(val)
        if self._worker is None:
            readback = self.hv.get_sipm_adc_voltage()
            self.ui.lblSipmVoltage.setText(f"{readback:.2f}")
            log.debug("PSU: sipm readback=%.2f", readback)

    def hardware_configuration_settings(self) -> dict[str, int | float]:
        """Return all IDS setpoint widgets (the backend exposes no getters)."""
        settings: dict[str, int | float] = {
            "hv_voltage": self.ui.spinHvVoltage.value(),
            "hv_compens_ct": self.ui.spinHvCompensCt.value(),
            "hv_compens_tref": self.ui.spinHvCompensTref.value(),
            "hv_compens_mode": self.ui.comboHvCompensMode.currentIndex(),
            "temp_digital_enable": self.ui.comboTempDigitalEnable.currentIndex(),
        }
        if self._sipm_available:
            settings.update(
                {
                    "sipm_enable": int(self.ui.cbSipmEnable.isChecked()),
                    "sipm_voltage": self.ui.spinSipmVoltage.value(),
                    "sipm_compens_ct": self.ui.spinSipmCompensCt.value(),
                    "sipm_compens_tref": self.ui.spinSipmCompensTref.value(),
                    "sipm_compens_mode": self.ui.comboSipmCompensMode.currentIndex(),
                }
            )
        return settings

    def populate_hardware_configuration_settings(self, settings: object) -> None:
        """Populate write-only IDS controls after their values are applied."""
        if not isinstance(settings, dict):
            return
        widgets = {
            "hv_voltage": self.ui.spinHvVoltage,
            "hv_compens_ct": self.ui.spinHvCompensCt,
            "hv_compens_tref": self.ui.spinHvCompensTref,
            "hv_compens_mode": self.ui.comboHvCompensMode,
            "temp_digital_enable": self.ui.comboTempDigitalEnable,
            "sipm_enable": self.ui.cbSipmEnable,
            "sipm_voltage": self.ui.spinSipmVoltage,
            "sipm_compens_ct": self.ui.spinSipmCompensCt,
            "sipm_compens_tref": self.ui.spinSipmCompensTref,
            "sipm_compens_mode": self.ui.comboSipmCompensMode,
        }
        for name, value in settings.items():
            widget = widgets.get(name)
            if widget is None:
                continue
            widget.blockSignals(True)
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                widget.setCurrentIndex(int(value))
            elif isinstance(widget, QDoubleSpinBox):
                widget.setValue(float(value))
            widget.blockSignals(False)

    def configuration_settings(self) -> dict[str, int]:
        return {
            "refresh_interval_ms": self.ui.spinRefreshRate.value(),
            "plot_time_range_s": self.ui.spinTimeRange.value(),
        }

    def apply_configuration_settings(self, settings: object) -> None:
        if not isinstance(settings, dict):
            return
        if "refresh_interval_ms" in settings:
            self.ui.spinRefreshRate.setValue(int(settings["refresh_interval_ms"]))
        if "plot_time_range_s" in settings:
            self.ui.spinTimeRange.setValue(int(settings["plot_time_range_s"]))

    # ------------------------------------------------------------------
    # Readback handling (main thread, via signal)
    # ------------------------------------------------------------------

    def _on_readback(self, rb: PSUReadback) -> None:
        if self._session_replay_active:
            return
        signal = getattr(self, "session_readback", None)
        if signal is not None:
            signal.emit(rb)
        self._display_readback(rb)

    def _display_readback(self, rb: PSUReadback) -> None:
        self._latest_readback = rb
        time_range = self.ui.spinTimeRange.value()

        self._ts.append(rb.timestamp)
        self._voltages.append(rb.hv_voltage)

        cutoff = rb.timestamp - time_range
        while self._ts and self._ts[0] < cutoff:
            self._ts.popleft()
            self._voltages.popleft()

        self._update_plot()
        self._update_readback_labels(rb)

    def dose_calibration_snapshot(self) -> PsuDoseCalibrationSnapshot:
        """Return non-blocking bias and temperature values for CSV logging."""
        readback = self._latest_readback
        return PsuDoseCalibrationSnapshot(
            hv_setpoint_v=float(self.ui.spinHvVoltage.value()),
            hv_readback_v=None if readback is None else float(readback.hv_voltage),
            sipm_setpoint_v=(
                float(self.ui.spinSipmVoltage.value()) if self._sipm_available else None
            ),
            sipm_readback_v=(
                None if readback is None or readback.sipm_voltage is None
                else float(readback.sipm_voltage)
            ),
            mcp3564_temperature_c=(
                None if readback is None else float(readback.temp_analog)
            ),
            temperature_digital_c=(
                None if readback is None else float(readback.temp_digital)
            ),
            ads5407_temperature_raw=(
                None if readback is None else float(readback.ads_temp)
            ),
        )

    def begin_session_replay(self) -> None:
        self._session_replay_active = True
        self._ts.clear()
        self._voltages.clear()
        self._plot_curve.setData([], [])

    def display_session_replay_readback(self, values: Mapping[str, object]) -> None:
        """Render one recorded PSU sample without emitting it as live telemetry."""

        def required_number(name: str) -> int | float:
            value = values.get(name)
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise ValueError(f"PSU replay field {name} is not numeric")
            return value

        def optional_float(name: str) -> float | None:
            value = values.get(name)
            if value is None:
                return None
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise ValueError(f"PSU replay field {name} is not numeric")
            return float(value)

        def optional_int(name: str) -> int | None:
            value = values.get(name)
            if value is None:
                return None
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise ValueError(f"PSU replay field {name} is not numeric")
            return int(value)

        readback = PSUReadback(
            timestamp=float(required_number("timestamp")),
            hv_voltage=float(required_number("hv_voltage")),
            hv_compens_output=float(required_number("hv_compens_output")),
            temp_analog=float(required_number("temp_analog")),
            temp_digital=float(required_number("temp_digital")),
            temp_digital_status=int(required_number("temp_digital_status")),
            ads_temp=float(required_number("ads_temp")),
            sipm_voltage=optional_float("sipm_voltage"),
            sipm_current=optional_float("sipm_current"),
            sipm_overload=optional_int("sipm_overload"),
            sipm_compens_output=optional_float("sipm_compens_output"),
        )
        recorded_sipm = all(
            value is not None
            for value in (
                readback.sipm_voltage,
                readback.sipm_current,
                readback.sipm_overload,
                readback.sipm_compens_output,
            )
        )
        self._set_sipm_controls_visible(recorded_sipm)
        self._display_readback(readback)

    def end_session_replay(self) -> None:
        self._session_replay_active = False
        self._set_sipm_controls_visible(self._sipm_available)

    def _update_plot(self) -> None:
        if not self._ts:
            return
        t = np.array(self._ts)
        v = np.array(self._voltages)
        self._plot_curve.setData(t, v)
        vb = self.ui.plotHvVoltage.getViewBox()
        vb.setXRange(t[-1] - self.ui.spinTimeRange.value(), t[-1], padding=0.02)

    def _update_readback_labels(self, rb: PSUReadback) -> None:
        if self._sipm_available and all(
            value is not None
            for value in (
                rb.sipm_voltage,
                rb.sipm_current,
                rb.sipm_overload,
                rb.sipm_compens_output,
            )
        ):
            self.ui.lblSipmVoltage.setText(f"{rb.sipm_voltage:.2f}")
            self.ui.lblSipmCurrent.setText(f"{rb.sipm_current:.4f}")
            self.ui.lblSipmOverload.setText(str(rb.sipm_overload))
            self.ui.lblSipmCompensOutput.setText(f"{rb.sipm_compens_output:.2f}")

        self.ui.lblHvVoltage.setText(f"{rb.hv_voltage:.1f}")
        self.ui.lblHvCompensOutput.setText(f"{rb.hv_compens_output:.1f}")

        self.ui.lblTempAnalog.setText(f"{rb.temp_analog:.1f}")
        self.ui.lblTempDigital.setText(f"{rb.temp_digital:.1f}")
        self.ui.lblTempDigitalStatus.setText(str(rb.temp_digital_status))
        self.ui.lblAdsTemp.setText(f"{rb.ads_temp:.1f}")
