from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Callable, Mapping

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QWidget

from nlab.analysis.dose_calibration import PsuDoseCalibrationSnapshot
from nlab.hardware.digitizer.hv import HV_PARAMETER_SPECS, HVParam, HVSupply
from nlab.hardware.digitizer.scope import RangeSpec, range_spec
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


_PROBE_COMPENSATION_INDEX = 1


def _temperature_text(value: float) -> str:
    """A missing sensor reads NaN; show a dash rather than "nan"."""
    return "—" if math.isnan(value) else f"{value:.1f}"


class PSUController(QWidget):
    """View + controller for a single channel's power supply (IDS subsystem).

    Loaded from ui_psu_view.ui.  Accepts an HVSupply instance which wraps
    the IDS IIO backend for SiPM/HV bias and temperature monitoring.

    Opening the panel writes nothing: it shows the supply's requested voltage
    and output state as found. Only HV ON drives the output; HV OFF latches.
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
        self._resume_timer = QTimer(self)
        self._resume_timer.setSingleShot(True)
        self._resume_timer.timeout.connect(self._on_start_monitor)
        self._latest_readback: PSUReadback | None = None
        self._probe_temperature_available = False
        self._hv_compens_mode_index = 0

        self._setup_plot()
        self._apply_parameter_specs()
        self._configure_compensation_modes()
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
    # Read the supply's state; opening the panel writes nothing
    # ------------------------------------------------------------------

    def _configure_compensation_modes(self) -> None:
        """Offer probe compensation only when this channel has a probe sensor."""
        try:
            available = self.hv.probe_temperature_available()
        except Exception:
            log.exception("Failed to check the HV probe temperature sensor")
            available = False
        self._probe_temperature_available = available
        model = self.ui.comboHvCompensMode.model()
        if isinstance(model, QStandardItemModel):
            item = model.item(_PROBE_COMPENSATION_INDEX)
            if item is not None:
                item.setEnabled(available)
                item.setToolTip(
                    "" if available else
                    "This channel has no probe TMP117 (cha_temp/chb_temp); "
                    "board temperatures are not substituted."
                )

    def _load_hardware_state(self) -> None:
        try:
            self._show_hv_output_state(self.hv.get_hv_output_enabled())
            setpoint = self.hv.get_hv_voltage_setpoint()
            self.ui.spinHvVoltage.blockSignals(True)
            self.ui.spinHvVoltage.setValue(setpoint)
            self.ui.spinHvVoltage.blockSignals(False)
        except Exception:
            log.exception("Failed to read the HV setpoint and output state")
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

            self.ui.lblHvVoltage.setText(f"{hv_voltage:.1f}")
            self.ui.lblHvCompensOutput.setText(f"{hv_compens_output:.1f}")

            self.ui.lblTempAnalog.setText(_temperature_text(temp_analog))
            self.ui.lblTempDigital.setText(_temperature_text(temp_digital))
            self.ui.lblTempDigitalStatus.setText(
                "present" if temp_digital_status else "absent"
            )
            self.ui.lblAdsTemp.setText(f"{ads_temp:.0f}")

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
        ui.btnHvOn.clicked.connect(lambda: self._on_hv_output_requested(True))
        ui.btnHvOff.clicked.connect(lambda: self._on_hv_output_requested(False))

        ui.comboHvCompensMode.currentIndexChanged.connect(self._on_hv_compens_mode_changed)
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

    def _write_hv_setting[V](self, message: str, value: V, setter: Callable[[V], None]) -> bool:
        """Log and apply one GUI-driven IDS write unless replay owns the hardware.

        A rejected write (for example a failed probe-temperature read) is
        reported in the panel; the backend keeps its previous value.
        """

        def write() -> None:
            log.debug(message, value)
            setter(value)

        try:
            self._apply_hardware_write(write)
        except Exception as exc:
            log.exception("PSU setting rejected")
            self.status.setText(f"HV setting not applied: {exc}")
            return False
        return True

    def refresh_output_state(self) -> None:
        self._show_hv_output_state(self.hv.get_hv_output_enabled())

    def _show_hv_output_state(self, enabled: bool) -> None:
        if self.hv.off_unconfirmed is True:
            self.ui.lblHvOutputState.setText("OFF unconfirmed")
            self.ui.btnHvOn.setEnabled(False)
            self.ui.btnHvOff.setEnabled(True)
            return
        self.ui.lblHvOutputState.setText("ON" if enabled else "OFF")
        self.ui.btnHvOn.setEnabled(not enabled and not self._replay_hardware_interlocked)
        # OFF stays available during replay: it only ever removes drive.
        self.ui.btnHvOff.setEnabled(enabled)

    def _on_hv_output_requested(self, enabled: bool) -> None:
        if enabled and (self._replay_hardware_interlocked or self.hv.off_unconfirmed is True):
            return
        state = "ON" if enabled else "OFF"
        try:
            self.hv.set_hv_output_enabled(enabled)
        except Exception as exc:
            log.exception("PSU: HV output %s failed", state)
            self.status.setText(f"HV {state} failed: {exc}")
        else:
            log.info("PSU: HV output %s", state)
            self.status.setText("")
        try:
            self._show_hv_output_state(self.hv.get_hv_output_enabled())
        except Exception:
            log.exception("Failed to read the HV output state")
        if self._worker is None:
            self._refresh_hv_output_labels()

    def _refresh_hv_output_labels(self) -> None:
        try:
            self.ui.lblHvCompensOutput.setText(f"{self.hv.get_hv_compens_output():.1f}")
            self.ui.lblHvVoltage.setText(f"{self.hv.get_hv_adc_voltage():.1f}")
        except Exception:
            log.exception("PSU: HV readback after an output change failed")

    def _on_hv_compens_mode_changed(self, index: int) -> None:
        if self._write_hv_setting(
            "PSU: hv_compens_mode=%d", index, self.hv.set_hv_compens_mode,
        ):
            self._hv_compens_mode_index = index
            return
        combo = self.ui.comboHvCompensMode
        combo.blockSignals(True)
        combo.setCurrentIndex(self._hv_compens_mode_index)
        combo.blockSignals(False)

    def set_replay_hardware_interlock(
        self,
        enabled: bool,
        *,
        resume_background: bool = True,
    ) -> None:
        enabled = bool(enabled)
        if enabled and not self._replay_hardware_interlocked:
            self._session_replay_active = True
            self._replay_resume_monitoring = (
                self._worker_thread is not None or self._resume_timer.isActive()
            )
            self.stop_monitor_sync()
        self._replay_hardware_interlocked = enabled
        for widget in (
            self.ui.groupSipm,
            self.ui.groupSipmCompens,
            self.ui.spinHvVoltage,
            self.ui.groupHvCompens,
            self.ui.comboTempDigitalEnable,
        ):
            widget.setEnabled(not enabled)
        try:
            self._show_hv_output_state(self.hv.get_hv_output_enabled())
        except Exception:
            log.exception("Failed to read the HV output state")
        self.ui.btnStartMonitor.setEnabled(not enabled and self._worker_thread is None)
        self.ui.btnStopMonitor.setEnabled(not enabled and self._worker_thread is not None)
        if not enabled:
            self._session_replay_active = False
            resume = self._replay_resume_monitoring and resume_background
            self._replay_resume_monitoring = False
            if resume:
                self._resume_timer.start(0)

    # ------------------------------------------------------------------
    # Monitoring start / stop
    # ------------------------------------------------------------------

    def _on_start_monitor(self) -> None:
        if self._replay_hardware_interlocked:
            return
        self._resume_timer.stop()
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
        self._resume_timer.stop()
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
        if not self._write_hv_setting("PSU: hv_voltage=%.2f", val, self.hv.set_hv_voltage):
            try:
                setpoint = self.hv.get_hv_voltage_setpoint()
            except Exception:
                log.exception("Failed to read the HV setpoint")
                return
            self.ui.spinHvVoltage.blockSignals(True)
            self.ui.spinHvVoltage.setValue(setpoint)
            self.ui.spinHvVoltage.blockSignals(False)
            return
        if self._worker is None:
            self._refresh_hv_output_labels()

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
        self._hv_compens_mode_index = self.ui.comboHvCompensMode.currentIndex()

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

        self.ui.lblTempAnalog.setText(_temperature_text(rb.temp_analog))
        self.ui.lblTempDigital.setText(_temperature_text(rb.temp_digital))
        self.ui.lblTempDigitalStatus.setText("present" if rb.temp_digital_status else "absent")
        self.ui.lblAdsTemp.setText(f"{rb.ads_temp:.0f}")
