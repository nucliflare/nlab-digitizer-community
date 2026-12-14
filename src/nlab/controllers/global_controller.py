from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import cast

from PySide6.QtCore import QSettings, QThread, QTime, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHeaderView, QTableWidgetItem, QWidget

from nlab import settings_keys
from nlab.analysis.dose_calibration import DigitizerTemperatureSnapshot
from nlab.hardware.digitizer.diagnostics import GlobalDiagnosticReading
from nlab.hardware.digitizer.digitizer import Digitizer
from nlab.hardware.digitizer.mca import MCA_PARAMETER_SPECS, MCAParam
from nlab.ui.ui_global_view import Ui_GlobalView
from nlab.views import theme
from nlab.views.responsive_layout import configure_global_layout
from nlab.workers.base_worker import pause_requests
from nlab.workers.global_diagnostics_worker import GlobalDiagnosticsWorker
from nlab.workers.temperature_correction_worker import (
    T_MAX,
    TemperatureCorrectionReadback,
    TemperatureCorrectionWorker,
    migrate_legacy_coefficient,
)
from nlab.workers.worker_thread import create_worker_thread, join_worker_thread

log = logging.getLogger(__name__)


class GlobalController(QWidget):
    """Global digitizer controls shared by every MCA channel."""

    _INTERVAL_SETTINGS_KEY = settings_keys.GLOBAL_DIAGNOSTICS_INTERVAL_MS
    _TEMPERATURE_INTERVAL_SETTINGS_KEY = settings_keys.GLOBAL_TEMPERATURE_INTERVAL_MS
    _TEMPERATURE_COEFFICIENT_SETTINGS_KEY = settings_keys.GLOBAL_TEMPERATURE_COEFFICIENT
    _TEMPERATURE_OFFSET_SETTINGS_KEY = settings_keys.GLOBAL_TEMPERATURE_OFFSET
    _TEMPERATURE_ENABLED_SETTINGS_KEY = settings_keys.GLOBAL_TEMPERATURE_ENABLED
    session_temperature_readback = Signal(object)
    session_diagnostics_readback = Signal(object)
    connection_lost = Signal(str)
    """The board connection was lost; carries the transport error message."""

    def __init__(
        self,
        devices: Sequence[Digitizer],
        channel_labels: Sequence[int | str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        if not devices:
            raise ValueError("GlobalController requires at least one digitizer channel")
        super().__init__(parent)

        # The first channel owns the shared sync core. Global diagnostics and
        # temperature correction may use any channel's IDS context because
        # IIO firmware can expose IDS hardware for only a subset of channels.
        self.device = next((device for device in devices if device.hv is not None), devices[0])
        self._devices = tuple(devices)
        self._channel_labels = tuple(
            channel_labels if channel_labels is not None else range(len(devices))
        )
        if len(self._channel_labels) != len(self._devices):
            raise ValueError("channel_labels must match the number of devices")
        self._sync = devices[0].mca.sync

        self.ui = Ui_GlobalView()
        self.ui.setupUi(self)
        configure_global_layout(self, self.ui)
        self.ui.tableDiagnostics.verticalHeader().setVisible(False)
        header = self.ui.tableDiagnostics.horizontalHeader()
        for column in range(self.ui.tableDiagnostics.columnCount()):
            header.setSectionResizeMode(
                column,
                QHeaderView.ResizeMode.ResizeToContents,
            )

        self._worker: GlobalDiagnosticsWorker | None = None
        self._worker_thread: QThread | None = None
        self._worker_stop_requested = False
        self._temperature_worker: TemperatureCorrectionWorker | None = None
        self._temperature_worker_thread: QThread | None = None
        self._temperature_worker_stop_requested = False
        self._replay_hardware_interlocked = False
        self._replay_resume_temperature_correction = False
        self._replay_resume_diagnostics = False
        self._session_replay_active = False
        self._latest_temperature_readback: TemperatureCorrectionReadback | None = None
        self._latest_diagnostics_readback: tuple[GlobalDiagnosticReading, ...] = ()
        self._reset_sync_for_initialization()
        compatible = all(device.mca_available() for device in self._devices)
        self._sync_available = compatible and self._load_sync_state()
        if not compatible:
            self.ui.groupSoftwareStart.setEnabled(False)
            self._set_sync_status(
                "Shared START disabled: MCA parameter ABI is unsupported.", error=True
            )
        self._load_settings()
        self._temperature_available = self.device.hv is not None and all(
            device.mca_available() for device in self._devices
        )
        self.ui.groupTemperatureCorrection.setEnabled(self._temperature_available)
        if not self._temperature_available:
            self._set_temperature_status(
                "Temperature correction unavailable: ADS5407 or MCA hardware is missing.",
                error=True,
            )
        self._connect_signals()
        self._start_diagnostics()
        if self._temperature_available and self.ui.cbTemperatureCorrectionEnabled.isChecked():
            self._start_temperature_correction()

    def _load_settings(self) -> None:
        settings = QSettings()
        value = cast(
            int,
            settings.value(self._INTERVAL_SETTINGS_KEY, 1000, type=int),
        )
        self.ui.spinDiagnosticsInterval.setValue(value)
        specs = MCA_PARAMETER_SPECS
        coefficient = cast(
            float,
            settings.value(
                self._TEMPERATURE_COEFFICIENT_SETTINGS_KEY,
                float(specs[MCAParam.TEMP_COEFF].default),
                type=float,
            ),
        )
        migrated = self._migrated_temperature_coefficient(coefficient, "saved settings")
        if migrated != coefficient:
            # One-time: the replaced value is stored so a later start is unchanged.
            settings.setValue(self._TEMPERATURE_COEFFICIENT_SETTINGS_KEY, migrated)
            coefficient = migrated
        offset = cast(
            int,
            settings.value(
                self._TEMPERATURE_OFFSET_SETTINGS_KEY,
                int(specs[MCAParam.TEMP_OFFSET].default),
                type=int,
            ),
        )
        interval = cast(
            int,
            settings.value(
                self._TEMPERATURE_INTERVAL_SETTINGS_KEY,
                1000,
                type=int,
            ),
        )
        enabled = cast(
            bool,
            settings.value(
                self._TEMPERATURE_ENABLED_SETTINGS_KEY,
                True,
                type=bool,
            ),
        )
        self.ui.spinTempCoeff.setValue(coefficient)
        self.ui.spinTempOffset.setValue(offset)
        self.ui.spinTemperatureInterval.setValue(interval)
        self.ui.cbTemperatureCorrectionEnabled.setChecked(enabled)
        self.ui.lblTemperatureMax.setText(f"{T_MAX:g} raw")

    def _load_sync_state(self) -> bool:
        try:
            source = self._sync.get_trig_src()
            enabled = self._sync.get_enable()
            software_state = self._sync.get_sw_trig()
        except Exception as exc:
            self.ui.groupSoftwareStart.setEnabled(False)
            self._set_sync_status(f"Trigger sync unavailable: {exc}", error=True)
            return False

        self.ui.comboSyncSource.blockSignals(True)
        self.ui.comboSyncSource.setCurrentIndex(source)
        self.ui.comboSyncSource.blockSignals(False)
        self.ui.cbSyncEnable.blockSignals(True)
        self.ui.cbSyncEnable.setChecked(enabled)
        self.ui.cbSyncEnable.blockSignals(False)
        self.ui.comboSyncSource.setEnabled(not enabled)
        self.ui.lblSoftwareState.setText("HIGH" if software_state else "LOW")
        self._set_sync_status("Shared trigger state loaded.")
        return True

    def _reset_sync_for_initialization(self) -> None:
        """Select software LOW with both processors stopped (ABI2 contract).

        start_enable=0 selects external bypass; it is not a common STOP.
        """
        if not all(device.mca_available() for device in self._devices):
            return
        try:
            for device in self._devices:
                if device.mca.dma_active():
                    raise RuntimeError("Close both list-mode buffers before shared START setup")
                device.mca.stop()
            self._sync.set_enable(False)
            self._sync.set_trig_src(0)
            self._sync.set_sw_trig(0)
            self._sync.set_enable(True)
        except Exception:
            log.warning("Could not prepare shared software LOW during startup", exc_info=True)

    def _require_sync_idle(self) -> None:
        if any(
            device.mca.get_global_enable() or device.mca.dma_active() for device in self._devices
        ):
            raise RuntimeError(
                "Stop both MCAs and close list DMA before changing shared START routing"
            )

    def _connect_signals(self) -> None:
        if self._sync_available:
            self.ui.comboSyncSource.currentIndexChanged.connect(
                self._on_sync_source_changed,
            )
            self.ui.cbSyncEnable.toggled.connect(self._on_sync_enable_changed)
            self.ui.btnPrepareSoftware.clicked.connect(self._prepare_software_sync)
            self.ui.btnSoftwareStart.clicked.connect(self._start_armed_channels)
            self.ui.btnSoftwareReset.clicked.connect(self._reset_software_level)
        if self._temperature_available:
            self.ui.spinTempCoeff.editingFinished.connect(
                self._on_temperature_coefficient_changed,
            )
            self.ui.spinTempOffset.editingFinished.connect(
                self._on_temperature_offset_changed,
            )
            self.ui.spinTemperatureInterval.valueChanged.connect(
                self._on_temperature_interval_changed,
            )
            self.ui.cbTemperatureCorrectionEnabled.toggled.connect(
                self._on_temperature_correction_toggled,
            )
        self.ui.spinDiagnosticsInterval.valueChanged.connect(
            self._on_diagnostics_interval_changed,
        )

    @staticmethod
    def _migrated_temperature_coefficient(coefficient: float, source: str) -> float:
        """Replace the superseded default base coefficient (nlab issue #6).

        Applies to QSettings and to configuration documents, including the
        automatic per-device snapshots, which would otherwise restore it.
        """
        migrated = migrate_legacy_coefficient(coefficient)
        if migrated != coefficient:
            log.info(
                "MCA temperature correction: %s held the former default base "
                "coefficient %g, which over-compensates by about 70 %%; using %g",
                source, coefficient, migrated,
            )
        return migrated

    def _set_temperature_status(self, message: str, *, error: bool = False) -> None:
        self.ui.lblTemperatureStatus.setText(message)
        color = theme.status_color(error=error)
        self.ui.lblTemperatureStatus.setStyleSheet(f"color: {color};")

    def _on_temperature_coefficient_changed(self) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        QSettings().setValue(
            self._TEMPERATURE_COEFFICIENT_SETTINGS_KEY,
            self.ui.spinTempCoeff.value(),
        )
        self._send_temperature_parameters()

    def _on_temperature_offset_changed(self) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        QSettings().setValue(
            self._TEMPERATURE_OFFSET_SETTINGS_KEY,
            self.ui.spinTempOffset.value(),
        )
        self._send_temperature_parameters()

    def _send_temperature_parameters(self) -> None:
        worker = self._temperature_worker
        if worker is not None:
            worker.change_parameters.emit(
                self.ui.spinTempCoeff.value(),
                self.ui.spinTempOffset.value(),
            )

    def _on_temperature_interval_changed(self, interval_ms: int) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        QSettings().setValue(
            self._TEMPERATURE_INTERVAL_SETTINGS_KEY,
            interval_ms,
        )
        if self._temperature_worker is not None:
            self._temperature_worker.change_interval.emit(interval_ms)

    def _on_temperature_correction_toggled(self, enabled: bool) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        QSettings().setValue(self._TEMPERATURE_ENABLED_SETTINGS_KEY, enabled)
        if enabled:
            self._start_temperature_correction()
        else:
            self._stop_temperature_correction_sync()
            self._set_temperature_status(
                "Temperature-correction loop disabled; the last correction remains applied.",
            )

    def _start_temperature_correction(self) -> None:
        if self._temperature_worker is not None:
            return
        hv = self.device.hv
        if hv is None:
            self._set_temperature_status(
                "Temperature correction unavailable: ADS5407 backend is missing.",
                error=True,
            )
            return
        worker = TemperatureCorrectionWorker(
            hv,
            [device.mca for device in self._devices],
            self.ui.spinTempCoeff.value(),
            self.ui.spinTempOffset.value(),
            self.ui.spinTemperatureInterval.value(),
        )
        worker.set_initial_paused(pause_requests(self).active)
        thread = create_worker_thread(self, worker, on_finished=self._on_temperature_finished)
        worker.readback.connect(self._on_temperature_readback)
        worker.error.connect(self._on_temperature_error)
        self._temperature_worker = worker
        self._temperature_worker_thread = thread
        self._temperature_worker_stop_requested = False
        thread.start()
        self._set_temperature_status("Temperature-correction loop started.")

    def _on_temperature_readback(
        self,
        readback: TemperatureCorrectionReadback,
    ) -> None:
        self._latest_temperature_readback = readback
        try:
            self.session_temperature_readback.emit(readback)
        except RuntimeError:
            # Some unit-level callers construct an uninitialized Qt wrapper.
            pass
        self.ui.lblAdsTemperature.setText(f"{readback.temperature:g} raw")
        self.ui.lblAppliedTempCoeff.setText(
            f"{readback.applied_coefficient:.9f}",
        )
        self.ui.lblAppliedTempOffset.setText(str(readback.applied_offset))
        self._set_temperature_status(
            f"Correction applied to {len(self._devices)} MCA channel(s).",
        )

    def begin_session_replay(self) -> None:
        self._session_replay_active = True
        self.ui.lblLastUpdate.setText("Session diagnostics replay ready.")
        self._set_temperature_status("Session temperature replay ready.")

    def display_session_replay_temperature(self, value: object) -> None:
        if not isinstance(value, Mapping):
            raise ValueError("temperature replay readback must be a mapping")
        readback = TemperatureCorrectionReadback(
            temperature=float(value["temperature"]),
            applied_coefficient=float(value["applied_coefficient"]),
            applied_offset=int(value["applied_offset"]),
        )
        self._latest_temperature_readback = readback
        self.ui.lblAdsTemperature.setText(f"{readback.temperature:g} raw")
        self.ui.lblAppliedTempCoeff.setText(f"{readback.applied_coefficient:.9f}")
        self.ui.lblAppliedTempOffset.setText(str(readback.applied_offset))
        self._set_temperature_status("Recorded temperature correction readback.")

    def display_session_replay_diagnostics(self, value: object) -> None:
        if not isinstance(value, list):
            raise ValueError("diagnostics replay readback must be a list")
        readings: list[GlobalDiagnosticReading] = []
        for item in value:
            if not isinstance(item, Mapping):
                raise ValueError("diagnostics replay entry must be a mapping")
            raw_value = item.get("value")
            if not isinstance(raw_value, int | float | bool):
                raise ValueError("diagnostics replay value must be numeric or boolean")
            healthy = item.get("healthy")
            readings.append(
                GlobalDiagnosticReading(
                    key=str(item.get("key", "")),
                    label=str(item.get("label", item.get("key", ""))),
                    value=raw_value,
                    unit=str(item.get("unit", "")),
                    precision=int(item.get("precision", 0)),
                    healthy=healthy if isinstance(healthy, bool) else None,
                )
            )
        self._display_diagnostics_readback(readings)
        self.ui.lblLastUpdate.setText("Recorded session")

    def finish_session_replay(self) -> None:
        if self._session_replay_active:
            self.ui.lblLastUpdate.setText("Session replay complete; final values held.")

    def end_session_replay(self) -> None:
        self._session_replay_active = False

    def _on_temperature_error(self, message: str) -> None:
        self._last_temperature_error = message
        self._set_temperature_status(
            f"Temperature-correction cycle failed: {message}",
            error=True,
        )

    def _on_temperature_finished(self, thread: QThread) -> None:
        if thread is not self._temperature_worker_thread:
            return  # an earlier worker; a restarted one is running
        stopped_by_worker = not self._temperature_worker_stop_requested
        self._temperature_worker = None
        self._temperature_worker_thread = None
        self._temperature_worker_stop_requested = False
        if stopped_by_worker:
            self.connection_lost.emit(
                getattr(self, "_last_temperature_error", "")
                or "temperature-correction loop stopped"
            )

    def _stop_temperature_correction_sync(self) -> None:
        thread = self._temperature_worker_thread
        self._request_temperature_correction_stop()
        join_worker_thread(thread, label="Temperature correction", warn_after_ms=5000)
        self._temperature_worker = None
        self._temperature_worker_thread = None
        self._temperature_worker_stop_requested = False

    def _request_temperature_correction_stop(self) -> None:
        if self._temperature_worker_stop_requested:
            return
        self._temperature_worker_stop_requested = True
        # Keep the Python wrapper alive until _stop_temperature_correction_sync()
        # joins its QThread. Dropping the last reference here can destroy the
        # worker-owned QTimer from this GUI thread and trigger Qt's
        # "Timers cannot be stopped from another thread" warning.
        worker = self._temperature_worker
        if worker is None:
            return
        try:
            worker.request_shutdown()
        except RuntimeError:
            # Idempotent shutdown: a queued thread-finished callback may not
            # yet have cleared a wrapper whose C++ QObject is already gone.
            log.debug("Temperature worker was already deleted during shutdown")

    def _request_diagnostics_stop(self) -> None:
        if self._worker_stop_requested:
            return
        self._worker_stop_requested = True
        worker = self._worker
        if worker is None:
            return
        try:
            worker.request_shutdown()
        except RuntimeError:
            log.debug("Diagnostics worker was already deleted during shutdown")

    def request_polling_stop(self) -> None:
        """Signal both global workers without waiting for either one."""
        # Replay may have queued a restart for the next GUI turn, after
        # shutdown has already joined both workers and closed the devices.
        self._replay_resume_temperature_correction = False
        self._replay_resume_diagnostics = False
        self._request_temperature_correction_stop()
        self._request_diagnostics_stop()

    def refresh_temperature_state(self) -> None:
        """Reapply the global base values after channel settings are loaded."""
        self._send_temperature_parameters()

    def hardware_configuration_settings(self) -> dict[str, int | bool]:
        """Return the user-configurable state of the shared trigger core."""
        if not self._sync_available:
            return {}
        return {
            "trigger_source": self._sync.get_trig_src(),
            "enabled": self._sync.get_enable(),
        }

    def apply_hardware_configuration_settings(self, settings: object) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            raise RuntimeError("exit session replay before applying shared hardware settings")
        if not self._sync_available or not isinstance(settings, dict):
            return
        self._require_sync_idle()
        # External bypass/source routing changes only while both cores and
        # list buffers are idle. The software level remains LOW.
        self._sync.set_enable(False)
        self._sync.set_sw_trig(0)
        if "trigger_source" in settings:
            self._sync.set_trig_src(int(settings["trigger_source"]))
        if "enabled" in settings:
            self._sync.set_enable(bool(settings["enabled"]))
        self._load_sync_state()

    def configuration_settings(self) -> dict[str, int | float | bool]:
        """Return global settings implemented by GUI workers."""
        return {
            "diagnostics_interval_ms": self.ui.spinDiagnosticsInterval.value(),
            "temperature_correction_enabled": (self.ui.cbTemperatureCorrectionEnabled.isChecked()),
            "temperature_coefficient": self.ui.spinTempCoeff.value(),
            "temperature_offset": self.ui.spinTempOffset.value(),
            "temperature_interval_ms": self.ui.spinTemperatureInterval.value(),
        }

    def apply_configuration_settings(self, settings: object) -> None:
        if not isinstance(settings, dict):
            return
        if "diagnostics_interval_ms" in settings:
            self.ui.spinDiagnosticsInterval.setValue(int(settings["diagnostics_interval_ms"]))
        if "temperature_coefficient" in settings:
            coefficient = self._migrated_temperature_coefficient(
                float(settings["temperature_coefficient"]), "configuration"
            )
            self.ui.spinTempCoeff.setValue(coefficient)
            self._on_temperature_coefficient_changed()
        if "temperature_offset" in settings:
            self.ui.spinTempOffset.setValue(int(settings["temperature_offset"]))
            self._on_temperature_offset_changed()
        if "temperature_interval_ms" in settings:
            self.ui.spinTemperatureInterval.setValue(int(settings["temperature_interval_ms"]))
        if "temperature_correction_enabled" in settings:
            self.ui.cbTemperatureCorrectionEnabled.setChecked(
                bool(settings["temperature_correction_enabled"])
            )

    def _set_sync_status(self, message: str, *, error: bool = False) -> None:
        self.ui.lblSyncStatus.setText(message)
        color = theme.status_color(error=error)
        self.ui.lblSyncStatus.setStyleSheet(f"color: {color};")

    def _on_sync_source_changed(self, source: int) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        try:
            self._require_sync_idle()
            self._sync.set_trig_src(source)
        except Exception as exc:
            self._load_sync_state()
            self._set_sync_status(f"Cannot change start source: {exc}", error=True)
            return
        self._set_sync_status(
            "Start source set to software."
            if source == 0
            else "Start source set to synchronized hardware input.",
        )

    def _on_sync_enable_changed(self, enabled: bool) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        try:
            self._require_sync_idle()
            self._sync.set_enable(enabled)
        except Exception as exc:
            self._load_sync_state()
            self._set_sync_status(f"Cannot change common gate: {exc}", error=True)
            return
        self.ui.comboSyncSource.setEnabled(not enabled)
        self._set_sync_status(
            "Selected common START source enabled."
            if enabled
            else "External START bypass selected; this is not STOP.",
        )

    def _prepare_software_sync(self) -> None:
        """Establish disabled/source-software/LOW/enabled in the safe order."""
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        try:
            self._require_sync_idle()
            self._sync.set_enable(False)
            self._sync.set_sw_trig(0)
            self._sync.set_trig_src(0)
            self._sync.set_enable(True)
        except Exception as exc:
            self._load_sync_state()
            self._set_sync_status(f"Software-sync preparation failed: {exc}", error=True)
            return
        self._load_sync_state()
        self._set_sync_status(
            "Software sync prepared at LOW. Arm every MCA channel, then press Start.",
        )

    def set_coincidence_locked(self, locked: bool) -> None:
        """Reserve manual shared-start controls for a two-channel session."""
        for control in (
            self.ui.comboSyncSource,
            self.ui.cbSyncEnable,
            self.ui.btnPrepareSoftware,
            self.ui.btnSoftwareStart,
            self.ui.btnSoftwareReset,
        ):
            control.setEnabled(
                not locked and not getattr(self, "_replay_hardware_interlocked", False)
            )
        if not locked and not getattr(self, "_replay_hardware_interlocked", False):
            self._load_sync_state()

    def set_replay_hardware_interlock(
        self,
        enabled: bool,
        *,
        resume_background: bool = True,
    ) -> None:
        """Pause background writes and disable shared hardware controls."""
        enabled = bool(enabled)
        if enabled == self._replay_hardware_interlocked:
            return
        self._replay_hardware_interlocked = enabled
        if enabled:
            self._replay_resume_temperature_correction = (
                self._temperature_worker is not None
            )
            self._replay_resume_diagnostics = self._worker is not None
            if self._temperature_worker is not None:
                self._stop_temperature_correction_sync()
                self._set_temperature_status(
                    "Temperature-correction loop paused during session replay."
                )
            if self._worker is not None:
                self._stop_diagnostics_sync()
        self.ui.groupSoftwareStart.setEnabled(
            not enabled and self._sync_available
        )
        self.ui.groupTemperatureCorrection.setEnabled(
            not enabled and self._temperature_available
        )
        if not enabled and self._replay_resume_temperature_correction:
            if resume_background:
                QTimer.singleShot(0, self._resume_temperature_after_replay)
            else:
                self._replay_resume_temperature_correction = False
        if not enabled and self._replay_resume_diagnostics:
            if resume_background:
                QTimer.singleShot(0, self._resume_diagnostics_after_replay)
            else:
                self._replay_resume_diagnostics = False

    def _resume_temperature_after_replay(self) -> None:
        resume = self._replay_resume_temperature_correction
        self._replay_resume_temperature_correction = False
        if (
            resume
            and not self._replay_hardware_interlocked
            and self._temperature_available
            and self.ui.cbTemperatureCorrectionEnabled.isChecked()
        ):
            self._start_temperature_correction()

    def _resume_diagnostics_after_replay(self) -> None:
        resume = self._replay_resume_diagnostics
        self._replay_resume_diagnostics = False
        if resume and not self._replay_hardware_interlocked and self._worker is None:
            self._start_diagnostics()

    @property
    def sync_available(self) -> bool:
        return self._sync_available

    def _arming_errors(self) -> list[str]:
        errors: list[str] = []
        for label, device in zip(self._channel_labels, self._devices, strict=True):
            if not device.mca.get_global_enable():
                errors.append(f"{self._formatted_channel_label(label)} is not armed")
            if not device.mca.get_ext_trig_enable():
                errors.append(
                    f"{self._formatted_channel_label(label)} has External Trigger disabled"
                )
        return errors

    @staticmethod
    def _formatted_channel_label(label: int | str) -> str:
        text = str(label)
        return text if text.startswith("D") else f"Ch {text}"

    def _start_armed_channels(self) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        try:
            if self._sync.get_trig_src() != 0:
                raise RuntimeError("shared start source is not Software")
            if not self._sync.get_enable():
                raise RuntimeError("common output gate is disabled")
            if self._sync.get_sw_trig() != 0:
                raise RuntimeError("software level is already HIGH; reset it before rearming")
            arming_errors = self._arming_errors()
            if arming_errors:
                raise RuntimeError("; ".join(arming_errors))
            self._sync.set_sw_trig(1)
        except Exception as exc:
            self._set_sync_status(f"Synchronized start blocked: {exc}", error=True)
            return

        self.ui.lblSoftwareState.setText("HIGH")
        self._set_sync_status("Software start asserted for all armed MCA channels.")
        log.info("Global software start asserted for %d MCA channel(s)", len(self._devices))

    def _reset_software_level(self) -> None:
        if getattr(self, "_replay_hardware_interlocked", False):
            return
        try:
            self._sync.set_sw_trig(0)
        except Exception as exc:
            self._set_sync_status(f"Cannot reset software level: {exc}", error=True)
            return
        self.ui.lblSoftwareState.setText("LOW")
        self._set_sync_status("Software start level reset to LOW.")

    def disarm_sync(self) -> None:
        """Stop cores and lower software level without changing shared routing."""
        if not self._sync_available:
            return
        try:
            for device in self._devices:
                device.mca.stop()
            self._sync.set_sw_trig(0)
        except Exception:
            log.warning("Failed to disarm shared MCA sync during shutdown", exc_info=True)
            return
        self.ui.lblSoftwareState.setText("LOW")

    def set_readbacks_paused(self, reason: str, paused: bool) -> None:
        """Pause or resume diagnostics and temperature-correction polling.

        While paused the temperature correction holds its last applied value.
        """
        requests = pause_requests(self)
        if not requests.update(reason, paused):
            return
        for worker in (
            getattr(self, "_worker", None), getattr(self, "_temperature_worker", None),
        ):
            if worker is not None:
                worker.set_paused.emit(requests.active)
        log.info(
            "Global: diagnostics and temperature readbacks %s (%s)",
            "paused" if requests.active else "resumed", reason,
        )

    def _start_diagnostics(self) -> None:
        interval_ms = self.ui.spinDiagnosticsInterval.value()
        self._worker = GlobalDiagnosticsWorker(self.device, interval_ms)
        self._worker.set_initial_paused(pause_requests(self).active)
        self._worker_stop_requested = False
        self._worker_thread = create_worker_thread(
            self, self._worker, on_finished=self._on_diagnostics_finished,
        )
        self._worker.readback.connect(self._on_diagnostics_readback)
        self._worker.error.connect(self._on_diagnostics_error)
        self._worker_thread.start()

    def _on_diagnostics_interval_changed(self, interval_ms: int) -> None:
        QSettings().setValue(self._INTERVAL_SETTINGS_KEY, interval_ms)
        if self._worker is not None:
            self._worker.change_interval.emit(interval_ms)

    def _on_diagnostics_readback(
        self,
        readings: list[GlobalDiagnosticReading],
    ) -> None:
        if self._session_replay_active:
            return
        try:
            self.session_diagnostics_readback.emit(readings)
        except RuntimeError:
            pass
        self._display_diagnostics_readback(readings)

    def _display_diagnostics_readback(
        self,
        readings: list[GlobalDiagnosticReading],
    ) -> None:
        self._latest_diagnostics_readback = tuple(readings)
        table = self.ui.tableDiagnostics
        table.setRowCount(len(readings))
        for row, reading in enumerate(readings):
            value = self._format_diagnostic_value(reading)
            items = (
                QTableWidgetItem(reading.label),
                QTableWidgetItem(value),
                QTableWidgetItem(reading.unit),
            )
            if reading.healthy is not None:
                palette = theme.colors()
                color = QColor(
                    palette.status_success_tint if reading.healthy else palette.status_error_tint
                )
                for item in items:
                    item.setBackground(color)
            for column, item in enumerate(items):
                table.setItem(row, column, item)
        table.resizeRowsToContents()
        table.resizeColumnsToContents()
        height = table.horizontalHeader().height()
        height += sum(table.rowHeight(row) for row in range(table.rowCount()))
        height += table.frameWidth() * 2 + 2
        table.setFixedHeight(height)
        width = sum(table.columnWidth(column) for column in range(table.columnCount()))
        width += table.frameWidth() * 2 + 2
        table.setFixedWidth(width)
        self.ui.lblLastUpdate.setText(QTime.currentTime().toString("HH:mm:ss"))

    def dose_calibration_temperature_snapshot(self) -> DigitizerTemperatureSnapshot:
        """Return cached board temperatures without performing hardware I/O."""
        values = {
            reading.key: float(reading.value)
            for reading in self._latest_diagnostics_readback
            if isinstance(reading.value, int | float)
            and not isinstance(reading.value, bool)
        }
        correction = self._latest_temperature_readback
        ads_raw = values.get("ads_temperature_raw")
        if ads_raw is None and correction is not None:
            ads_raw = float(correction.temperature)
        return DigitizerTemperatureSnapshot(
            hat_temperature_c=values.get("hat_temperature"),
            fpga_temperature_c=values.get("fpga_temperature"),
            ads5407_temperature_raw=ads_raw,
        )

    @staticmethod
    def _format_diagnostic_value(reading: GlobalDiagnosticReading) -> str:
        if isinstance(reading.value, bool):
            return "Yes" if reading.value else "No"
        if isinstance(reading.value, float):
            return f"{reading.value:.{reading.precision}f}"
        return f"{reading.value:,}"

    def _on_diagnostics_error(self, message: str) -> None:
        self._last_diagnostics_error = message
        self.ui.lblLastUpdate.setText(f"Read error: {message}")
        self.ui.lblLastUpdate.setStyleSheet(f"color: {theme.colors().status_error};")

    def _on_diagnostics_finished(self, thread: QThread) -> None:
        if thread is not self._worker_thread:
            return  # an earlier worker; a restarted one is running
        stopped_by_worker = not self._worker_stop_requested
        self._worker = None
        self._worker_thread = None
        self._worker_stop_requested = False
        if stopped_by_worker:
            # The worker only ends itself when the board connection is gone.
            self.connection_lost.emit(
                getattr(self, "_last_diagnostics_error", "") or "diagnostics readback stopped"
            )

    def _stop_diagnostics_sync(self) -> None:
        thread = self._worker_thread
        self._request_diagnostics_stop()
        join_worker_thread(thread, label="Global diagnostics", warn_after_ms=5000)
        self._worker = None
        self._worker_thread = None
        self._worker_stop_requested = False

    def stop_polling_sync(self) -> None:
        """Stop both global workers before closing their device contexts."""
        # Start both shutdowns together. If each is inside a synchronous
        # network read, their bounded completion times now overlap instead of
        # being paid serially.
        self.request_polling_stop()
        self._stop_temperature_correction_sync()
        thread = self._worker_thread
        self._request_diagnostics_stop()
        # A remote libiio read is synchronous: never close the contexts
        # underneath it; wait for the in-flight read instead.
        join_worker_thread(thread, label="Global diagnostics", warn_after_ms=5000)
        self._worker = None
        self._worker_thread = None
        self._worker_stop_requested = False
