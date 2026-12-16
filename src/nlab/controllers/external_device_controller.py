from __future__ import annotations

import logging
import math
from collections import deque
from typing import override

import pyqtgraph as pg
from nlab_modbus.core.base_modbus_device import BaseModbusDevice
from nlab_modbus.core.register_specs import RegisterSpec, RegisterType
from PySide6.QtCore import QLocale, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QDoubleSpinBox,
    QHeaderView,
    QSizePolicy,
    QSpinBox,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from nlab.ui.ui_external_device_view import Ui_ExternalDeviceView
from nlab.views import theme
from nlab.views.numeric_controls import bind_numeric_control
from nlab.views.responsive_layout import configure_external_layout
from nlab.workers.external_device_worker import ExternalDeviceWorker
from nlab.workers.worker_thread import create_worker_thread, join_worker_thread

log = logging.getLogger(__name__)

_CURRENT_TO_UA = {"A": 1e6, "mA": 1e3, "uA": 1.0, "µA": 1.0, "μA": 1.0}
_UNIT_SYMBOLS = {"degC": "°C", "mV/degC": "mV/°C", "uA": "µA"}


def _is_boolean_spec(spec: RegisterSpec) -> bool:
    return bool(spec.scale == 1.0 and spec.min == 0 and spec.max == 1)


# nlab-modbus 0.3 maps the firmware's reset command as an ordinary holding
# register. Writing it restarts the board, so it is never a setting: listing it
# would also save it with the configuration and write it back on every restore.
_COMMAND_REGISTERS = frozenset({"reset_device_command"})
# Board identity words (0.3 reads the whole input table). They never change
# while connected and are not telemetry to plot.
_IDENTITY_REGISTERS = frozenset({
    "hardware_version", "firmware_version", "modbus_reg_version",
    "serial_number_hi", "serial_number_lo",
})


def _is_service_register(name: str) -> bool:
    """RS-485 diagnostics/config, the static-pass register, reserved (dummy_*)
    registers, commands and identity words are not operating settings or telemetry.
    """
    return (
        name.startswith("rs485")
        or name.startswith("dummy")
        or name == "pass_static"
        or name in _COMMAND_REGISTERS
        or name in _IDENTITY_REGISTERS
    )


# Human-readable labels for register names shown in the Settings/Telemetry
# tables. Covers the registers across SiPM, Geiger, and PMT HV PSU maps that
# survive the filters above; anything missing falls back to a generic
# snake_case -> Title Case conversion in _label_for(). Physical units and
# scaling come from the shared register maps, aligned with modbus_reg.c.
_REGISTER_LABELS: dict[str, str] = {
    # shared across device types
    "cpu_temp": "CPU Temperature",
    "board_temp": "Board Temperature",
    "eeprom_error": "EEPROM Error",
    "supply_voltage": "Supply Voltage",
    "hv_voltage": "HV Voltage",
    "pwm_enable": "HV Enable",
    "pwm_set_voltage": "HV Voltage Setpoint",
    "pwm_duty": "HV PWM Duty Cycle",
    "pwm_cmpss_action": "PWM Comparator Action",
    "vout_ripple": "Output Voltage Ripple",
    "pid_saturation": "PID Saturation",
    # SiPM
    "vout_pwr_en": "Output Enable",
    "vout_set": "Output Voltage Setpoint",
    "sipm_comp_en": "Temp. Compensation Enable",
    "sipm_comp_tref": "Temp. Compensation Reference",
    "sipm_comp_ct": "Temp. Compensation Coefficient",
    "led_drv_enable": "LED Driver Enable",
    "sipm_voltage_10mv": "SiPM Output Voltage",
    "sipm_current_ua": "SiPM Output Current",
    "board_temp_adc": "Current Sensor Temperature",
    "adc_sipm_vout": "SiPM Output Voltage (ADC)",
    "sipm_board_temp": "SiPM Board Temperature",
    "sipm_correct_voltage_mv": "SiPM Compensation Voltage",
    "vout_supply_fault": "Output Supply Fault",
    "ext_amp_supply_fault": "External Amplifier Supply Fault",
    "led_drv_temp": "LED Driver Temperature",
    "led_drv_status": "LED Driver Status",
    # Geiger
    "pulses_per_sec": "Pulse Rate",
    "dose_level_msvh": "Dose Rate",
    "dose_msv": "Accumulated Dose",
    "pulse_integer": "Pulse Integrator Voltage",
    "gm_supply_fault": "GM Tube Supply Fault",
    "pulses": "Pulse Count",
    "pwm_pulse_width_ns": "HV PWM Pulse Width",
    "vout_overload": "Output Overload",
    # PMT HV PSU
    "hv_current": "HV Current",
    "pmt_temp": "PMT Temperature",
}


def _label_for(name: str) -> str:
    return _REGISTER_LABELS.get(name, name.replace("_", " ").title())


def _format_register_value(value: int | float) -> str:
    if isinstance(value, float):
        # nlab-modbus 0.3 decodes a missing temperature sensor as NaN.
        return f"{value:.4f}" if math.isfinite(value) else "n/a"
    return str(value)


def _value_placeholder(spec: RegisterSpec) -> str:
    """Widest value this register can show, used to pre-size the Value column.

    Telemetry text is filled in after the first poll, but the column width is
    frozen (see _size_register_tables) right after the table is built —
    sizing it from an empty string would later clip real, wider readings.
    """
    lo = spec.min * spec.scale if spec.scale != 1.0 else spec.min
    hi = spec.max * spec.scale if spec.scale != 1.0 else spec.max
    return max(_format_register_value(lo), _format_register_value(hi), key=len)


class _UnitDelegate(QStyledItemDelegate):
    """Use typographic symbols in the view while retaining the Modbus unit string."""

    @override
    def displayText(self, value: object, locale: QLocale | QLocale.Language) -> str:
        text = super().displayText(value, locale)
        return _UNIT_SYMBOLS.get(text, text)


class ExternalDeviceController(QWidget):
    """View + controller for one external Modbus device (SiPM / Geiger / PMT HV PSU).

    Loaded from ui_external_device_view.ui. The Settings/Telemetry tables and
    the Monitoring controls are static, defined in the form; only their row
    contents are built generically here from the device's REGISTER_MAP, since
    that set varies per device type and can't be known at design time.
    """

    session_readback = Signal(str, float, object)

    def __init__(
        self,
        device: BaseModbusDevice,
        parent: QWidget | None = None,
        *,
        auto_start: bool = True,
    ) -> None:
        super().__init__(parent)
        # Keep inputs consistent with Python-formatted telemetry and saved numbers.
        locale = QLocale.c()
        locale.setNumberOptions(
            QLocale.NumberOption.OmitGroupSeparator | QLocale.NumberOption.RejectGroupSeparator
        )
        self.setLocale(locale)
        self.device = device
        self.ui = Ui_ExternalDeviceView()
        self.ui.setupUi(self)
        configure_external_layout(self, self.ui)

        self._worker: ExternalDeviceWorker | None = None
        self._worker_thread: QThread | None = None
        self._worker_stop_requested = False
        self._replay_hardware_interlocked = False
        self._session_replay_active = False
        self._replay_resume_polling = False
        self._resume_timer = QTimer(self)
        self._resume_timer.setSingleShot(True)
        self._resume_timer.timeout.connect(self._on_start_monitor)
        self._row_by_name: dict[str, int] = {}

        self._plot_colors: dict[str, object] = {}
        self._plot_curves: dict[str, pg.PlotDataItem] = {}
        self._plot_ts: dict[str, deque[float]] = {}
        self._plot_values: dict[str, deque[float]] = {}

        self._implemented = self._implemented_registers()
        self._build_ui()
        self._load_settings()
        if auto_start:
            self._on_start_monitor()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.ui.lblHeader.setText(
            f"{self.device.device_type.name}  —  {self.device.connection_info()}"
        )

        self._configure_table(self.ui.settingsTable)
        self._configure_table(self.ui.telemetryTable)

        self.ui.btnStartMonitor.clicked.connect(self._on_start_monitor)
        self.ui.btnStopMonitor.clicked.connect(self._on_stop_monitor)
        self.ui.spinRefreshRate.valueChanged.connect(self._on_refresh_rate_changed)

        self.ui.plotWidget.setBackground(theme.colors().plot_background)
        self.ui.plotWidget.showGrid(x=True, y=True, alpha=0.2)
        self.ui.plotWidget.setLabel("bottom", "Time", units="s")
        self.ui.plotWidget.setLabel("left", "Value", units="")
        # Register units already contain prefixes (uA, mV, ...); retain those units.
        self.ui.plotWidget.getAxis("left").enableAutoSIPrefix(False)
        self.ui.plotWidget.addLegend()

        self._populate_settings_rows()
        self._populate_telemetry_rows()
        self._size_register_tables()
        for row in range(self.ui.telemetryTable.rowCount()):
            item = self.ui.telemetryTable.item(row, 1)
            if item is not None:
                item.setText("")

    @staticmethod
    def _configure_table(table: QTableWidget) -> None:
        table.setStyleSheet(theme.external_table_style())
        font = table.font()
        if font.pointSizeF() > 0:
            font.setPointSizeF(max(8.0, font.pointSizeF() - 0.5))
        elif font.pixelSize() > 0:
            font.setPixelSize(max(10, font.pixelSize() - 1))
        table.setFont(font)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setFont(font)
        table.setTextElideMode(Qt.TextElideMode.ElideRight)
        table.setWordWrap(False)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setHighlightSections(False)
        register_header = table.horizontalHeaderItem(0)
        assert register_header is not None
        register_header.setTextAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )

    def _size_register_tables(self) -> None:
        """Align both Register columns once, before live readings replace the placeholders."""
        settings, telemetry = self.ui.settingsTable, self.ui.telemetryTable
        value_header = telemetry.horizontalHeaderItem(1)
        assert value_header is not None
        value_header.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        for table, minimum in ((settings, 31), (telemetry, 25)):
            table.resizeColumnsToContents()
            rows = table.verticalHeader()
            rows.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
            height = max((table.sizeHintForRow(i) for i in range(table.rowCount())), default=0)
            rows.setDefaultSectionSize(max(minimum, height))
            header_height = table.horizontalHeader().sizeHint().height()
            table.setFixedHeight(header_height + rows.length() + 2 * table.frameWidth())
            table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        # Reserve the same space after Register in both tables. Telemetry
        # shares that space between the reading, its unit and the Plot checkbox.
        settings_unit = min(96, max(64, settings.columnWidth(2)))
        telemetry_unit = min(62, max(48, telemetry.columnWidth(2)))
        plot = min(54, max(44, telemetry.columnWidth(3)))
        reserved = max(
            min(112, max(106, settings.columnWidth(1))) + settings_unit,
            min(100, max(78, telemetry.columnWidth(1))) + telemetry_unit + plot,
        )
        for table, trailing in ((settings, (settings_unit,)), (telemetry, (telemetry_unit, plot))):
            header = table.horizontalHeader()
            header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
            table.setColumnWidth(1, reserved - sum(trailing))
            for col, width in enumerate(trailing, start=2):
                table.setColumnWidth(col, width)
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            table.setMinimumWidth(144 + reserved + 2 * table.frameWidth())
            table.setItemDelegateForColumn(2, _UnitDelegate(table))

    @staticmethod
    def _unit_item(spec: RegisterSpec) -> QTableWidgetItem:
        item = QTableWidgetItem(spec.unit or "")
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        if theme.colors().mode is not theme.ThemeMode.CLASSIC:
            item.setForeground(QColor(theme.colors().text_muted))
        return item

    def _implemented_registers(self) -> frozenset[str] | None:
        """Register names the board's firmware implements; None lists the whole map.

        nlab-modbus 0.3 detects the shorter register tables of older firmware.
        Listing registers beyond them would leave rows that never fill and
        settings whose writes the board rejects. A replay device has no
        firmware to ask and already lists only the registers it recorded.
        """
        available = getattr(self.device, "available_registers", None)
        if not callable(available):
            return None
        try:
            return frozenset(available())
        except Exception:
            log.warning(
                "Could not detect the register tables of %s; listing the full map",
                self.device.connection_info(), exc_info=True,
            )
            return None

    def _listed(self, name: str) -> bool:
        return not _is_service_register(name) and (
            self._implemented is None or name in self._implemented
        )

    def _holding_specs(self) -> list[tuple[str, RegisterSpec]]:
        """Writable operating settings: no password-protected, service or command registers."""
        items = self.device.REGISTER_MAP.items()
        return [
            (n, s)
            for n, s in items
            if s.reg_type == RegisterType.HOLDING
            and not s.password_protected
            and self._listed(n)
        ]

    def _input_specs(self) -> list[tuple[str, RegisterSpec]]:
        """Input (telemetry) registers the device's read_snapshot() returns.

        nlab-modbus 0.3 reads the whole implemented input table. Version 0.2
        read only READOUT_START..READOUT_STOP, and replay devices built from
        its recordings still declare that range; keep to it when declared, or
        a polled table would show registers that never fill.
        """
        start = getattr(self.device, "READOUT_START", None)
        stop = getattr(self.device, "READOUT_STOP", None)
        items = self.device.REGISTER_MAP.items()
        specs = [
            (n, s)
            for n, s in items
            if s.reg_type == RegisterType.INPUT and self._listed(n)
        ]
        if start is not None and stop is not None:
            specs = [(n, s) for n, s in specs if start <= s.address < stop]
        return specs

    def _populate_settings_rows(self) -> None:
        specs = self._holding_specs()
        self.ui.settingsTable.setRowCount(len(specs))
        for row, (name, spec) in enumerate(specs):
            label = _label_for(name)
            label_item = QTableWidgetItem(label)
            label_item.setToolTip(f"{label}\nModbus register: {name}")
            self.ui.settingsTable.setItem(row, 0, label_item)
            self.ui.settingsTable.setItem(row, 2, self._unit_item(spec))
            self.ui.settingsTable.setCellWidget(row, 1, self._make_editor(name, spec))
            self._row_by_name[f"settings:{name}"] = row

    def _populate_telemetry_rows(self) -> None:
        specs = self._input_specs()
        self.ui.telemetryTable.setRowCount(len(specs))
        for row, (name, spec) in enumerate(specs):
            label = _label_for(name)
            label_item = QTableWidgetItem(label)
            label_item.setToolTip(f"{label}\nModbus register: {name}")
            self.ui.telemetryTable.setItem(row, 0, label_item)
            value = QTableWidgetItem(_value_placeholder(spec))
            value.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.ui.telemetryTable.setItem(row, 1, value)
            self.ui.telemetryTable.setItem(row, 2, self._unit_item(spec))
            self._row_by_name[f"telemetry:{name}"] = row

            self._plot_colors[name] = pg.intColor(row, hues=max(len(specs), 1))
            checkbox = QCheckBox()
            checkbox.setAccessibleName(f"Plot {label}")
            checkbox.setToolTip(f"Plot {label}")
            checkbox.toggled.connect(lambda checked, n=name: self._on_plot_toggled(n, checked))
            self.ui.telemetryTable.setCellWidget(row, 3, checkbox)

    def _on_plot_toggled(self, name: str, checked: bool) -> None:
        if checked:
            pen = pg.mkPen(self._plot_colors[name], width=2)
            unit, _scale = self._plot_unit_and_scale(name)
            label = _label_for(name)
            legend = f"{label} ({unit})" if unit else label
            self._plot_curves[name] = self.ui.plotWidget.plot(pen=pen, name=legend)
            self._plot_ts[name] = deque()
            self._plot_values[name] = deque()
        else:
            curve = self._plot_curves.pop(name, None)
            if curve is not None:
                self.ui.plotWidget.removeItem(curve)
            self._plot_ts.pop(name, None)
            self._plot_values.pop(name, None)
        self._update_plot_axis_label()

    def _plot_unit_and_scale(self, name: str) -> tuple[str, float]:
        unit = self.device.REGISTER_MAP[name].unit or ""
        if name == "sipm_current_ua" and unit in _CURRENT_TO_UA:
            # Live values are already uA. Convert older recorded A/mA only for
            # display; cached samples, tables, recording data and schemas stay native.
            return "uA", _CURRENT_TO_UA[unit]
        return unit, 1.0

    def _update_plot_axis_label(self) -> None:
        names = list(self._plot_curves)
        units = {self._plot_unit_and_scale(name)[0] for name in names}
        if len(names) == 1:
            label, unit = _label_for(names[0]), units.pop()
        elif len(units) == 1:
            label, unit = "Value", units.pop()
        else:
            label = "Value (units in legend)" if names else "Value"
            unit = ""
        self.ui.plotWidget.setLabel("left", label, units=unit)

    def _make_editor(self, name: str, spec: RegisterSpec) -> QAbstractSpinBox | QCheckBox:
        if _is_boolean_spec(spec):
            box = QCheckBox()
            box.setAccessibleName(_label_for(name))
            box.toggled.connect(lambda v, n=name: self._on_setting_changed(n, int(v)))
            return box
        editor: QAbstractSpinBox
        if spec.scale != 1.0:
            double_editor = QDoubleSpinBox()
            double_editor.setDecimals(4)
            double_editor.setRange(spec.min * spec.scale, spec.max * spec.scale)
            double_editor.setSingleStep(spec.scale)
            bind_numeric_control(double_editor, snap_to_step=True)
            double_editor.editingFinished.connect(
                lambda n=name, e=double_editor: self._on_setting_changed(n, e.value())
            )
            editor = double_editor
        else:
            int_editor = QSpinBox()
            int_editor.setRange(spec.min, spec.max)
            bind_numeric_control(int_editor, snap_to_step=True)
            int_editor.editingFinished.connect(
                lambda n=name, e=int_editor: self._on_setting_changed(n, e.value())
            )
            editor = int_editor
        editor.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return editor

    # ------------------------------------------------------------------
    # Initial hardware readout
    # ------------------------------------------------------------------

    def _load_settings(self) -> None:
        try:
            values = self.device.get_all_holding_registers()
        except Exception:
            log.exception("Failed to read initial settings for %s", self.device.connection_info())
            return
        for name, value in values.items():
            row = self._row_by_name.get(f"settings:{name}")
            if row is None:
                continue
            widget = self.ui.settingsTable.cellWidget(row, 1)
            if widget is None:
                continue
            widget.blockSignals(True)
            try:
                if isinstance(widget, QCheckBox):
                    widget.setChecked(bool(value))
                elif isinstance(widget, QDoubleSpinBox | QSpinBox):
                    widget.setValue(value)
            finally:
                widget.blockSignals(False)

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def _on_setting_changed(self, name: str, value: int | float) -> None:
        if self._replay_hardware_interlocked:
            return
        log.debug("%s: %s=%s", self.device.connection_info(), name, value)
        try:
            self.device.write(name, value)
        except Exception:
            log.exception("Write failed for %s.%s", self.device.connection_info(), name)

    @property
    def configuration_id(self) -> str:
        """Stable human-readable identifier within one discovered bus."""
        return f"{self.device.device_type.name}:{self.device.device_id}"

    def hardware_configuration_settings(self) -> dict[str, int | float]:
        values: dict[str, int | float] = {}
        for name, _spec in self._holding_specs():
            row = self._row_by_name.get(f"settings:{name}")
            widget = self.ui.settingsTable.cellWidget(row, 1) if row is not None else None
            if isinstance(widget, QCheckBox):
                values[name] = int(widget.isChecked())
            elif isinstance(widget, QDoubleSpinBox | QSpinBox):
                values[name] = widget.value()
        return values

    def replay_schema(self) -> dict[str, object]:
        """Describe visible registers so offline replay preserves units and ranges."""

        def document(name: str, spec: RegisterSpec) -> dict[str, object]:
            return {
                "name": name,
                "register_type": spec.reg_type.value,
                "address": spec.address,
                "dtype": spec.dtype,
                "min": spec.min,
                "max": spec.max,
                "count": spec.count,
                "scale": spec.scale,
                "unit": spec.unit,
                "password_protected": spec.password_protected,
                "description": spec.description,
            }

        return {
            "registers": [
                document(name, spec)
                for name, spec in (*self._holding_specs(), *self._input_specs())
            ],
            "readout_start": getattr(self.device, "READOUT_START", None),
            "readout_stop": getattr(self.device, "READOUT_STOP", None),
        }

    def apply_hardware_configuration_settings(self, settings: object) -> None:
        if self._replay_hardware_interlocked:
            raise RuntimeError("exit session replay before applying external settings")
        if not isinstance(settings, dict):
            return
        specs = dict(self._holding_specs())
        for name, value in settings.items():
            if name not in specs or not isinstance(value, int | float):
                continue
            row = self._row_by_name.get(f"settings:{name}")
            widget = self.ui.settingsTable.cellWidget(row, 1) if row is not None else None
            if widget is not None:
                widget.blockSignals(True)
                try:
                    if isinstance(widget, QCheckBox):
                        widget.setChecked(bool(value))
                    elif isinstance(widget, QDoubleSpinBox):
                        widget.setValue(float(value))
                    elif isinstance(widget, QSpinBox):
                        widget.setValue(int(value))
                finally:
                    widget.blockSignals(False)
            self.device.write(name, value)

    def set_replay_hardware_interlock(
        self,
        enabled: bool,
        *,
        resume_background: bool = True,
    ) -> None:
        enabled = bool(enabled)
        if enabled and not self._replay_hardware_interlocked:
            self._session_replay_active = True
            self._replay_resume_polling = (
                self._worker_thread is not None or self._resume_timer.isActive()
            )
            self.stop_polling_sync()
        self._replay_hardware_interlocked = enabled
        self.ui.groupSettings.setEnabled(not enabled)
        self.ui.btnStartMonitor.setEnabled(not enabled and self._worker_thread is None)
        self.ui.btnStopMonitor.setEnabled(not enabled and self._worker_thread is not None)
        if not enabled:
            self._session_replay_active = False
            resume = self._replay_resume_polling and resume_background
            self._replay_resume_polling = False
            if resume:
                self._resume_timer.start(0)

    def configuration_settings(self) -> dict[str, object]:
        plotted: list[str] = []
        for name, _spec in self._input_specs():
            row = self._row_by_name.get(f"telemetry:{name}")
            widget = self.ui.telemetryTable.cellWidget(row, 3) if row is not None else None
            if isinstance(widget, QCheckBox) and widget.isChecked():
                plotted.append(name)
        return {
            "refresh_interval_ms": self.ui.spinRefreshRate.value(),
            "plot_time_range_s": self.ui.spinTimeRange.value(),
            "plotted_registers": plotted,
        }

    def apply_configuration_settings(self, settings: object) -> None:
        if not isinstance(settings, dict):
            return
        if "refresh_interval_ms" in settings:
            self.ui.spinRefreshRate.setValue(int(settings["refresh_interval_ms"]))
        if "plot_time_range_s" in settings:
            self.ui.spinTimeRange.setValue(int(settings["plot_time_range_s"]))
        plotted = settings.get("plotted_registers")
        if isinstance(plotted, list):
            selected = {str(name) for name in plotted}
            for name, _spec in self._input_specs():
                row = self._row_by_name.get(f"telemetry:{name}")
                widget = self.ui.telemetryTable.cellWidget(row, 3) if row is not None else None
                if isinstance(widget, QCheckBox):
                    widget.setChecked(name in selected)

    # ------------------------------------------------------------------
    # Polling start / stop
    # ------------------------------------------------------------------

    def start_polling(self, interval_ms: int = 1000) -> None:
        if self._replay_hardware_interlocked:
            return
        self._resume_timer.stop()
        self._worker = ExternalDeviceWorker(self.device, interval_ms=interval_ms)
        self._worker_stop_requested = False
        self._worker_thread = create_worker_thread(
            self, self._worker, on_finished=self._on_polling_finished,
        )
        self._worker.readback.connect(self._on_readback)

        self._worker_thread.start()
        log.info("External device polling started: %s", self.device.connection_info())

    def _on_start_monitor(self) -> None:
        self.start_polling(interval_ms=self.ui.spinRefreshRate.value())
        self.ui.btnStartMonitor.setEnabled(False)
        self.ui.btnStopMonitor.setEnabled(True)

    def _on_stop_monitor(self) -> None:
        self.request_polling_stop()
        self.ui.btnStartMonitor.setEnabled(True)
        self.ui.btnStopMonitor.setEnabled(False)

    def _on_refresh_rate_changed(self, value: int) -> None:
        if self._worker is not None:
            self._worker.change_interval.emit(value)

    def _on_polling_finished(self, thread: QThread) -> None:
        if thread is not self._worker_thread:
            return  # an earlier poller; a restarted one is running
        self._worker = None
        self._worker_thread = None
        self._worker_stop_requested = False

    def request_polling_stop(self) -> None:
        """Ask the Modbus worker to stop without blocking the GUI thread."""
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
            log.debug("External device worker was already deleted during shutdown")

    def stop_polling_sync(self) -> None:
        """Blocking stop for use during application shutdown only."""
        thread = self._worker_thread
        self.request_polling_stop()
        join_worker_thread(thread, label="External device polling")
        self._worker_thread = None
        self._worker = None
        self._worker_stop_requested = False

    def _on_readback(self, timestamp: float, snapshot: dict[str, int | float]) -> None:
        if self._session_replay_active:
            return
        signal = getattr(self, "session_readback", None)
        if signal is not None:
            signal.emit(self.configuration_id, timestamp, snapshot)
        self._display_readback(timestamp, snapshot)

    def _display_readback(
        self,
        timestamp: float,
        snapshot: dict[str, int | float],
    ) -> None:
        for name, value in snapshot.items():
            row = self._row_by_name.get(f"telemetry:{name}")
            if row is None:
                continue
            item = self.ui.telemetryTable.item(row, 1)
            if item is None:
                continue
            item.setText(_format_register_value(value))

            curve = self._plot_curves.get(name)
            if curve is None:
                continue
            ts = self._plot_ts[name]
            values = self._plot_values[name]
            ts.append(timestamp)
            values.append(value)
            cutoff = timestamp - self.ui.spinTimeRange.value()
            while ts and ts[0] < cutoff:
                ts.popleft()
                values.popleft()
            _unit, scale = self._plot_unit_and_scale(name)
            curve.setData(list(ts), [sample * scale for sample in values])

    def begin_session_replay(self) -> None:
        self._session_replay_active = True
        for name in tuple(self._plot_ts):
            self._plot_ts[name].clear()
            self._plot_values[name].clear()
            self._plot_curves[name].setData([], [])

    def display_session_replay_readback(
        self,
        timestamp: float,
        snapshot: object,
    ) -> None:
        if not isinstance(snapshot, dict):
            raise ValueError("external replay telemetry must be a mapping")
        values: dict[str, int | float] = {}
        for name, value in snapshot.items():
            if isinstance(name, str) and isinstance(value, int | float) and not isinstance(
                value, bool
            ):
                values[name] = value
        self._display_readback(float(timestamp), values)

    def end_session_replay(self) -> None:
        self._session_replay_active = False
