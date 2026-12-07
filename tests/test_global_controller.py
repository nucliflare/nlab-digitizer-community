from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from nlab import settings_keys
from nlab.controllers import global_controller as global_controller_module
from nlab.controllers.global_controller import GlobalController
from nlab.hardware.digitizer.diagnostics import GlobalDiagnosticReading
from nlab.ui.ui_global_view import Ui_GlobalView


class _Sync:
    def __init__(self) -> None:
        self.enable = True
        self.source = 0
        self.software = 0
        self.writes: list[int] = []
        self.events: list[tuple[str, int | bool]] = []

    def set_trig_src(self, value: int) -> None:
        self.source = value
        self.events.append(("source", value))

    def get_enable(self) -> bool:
        return self.enable

    def get_trig_src(self) -> int:
        return self.source

    def get_sw_trig(self) -> int:
        return self.software

    def set_sw_trig(self, value: int) -> None:
        self.software = value
        self.writes.append(value)
        self.events.append(("software", value))

    def set_enable(self, value: bool) -> None:
        self.enable = value
        self.events.append(("enable", value))


class _MCA:
    def __init__(self, *, armed: bool = True, external: bool = True) -> None:
        self._armed = armed
        self._external = external

    def get_global_enable(self) -> bool:
        return self._armed

    def stop(self) -> None:
        self._armed = False

    def dma_active(self) -> bool:
        return False

    def get_ext_trig_enable(self) -> bool:
        return self._external


def _controller(sync: _Sync, *mcas: _MCA) -> GlobalController:
    controller: Any = GlobalController.__new__(GlobalController)
    controller._sync = sync
    controller._devices = tuple(
        SimpleNamespace(mca=mca, mca_available=lambda: True) for mca in mcas
    )
    controller._channel_labels = tuple(range(len(mcas)))
    controller.ui = SimpleNamespace(
        lblSoftwareState=SimpleNamespace(setText=Mock()),
        lblSyncStatus=SimpleNamespace(setText=Mock(), setStyleSheet=Mock()),
    )
    return cast(GlobalController, controller)


def test_software_start_fires_only_after_all_channels_are_armed() -> None:
    sync = _Sync()
    controller = _controller(sync, _MCA(), _MCA())

    controller._start_armed_channels()

    assert sync.writes == [1]
    ui = cast(Any, controller.ui)
    ui.lblSoftwareState.setText.assert_called_once_with("HIGH")


def test_software_start_reports_every_unready_channel_without_firing() -> None:
    sync = _Sync()
    controller = _controller(
        sync,
        _MCA(armed=False),
        _MCA(external=False),
    )

    controller._start_armed_channels()

    assert sync.writes == []
    ui = cast(Any, controller.ui)
    status = ui.lblSyncStatus.setText.call_args.args[0]
    assert "Ch 0 is not armed" in status
    assert "Ch 1 has External Trigger disabled" in status


def test_global_start_output_is_reset_to_safe_state_during_initialization() -> None:
    sync = _Sync()
    sync.software = 1
    controller = _controller(sync, _MCA(), _MCA())

    controller._reset_sync_for_initialization()

    assert sync.events == [("enable", False), ("source", 0), ("software", 0), ("enable", True)]
    assert sync.enable is True
    assert sync.software == 0


def test_diagnostic_value_formatting_respects_type_and_precision() -> None:
    assert GlobalController._format_diagnostic_value(
        GlobalDiagnosticReading("temp", "Temperature", 46.875, "°C", 1)
    ) == "46.9"
    assert GlobalController._format_diagnostic_value(
        GlobalDiagnosticReading("pll", "PLL", True, healthy=True)
    ) == "Yes"
    assert GlobalController._format_diagnostic_value(
        GlobalDiagnosticReading("clock", "Clock", 500_000_000, "Hz")
    ) == "500,000,000"


def test_temperature_parameter_edit_is_forwarded_to_worker() -> None:
    controller: Any = GlobalController.__new__(GlobalController)
    emit = Mock()
    controller._temperature_worker = SimpleNamespace(
        change_parameters=SimpleNamespace(emit=emit),
    )
    controller.ui = SimpleNamespace(
        spinTempCoeff=SimpleNamespace(value=Mock(return_value=-0.25)),
        spinTempOffset=SimpleNamespace(value=Mock(return_value=7)),
    )

    controller._send_temperature_parameters()

    emit.assert_called_once_with(-0.25, 7)


def test_temperature_readback_updates_global_panel() -> None:
    from nlab.workers.temperature_correction_worker import (
        TemperatureCorrectionReadback,
    )

    controller: Any = GlobalController.__new__(GlobalController)
    controller._devices = (object(), object())
    controller.ui = SimpleNamespace(
        lblAdsTemperature=SimpleNamespace(setText=Mock()),
        lblAppliedTempCoeff=SimpleNamespace(setText=Mock()),
        lblAppliedTempOffset=SimpleNamespace(setText=Mock()),
        lblTemperatureStatus=SimpleNamespace(setText=Mock(), setStyleSheet=Mock()),
    )

    controller._on_temperature_readback(
        TemperatureCorrectionReadback(69.0, -0.0005347, 14),
    )

    controller.ui.lblAdsTemperature.setText.assert_called_once_with("69 raw")
    controller.ui.lblAppliedTempCoeff.setText.assert_called_once_with("-0.000534700")
    controller.ui.lblAppliedTempOffset.setText.assert_called_once_with("14")
    assert "2 MCA channel" in controller.ui.lblTemperatureStatus.setText.call_args.args[0]


def test_shared_settings_refuse_armed_channels_before_routing_writes() -> None:
    import pytest
    sync = _Sync()
    controller = _controller(sync, _MCA(armed=True), _MCA(armed=False))
    controller._sync_available = True
    with pytest.raises(RuntimeError, match="Stop both MCAs"):
        controller.apply_hardware_configuration_settings({"trigger_source": 1, "enabled": False})
    assert sync.events == []


def _temperature_controller(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    stored: dict[str, object],
) -> tuple[GlobalController, Path]:
    """A controller with the real Global form and an isolated settings file."""
    path = tmp_path / "nlab.ini"
    seed = QSettings(str(path), QSettings.Format.IniFormat)
    for key, value in stored.items():
        seed.setValue(key, value)
    seed.sync()
    monkeypatch.setattr(
        global_controller_module,
        "QSettings",
        lambda: QSettings(str(path), QSettings.Format.IniFormat),
    )
    view = QWidget()
    qtbot.addWidget(view)
    ui = Ui_GlobalView()
    ui.setupUi(view)
    controller: Any = GlobalController.__new__(GlobalController)
    controller.ui = ui
    controller._test_view = view  # keep the form's widgets alive
    controller._temperature_worker = None
    return cast(GlobalController, controller), path


def _stored_coefficient(path: Path) -> float:
    settings = QSettings(str(path), QSettings.Format.IniFormat)
    return cast(
        float,
        settings.value(settings_keys.GLOBAL_TEMPERATURE_COEFFICIENT, type=float),
    )


def test_fresh_settings_enable_correction_with_measured_default(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    controller, _path = _temperature_controller(qtbot, monkeypatch, tmp_path, {})

    controller._load_settings()

    assert controller.ui.spinTempCoeff.value() == -0.00016
    assert controller.ui.spinTempOffset.value() == 7
    assert controller.ui.cbTemperatureCorrectionEnabled.isChecked()


def test_saved_former_default_coefficient_is_replaced_once(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    controller, path = _temperature_controller(
        qtbot, monkeypatch, tmp_path,
        {settings_keys.GLOBAL_TEMPERATURE_COEFFICIENT: -0.00026735},
    )

    controller._load_settings()

    assert controller.ui.spinTempCoeff.value() == -0.00016
    assert _stored_coefficient(path) == -0.00016


def test_saved_user_choices_are_kept(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    controller, path = _temperature_controller(
        qtbot, monkeypatch, tmp_path,
        {
            settings_keys.GLOBAL_TEMPERATURE_COEFFICIENT: -1.84e-4,
            settings_keys.GLOBAL_TEMPERATURE_ENABLED: False,
        },
    )

    controller._load_settings()

    assert controller.ui.spinTempCoeff.value() == -1.84e-4
    assert _stored_coefficient(path) == -1.84e-4
    assert not controller.ui.cbTemperatureCorrectionEnabled.isChecked()


@pytest.mark.parametrize(
    ("loaded", "expected"),
    [(-0.00026735, -0.00016), (-1.84e-4, -1.84e-4)],
)
def test_configuration_documents_replace_only_the_former_default(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    loaded: float,
    expected: float,
) -> None:
    # Configuration files and automatic per-device snapshots saved by nlab
    # 0.9.9 and earlier hold the former default; loading one must not undo
    # the settings migration.
    controller, path = _temperature_controller(qtbot, monkeypatch, tmp_path, {})

    controller.apply_configuration_settings({"temperature_coefficient": loaded})

    assert controller.ui.spinTempCoeff.value() == expected
    assert _stored_coefficient(path) == expected
