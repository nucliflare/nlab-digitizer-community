"""Every workspace controller shares one replay-interlock signature."""

from __future__ import annotations

import inspect

import pytest
from PySide6.QtCore import QThread
from pytestqt.qtbot import QtBot

from nlab.controllers.coincidence_controller import CoincidenceController
from nlab.controllers.current_monitor_controller import CurrentMonitorController
from nlab.controllers.external_device_controller import ExternalDeviceController
from nlab.controllers.global_controller import GlobalController
from nlab.controllers.interlock import ReplayInterlock
from nlab.controllers.mca_controller import MCAController
from nlab.controllers.psu_controller import PSUController
from nlab.controllers.scope_controller import ScopeController
from nlab.hardware.digitizer.offline import create_offline_digitizer, create_offline_external_device

CONTROLLERS = (
    CoincidenceController, CurrentMonitorController, ExternalDeviceController,
    GlobalController, MCAController, PSUController, ScopeController,
)


@pytest.mark.parametrize("controller", CONTROLLERS, ids=lambda cls: cls.__name__)
def test_controller_implements_the_replay_interlock_contract(controller: type) -> None:
    expected = inspect.signature(ReplayInterlock.set_replay_hardware_interlock)
    actual = inspect.signature(controller.set_replay_hardware_interlock)
    assert list(actual.parameters) == list(expected.parameters)
    option = actual.parameters["resume_background"]
    assert option.kind is inspect.Parameter.KEYWORD_ONLY and option.default is True


@pytest.mark.usefixtures("isolated_qsettings")
@pytest.mark.parametrize("panel", ["global", "psu", "external"])
def test_shutdown_cancels_pending_polling_restart(qtbot: QtBot, panel: str) -> None:
    device = create_offline_digitizer(0)
    if panel == "global":
        view = GlobalController([device])
        stop = view.stop_polling_sync
    elif panel == "psu":
        assert device.hv is not None
        view = PSUController(device.hv)
        view.ui.btnStartMonitor.click()
        stop = view.stop_monitor_sync
    else:
        view = ExternalDeviceController(create_offline_external_device("GEIGER:7", {}, {}))
        stop = view.stop_polling_sync
    qtbot.addWidget(view)

    def running() -> int:
        return sum(thread.isRunning() for thread in view.findChildren(QThread))

    try:
        initial = running()
        assert initial > 0
        for closing in (False, True):
            view.set_replay_hardware_interlock(True)
            assert running() == 0
            view.set_replay_hardware_interlock(False)
            if closing:
                stop()  # Close before Qt dispatches the deferred restart.
            qtbot.wait(10)  # Dispatch zero-timeout restarts and deferred deletions.
            assert running() == (0 if closing else initial)
    finally:
        stop()
        qtbot.waitUntil(lambda: not view.findChildren(QThread))
        device.close()
