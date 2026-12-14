from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from nlab.controllers import main_window_controller as main_window_module
from nlab.controllers import session_replay_coordinator as replay_module
from nlab.controllers.global_controller import GlobalController
from nlab.controllers.main_window_controller import MainWindowController
from nlab.controllers.session_replay_coordinator import SessionReplayCoordinator
from nlab.session.replay import (
    CurrentReplaySample,
    McaReplayBatch,
    ReplayStreamSummary,
    ScopeReplayFrame,
    TelemetryReplayEvent,
)
from nlab.workers.current_monitor_worker import CurrentSample


def test_startup_reports_connection_and_view_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    progress: list[str] = []
    connected: list[int] = []

    def connect(_self: MainWindowController, channel: int) -> object:
        connected.append(channel)
        return object()

    monkeypatch.setattr(MainWindowController, "_connect_channel", connect)
    monkeypatch.setattr(MainWindowController, "_make_dock_host", staticmethod(object))
    for name in (
        "_build_global_tab",
        "_build_channel_docks",
        "_build_coincidence_tab",
        "_build_external_docks",
        "_restore_dock_state",
        "_connect_signals",
    ):
        monkeypatch.setattr(MainWindowController, name, lambda _self: None)
    monkeypatch.setattr(main_window_module, "ExternalDevices", Mock())

    MainWindowController(
        SimpleNamespace(),
        host="192.0.2.10",
        port=30431,
        channels=2,
        on_progress=progress.append,
    )

    assert connected == [0, 1]
    assert progress == [
        "Connecting channel 1 of 2...",
        "Connecting channel 2 of 2...",
        "Preparing global controls...",
        "Preparing channel views...",
        "Preparing coincidence view...",
        "Discovering external devices...",
        "Restoring dock layout...",
    ]


def test_offline_startup_uses_in_memory_channels_and_interlocks_hardware(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress: list[str] = []
    devices = [object(), object()]
    factory = Mock(side_effect=devices)
    live_connect = Mock()
    interlock = Mock()
    monkeypatch.setattr(main_window_module, "create_offline_digitizer", factory)
    monkeypatch.setattr(MainWindowController, "_connect_channel", live_connect)
    monkeypatch.setattr(MainWindowController, "_make_dock_host", staticmethod(object))
    monkeypatch.setattr(MainWindowController, "_set_replay_hardware_interlock", interlock)
    for name in (
        "_build_global_tab",
        "_build_channel_docks",
        "_build_coincidence_tab",
        "_build_external_docks",
        "_restore_dock_state",
        "_connect_signals",
    ):
        monkeypatch.setattr(MainWindowController, name, lambda _self: None)
    monkeypatch.setattr(main_window_module, "ExternalDevices", Mock())

    controller = MainWindowController(
        SimpleNamespace(),
        channels=2,
        on_progress=progress.append,
        offline=True,
    )

    assert controller._devices == devices
    assert factory.call_args_list == [call(0), call(1)]
    live_connect.assert_not_called()
    interlock.assert_called_once_with(True, resume_background=False)
    assert progress[:2] == [
        "Preparing offline channel 1 of 2...",
        "Preparing offline channel 2 of 2...",
    ]


def test_offline_connect_opens_all_channels_before_replacing_workspace() -> None:
    controller = _bare_controller()
    controller._offline = True
    controller._channels = 2
    offline_devices = [SimpleNamespace(close=Mock()) for _ in range(2)]
    controller._devices = offline_devices  # type: ignore[assignment]
    connected = [SimpleNamespace(close=Mock()) for _ in range(2)]
    connector = Mock(side_effect=connected)
    controller._connect_endpoint_channel = connector  # type: ignore[method-assign]
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]
    controller._rebuild_connection_views = Mock()  # type: ignore[method-assign]
    controller._set_replay_hardware_interlock = Mock()  # type: ignore[method-assign]
    progress: list[str] = []

    controller.connect_to_device(
        " digitizer.local ",
        30431,
        2,
        on_progress=progress.append,
    )

    assert connector.call_args_list == [
        call("digitizer.local", 30431, 0),
        call("digitizer.local", 30431, 1),
    ]
    controller._teardown_connection_runtime.assert_called_once_with()  # type: ignore[attr-defined]
    controller._rebuild_connection_views.assert_called_once_with(  # type: ignore[attr-defined]
        on_progress=progress.append,
        normalize_docks=False,
    )
    for device in offline_devices:
        device.close.assert_called_once_with()
    assert controller._devices == connected
    assert controller._host == "digitizer.local"
    assert controller._port == 30431
    assert controller._channels == 2
    assert not controller._offline
    assert progress == [
        "Connecting channel 1 of 2...",
        "Connecting channel 2 of 2...",
    ]


def test_offline_connect_failure_preserves_workspace() -> None:
    controller = _bare_controller()
    controller._offline = True
    controller._channels = 2
    original_devices = [object(), object()]
    controller._devices = original_devices  # type: ignore[assignment]
    opened = SimpleNamespace(close=Mock())
    controller._connect_endpoint_channel = Mock(  # type: ignore[method-assign]
        side_effect=[opened, RuntimeError("unavailable")]
    )
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="unavailable"):
        controller.connect_to_device("digitizer.local", 30431, 2)

    opened.close.assert_called_once_with()
    controller._teardown_connection_runtime.assert_not_called()  # type: ignore[attr-defined]
    assert controller._devices is original_devices
    assert controller._offline


def test_offline_connect_rebuild_failure_restores_offline_workspace() -> None:
    controller = _bare_controller()
    controller._offline = True
    controller._channels = 2
    offline_devices = [SimpleNamespace(close=Mock()) for _ in range(2)]
    connected = [SimpleNamespace(close=Mock()) for _ in range(2)]
    controller._devices = offline_devices  # type: ignore[assignment]
    controller._endpoints = []
    controller._device_channels = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
    ]
    controller._connect_endpoint_channel = Mock(  # type: ignore[method-assign]
        side_effect=connected
    )
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]
    controller._rebuild_connection_views = Mock(  # type: ignore[method-assign]
        side_effect=[RuntimeError("live views failed"), None]
    )
    controller._set_replay_hardware_interlock = Mock()  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="live views failed"):
        controller.connect_to_device("digitizer.local", 30431, 2)

    assert controller._offline
    assert controller._devices == offline_devices
    assert controller._endpoints == []
    for device in connected:
        device.close.assert_called_once_with()
    for device in offline_devices:
        device.close.assert_not_called()
    assert controller._teardown_connection_runtime.call_args_list == [  # type: ignore[attr-defined]
        call(),
        call(),
    ]
    controller._set_replay_hardware_interlock.assert_called_once_with(  # type: ignore[attr-defined]
        True,
        resume_background=False,
    )


def _install_address_resolution(
    monkeypatch: pytest.MonkeyPatch,
    addresses: dict[str, str],
) -> None:
    def getaddrinfo(host: object, *_args: object, **_kwargs: object) -> list[tuple[object, ...]]:
        address = addresses[str(host)]
        return [
            (
                main_window_module.socket.AF_INET,
                main_window_module.socket.SOCK_STREAM,
                main_window_module.socket.IPPROTO_TCP,
                "",
                (address, 0),
            )
        ]

    monkeypatch.setattr(main_window_module.socket, "getaddrinfo", getaddrinfo)


def test_live_connect_adds_a_second_digitizer_with_physical_channel_addresses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_address_resolution(
        monkeypatch,
        {
            "board.local": "192.0.2.10",
            "board-2.local": "192.0.2.11",
        },
    )
    controller = _bare_controller()
    controller._offline = False
    controller._channels = 2
    original_devices = [object(), object()]
    controller._devices = original_devices  # type: ignore[assignment]
    controller._endpoints = [main_window_module.DigitizerEndpoint("board.local", 30431, 2)]
    controller._device_channels = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
    ]
    added = [object(), object()]
    controller._connect_endpoint_channel = Mock(side_effect=added)  # type: ignore[method-assign]
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]
    controller._rebuild_connection_views = Mock()  # type: ignore[method-assign]
    progress: list[str] = []

    number = controller.add_digitizer(
        " board-2.local ",
        30431,
        2,
        on_progress=progress.append,
    )

    assert number == 2
    assert controller._devices == [*original_devices, *added]
    assert controller._endpoints[-1] == main_window_module.DigitizerEndpoint(
        "board-2.local", 30431, 2
    )
    assert [controller._channel_label(index) for index in range(4)] == [
        "D1:CH0",
        "D1:CH1",
        "D2:CH0",
        "D2:CH1",
    ]
    controller._teardown_connection_runtime.assert_called_once_with()  # type: ignore[attr-defined]
    controller._rebuild_connection_views.assert_called_once_with(  # type: ignore[attr-defined]
        on_progress=progress.append,
        normalize_docks=True,
    )
    assert progress == [
        "Connecting D2:CH0 (1 of 2)...",
        "Connecting D2:CH1 (2 of 2)...",
    ]


@pytest.mark.parametrize(
    ("connected_host", "candidate_host"),
    (
        ("192.168.10.128", "nucliflare-001ec0ade4c7.local"),
        ("nucliflare-001ec0ade4c7.local", "192.168.10.128"),
    ),
)
def test_live_add_rejects_ip_and_avahi_aliases_of_the_same_digitizer(
    monkeypatch: pytest.MonkeyPatch,
    connected_host: str,
    candidate_host: str,
) -> None:
    _install_address_resolution(
        monkeypatch,
        {"nucliflare-001ec0ade4c7.local": "192.168.10.128"},
    )
    controller = _bare_controller()
    controller._offline = False
    controller._channels = 2
    controller._devices = [object(), object()]  # type: ignore[assignment]
    controller._endpoints = [
        main_window_module.DigitizerEndpoint(connected_host, 30431, 2)
    ]
    controller._connect_endpoint_channel = Mock()  # type: ignore[method-assign]
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]

    with pytest.raises(
        ValueError,
        match="already connected as D1",
    ):
        controller.add_digitizer(candidate_host, 30431, 2)

    controller._connect_endpoint_channel.assert_not_called()  # type: ignore[attr-defined]
    controller._teardown_connection_runtime.assert_not_called()  # type: ignore[attr-defined]


def test_live_add_does_not_connect_when_alias_resolution_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        main_window_module.socket,
        "getaddrinfo",
        Mock(side_effect=main_window_module.socket.gaierror("unresolved")),
    )
    controller = _bare_controller()
    controller._offline = False
    controller._channels = 2
    controller._devices = [object(), object()]  # type: ignore[assignment]
    controller._endpoints = [
        main_window_module.DigitizerEndpoint("192.168.10.128", 30431, 2)
    ]
    controller._connect_endpoint_channel = Mock()  # type: ignore[method-assign]
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="duplicate-device safety check"):
        controller.add_digitizer("unresolved.local", 30431, 2)

    controller._connect_endpoint_channel.assert_not_called()  # type: ignore[attr-defined]
    controller._teardown_connection_runtime.assert_not_called()  # type: ignore[attr-defined]


def test_live_add_connection_failure_leaves_existing_workspace_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_address_resolution(
        monkeypatch,
        {
            "board.local": "192.0.2.10",
            "board-2.local": "192.0.2.11",
        },
    )
    controller = _bare_controller()
    controller._offline = False
    controller._channels = 2
    original_devices = [object(), object()]
    controller._devices = original_devices  # type: ignore[assignment]
    controller._endpoints = [main_window_module.DigitizerEndpoint("board.local", 30431, 2)]
    opened = SimpleNamespace(close=Mock())
    controller._connect_endpoint_channel = Mock(  # type: ignore[method-assign]
        side_effect=[opened, RuntimeError("unavailable")]
    )
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="unavailable"):
        controller.add_digitizer("board-2.local", 30431, 2)

    opened.close.assert_called_once_with()
    controller._teardown_connection_runtime.assert_not_called()  # type: ignore[attr-defined]
    assert controller._devices is original_devices


def test_disconnect_digitizer_reindexes_remaining_physical_channels() -> None:
    controller = _bare_controller()
    controller._offline = False
    devices = [SimpleNamespace(close=Mock()) for _ in range(4)]
    controller._devices = devices  # type: ignore[assignment]
    controller._endpoints = [
        main_window_module.DigitizerEndpoint("board-1.local", 30431, 2),
        main_window_module.DigitizerEndpoint("board-2.local", 30432, 2),
    ]
    controller._device_channels = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
        main_window_module.DigitizerChannel(1, 0),
        main_window_module.DigitizerChannel(1, 1),
    ]
    controller._channels = 4
    controller._coincidence_settings_by_digitizer = {
        0: {"gate_ns": 100},
        1: {"gate_ns": 200},
    }
    controller._selected_coincidence_digitizer = 1
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]
    controller._rebuild_connection_views = Mock()  # type: ignore[method-assign]
    progress: list[str] = []

    offline = controller.disconnect_digitizer(0, on_progress=progress.append)

    assert not offline
    assert controller._devices == devices[2:]
    assert controller._endpoints == [
        main_window_module.DigitizerEndpoint("board-2.local", 30432, 2)
    ]
    assert controller._device_channels == [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
    ]
    assert controller._host == "board-2.local"
    assert controller._port == 30432
    assert controller._channels == 2
    assert controller._coincidence_settings_by_digitizer == {0: {"gate_ns": 200}}
    assert controller._selected_coincidence_digitizer == 0
    for device in devices[:2]:
        device.close.assert_called_once_with()
    for device in devices[2:]:
        device.close.assert_not_called()
    controller._teardown_connection_runtime.assert_called_once_with()  # type: ignore[attr-defined]
    controller._rebuild_connection_views.assert_called_once_with(  # type: ignore[attr-defined]
        on_progress=progress.append,
        normalize_docks=True,
    )
    assert progress == [
        "Stopping measurements for D1...",
        "Rebuilding remaining digitizer views...",
    ]


def test_disconnect_final_digitizer_restores_offline_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._offline = False
    live_devices = [SimpleNamespace(close=Mock()) for _ in range(2)]
    offline_devices = [object(), object()]
    controller._devices = live_devices  # type: ignore[assignment]
    controller._endpoints = [
        main_window_module.DigitizerEndpoint("board.local", 30431, 2)
    ]
    controller._device_channels = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
    ]
    controller._channels = 2
    controller._coincidence_settings_by_digitizer = {0: {"gate_ns": 100}}
    controller._selected_coincidence_digitizer = 0
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]
    controller._rebuild_connection_views = Mock()  # type: ignore[method-assign]
    controller._set_replay_hardware_interlock = Mock()  # type: ignore[method-assign]
    factory = Mock(side_effect=offline_devices)
    monkeypatch.setattr(main_window_module, "create_offline_digitizer", factory)

    offline = controller.disconnect_digitizer(0)

    assert offline
    assert controller._offline
    assert controller._host == ""
    assert controller._endpoints == []
    assert controller._devices == offline_devices
    assert controller._device_channels == [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
    ]
    assert controller._coincidence_settings_by_digitizer == {}
    factory.assert_has_calls([call(0), call(1)])
    for device in live_devices:
        device.close.assert_called_once_with()
    controller._set_replay_hardware_interlock.assert_called_once_with(  # type: ignore[attr-defined]
        True,
        resume_background=False,
    )


def test_disconnect_rebuild_failure_restores_original_live_workspace() -> None:
    controller = _bare_controller()
    controller._offline = False
    devices = [SimpleNamespace(close=Mock()) for _ in range(4)]
    endpoints = [
        main_window_module.DigitizerEndpoint("board-1.local", 30431, 2),
        main_window_module.DigitizerEndpoint("board-2.local", 30432, 2),
    ]
    addresses = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
        main_window_module.DigitizerChannel(1, 0),
        main_window_module.DigitizerChannel(1, 1),
    ]
    controller._devices = devices  # type: ignore[assignment]
    controller._endpoints = endpoints
    controller._device_channels = addresses
    controller._channels = 4
    controller._coincidence_settings_by_digitizer = {}
    controller._selected_coincidence_digitizer = 0
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]
    controller._rebuild_connection_views = Mock(  # type: ignore[method-assign]
        side_effect=[RuntimeError("rebuild failed"), None]
    )

    with pytest.raises(RuntimeError, match="rebuild failed"):
        controller.disconnect_digitizer(1)

    assert controller._devices == devices
    assert controller._endpoints == endpoints
    assert controller._device_channels == addresses
    assert controller._host == "board-1.local"
    assert controller._port == 30431
    assert controller._channels == 4
    assert not controller._offline
    for device in devices:
        device.close.assert_not_called()
    assert controller._teardown_connection_runtime.call_args_list == [  # type: ignore[attr-defined]
        call(),
        call(),
    ]
    assert controller._rebuild_connection_views.call_count == 2  # type: ignore[attr-defined]


def test_disconnect_teardown_failure_restores_original_live_workspace() -> None:
    controller = _bare_controller()
    controller._offline = False
    devices = [SimpleNamespace(close=Mock()) for _ in range(4)]
    endpoints = [
        main_window_module.DigitizerEndpoint("board-1.local", 30431, 2),
        main_window_module.DigitizerEndpoint("board-2.local", 30432, 2),
    ]
    addresses = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
        main_window_module.DigitizerChannel(1, 0),
        main_window_module.DigitizerChannel(1, 1),
    ]
    controller._devices = devices  # type: ignore[assignment]
    controller._endpoints = endpoints
    controller._device_channels = addresses
    controller._channels = 4
    controller._coincidence_settings_by_digitizer = {}
    controller._selected_coincidence_digitizer = 0
    controller._teardown_connection_runtime = Mock(  # type: ignore[method-assign]
        side_effect=[RuntimeError("worker stop failed"), None]
    )
    controller._rebuild_connection_views = Mock()  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="worker stop failed"):
        controller.disconnect_digitizer(1)

    assert controller._devices == devices
    assert controller._endpoints == endpoints
    assert controller._device_channels == addresses
    assert controller._host == "board-1.local"
    assert controller._channels == 4
    for device in devices:
        device.close.assert_not_called()
    assert controller._teardown_connection_runtime.call_args_list == [  # type: ignore[attr-defined]
        call(),
        call(),
    ]
    controller._rebuild_connection_views.assert_called_once_with(  # type: ignore[attr-defined]
        on_progress=None,
        normalize_docks=True,
    )


def test_final_disconnect_offline_creation_failure_restores_live_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._offline = False
    devices = [SimpleNamespace(close=Mock()) for _ in range(2)]
    endpoints = [
        main_window_module.DigitizerEndpoint("board.local", 30431, 2)
    ]
    addresses = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
    ]
    controller._devices = devices  # type: ignore[assignment]
    controller._endpoints = endpoints
    controller._device_channels = addresses
    controller._channels = 2
    controller._coincidence_settings_by_digitizer = {}
    controller._selected_coincidence_digitizer = 0
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]
    controller._rebuild_connection_views = Mock()  # type: ignore[method-assign]
    partial_offline = SimpleNamespace(close=Mock())
    monkeypatch.setattr(
        main_window_module,
        "create_offline_digitizer",
        Mock(side_effect=[partial_offline, RuntimeError("offline creation failed")]),
    )

    with pytest.raises(RuntimeError, match="offline creation failed"):
        controller.disconnect_digitizer(0)

    assert controller._devices == devices
    assert controller._endpoints == endpoints
    assert controller._device_channels == addresses
    assert not controller._offline
    for device in devices:
        device.close.assert_not_called()
    partial_offline.close.assert_called_once_with()
    controller._teardown_connection_runtime.assert_not_called()  # type: ignore[attr-defined]
    controller._rebuild_connection_views.assert_not_called()  # type: ignore[attr-defined]


def test_reconnect_reopens_every_configured_digitizer_endpoint() -> None:
    controller = _bare_controller()
    controller._offline = False
    controller._channels = 4
    previous = [SimpleNamespace(close=Mock()) for _ in range(4)]
    controller._devices = previous  # type: ignore[assignment]
    controller._endpoints = [
        main_window_module.DigitizerEndpoint("board-1.local", 30431, 2),
        main_window_module.DigitizerEndpoint("board-2.local", 30432, 2),
    ]
    controller._device_channels = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
        main_window_module.DigitizerChannel(1, 0),
        main_window_module.DigitizerChannel(1, 1),
    ]
    connected = [SimpleNamespace(close=Mock()) for _ in range(4)]
    connector = Mock(side_effect=connected)
    controller._connect_endpoint_channel = connector  # type: ignore[method-assign]
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]
    controller._rebuild_connection_views = Mock()  # type: ignore[method-assign]

    controller.reconnect()

    assert connector.call_args_list == [
        call("board-1.local", 30431, 0),
        call("board-1.local", 30431, 1),
        call("board-2.local", 30432, 0),
        call("board-2.local", 30432, 1),
    ]
    assert controller._devices == connected
    assert controller._device_channels == [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
        main_window_module.DigitizerChannel(1, 0),
        main_window_module.DigitizerChannel(1, 1),
    ]
    controller._teardown_connection_runtime.assert_called_once_with()  # type: ignore[attr-defined]
    for device in previous:
        device.close.assert_called_once_with()
    for device in connected:
        device.close.assert_not_called()


def test_reconnect_open_failure_leaves_existing_workspace_running() -> None:
    controller = _bare_controller()
    controller._offline = False
    previous = [SimpleNamespace(close=Mock()) for _ in range(2)]
    opened = SimpleNamespace(close=Mock())
    controller._devices = previous  # type: ignore[assignment]
    controller._endpoints = [
        main_window_module.DigitizerEndpoint("board.local", 30431, 2)
    ]
    controller._device_channels = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
    ]
    controller._channels = 2
    controller._connect_endpoint_channel = Mock(  # type: ignore[method-assign]
        side_effect=[opened, RuntimeError("replacement unavailable")]
    )
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="replacement unavailable"):
        controller.reconnect()

    opened.close.assert_called_once_with()
    controller._teardown_connection_runtime.assert_not_called()  # type: ignore[attr-defined]
    assert controller._devices == previous
    for device in previous:
        device.close.assert_not_called()


def test_reconnect_rebuild_failure_restores_existing_transports() -> None:
    controller = _bare_controller()
    controller._offline = False
    previous = [SimpleNamespace(close=Mock()) for _ in range(2)]
    replacement = [SimpleNamespace(close=Mock()) for _ in range(2)]
    endpoints = [main_window_module.DigitizerEndpoint("board.local", 30431, 2)]
    addresses = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
    ]
    controller._devices = previous  # type: ignore[assignment]
    controller._endpoints = endpoints
    controller._device_channels = addresses
    controller._channels = 2
    controller._connect_endpoint_channel = Mock(  # type: ignore[method-assign]
        side_effect=replacement
    )
    controller._teardown_connection_runtime = Mock()  # type: ignore[method-assign]
    controller._rebuild_connection_views = Mock(  # type: ignore[method-assign]
        side_effect=[RuntimeError("view rebuild failed"), None]
    )

    with pytest.raises(RuntimeError, match="view rebuild failed"):
        controller.reconnect()

    assert controller._devices == previous
    assert controller._endpoints == endpoints
    assert controller._device_channels == addresses
    for device in replacement:
        device.close.assert_called_once_with()
    for device in previous:
        device.close.assert_not_called()
    assert controller._teardown_connection_runtime.call_args_list == [  # type: ignore[attr-defined]
        call(),
        call(),
    ]


def test_offline_external_replay_panels_are_derived_from_recorded_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._offline = True
    controller._external_controllers = []
    panels = [
        SimpleNamespace(
            configuration_id="GEIGER:7",
            apply_configuration_settings=Mock(),
        ),
        SimpleNamespace(
            configuration_id="PMT:9",
            apply_configuration_settings=Mock(),
        ),
    ]

    def install(devices: object) -> None:
        assert list(devices) == ["recorded-device", "config-only-device"]  # type: ignore[arg-type]
        controller._external_controllers = panels

    controller._build_external_docks = Mock(side_effect=install)  # type: ignore[method-assign]
    device_factory = Mock(side_effect=["recorded-device", "config-only-device"])
    monkeypatch.setattr(
        main_window_module,
        "create_offline_external_device",
        device_factory,
    )
    replay = SimpleNamespace(
        configuration_snapshot=Mock(
            return_value={
                "hardware": {
                    "external_devices": {
                        "GEIGER:7": {"pwm_enable": 1},
                        "PMT:9": {"pwm_enable": 0},
                    },
                },
                "application": {
                    "external_devices": {
                        "GEIGER:7": {"plotted_registers": ["pulses_per_sec"]},
                    },
                },
            },
        ),
    )
    events = [
        TelemetryReplayEvent(
            sequence=0,
            host_monotonic_ns=10,
            source="external.GEIGER:7",
            payload={
                "worker_timestamp": 1.0,
                "values": {"pulses_per_sec": 42},
            },
        ),
    ]

    controller._install_offline_external_replay_controllers(replay, events)

    assert device_factory.call_args_list == [
        call("GEIGER:7", {"pwm_enable": 1}, {"pulses_per_sec": 42}),
        call("PMT:9", {"pwm_enable": 0}, {}),
    ]
    panels[0].apply_configuration_settings.assert_called_once_with(
        {"plotted_registers": ["pulses_per_sec"]}
    )
    panels[1].apply_configuration_settings.assert_called_once_with(None)


def test_waveform_file_opens_standalone_workbench(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._window = object()
    controller._waveform_analysis_dialog = None
    path = Path("channel-1.bin")
    dialog = SimpleNamespace(show_workspace=Mock(), open_path=Mock())
    factory = Mock(return_value=dialog)
    monkeypatch.setattr(main_window_module, "WaveformAnalysisDialog", factory)

    controller.load_waveform_file(path)
    controller.show_waveform_analysis()

    factory.assert_called_once_with(
        parent=controller._window, gate_targets=controller._waveform_mca_targets,
    )
    assert dialog.show_workspace.call_count == 2
    dialog.open_path.assert_called_once_with(path)


def test_psd_file_opens_standalone_readback_workbench(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._window = object()
    controller._psd_readback_dialog = None
    path = Path("events.h5")
    dialog = SimpleNamespace(show_workspace=Mock(), open_path=Mock())
    factory = Mock(return_value=dialog)
    monkeypatch.setattr(main_window_module, "PsdReadbackDialog", factory)

    controller.load_psd_events(path)
    controller.show_psd_event_readback()

    factory.assert_called_once_with(parent=controller._window)
    assert dialog.show_workspace.call_count == 2
    dialog.open_path.assert_called_once_with(path)


def _bare_controller() -> MainWindowController:
    controller = object.__new__(MainWindowController)
    controller._host = "board.local"
    controller._port = 30431
    controller._scope_controllers = []
    controller._current_monitor_controllers = []
    controller._session_replayer = SessionReplayCoordinator(controller)
    return controller


@pytest.mark.parametrize("change", ["order", "channel"])
def test_settings_preflight_precedes_every_write(change, tmp_path):
    from nlab.utils.settings_io import write_configuration

    window = _bare_controller()
    window._offline = False
    window._coincidence_controller = None
    window._devices = [Mock(), Mock()]
    window._endpoints = [main_window_module.DigitizerEndpoint(host, 30431, 1)
                         for host in ("b", "a")]
    hosts = ("a", "b") if change == "order" else ("b", "a")
    path = tmp_path / "new.yaml"
    write_configuration(path, {
        "format_version": 5,
        "connection": {
            "digitizers": [{"id": f"D{i}", "ip": host, "port": 30431, "channels": 1}
                           for i, host in enumerate(hosts, 1)],
            "channel_topology": {"0": "D1:CH0", "1": "D2:CH0"},
        },
        "hardware": {"channels": {
            "0": {"scope": {"trigger_level": 12}},
            "1": {"psu": {"hv_compens_mode": 3}} if change == "channel" else {},
        }},
    })
    with pytest.raises(ValueError, match="topology" if change == "order" else "compensation"):
        window.load_all_settings(path)
    window._devices[0].scope.set_trigger_level.assert_not_called()


def test_shutdown_closes_remaining_channels_after_one_close_fails():
    window = _bare_controller()
    window.clear_session_replay = window._save_dock_state = window._stop_all_workers = Mock()
    for name in ("energy_calibration", "dose_calibration", "mca_peak_analysis",
                 "psd_readback", "current_capture", "waveform_analysis"):
        setattr(window, f"_{name}_dialog", None)
    window._external_devices = Mock()
    first, second = Mock(), Mock()
    first.close.side_effect = OSError("connection lost")
    window._devices = [first, second]
    window.shutdown()
    second.close.assert_called_once_with()
    window._external_devices.close.assert_called_once_with()
    assert not window._devices


def test_session_recording_attaches_buffers_and_enables_mca_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_recorder = None
    controller._mca_event_buffers = {0: object()}  # type: ignore[dict-item]
    identity = {"record_schema": "unknown", "record_schema_source": "unknown"}
    reader = Mock(return_value=identity)
    controller._devices = [SimpleNamespace(mca_dma=SimpleNamespace(transport_identity=reader))]
    controller._scope_frame_buffers = {0: object()}  # type: ignore[dict-item]
    mca = SimpleNamespace(channel=0, set_session_capture_enabled=Mock(return_value=True))
    controller._mca_controllers = [mca]
    configuration = {"format_version": 4}
    controller.configuration_document = Mock(return_value=configuration)  # type: ignore[method-assign]
    recorder = SimpleNamespace(
        is_recording=True,
        record_command=Mock(),
        mark_integrity_issue=Mock(),
    )
    factory = Mock(return_value=recorder)
    monkeypatch.setattr(main_window_module, "SessionRecorder", factory)
    path = Path("measurement.nlab-session")

    assert controller.start_session_recording(path) == path
    reader.assert_called_once_with()
    assert factory.call_args.args[1]["mca_producers"] == {"0": identity}

    factory.assert_called_once_with(
        path,
        configuration,
        mca_event_buffers=controller._mca_event_buffers,
        scope_frame_buffers=controller._scope_frame_buffers,
    )
    mca.set_session_capture_enabled.assert_called_once_with(True)
    assert controller._session_recorder is recorder


def test_session_stop_still_finalizes_when_final_configuration_fails() -> None:
    controller = _bare_controller()
    mca = SimpleNamespace(set_session_capture_enabled=Mock())
    controller._mca_controllers = [mca]
    controller.configuration_document = Mock(side_effect=OSError("transport lost"))  # type: ignore[method-assign]
    path = Path("measurement.nlab-session")
    recorder = SimpleNamespace(
        record_command=Mock(),
        mark_integrity_issue=Mock(),
        stop=Mock(return_value=path),
    )
    controller._session_recorder = recorder

    assert controller.stop_session_recording() == path

    recorder.mark_integrity_issue.assert_called_once_with(
        "final_configuration_snapshot_failed"
    )
    recorder.stop.assert_called_once_with(final_configuration=None)
    mca.set_session_capture_enabled.assert_called_once_with(False)
    assert controller._session_recorder is None


def test_replay_state_is_retained_until_explicitly_cleared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = None
    controller._session_replayer._session_replay_path = None
    controller._session_replayer._session_replay_spectrum_ids = set()
    spectra = [SimpleNamespace(spectrum_id="replay-a"), SimpleNamespace(spectrum_id="replay-b")]
    replay = SimpleNamespace(
        replay_mca_spectra=Mock(return_value=spectra),
        scope_frames=Mock(return_value=[]),
        manifest={"started_monotonic_ns": 1},
        integrity="verified",
    )
    monkeypatch.setattr(replay_module, "SessionReplay", Mock(return_value=replay))
    dialog = SimpleNamespace(
        show_workspace=Mock(),
        add_spectra=Mock(),
        remove_spectra=Mock(),
    )
    controller._mca_peak_analysis_dialog = dialog
    path = Path("measurement.nlab-session")

    assert controller.replay_session(path) is replay
    assert controller.session_replay is replay
    assert controller.session_replay_path == path
    dialog.add_spectra.assert_called_once_with(spectra)
    dialog.show_workspace.assert_not_called()

    controller.clear_session_replay()

    dialog.remove_spectra.assert_called_once_with({"replay-a", "replay-b"})
    assert controller.session_replay is None
    assert controller.session_replay_path is None


def test_replay_created_workbench_still_routes_compton_edges_to_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: replay used to construct the workbench itself without the
    # Compton-edge → energy-calibration connection, so the transfer was dropped.
    controller = _bare_controller()
    controller._session_replayer._session_replay = None
    controller._session_replayer._session_replay_path = None
    controller._session_replayer._session_replay_spectrum_ids = set()
    controller._mca_controllers = []
    controller._window = object()
    controller._mca_peak_analysis_dialog = None
    spectra = [SimpleNamespace(spectrum_id="replay-a")]
    replay = SimpleNamespace(
        replay_mca_spectra=Mock(return_value=spectra),
        scope_frames=Mock(return_value=[]),
        manifest={"started_monotonic_ns": 1},
        integrity="verified",
    )
    monkeypatch.setattr(replay_module, "SessionReplay", Mock(return_value=replay))
    workbench = SimpleNamespace(
        show_workspace=Mock(),
        add_spectra=Mock(),
        compton_calibration_requested=Mock(),
    )
    factory = Mock(return_value=workbench)
    monkeypatch.setattr(main_window_module, "McaPeakAnalysisDialog", factory)

    controller.replay_session(Path("measurement.nlab-session"))
    controller.show_mca_peak_analysis()

    factory.assert_called_once_with(controller._mca_controllers, parent=controller._window)
    workbench.add_spectra.assert_called_once_with(spectra)
    workbench.compton_calibration_requested.connect.assert_called_once_with(
        controller._receive_compton_calibration_points
    )
    workbench.show_workspace.assert_called_once_with()


def test_offline_replay_rejects_missing_channel_before_clearing_current_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    old_replay = object()
    controller._session_replayer._session_replay = old_replay
    controller._session_recorder = None
    controller._coincidence_controller = None
    controller._offline = True
    controller._channels = 1
    replay = SimpleNamespace(
        replay_mca_spectra=Mock(return_value=[]),
        recorded_channels=Mock(return_value=[0, 1]),
    )
    monkeypatch.setattr(replay_module, "SessionReplay", Mock(return_value=replay))

    with pytest.raises(RuntimeError, match="at least 2 channels"):
        controller.replay_session(Path("two-channel.nlab-session"))

    assert controller._session_replayer._session_replay is old_replay


def test_scope_replay_uses_recorded_timing_and_holds_at_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = None
    controller._session_replayer._session_replay_path = None
    controller._session_replayer._session_replay_spectrum_ids = set()
    timer = SimpleNamespace(start=Mock(), stop=Mock())
    controller._session_replayer._session_scope_replay_timer = timer  # type: ignore[assignment]
    scope = SimpleNamespace(
        channel=0,
        set_replay_hardware_interlock=Mock(),
        begin_session_replay=Mock(),
        display_session_replay_frame=Mock(),
        finish_session_replay=Mock(),
        end_session_replay=Mock(),
    )
    controller._scope_controllers = [scope]
    frames = [
        ScopeReplayFrame(
            channel=0,
            sequence=0,
            host_monotonic_ns=200,
            samples=np.array([1, 2], dtype=np.int16),
            sample_period_ns=8,
            source="viewer",
        ),
        ScopeReplayFrame(
            channel=0,
            sequence=1,
            host_monotonic_ns=300,
            samples=np.array([3, 4], dtype=np.int16),
            sample_period_ns=8,
            source="viewer",
        ),
    ]
    replay = SimpleNamespace(
        replay_mca_spectra=Mock(return_value=[]),
        scope_frames=Mock(return_value=frames),
        manifest={"started_monotonic_ns": 100},
        integrity="verified",
    )
    monkeypatch.setattr(replay_module, "SessionReplay", Mock(return_value=replay))
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100, 1_200]),
    )

    controller.replay_session(Path("measurement.nlab-session"))

    scope.begin_session_replay.assert_called_once_with(frame_count=2, duration_ns=200)
    scope.display_session_replay_frame.assert_not_called()
    timer.start.assert_called_once_with(1)

    controller._session_replayer._advance_session_scope_replay()

    assert scope.display_session_replay_frame.call_count == 1
    first_call = scope.display_session_replay_frame.call_args
    np.testing.assert_array_equal(first_call.args[0], [1, 2])
    assert first_call.kwargs["frame_index"] == 1
    scope.finish_session_replay.assert_not_called()

    controller._session_replayer._advance_session_scope_replay()

    assert scope.display_session_replay_frame.call_count == 2
    scope.finish_session_replay.assert_called_once_with(
        frame_count=2,
        duration_ns=200,
    )

    controller.clear_session_replay()
    scope.end_session_replay.assert_called_once_with()


def test_telemetry_replay_uses_recorded_timing_for_psu_and_external(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_telemetry_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    psu = SimpleNamespace(
        begin_session_replay=Mock(),
        display_session_replay_readback=Mock(),
    )
    external = SimpleNamespace(
        configuration_id="sipm:3",
        begin_session_replay=Mock(),
        display_session_replay_readback=Mock(),
    )
    controller._psu_controller_by_device = {0: psu}
    controller._external_controllers = [external]
    replay = SimpleNamespace(manifest={"started_monotonic_ns": 100})
    events = [
        TelemetryReplayEvent(
            sequence=1,
            host_monotonic_ns=200,
            source="psu.ch0",
            payload={"readback": {"timestamp": 1.0, "hv_voltage": 42.0}},
        ),
        TelemetryReplayEvent(
            sequence=2,
            host_monotonic_ns=300,
            source="external.sipm:3",
            payload={"worker_timestamp": 2.0, "values": {"cpu_temp": 31.5}},
        ),
    ]
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100, 1_200]),
    )

    controller._session_replayer._start_session_telemetry_replay(replay, events)

    psu.begin_session_replay.assert_called_once_with()
    external.begin_session_replay.assert_called_once_with()
    psu.display_session_replay_readback.assert_not_called()
    controller._session_replayer._advance_session_telemetry_replay()
    psu.display_session_replay_readback.assert_called_once_with(
        {"timestamp": 1.0, "hv_voltage": 42.0}
    )
    external.display_session_replay_readback.assert_not_called()
    controller._session_replayer._advance_session_telemetry_replay()
    external.display_session_replay_readback.assert_called_once_with(
        2.0,
        {"cpu_temp": 31.5},
    )


def test_current_replay_uses_recorded_timing_and_holds_at_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_current_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    current = SimpleNamespace(
        channel=0,
        begin_session_replay=Mock(),
        display_session_replay_samples=Mock(),
        finish_session_replay=Mock(),
    )
    controller._current_monitor_controllers = [current]
    samples = [
        CurrentReplaySample(0, 200, CurrentSample(0, 200, 10.0, 50)),
        CurrentReplaySample(0, 300, CurrentSample(1, 300, 11.0, 60)),
    ]
    replay = SimpleNamespace(
        manifest={"started_monotonic_ns": 100},
        current_summary=Mock(return_value=ReplayStreamSummary({0: 2}, 200, 300)),
        iter_current_samples=Mock(return_value=iter(samples)),
        current_dropped_samples=Mock(return_value=3),
        configuration_snapshot=Mock(
            return_value={
                "application": {
                    "channels": {"0": {"current_monitor": {"unit": "nA"}}}
                }
            }
        ),
    )
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100, 1_200]),
    )

    controller._session_replayer._start_session_current_replay(replay)

    current.begin_session_replay.assert_called_once_with(
        settings={"unit": "nA"},
        dropped_samples=3,
    )
    current.display_session_replay_samples.assert_not_called()
    controller._session_replayer._advance_session_current_replay()
    assert current.display_session_replay_samples.call_args.args[0][0].raw_code == 10.0
    controller._session_replayer._advance_session_current_replay()
    assert current.display_session_replay_samples.call_count == 2
    current.finish_session_replay.assert_called_once_with()


def test_global_telemetry_is_dispatched_during_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_telemetry_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    controller._psu_controller_by_device = {}
    controller._external_controllers = []
    global_controller = SimpleNamespace(
        begin_session_replay=Mock(),
        display_session_replay_temperature=Mock(),
        display_session_replay_diagnostics=Mock(),
        finish_session_replay=Mock(),
    )
    controller._global_controller = global_controller
    events = [
        TelemetryReplayEvent(
            0,
            100,
            "global.temperature_correction",
            {"readback": {"temperature": 68.0}},
        ),
        TelemetryReplayEvent(
            1,
            200,
            "global.diagnostics",
            {"readings": [{"key": "pll", "value": True}]},
        ),
    ]
    replay = SimpleNamespace(manifest={"started_monotonic_ns": 100})
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100]),
    )

    controller._session_replayer._start_session_telemetry_replay(replay, events)

    global_controller.begin_session_replay.assert_called_once_with()
    global_controller.display_session_replay_temperature.assert_called_once_with(
        {"temperature": 68.0}
    )
    controller._session_replayer._advance_session_telemetry_replay()
    global_controller.display_session_replay_diagnostics.assert_called_once_with(
        [{"key": "pll", "value": True}]
    )
    global_controller.finish_session_replay.assert_called_once_with()


def test_second_digitizer_global_telemetry_replays_to_its_own_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_telemetry_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    controller._psu_controller_by_device = {}
    controller._external_controllers = []
    globals_ = [
        SimpleNamespace(
            begin_session_replay=Mock(),
            display_session_replay_temperature=Mock(),
            display_session_replay_diagnostics=Mock(),
            finish_session_replay=Mock(),
        )
        for _index in range(2)
    ]
    controller._global_controller = globals_[0]
    controller._global_controllers = globals_
    events = [
        TelemetryReplayEvent(
            0,
            100,
            "digitizer.d2.temperature_correction",
            {"readback": {"temperature": 67.5}},
        ),
        TelemetryReplayEvent(
            1,
            200,
            "digitizer.d2.diagnostics",
            {"readings": [{"key": "pll", "value": True}]},
        ),
    ]
    replay = SimpleNamespace(manifest={"started_monotonic_ns": 100})
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100]),
    )

    controller._session_replayer._start_session_telemetry_replay(replay, events)
    controller._session_replayer._advance_session_telemetry_replay()

    globals_[0].begin_session_replay.assert_not_called()
    globals_[1].begin_session_replay.assert_called_once_with()
    globals_[1].display_session_replay_temperature.assert_called_once_with(
        {"temperature": 67.5}
    )
    globals_[1].display_session_replay_diagnostics.assert_called_once_with(
        [{"key": "pll", "value": True}]
    )
    globals_[1].finish_session_replay.assert_called_once_with()


def test_analysis_replay_feeds_recorded_events_to_psd_and_coincidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    worker = Mock()
    factory = Mock(return_value=worker)
    monkeypatch.setattr(replay_module, "SessionAnalysisReplayThread", factory)
    controller._session_replayer._session_analysis_replay_timer = SimpleNamespace(start=Mock())
    psd = SimpleNamespace(
        channel=0, begin_session_replay=Mock(),
        session_replay_accumulator=Mock(return_value=object()),
        use_session_replay_worker=Mock(),
    )
    mca0 = SimpleNamespace(channel=0)
    mca1 = SimpleNamespace(channel=1)
    coincidence = SimpleNamespace(begin_session_replay=Mock())
    controller._psd_controllers = [psd]
    controller._mca_controllers = [mca0, mca1]
    controller._coincidence_controller = coincidence
    events = {
        0: np.array([1, 2], dtype=np.int16),
        1: np.array([3, 4], dtype=np.int16),
    }
    settings = object()
    replay = SimpleNamespace(
        mca_readbacks=Mock(return_value=[]),
        mca_event_batches=Mock(
            return_value=[
                McaReplayBatch(0, 0, 100, events[0]),
                McaReplayBatch(1, 0, 100, events[1]),
            ]
        ),
        configuration_snapshot=Mock(
            return_value={
                "application": {"channels": {"0": {"psd": {"energy_bins": 64}}}}
            }
        ),
        coincidence_settings=Mock(return_value=(settings, {"operator": "AND"})),
        manifest={"started_monotonic_ns": 100},
    )

    controller._session_replayer._start_session_analysis_replay(replay)

    psd.begin_session_replay.assert_called_once_with(settings={"energy_bins": 64})
    coincidence.begin_session_replay.assert_called_once()
    passed_settings, passed_display = coincidence.begin_session_replay.call_args.args
    assert passed_settings is settings
    assert passed_display == {"operator": "AND"}
    assert factory.call_args.kwargs["coincidence_settings"] is settings
    assert factory.call_args.kwargs["coincidence_channels"] == {0: 0, 1: 1}
    worker.start.assert_called_once_with()
    controller._session_replayer._session_analysis_replay_timer.start.assert_called_once_with(100)


def test_analysis_replay_names_the_replayed_session_to_coincidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    monkeypatch.setattr(replay_module, "SessionAnalysisReplayThread", Mock())
    controller._session_replayer._session_analysis_replay_timer = SimpleNamespace(start=Mock())
    coincidence = SimpleNamespace(begin_session_replay=Mock())
    controller._psd_controllers = []
    controller._mca_controllers = [SimpleNamespace(channel=0), SimpleNamespace(channel=1)]
    controller._coincidence_controller = coincidence
    source = object()
    replay = SimpleNamespace(
        mca_readbacks=Mock(return_value=[]),
        mca_event_batches=Mock(
            return_value=[
                McaReplayBatch(channel, 0, 100, np.array([1], dtype=np.int16))
                for channel in (0, 1)
            ]
        ),
        configuration_snapshot=Mock(return_value={}),
        coincidence_settings=Mock(return_value=(object(), {})),
        coincidence_source=Mock(return_value=source),
        manifest={"started_monotonic_ns": 100},
    )

    controller._session_replayer._start_session_analysis_replay(replay)

    replay.coincidence_source.assert_called_once_with((0, 1))
    assert coincidence.begin_session_replay.call_args.kwargs["source"] is source


def test_analysis_replay_only_presents_latest_worker_snapshot() -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_analysis_replay_complete = False
    controller._session_replayer._session_analysis_replay_readback_sequences = {}
    controller._session_replayer._session_analysis_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    mca = SimpleNamespace(
        channel=0, display_session_replay_readback=Mock(), finish_session_replay=Mock(),
    )
    psd = SimpleNamespace(channel=0, display_session_replay_snapshot=Mock())
    coincidence = SimpleNamespace(display_session_replay_snapshot=Mock())
    controller._mca_controllers = [mca]
    controller._psd_controllers = [psd]
    controller._coincidence_controller = coincidence
    controller._session_replayer._session_analysis_replay_mca_channels = {0}
    readback = SimpleNamespace()
    accumulator, result, fit = object(), object(), object()
    snapshot = SimpleNamespace(
        readbacks={0: SimpleNamespace(readback=readback, sequence=1)},
        psd={0: accumulator}, coincidence=result, timing_fit=fit,
        complete=True, processed=3664, error=None,
    )
    controller._session_replayer._session_analysis_replay_worker = SimpleNamespace(
        take_snapshot=Mock(side_effect=[snapshot, None]),
    )

    controller._session_replayer._advance_session_analysis_replay()
    controller._session_replayer._advance_session_analysis_replay()

    assert controller._session_replayer._session_analysis_replay_index == 3664
    mca.display_session_replay_readback.assert_called_once_with(readback)
    mca.finish_session_replay.assert_called_once_with()
    psd.display_session_replay_snapshot.assert_called_once_with(accumulator, True)
    coincidence.display_session_replay_snapshot.assert_called_once_with(result, fit, True)
    timer = controller._session_replayer._session_analysis_replay_timer
    assert timer.start.call_args_list == [call(100), call(100)]


def test_replay_hardware_interlock_reaches_every_hardware_controller() -> None:
    controller = _bare_controller()
    targets = [
        SimpleNamespace(set_replay_hardware_interlock=Mock())
        for _index in range(7)
    ]
    controller._coincidence_controller = targets[0]
    controller._current_monitor_controllers = [targets[1]]
    controller._scope_controllers = [targets[2]]
    controller._mca_controllers = [targets[3]]
    controller._global_controller = targets[4]
    controller._psu_controllers = [targets[5]]
    controller._external_controllers = [targets[6]]
    controller._replay_hardware_interlocked = False

    controller._set_replay_hardware_interlock(True)
    controller._set_replay_hardware_interlock(False)

    # One interlock contract (nlab.controllers.interlock.ReplayInterlock).
    for target in targets:
        assert target.set_replay_hardware_interlock.call_args_list == [
            call(True, resume_background=True),
            call(False, resume_background=True),
        ]


def test_replay_exit_joins_worker_before_restoring_views() -> None:
    controller = _bare_controller()
    sequence = Mock()
    worker = SimpleNamespace(request_stop=sequence.stop, join=sequence.join)
    controller._session_replayer._session_analysis_replay_worker = worker
    controller._session_replayer._session_replay_psd_channels = {0}
    controller._psd_controllers = [
        SimpleNamespace(channel=0, end_session_replay=sequence.restore),
    ]
    controller.clear_session_replay()

    assert sequence.mock_calls == [call.stop(), call.join(), call.restore()]
    assert controller._session_replayer._session_analysis_replay_worker is None


def test_worker_replay_failure_is_logged_and_displayed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_replay_coincidence_active = True
    controller._session_replayer._session_replay_psd_channels = set()
    controller._session_replayer._session_analysis_replay_timer = SimpleNamespace(start=Mock())
    status = SimpleNamespace(setText=Mock())
    controller._coincidence_controller = SimpleNamespace(status=status)
    bar = SimpleNamespace(showMessage=Mock())
    controller._window = SimpleNamespace(statusBar=lambda: bar)
    snapshot = SimpleNamespace(
        processed=0, readbacks={}, psd={}, coincidence=None,
        error="OSError: corrupt recording", complete=False,
    )
    controller._session_replayer._session_analysis_replay_worker = SimpleNamespace(
        take_snapshot=lambda: snapshot,
    )

    controller._session_replayer._advance_session_analysis_replay()

    assert "Session analysis replay failed: OSError: corrupt recording" in caplog.text
    status.setText.assert_called_once()
    bar.showMessage.assert_called_once_with(status.setText.call_args.args[0])
    controller._session_replayer._session_analysis_replay_timer.start.assert_not_called()


def test_general_settings_read_first_channel_and_apply_to_every_channel() -> None:
    controller = _bare_controller()
    scope0 = SimpleNamespace(
        configuration_settings=lambda: {
            "display_mode": 1,
            "persistence": 750,
            "refresh_rate_hz": 20,
        },
        apply_configuration_settings=Mock(),
    )
    scope1 = SimpleNamespace(
        configuration_settings=lambda: {},
        apply_configuration_settings=Mock(),
    )
    mca0 = SimpleNamespace(
        configuration_settings=lambda: {"refresh_rate_hz": 8},
        apply_configuration_settings=Mock(),
    )
    mca1 = SimpleNamespace(
        configuration_settings=lambda: {},
        apply_configuration_settings=Mock(),
    )
    psu0 = SimpleNamespace(
        configuration_settings=lambda: {
            "refresh_interval_ms": 500,
            "plot_time_range_s": 120,
        },
        apply_configuration_settings=Mock(),
    )
    psu1 = SimpleNamespace(
        configuration_settings=lambda: {},
        apply_configuration_settings=Mock(),
    )
    controller._scope_controllers = [scope0, scope1]
    controller._mca_controllers = [mca0, mca1]
    controller._psu_controllers = [psu0, psu1]

    settings = controller.general_configuration_settings()

    assert settings == {
        "scope_display_mode": 1,
        "scope_persistence": 750,
        "scope_refresh_rate_hz": 20,
        "mca_refresh_rate_hz": 8,
        "psu_refresh_interval_ms": 500,
        "psu_plot_time_range_s": 120,
    }

    controller.apply_general_configuration_settings(settings)

    for scope in (scope0, scope1):
        scope.apply_configuration_settings.assert_called_once_with(
            {"display_mode": 1, "persistence": 750, "refresh_rate_hz": 20}
        )
    for mca in (mca0, mca1):
        mca.apply_configuration_settings.assert_called_once_with(
            {"refresh_rate_hz": 8}
        )
    for psu in (psu0, psu1):
        psu.apply_configuration_settings.assert_called_once_with(
            {"refresh_interval_ms": 500, "plot_time_range_s": 120}
        )


def test_differential_histogram_view_mode_applies_to_every_mca_channel() -> None:
    controller = _bare_controller()
    channels = [
        SimpleNamespace(set_differential_histogram=Mock()),
        SimpleNamespace(set_differential_histogram=Mock()),
    ]
    controller._mca_controllers = channels

    controller.set_differential_histogram(True)

    for channel in channels:
        channel.set_differential_histogram.assert_called_once_with(True)


def test_mca_histogram_hover_is_reported_across_channels() -> None:
    controller = object.__new__(MainWindowController)
    controller._mca_controllers = [
        SimpleNamespace(histogram_under_mouse=Mock(return_value=False)),
        SimpleNamespace(histogram_under_mouse=Mock(return_value=True)),
    ]

    assert controller.mca_histogram_under_mouse()


def test_iio_startup_explicitly_requests_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = _bare_controller()
    expected = object()
    factory = Mock(return_value=expected)
    monkeypatch.setattr(main_window_module.Digitizer, "from_iio", factory)

    result = controller._connect_channel(0)

    assert result is expected
    factory.assert_called_once_with(
        channel=0,
        uri="ip:board.local:30431",
        with_ids=True,
    )


def test_startup_builds_one_psu_controller_and_dock_per_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    supplies = [object(), object()]
    controller._devices = [
        SimpleNamespace(
            scope=object(),
            scope_dma=None,
            mca=object(),
            mca_dma=None,
            hv=supply,
            capabilities=SimpleNamespace(mca=False, mca_dma=False),
            mca_available=lambda: False,
        )
        for supply in supplies
    ]
    controller._scope_controllers = []
    controller._mca_controllers = []
    controller._psd_controllers = []
    controller._psd_controller_by_device = {}
    controller._psu_controllers = []
    controller._scope_dock_host = object()
    controller._current_dock_host = object()
    controller._mca_dock_host = object()
    controller._psd_dock_host = object()
    controller._psu_dock_host = object()

    tab_current = SimpleNamespace(setToolTip=Mock())
    tab_mca = SimpleNamespace(setToolTip=Mock())
    tab_psd = SimpleNamespace(setToolTip=Mock())
    tab_psu = SimpleNamespace(setToolTip=Mock())
    main_tabs = SimpleNamespace(
        indexOf=Mock(side_effect=lambda tab: 7 if tab is tab_mca else 8),
        setTabEnabled=Mock(),
    )
    controller._window = SimpleNamespace(
        ui=SimpleNamespace(
            layoutTabScope=SimpleNamespace(addWidget=Mock()),
            layoutTabCurrent=SimpleNamespace(addWidget=Mock()),
            layoutTabMCA=SimpleNamespace(addWidget=Mock()),
            layoutTabPSD=SimpleNamespace(addWidget=Mock()),
            layoutTabPSU=SimpleNamespace(addWidget=Mock()),
            mainTabs=main_tabs,
            tabCurrent=tab_current,
            tabMCA=tab_mca,
            tabPSD=tab_psd,
            tabPSU=tab_psu,
        )
    )

    scope_factory = Mock(side_effect=lambda *args, **kwargs: SimpleNamespace())
    psu_factory = Mock(side_effect=lambda hv: SimpleNamespace(hv=hv))
    monkeypatch.setattr(main_window_module, "ScopeController", scope_factory)
    monkeypatch.setattr(main_window_module, "PSUController", psu_factory)

    made_docks: list[tuple[str, str, object]] = []
    controller._make_dock = Mock(
        side_effect=lambda name, title, widget: (
            made_docks.append((name, title, widget)) or SimpleNamespace()
        )
    )
    controller._populate_dock_host = Mock()

    controller._build_channel_docks()

    assert psu_factory.call_args_list == [call(supplies[0]), call(supplies[1])]
    assert len(controller._psu_controllers) == 2
    assert controller._psu_controller_by_device == {
        0: controller._psu_controllers[0],
        1: controller._psu_controllers[1],
    }
    assert [name for name, _, _ in made_docks if name.startswith("psu_")] == [
        "psu_ch0",
        "psu_ch1",
    ]
    controller._window.ui.layoutTabPSU.addWidget.assert_called_once_with(controller._psu_dock_host)
    main_tabs.setTabEnabled.assert_any_call(8, True)
    tab_psu.setToolTip.assert_called_once_with("")


def test_startup_disables_psu_tab_when_backend_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._devices = [
        SimpleNamespace(
            scope=object(),
            scope_dma=None,
            mca=object(),
            mca_dma=None,
            hv=None,
            capabilities=SimpleNamespace(mca=False, mca_dma=False),
            mca_available=lambda: False,
        )
    ]
    controller._scope_controllers = []
    controller._mca_controllers = []
    controller._psd_controllers = []
    controller._psd_controller_by_device = {}
    controller._psu_controllers = []
    controller._scope_dock_host = object()
    controller._current_dock_host = object()
    controller._mca_dock_host = object()
    controller._psd_dock_host = object()
    controller._psu_dock_host = object()
    tab_current = SimpleNamespace(setToolTip=Mock())
    tab_mca = SimpleNamespace(setToolTip=Mock())
    tab_psd = SimpleNamespace(setToolTip=Mock())
    tab_psu = SimpleNamespace(setToolTip=Mock())
    main_tabs = SimpleNamespace(
        indexOf=Mock(side_effect=lambda tab: 7 if tab is tab_mca else 8),
        setTabEnabled=Mock(),
    )
    controller._window = SimpleNamespace(
        ui=SimpleNamespace(
            layoutTabScope=SimpleNamespace(addWidget=Mock()),
            layoutTabCurrent=SimpleNamespace(addWidget=Mock()),
            layoutTabMCA=SimpleNamespace(addWidget=Mock()),
            layoutTabPSD=SimpleNamespace(addWidget=Mock()),
            layoutTabPSU=SimpleNamespace(addWidget=Mock()),
            mainTabs=main_tabs,
            tabCurrent=tab_current,
            tabMCA=tab_mca,
            tabPSD=tab_psd,
            tabPSU=tab_psu,
        )
    )
    monkeypatch.setattr(
        main_window_module,
        "ScopeController",
        Mock(return_value=SimpleNamespace()),
    )
    controller._make_dock = Mock(return_value=SimpleNamespace())
    controller._populate_dock_host = Mock()

    controller._build_channel_docks()

    assert controller._psu_controllers == []
    assert controller._psu_controller_by_device == {}
    main_tabs.setTabEnabled.assert_any_call(8, False)
    assert "no IDS/HV backend" in tab_psu.setToolTip.call_args.args[0]


def test_startup_builds_mca_features_only_for_capable_channels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    dma = object()
    controller._devices = [
        SimpleNamespace(
            scope=object(),
            scope_dma=None,
            mca=object(),
            mca_dma=dma,
            hv=None,
            capabilities=SimpleNamespace(mca=True, mca_dma=True),
            mca_available=lambda: True,
        ),
        SimpleNamespace(
            scope=object(),
            scope_dma=None,
            mca=object(),
            mca_dma=None,
            hv=None,
            capabilities=SimpleNamespace(mca=False, mca_dma=False),
            mca_available=lambda: False,
        ),
    ]
    controller._scope_controllers = []
    controller._mca_controllers = []
    controller._psd_controllers = []
    controller._psd_controller_by_device = {}
    controller._psu_controllers = []
    controller._scope_dock_host = object()
    controller._current_dock_host = object()
    controller._mca_dock_host = object()
    controller._psd_dock_host = object()
    controller._psu_dock_host = object()

    tab_current = SimpleNamespace(setToolTip=Mock())
    tab_mca = SimpleNamespace(setToolTip=Mock())
    tab_psd = SimpleNamespace(setToolTip=Mock())
    tab_psu = SimpleNamespace(setToolTip=Mock())
    main_tabs = SimpleNamespace(indexOf=Mock(return_value=1), setTabEnabled=Mock())
    controller._window = SimpleNamespace(
        ui=SimpleNamespace(
            layoutTabScope=SimpleNamespace(addWidget=Mock()),
            layoutTabCurrent=SimpleNamespace(addWidget=Mock()),
            layoutTabMCA=SimpleNamespace(addWidget=Mock()),
            layoutTabPSD=SimpleNamespace(addWidget=Mock()),
            layoutTabPSU=SimpleNamespace(addWidget=Mock()),
            mainTabs=main_tabs,
            tabCurrent=tab_current,
            tabMCA=tab_mca,
            tabPSD=tab_psd,
            tabPSU=tab_psu,
        )
    )

    scopes = [object(), object()]
    psd = object()
    mca = object()
    scope_factory = Mock(side_effect=scopes)
    current_factory = Mock(return_value=object())
    psd_factory = Mock(return_value=psd)
    mca_factory = Mock(return_value=mca)
    monkeypatch.setattr(main_window_module, "ScopeController", scope_factory)
    monkeypatch.setattr(main_window_module, "CurrentMonitorController", current_factory)
    monkeypatch.setattr(main_window_module, "PSDController", psd_factory)
    monkeypatch.setattr(main_window_module, "MCAController", mca_factory)
    controller._make_dock = Mock(return_value=SimpleNamespace())
    controller._populate_dock_host = Mock()

    controller._build_channel_docks()

    current_accumulator = scope_factory.call_args_list[0].kwargs["current_accumulator"]
    assert isinstance(
        current_accumulator, main_window_module.ScopeCurrentAccumulator
    )
    current_factory.assert_called_once_with(
        controller._devices[0].mca,
        channel=0,
        auto_start=False,
        scope_controller=scopes[0],
        scope_current_accumulator=current_accumulator,
    )
    assert controller._current_monitor_controllers == [current_factory.return_value]
    assert controller._current_monitor_controller_by_device == {
        0: current_factory.return_value
    }
    psd_buffer = psd_factory.call_args.kwargs["event_buffer"]
    assert isinstance(psd_buffer, main_window_module.McaEventBuffer)
    assert mca_factory.call_args.kwargs["event_buffer"] is psd_buffer
    assert mca_factory.call_args.kwargs["psd_capture"] is psd
    assert controller._psd_controllers == [psd]
    assert controller._psd_controller_by_device == {0: psd}
    assert controller._mca_controller_by_device == {0: mca}
    main_tabs.setTabEnabled.assert_any_call(1, True)
    assert "channel(s): D1:CH1" in tab_mca.setToolTip.call_args.args[0]


def test_startup_builds_one_global_controller_for_each_digitizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._devices = [object(), object()]
    controller._global_dock_host = object()
    layout = SimpleNamespace(indexOf=Mock(return_value=-1), addWidget=Mock())
    controller._window = SimpleNamespace(
        ui=SimpleNamespace(layoutTabGlobal=layout),
    )
    expected = object()
    expected_dock = object()
    factory = Mock(return_value=expected)
    monkeypatch.setattr(main_window_module, "GlobalController", factory)
    controller._make_dock = Mock(return_value=expected_dock)
    controller._populate_dock_host = Mock()

    controller._build_global_tab()

    factory.assert_called_once_with(controller._devices, ["D1:CH0", "D1:CH1"])
    assert controller._global_controller is expected
    assert controller._global_controllers == [expected]
    controller._make_dock.assert_called_once_with(
        "global_panel",
        "D1",
        expected,
    )
    controller._populate_dock_host.assert_called_once_with(
        controller._global_dock_host,
        [expected_dock],
    )
    layout.addWidget.assert_called_once_with(controller._global_dock_host)


def test_coincidence_pair_never_crosses_digitizer_boundary(
    monkeypatch: pytest.MonkeyPatch,
    qapp: object,
) -> None:
    controller = _bare_controller()
    controller._devices = [
        SimpleNamespace(capabilities=SimpleNamespace(mca_dma=True)),
        SimpleNamespace(capabilities=SimpleNamespace(mca_dma=True)),
        SimpleNamespace(capabilities=SimpleNamespace(mca_dma=True)),
    ]
    controller._device_channels = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(1, 0),
        main_window_module.DigitizerChannel(1, 1),
    ]
    mca = [object(), object(), object()]
    controller._mca_controller_by_device = dict(enumerate(mca))
    d1_global = SimpleNamespace(sync_available=True)
    d2_global = SimpleNamespace(sync_available=True)
    controller._global_controller_by_digitizer = {0: d1_global, 1: d2_global}
    controller._coincidence_controller = None
    tab = SimpleNamespace(setToolTip=Mock())
    tabs = SimpleNamespace(indexOf=Mock(return_value=5), setTabEnabled=Mock())
    layout = SimpleNamespace(addWidget=Mock())
    controller._window = SimpleNamespace(
        ui=SimpleNamespace(
            mainTabs=tabs,
            tabCoincidence=tab,
            layoutTabCoincidence=layout,
        )
    )
    created = object()
    factory = Mock(return_value=created)
    monkeypatch.setattr(main_window_module, "CoincidenceController", factory)

    controller._build_coincidence_tab()

    assert controller._coincidence_channels == (1, 2)
    factory.assert_called_once_with(
        controller._devices[1:3],
        mca[1:3],
        d2_global,
        channel_labels=["D2:CH0", "D2:CH1"],
    )
    assert "Cross-digitizer coincidence is disabled" in tab.setToolTip.call_args.args[0]


def test_coincidence_digitizer_selector_switches_same_board_pairs(
    monkeypatch: pytest.MonkeyPatch,
    qapp: object,
) -> None:
    controller = _bare_controller()
    controller._devices = [
        SimpleNamespace(capabilities=SimpleNamespace(mca_dma=True))
        for _ in range(4)
    ]
    controller._device_channels = [
        main_window_module.DigitizerChannel(0, 0),
        main_window_module.DigitizerChannel(0, 1),
        main_window_module.DigitizerChannel(1, 0),
        main_window_module.DigitizerChannel(1, 1),
    ]
    mca = [object(), object(), object(), object()]
    controller._mca_controller_by_device = dict(enumerate(mca))
    globals_by_digitizer = {
        index: SimpleNamespace(sync_available=True) for index in range(2)
    }
    controller._global_controller_by_digitizer = globals_by_digitizer
    controller._coincidence_controller = None
    controller._coincidence_settings_by_digitizer = {}
    controller._selected_coincidence_digitizer = 0
    tab = SimpleNamespace(setToolTip=Mock())
    tabs = SimpleNamespace(indexOf=Mock(return_value=5), setTabEnabled=Mock())
    layout = SimpleNamespace(addWidget=Mock(), removeWidget=Mock())
    controller._window = SimpleNamespace(
        ui=SimpleNamespace(
            mainTabs=tabs,
            tabCoincidence=tab,
            layoutTabCoincidence=layout,
        )
    )

    first = SimpleNamespace(
        active=False,
        configuration_settings=Mock(return_value={"gate_ns": 120}),
        apply_configuration_settings=Mock(),
        set_digitizer_selector_widget=Mock(),
        setParent=Mock(),
        deleteLater=Mock(),
    )
    second = SimpleNamespace(
        active=False,
        configuration_settings=Mock(return_value={"gate_ns": 240}),
        apply_configuration_settings=Mock(),
        set_digitizer_selector_widget=Mock(),
        setParent=Mock(),
        deleteLater=Mock(),
    )
    restored_first = SimpleNamespace(
        active=False,
        configuration_settings=Mock(return_value={"gate_ns": 120}),
        apply_configuration_settings=Mock(),
        set_digitizer_selector_widget=Mock(),
        setParent=Mock(),
        deleteLater=Mock(),
    )
    factory = Mock(side_effect=[first, second, restored_first])
    monkeypatch.setattr(main_window_module, "CoincidenceController", factory)

    controller._build_coincidence_tab()

    selector = controller._coincidence_selector
    assert selector is not None
    assert selector.count() == 2
    assert selector.itemData(0) == 0
    assert selector.itemData(1) == 1
    assert "D1:CH0 + D1:CH1" in selector.itemText(0)
    assert "D2:CH0 + D2:CH1" in selector.itemText(1)
    assert controller._coincidence_channels == (0, 1)
    first.set_digitizer_selector_widget.assert_called_once_with(
        controller._coincidence_selector_row
    )

    selector.setCurrentIndex(1)

    assert controller._coincidence_controller is second
    assert controller._coincidence_channels == (2, 3)
    assert controller._selected_coincidence_digitizer == 1
    first.configuration_settings.assert_called_once_with()
    assert first.set_digitizer_selector_widget.call_args_list == [
        call(controller._coincidence_selector_row),
        call(None),
    ]
    second.set_digitizer_selector_widget.assert_called_once_with(
        controller._coincidence_selector_row
    )
    first.setParent.assert_called_once_with(None)
    first.deleteLater.assert_called_once_with()

    second.active = True
    selector.setCurrentIndex(0)

    assert selector.currentData() == 1
    assert controller._coincidence_controller is second
    assert factory.call_count == 2

    second.active = False
    selector.setCurrentIndex(0)

    assert controller._coincidence_controller is restored_first
    assert controller._coincidence_channels == (0, 1)
    assert second.set_digitizer_selector_widget.call_args_list == [
        call(controller._coincidence_selector_row),
        call(None),
    ]
    restored_first.set_digitizer_selector_widget.assert_called_once_with(
        controller._coincidence_selector_row
    )
    restored_first.apply_configuration_settings.assert_called_once_with(
        {"gate_ns": 120}
    )


def test_reset_dock_host_restores_flat_physical_channel_order() -> None:
    docks = {
        index: SimpleNamespace(
            objectName=Mock(return_value=f"scope_ch{index}"),
            setFloating=Mock(),
            show=Mock(),
            raise_=Mock(),
        )
        for index in range(4)
    }
    scrambled = [docks[0], docks[3], docks[2], docks[1]]
    host = SimpleNamespace(
        findChildren=Mock(return_value=scrambled),
        removeDockWidget=Mock(),
        addDockWidget=Mock(),
        tabifyDockWidget=Mock(),
    )

    MainWindowController._reset_dock_host(host)  # type: ignore[arg-type]

    ordered = [docks[index] for index in range(4)]
    assert host.removeDockWidget.call_args_list == [call(dock) for dock in ordered]
    assert host.addDockWidget.call_args_list == [
        call(main_window_module.Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        for dock in ordered
    ]
    assert host.tabifyDockWidget.call_args_list == [
        call(docks[0], docks[1]),
        call(docks[1], docks[2]),
        call(docks[2], docks[3]),
    ]
    docks[0].raise_.assert_called_once_with()


def test_saved_dock_layout_is_reset_when_channel_topology_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values: dict[str, object] = {
        MainWindowController._DOCK_STATE_KEY_SCOPE: b"four-channel-state",
        MainWindowController._dock_topology_key("scope"): [
            "scope_ch0",
            "scope_ch1",
            "scope_ch2",
            "scope_ch3",
        ],
    }

    class MemorySettings:
        def value(self, key: str) -> object | None:
            return values.get(key)

        def setValue(self, key: str, value: object) -> None:  # noqa: N802
            values[key] = value

    docks = [
        SimpleNamespace(
            objectName=Mock(return_value=f"scope_ch{index}"),
            setFloating=Mock(),
            show=Mock(),
            raise_=Mock(),
        )
        for index in range(2)
    ]
    host = SimpleNamespace(
        findChildren=Mock(return_value=docks),
        removeDockWidget=Mock(),
        addDockWidget=Mock(),
        tabifyDockWidget=Mock(),
        restoreState=Mock(return_value=True),
        saveState=Mock(return_value=b"two-channel-state"),
    )
    controller = _bare_controller()
    controller._dock_state_hosts = Mock(  # type: ignore[method-assign]
        return_value=(("scope", controller._DOCK_STATE_KEY_SCOPE, host),)
    )
    monkeypatch.setattr(main_window_module, "QSettings", MemorySettings)

    controller._restore_dock_state()

    host.restoreState.assert_not_called()
    assert host.tabifyDockWidget.call_args_list == [call(docks[0], docks[1])]
    assert values[controller._DOCK_STATE_KEY_SCOPE] == b"two-channel-state"
    assert values[controller._dock_topology_key("scope")] == [
        "scope_ch0",
        "scope_ch1",
    ]


def test_saved_dock_layout_is_restored_when_channel_topology_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = b"two-channel-state"
    values: dict[str, object] = {
        MainWindowController._DOCK_STATE_KEY_SCOPE: state,
        MainWindowController._dock_topology_key("scope"): [
            "scope_ch0",
            "scope_ch1",
        ],
    }

    class MemorySettings:
        def value(self, key: str) -> object | None:
            return values.get(key)

        def setValue(self, key: str, value: object) -> None:  # noqa: N802
            values[key] = value

    docks = [
        SimpleNamespace(objectName=Mock(return_value=f"scope_ch{index}"))
        for index in range(2)
    ]
    host = SimpleNamespace(
        findChildren=Mock(return_value=docks),
        restoreState=Mock(return_value=True),
    )
    controller = _bare_controller()
    controller._dock_state_hosts = Mock(  # type: ignore[method-assign]
        return_value=(("scope", controller._DOCK_STATE_KEY_SCOPE, host),)
    )
    monkeypatch.setattr(main_window_module, "QSettings", MemorySettings)

    controller._restore_dock_state()

    host.restoreState.assert_called_once_with(state)


def test_configured_dock_layout_is_ignored_when_channel_topology_changed() -> None:
    docks = [
        SimpleNamespace(
            objectName=Mock(return_value=f"mca_ch{index}"),
            setFloating=Mock(),
            show=Mock(),
            raise_=Mock(),
        )
        for index in range(2)
    ]
    host = SimpleNamespace(
        findChildren=Mock(return_value=docks),
        removeDockWidget=Mock(),
        addDockWidget=Mock(),
        tabifyDockWidget=Mock(),
        restoreState=Mock(return_value=True),
    )
    controller = _bare_controller()
    controller._dock_state_hosts = Mock(  # type: ignore[method-assign]
        return_value=(("mca", controller._DOCK_STATE_KEY_MCA, host),)
    )

    controller._restore_yaml_dock_layout(
        {
            "mca": "c3RhbGU=",
            "topology": {
                "mca": ["mca_ch0", "mca_ch1", "mca_ch2", "mca_ch3"],
            },
        }
    )

    host.restoreState.assert_not_called()
    assert host.tabifyDockWidget.call_args_list == [call(docks[0], docks[1])]


def test_startup_discovers_external_modules_and_builds_one_dock_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    modules = [
        SimpleNamespace(
            device_type=SimpleNamespace(name="SIPM"),
            device_id=3,
        ),
        SimpleNamespace(
            device_type=SimpleNamespace(name="GEIGER"),
            device_id=7,
        ),
    ]
    controller._external_devices = SimpleNamespace(
        discover=Mock(return_value=modules),
    )
    controller._external_controllers = []
    controller._external_dock_host = object()

    tab_external = SimpleNamespace(setToolTip=Mock())
    layout = SimpleNamespace(indexOf=Mock(return_value=-1), addWidget=Mock())
    main_tabs = SimpleNamespace(indexOf=Mock(return_value=9), setTabEnabled=Mock())
    controller._window = SimpleNamespace(
        ui=SimpleNamespace(
            layoutTabExternal=layout,
            mainTabs=main_tabs,
            tabExternal=tab_external,
        ),
    )

    created_controllers = [object(), object()]
    factory = Mock(side_effect=created_controllers)
    monkeypatch.setattr(main_window_module, "ExternalDeviceController", factory)
    docks = [object(), object()]
    controller._make_dock = Mock(side_effect=docks)
    controller._populate_dock_host = Mock()

    controller._build_external_docks()

    controller._external_devices.discover.assert_called_once_with("board.local")
    assert factory.call_args_list == [call(modules[0]), call(modules[1])]
    assert controller._external_controllers == created_controllers
    assert controller._make_dock.call_args_list == [
        call("external_0", "Sipm #3", created_controllers[0]),
        call("external_1", "Geiger #7", created_controllers[1]),
    ]
    controller._populate_dock_host.assert_called_once_with(
        controller._external_dock_host,
        docks,
    )
    layout.addWidget.assert_called_once_with(controller._external_dock_host)
    main_tabs.setTabEnabled.assert_called_once_with(9, True)
    tab_external.setToolTip.assert_called_once_with("")


def test_external_tab_is_disabled_when_discovery_finds_no_modules() -> None:
    controller = _bare_controller()
    controller._external_devices = SimpleNamespace(discover=Mock(return_value=[]))
    controller._external_controllers = []
    controller._external_dock_host = object()

    tab_external = SimpleNamespace(setToolTip=Mock())
    layout = SimpleNamespace(indexOf=Mock(return_value=0), addWidget=Mock())
    main_tabs = SimpleNamespace(indexOf=Mock(return_value=9), setTabEnabled=Mock())
    controller._window = SimpleNamespace(
        ui=SimpleNamespace(
            layoutTabExternal=layout,
            mainTabs=main_tabs,
            tabExternal=tab_external,
        ),
    )
    controller._populate_dock_host = Mock()

    controller._build_external_docks()

    controller._external_devices.discover.assert_called_once_with("board.local")
    controller._populate_dock_host.assert_called_once_with(
        controller._external_dock_host,
        [],
    )
    layout.addWidget.assert_not_called()
    main_tabs.setTabEnabled.assert_called_once_with(9, False)
    assert "No external Modbus modules" in tab_external.setToolTip.call_args.args[0]


def test_shutdown_requests_all_pollers_before_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    events: list[str] = []

    def record(name: str) -> Mock:
        return Mock(side_effect=lambda *args: events.append(name))

    controller._global_controller = SimpleNamespace(
        request_polling_stop=record("request-global"),
        disarm_sync=record("disarm-global"),
        stop_polling_sync=record("wait-global"),
    )
    controller._scope_controllers = [
        SimpleNamespace(
            _refresh_timer=SimpleNamespace(stop=record("stop-scope-timer")),
            stop_dma_sync=record("wait-scope-dma"),
        )
    ]
    controller._mca_controllers = [
        SimpleNamespace(
            stop_dma_sync=record("wait-mca-dma"),
            stop_worker_sync=record("wait-mca-worker"),
        )
    ]
    controller._psd_controllers = [SimpleNamespace(stop_processing=record("stop-psd"))]
    controller._psu_controllers = [
        SimpleNamespace(
            request_monitor_stop=record("request-psu"),
            stop_monitor_sync=record("wait-psu"),
        )
    ]
    controller._external_controllers = [
        SimpleNamespace(
            request_polling_stop=record("request-external"),
            stop_polling_sync=record("wait-external"),
        )
    ]
    controller._current_monitor_controllers = [
        SimpleNamespace(
            request_monitor_stop=record("request-current"),
            stop_monitor_sync=record("wait-current"),
        )
    ]
    controller._thread = None
    thread_pool = SimpleNamespace(waitForDone=record("wait-thread-pool"))
    monkeypatch.setattr(
        main_window_module.QThreadPool,
        "globalInstance",
        Mock(return_value=thread_pool),
    )

    controller._stop_all_workers()

    assert events[:4] == [
        "request-global",
        "request-psu",
        "request-external",
        "request-current",
    ]
    first_wait = min(index for index, event in enumerate(events) if event.startswith("wait-"))
    assert all(
        events.index(request) < first_wait
        for request in (
            "request-global",
            "request-psu",
            "request-external",
            "request-current",
        )
    )


def test_global_stop_request_keeps_worker_alive_and_emits_only_once() -> None:
    request_shutdown = Mock()
    worker = SimpleNamespace(request_shutdown=request_shutdown)
    controller = SimpleNamespace(
        _temperature_worker=worker,
        _temperature_worker_stop_requested=False,
    )

    GlobalController._request_temperature_correction_stop(controller)  # type: ignore[arg-type]
    GlobalController._request_temperature_correction_stop(controller)  # type: ignore[arg-type]

    request_shutdown.assert_called_once_with()
    assert controller._temperature_worker is worker
    assert controller._temperature_worker_stop_requested


def test_global_stop_request_tolerates_already_deleted_qobject() -> None:
    controller = SimpleNamespace(
        _worker=SimpleNamespace(
            request_shutdown=Mock(side_effect=RuntimeError("Signal source has been deleted")),
        ),
        _worker_stop_requested=False,
    )

    GlobalController._request_diagnostics_stop(controller)  # type: ignore[arg-type]

    assert controller._worker_stop_requested


def test_peak_analysis_workbench_is_modeless_and_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._mca_controllers = [object(), object()]
    controller._window = object()
    controller._mca_peak_analysis_dialog = None
    dialog = SimpleNamespace(show_workspace=Mock(), compton_calibration_requested=Mock())
    factory = Mock(return_value=dialog)
    monkeypatch.setattr(main_window_module, "McaPeakAnalysisDialog", factory)

    controller.show_mca_peak_analysis()
    controller.show_mca_peak_analysis()

    factory.assert_called_once_with(controller._mca_controllers, parent=controller._window)
    assert dialog.show_workspace.call_count == 2
    dialog.compton_calibration_requested.connect.assert_called_once_with(
        controller._receive_compton_calibration_points
    )


def test_compton_edges_route_between_workbench_and_energy_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nlab.analysis.energy_calibration import CalibrationPoint, CalibrationPointTransfer
    from nlab.analysis.spectrum import Spectrum

    controller = _bare_controller()
    controller._mca_controllers = [object()]
    controller._window = object()
    controller._mca_peak_analysis_dialog = None
    controller._energy_calibration_dialog = None
    workbench = SimpleNamespace(
        show_workspace=Mock(),
        compton_calibration_requested=Mock(),
        add_compton_datasets=Mock(),
    )
    calibration = SimpleNamespace(
        show_workspace=Mock(),
        compton_fit_requested=Mock(),
        add_calibration_points=Mock(),
    )
    monkeypatch.setattr(main_window_module, "McaPeakAnalysisDialog", Mock(return_value=workbench))
    monkeypatch.setattr(
        main_window_module, "EnergyCalibrationDialog", Mock(return_value=calibration)
    )
    transfer = CalibrationPointTransfer(
        points=(CalibrationPoint(2145.0, 477.334, source="compton-edge fit"),),
        energy_unit="keVee",
        source_label="Compton-edge fit",
        channel=0,
    )
    spectrum = Spectrum.create(label="Cs-137", counts=np.arange(16.0), source="mca")

    controller._receive_compton_calibration_points(transfer)
    controller._open_compton_edge_fit([spectrum, "ignored"])
    controller._receive_compton_calibration_points("not a transfer")

    calibration.compton_fit_requested.connect.assert_called_once_with(
        controller._open_compton_edge_fit
    )
    calibration.add_calibration_points.assert_called_once_with(transfer)
    workbench.add_compton_datasets.assert_called_once_with([spectrum])
    assert calibration.show_workspace.call_count == 1
    assert workbench.show_workspace.call_count == 1


def test_saved_sums_open_independent_tool_without_current_or_device(monkeypatch) -> None:
    dialog = Mock()
    factory = Mock(return_value=dialog)
    monkeypatch.setattr(main_window_module, "CurrentCaptureDialog", factory)
    controller = SimpleNamespace(_current_capture_dialog=None, _window=Mock())
    path = Path("recorded-sums.h5")
    MainWindowController.show_scope_sums(controller)
    MainWindowController.show_scope_sums(controller, path)
    factory.assert_called_once_with(parent=controller._window)
    assert dialog.show_workspace.call_count == 2
    dialog.open_path.assert_called_once_with(path)
