"""Opening, replacing and rolling back offline and live digitizer workspaces."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from nlab.controllers import main_window_controller as main_window_module
from tests._controller_harness import _bare_controller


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


@pytest.mark.parametrize(
    "stage,reason", [("teardown", "worker stop failed"), ("rebuild", "rebuild failed")],
)
def test_disconnect_failure_restores_original_live_workspace(stage, reason):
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
    teardown, rebuild = Mock(), Mock()
    controller._teardown_connection_runtime = teardown
    controller._rebuild_connection_views = rebuild
    failing = teardown if stage == "teardown" else rebuild
    failing.side_effect = [RuntimeError(reason), None]

    with pytest.raises(RuntimeError, match=reason):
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
    if stage == "teardown":
        rebuild.assert_called_once_with(on_progress=None, normalize_docks=True)
    else:
        assert rebuild.call_count == 2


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
