"""Real controllers on a recording, transport-free backend.

Characterization tests build the production ScopeController, MCAController
and PSUController on top of the Offline-mode backend and observe them only
through public surfaces (widgets, signals, settings and backend writes), so
internal refactoring cannot break them by renaming private attributes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock

from nlab.hardware.digitizer.backends.base import DigitizerBackend, IDSBackend
from nlab.hardware.digitizer.digitizer import Digitizer
from nlab.hardware.digitizer.offline import _OfflineDigitizerBackend, _OfflineIDSBackend
from nlab.hardware.digitizer.scope import PARAMETER_SPECS, Scope, TriggerMode


class RecordingBackend(_OfflineDigitizerBackend):
    """Offline backend that records every hardware write in order."""

    def __init__(self, channel: int = 0) -> None:
        self.writes: list[tuple[str, object]] = []
        super().__init__(channel)
        self.writes.clear()  # construction defaults are not test actions

    def __getattr__(self, name: str) -> Callable[..., object]:
        attribute = super().__getattr__(name)
        if not name.startswith("set_"):
            return attribute

        def record(value: object) -> None:
            self.writes.append((name, value))
            attribute(value)

        return record

    def configure_mca_parameters(self, values: dict[str, int]) -> None:
        if hasattr(self, "writes"):
            self.writes.append(("configure_mca_parameters", dict(values)))
        super().configure_mca_parameters(values)

    def written(self, name: str) -> list[object]:
        """Values written through ``name`` (e.g. ``"set_enable"``), in order."""
        return [value for setter, value in self.writes if setter == name]


class RecordingIDSBackend(_OfflineIDSBackend):
    def __init__(self) -> None:
        self.writes: list[tuple[str, object]] = []
        super().__init__()

    def __getattr__(self, name: str) -> Callable[..., object]:
        attribute = super().__getattr__(name)
        if not name.startswith("set_"):
            return attribute

        def record(value: object) -> None:
            self.writes.append((name, value))
            attribute(value)

        return record


def recording_digitizer(
    channel: int = 0,
) -> tuple[Digitizer, RecordingBackend, RecordingIDSBackend]:
    backend = RecordingBackend(channel)
    ids = RecordingIDSBackend()
    device = Digitizer(
        cast(DigitizerBackend, backend), cast(IDSBackend, ids), mca_dma=None,
    )
    return device, backend, ids


def signal_log(signal: Any) -> list[tuple[Any, ...]]:
    """Collect a Qt signal's emissions as argument tuples."""
    received: list[tuple[Any, ...]] = []
    signal.connect(lambda *args: received.append(args))
    return received


if TYPE_CHECKING:
    from nlab.controllers.main_window_controller import MainWindowController


def _bare_controller() -> MainWindowController:
    from nlab.controllers.main_window_controller import MainWindowController
    from nlab.controllers.session_replay_coordinator import SessionReplayCoordinator

    controller = object.__new__(MainWindowController)
    controller._host = "board.local"
    controller._port = 30431
    controller._scope_controllers = []
    controller._current_monitor_controllers = []
    controller._coincidence_controller = None
    controller._coincidence_filter_zero_zc_offset = False
    controller._coincidence_fit_y0 = True
    controller._session_replayer = SessionReplayCoordinator(controller)
    return controller


def scope_model() -> MagicMock:
    scope = MagicMock(spec=Scope)
    scope.specs = PARAMETER_SPECS
    scope.get_trigger_level.return_value = 0
    scope.get_dac_value.return_value = 512
    scope.get_pretrigger_samples.return_value = 32
    scope.get_frame_samples.return_value = 1024
    scope.get_frame_period_cycles.return_value = 0
    scope.get_trigger_mode.return_value = TriggerMode.ANY_BELOW
    scope.frame_period_cycles_supported.return_value = True
    scope.dma_active.return_value = False
    scope.get_enable.return_value = False
    return scope
