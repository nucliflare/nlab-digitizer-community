"""Physical channel identity and rollback state for one digitizer workspace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nlab.hardware.digitizer.digitizer import Digitizer


@dataclass(frozen=True)
class DigitizerEndpoint:
    """One physical digitizer and the channels opened from its IIO endpoint."""

    host: str
    port: int
    channels: int


@dataclass(frozen=True)
class DigitizerChannel:
    """Physical address for one entry in the flat controller/device lists."""

    digitizer: int
    channel: int


@dataclass(frozen=True)
class _ConnectionTopology:
    """Validated device ownership and addressing for one complete workspace."""

    offline: bool
    endpoints: tuple[DigitizerEndpoint, ...]
    devices: tuple[Digitizer, ...]
    device_channels: tuple[DigitizerChannel, ...]
    offline_port: int

    def __post_init__(self) -> None:
        if len(self.devices) != len(self.device_channels):
            raise ValueError("every digitizer channel requires one physical address")
        if self.offline:
            if self.endpoints:
                raise ValueError("offline topology cannot contain hardware endpoints")
            return
        if not self.endpoints:
            raise ValueError("live topology requires at least one hardware endpoint")
        expected_channels = tuple(
            DigitizerChannel(digitizer, channel)
            for digitizer, endpoint in enumerate(self.endpoints)
            for channel in range(endpoint.channels)
        )
        if self.device_channels != expected_channels:
            raise ValueError("digitizer devices and endpoint channels are inconsistent")

    @property
    def host(self) -> str:
        return "" if self.offline else self.endpoints[0].host

    @property
    def port(self) -> int:
        return self.offline_port if self.offline else self.endpoints[0].port


@dataclass(frozen=True)
class _ConnectionRuntime:
    """Rollback snapshot for a topology and its per-board UI state."""

    topology: _ConnectionTopology
    coincidence_settings: dict[int, dict[str, object]]
    selected_coincidence_digitizer: int
    replay_hardware_interlocked: bool


@dataclass(frozen=True)
class CoincidenceDigitizerOption:
    """One same-board pair eligible for the coincidence workspace."""

    digitizer: int
    device_indices: tuple[int, int]
