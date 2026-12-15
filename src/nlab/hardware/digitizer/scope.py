from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import TypedDict

import numpy as np

from .backends.base import ScopeBackend

SCOPE_ADC_SAMPLE_PERIOD_NS = 2
SCOPE_DATAPATH_CLOCK_PERIOD_NS = 8
# PetaLinux 98ced6f docs/user-api.md, "Sample scale": 12-bit samples
# occupy the high 12 bits. These are sample rails, not trigger limits.
SCOPE_ADC_LOW = -32_768
SCOPE_ADC_HIGH = 32_752

# ---------------------------------------------------------------------------
# Parameter spec types — used for validation and GUI settings generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RangeSpec:
    min_val: int | float
    max_val: int | float
    step: int | float
    default: int | float

    def validate(self, val: int | float, name: str = "") -> None:
        if not (self.min_val <= val <= self.max_val):
            raise ValueError(f"{name}: {val} out of range [{self.min_val}, {self.max_val}]")
        if self.step and isinstance(val, int) and isinstance(self.step, int):
            if (val - self.min_val) % self.step != 0:
                raise ValueError(f"{name}: {val} not aligned to step {self.step}")

    def scaled(self, factor: int) -> RangeSpec:
        """The same range in other units, e.g. ADC samples to nanoseconds."""
        return RangeSpec(
            self.min_val * factor, self.max_val * factor,
            self.step * factor, self.default * factor,
        )


@dataclass(frozen=True)
class ListSpec:
    items: tuple[bool | int | float | str, ...]
    default: bool | int | float | str

    def validate(self, val: bool | int | float | str, name: str = "") -> None:
        if val not in self.items:
            raise ValueError(f"{name}: '{val}' not in {self.items}")


ParameterSpec = RangeSpec | ListSpec


def range_spec[K](specs: Mapping[K, ParameterSpec], key: K) -> RangeSpec:
    """Look up a numeric parameter; a list spec here is a programming error."""
    spec = specs[key]
    if not isinstance(spec, RangeSpec):
        raise TypeError(f"parameter {key!r} is not a numeric range")
    return spec


def choice_default[K](specs: Mapping[K, ParameterSpec], key: K) -> int:
    """The integer default of an enumerated parameter."""
    spec = specs[key]
    if not isinstance(spec, ListSpec) or not isinstance(spec.default, int):
        raise TypeError(f"parameter {key!r} is not an integer choice")
    return spec.default


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TriggerMode(IntEnum):
    ANY_ABOVE = 0
    ANY_BELOW = 1
    FALLING_EDGE = 2
    RISING_EDGE = 3
    TIMED = 4
    PERIODIC_SUM = 5


class ScopeParam(IntEnum):
    # Values equal the corresponding vdpp_config.json "scope" section widget id
    TRIGGER_LEVEL = 1
    PRETRIGGER_SAMPLES = 2
    FRAME_SAMPLES = 3
    EDGE_MODE = 4
    DAC_VALUE = 5
    FRAME_PERIOD_CYCLES = 101


# ---------------------------------------------------------------------------
# Parameter specs (hardware limits)
# ---------------------------------------------------------------------------

PARAMETER_SPECS: dict[ScopeParam, ParameterSpec] = {
    # vdpp-scope.c / user-api.md, confirmed by live v121 IIO discovery.
    ScopeParam.TRIGGER_LEVEL: RangeSpec(min_val=-32768, max_val=32767, step=1, default=0),
    # Four ADC samples arrive per datapath beat, so both lengths are exact
    # multiples of four. The driver rejects, rather than rounds, bad values.
    ScopeParam.PRETRIGGER_SAMPLES: RangeSpec(min_val=0, max_val=1020, step=4, default=32),
    ScopeParam.FRAME_SAMPLES: RangeSpec(min_val=4, max_val=8188, step=4, default=1024),
    # vdpp-scope.c's Scope_Frame_Period is a gap after each frame, expressed
    # directly in 125 MHz datapath clocks. The IIO attribute accepts the full
    # unsigned 16-bit range with no client-side conversion.
    ScopeParam.FRAME_PERIOD_CYCLES: RangeSpec(
        min_val=0, max_val=65535, step=1, default=0,
    ),
    ScopeParam.EDGE_MODE: ListSpec(
        items=tuple(m.name for m in TriggerMode),
        default=TriggerMode.ANY_BELOW,
    ),
    # 0-1023: confirmed live against vdpp_afe_dac's baseline_available
    # (min=0, step=1, max=1023) -- 1024 is rejected by the driver with
    # ERANGE, so the spec must match the hardware's real range, not just
    # the round-number ceiling an older comment assumed.
    ScopeParam.DAC_VALUE: RangeSpec(min_val=0, max_val=1023, step=1, default=512),
}


# ---------------------------------------------------------------------------
# TypedDict for GUI settings consumers
# ---------------------------------------------------------------------------


class ScopeSettingEntry(TypedDict):
    id: int
    value: int | str | bool


# ---------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------


class _TriggerModeMirror:
    """Last trigger mode written or read by any client of one Scope channel.

    Shared by a Scope and the isolated clients it creates (Auto Setup, the
    viewer), so a mode change on any of them is visible to the others without
    a network read. A single attribute assignment is atomic under the GIL.
    """

    __slots__ = ("mode",)

    def __init__(self) -> None:
        self.mode: TriggerMode | None = None


class Scope:
    """High-level scope interface. All validation lives here; the backend is
    a thin hardware translator with no business logic."""

    specs: dict[ScopeParam, ParameterSpec] = PARAMETER_SPECS

    def __init__(
        self, backend: ScopeBackend, *, _trigger_mirror: _TriggerModeMirror | None = None
    ) -> None:
        self._b = backend
        self._trigger_mirror = _trigger_mirror or _TriggerModeMirror()

    def create_isolated_client(self) -> Scope:
        """Create a scope client whose transport belongs to a worker thread."""
        return type(self)(
            self._b.create_isolated_scope_backend(), _trigger_mirror=self._trigger_mirror
        )

    def close(self) -> None:
        """Close this client's backend connection."""
        self._b.close()

    # ---- read-only device info ----

    def get_ip_version(self) -> int:
        return self._b.get_ip_version()

    def get_mem_frame_size(self) -> int:
        return self._b.get_mem_frame_size()

    # ---- arm / disarm ----

    def get_enable(self) -> bool:
        return self._b.get_enable()

    def set_enable(self, val: bool) -> None:
        self._b.set_enable(val)

    def dma_active(self) -> bool:
        """Whether the driver currently owns an armed Scope DMA buffer."""
        return self._b.scope_dma_active()

    def start(self) -> None:
        self._b.set_enable(True)

    def stop(self) -> None:
        self._b.set_enable(False)

    # ---- trigger ----

    def get_trigger_level(self) -> int:
        return self._b.get_trigger_level()

    def set_trigger_level(self, val: int) -> None:
        PARAMETER_SPECS[ScopeParam.TRIGGER_LEVEL].validate(val, "trigger_level")
        self._b.set_trigger_level(val)

    def supported_trigger_modes(self) -> tuple[TriggerMode, ...]:
        reader = getattr(self._b, "get_scope_trigger_modes", None)
        modes = reader() if reader is not None else tuple(range(5))
        return tuple(TriggerMode(mode) for mode in modes)

    def get_trigger_mode(self) -> TriggerMode:
        """Read the hardware trigger mode (one IIO round trip)."""
        mode = TriggerMode(self._b.get_edge())
        self._trigger_mirror.mode = mode
        return mode

    def cached_trigger_mode(self) -> TriggerMode:
        """Last mode this channel's clients wrote or read; reads once if unknown.

        For high-rate GUI ticks. Every write goes through set_trigger_mode()
        on this Scope or one of its isolated clients, so the mirror cannot
        miss an nlab-originated change.
        """
        mode = self._trigger_mirror.mode
        return mode if mode is not None else self.get_trigger_mode()

    def set_trigger_mode(self, val: TriggerMode) -> None:
        if val not in self.supported_trigger_modes():
            raise ValueError("Trigger mode is not supported by this Scope IP")
        try:
            self._b.set_edge(int(val))
        except BaseException:
            self._trigger_mirror.mode = None  # outcome unknown: re-read next time
            raise
        self._trigger_mirror.mode = TriggerMode(val)

    def frame_period_cycles_supported(self) -> bool:
        """Whether this backend exposes the v121 periodic-gap register."""
        return callable(getattr(self._b, "get_frame_period_cycles", None)) and callable(
            getattr(self._b, "set_frame_period_cycles", None)
        )

    def get_frame_period_cycles(self) -> int:
        """Return the gap after a periodic frame, in 8 ns datapath clocks.

        Older backend implementations may have no matching command. Their
        safe software-only fallback is the documented reset/default value;
        the controller disables the editor when support is absent.
        """
        reader = getattr(self._b, "get_frame_period_cycles", None)
        if reader is None:
            spec = PARAMETER_SPECS[ScopeParam.FRAME_PERIOD_CYCLES]
            return int(spec.default)
        return int(reader())

    def set_frame_period_cycles(self, val: int) -> None:
        """Set the periodic gap in 8 ns clocks when supported by the backend."""
        PARAMETER_SPECS[ScopeParam.FRAME_PERIOD_CYCLES].validate(
            val, "frame_period_cycles"
        )
        writer = getattr(self._b, "set_frame_period_cycles", None)
        if writer is not None:
            writer(val)

    # ---- timing (in samples) ----

    def get_pretrigger_samples(self) -> int:
        return self._b.get_pretrigger_samples()

    def set_pretrigger_samples(self, val: int) -> None:
        PARAMETER_SPECS[ScopeParam.PRETRIGGER_SAMPLES].validate(val, "pretrigger_samples")
        self._b.set_pretrigger_samples(val)

    def get_frame_samples(self) -> int:
        return self._b.get_frame_samples()

    def set_frame_samples(self, val: int) -> None:
        PARAMETER_SPECS[ScopeParam.FRAME_SAMPLES].validate(val, "frame_samples")
        self._b.set_frame_samples(val)

    # ---- DC offset ----

    def dac_available(self) -> bool:
        return bool(getattr(self._b, "supports_dac", lambda: True)())

    def acquisition_profile(self) -> dict[str, object]:
        return getattr(self._b, "acquisition_profile", lambda: {})()

    def apply_acquisition_profile(self, values: dict[str, object]) -> None:
        self._b.apply_acquisition_profile(values)

    def get_dac_value(self) -> int:
        return self._b.get_dac_value()

    def set_dac_value(self, val: int) -> None:
        PARAMETER_SPECS[ScopeParam.DAC_VALUE].validate(val, "dac_value")
        self._b.set_dac_value(val)

    # ---- data acquisition ----

    def acquire_frame(self) -> np.ndarray:
        """Read one captured frame. Returns int16 array of shape (n_samples,)."""
        return self._b.read_frame()

    def get_viewer_frame_samples_limit(self) -> int | None:
        """Return a backend-specific live-viewer limit, if one exists.

        The current IIO driver transports viewer data as page-sized text,
        which is more restrictive than its binary DMA frame geometry.
        """
        reader = getattr(self._b, "get_viewer_frame_samples_limit", None)
        if reader is None:
            return None
        value = reader()
        return int(value) if value is not None else None

    # ---- DMA fault recovery ----
    # Extension methods for backends that latch a genuine DMA session error;
    # see IIODigitizerBackend._refill_dma_buffer(). Implementations without
    # this concept remain no-ops so callers need no concrete-type check.

    def dma_fault_is_latched(self) -> bool:
        return bool(getattr(self._b, "dma_fault_is_latched", lambda: False)())

    def acknowledge_dma_recovery(self) -> None:
        ack = getattr(self._b, "acknowledge_dma_recovery", None)
        if ack is not None:
            ack()

    # ---- GUI helpers ----

    def get_settings(self) -> list[ScopeSettingEntry]:
        """Return current hardware state as a flat list for GUI consumption.

        IDs match vdpp_config.json scope section widget ids.
        """
        return [
            ScopeSettingEntry(id=int(ScopeParam.TRIGGER_LEVEL), value=self.get_trigger_level()),
            ScopeSettingEntry(
                id=int(ScopeParam.PRETRIGGER_SAMPLES),
                value=self.get_pretrigger_samples(),
            ),
            ScopeSettingEntry(id=int(ScopeParam.FRAME_SAMPLES), value=self.get_frame_samples()),
            ScopeSettingEntry(
                id=int(ScopeParam.FRAME_PERIOD_CYCLES),
                value=self.get_frame_period_cycles(),
            ),
            ScopeSettingEntry(id=int(ScopeParam.EDGE_MODE), value=self.get_trigger_mode().name),
            ScopeSettingEntry(id=int(ScopeParam.DAC_VALUE), value=self.get_dac_value()),
        ]
