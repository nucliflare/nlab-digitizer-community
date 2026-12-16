"""Bounded host timing for the steady-state list-mode reader."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class _Interval:
    max_ns: int = 0
    start_ns: int = 0
    frame: int = 0
    over_5ms: int = 0

    def observe(self, start: int, end: int, frame: int) -> None:
        elapsed = end - start
        if elapsed > 5_000_000:
            self.over_5ms += 1
        if not self.frame or elapsed > self.max_ns:
            self.max_ns = elapsed
            self.start_ns = start
            self.frame = frame


@dataclass(slots=True)
class ListModeTiming:
    """Intervals measured on the host's perf_counter_ns clock.

    Frame numbers start at one and refer to received blocks, before START
    filtering. A long refill can simply mean the source was quiet. Timing
    never determines continuity or whether to stop reading.
    """

    frames: int = 0
    idle_timeouts: int = 0
    first_frame_ns: int = 0
    last_frame_ns: int = 0
    waiting: _Interval = field(default_factory=_Interval)
    between_reads: _Interval = field(default_factory=_Interval)

    def received(self, start: int, end: int) -> None:
        self.frames += 1
        if self.frames == 1:
            # Exclude arming and waiting for the first external trigger.
            self.first_frame_ns = end
        else:
            self.between_reads.observe(self.last_frame_ns, start, self.frames)
            self.waiting.observe(start, end, self.frames)
        self.last_frame_ns = end

    def summary(self) -> dict[str, object]:
        return asdict(self)
