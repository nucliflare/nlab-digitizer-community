"""In-memory current sum acquisition for GUI file and series tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QObject, Signal


class _FakeSumWorker:
    def __init__(self) -> None:
        self.done = False
        self.error = ""
        self.message = "Stopped."
        self.capture = object()
        self.analysis = SimpleNamespace(
            snapshot=lambda: {"packets": 0, "points": np.empty((0, 2)), "mean": None}
        )

    def request_stop(self) -> None:
        self.done = True

    def join(self) -> None:
        pass


class _FakeSumScope(QObject):
    current_dma_state_changed = Signal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        self.outputs: list[tuple[Path | None, bool]] = []
        self.last_dma_error: str | None = None

    def current_sum_supported(self) -> bool:
        return True

    def current_dma_supported(self) -> bool:
        return False

    def start_current_sum_monitor(
        self, *, gap_cycles: int, frame_samples: int | None = None,
        output: Path | None = None, overwrite: bool = False,
    ) -> _FakeSumWorker:
        self.outputs.append((output, overwrite))
        return _FakeSumWorker()

    def finish_current_sum_monitor(self) -> None:
        pass
