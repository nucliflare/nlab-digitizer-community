"""GUI-owned jobs for bounded offline analysis and serialized report rendering."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from threading import Event, Lock
from typing import TypeVar, cast

from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, Signal, Slot
from PySide6.QtWidgets import QLabel

_T = TypeVar("_T")
log = logging.getLogger(__name__)
# Matplotlib and the PDF font registry have process-wide state.
_report_lock = Lock()


class _Result(QObject):
    ready = Signal(int, object, str)


class _Job(QRunnable):
    def __init__(
        self, generation: int, cancel: Event, work: Callable[[Event], object],
    ) -> None:
        super().__init__()
        self.result = _Result()
        self.generation = generation
        self.cancel = cancel
        self.work = work

    def run(self) -> None:
        if self.cancel.is_set():
            return
        value: object = None
        error = ""
        try:
            value = self.work(self.cancel)
        except Exception as exc:
            if self.cancel.is_set():
                return
            log.exception("Offline task failed")
            error = str(exc) or type(exc).__name__
        if not self.cancel.is_set():
            self.result.ready.emit(self.generation, value, error)


class BackgroundTask(QObject):
    """Only deliver the current generation, on the owner's GUI thread."""

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._generation = 0
        self._cancel = Event()
        self._callback: Callable[[object, str], None] | None = None

    @property
    def busy(self) -> bool:
        return self._callback is not None

    def cancel(self) -> None:
        self._cancel.set()
        self._generation += 1
        self._callback = None

    def start(
        self,
        work: Callable[[Event], _T],
        success: Callable[[_T], None],
        failure: Callable[[str], None],
    ) -> None:
        self.cancel()
        self._cancel = Event()

        def dispatch(value: object, message: str) -> None:
            if message:
                failure(message)
            else:
                success(cast(_T, value))

        self._callback = dispatch
        job = _Job(self._generation, self._cancel, work)
        job.result.ready.connect(self._finish, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    @Slot(int, object, str)
    def _finish(self, generation: int, value: object, message: str) -> None:
        if generation == self._generation and self._callback is not None:
            callback, self._callback = self._callback, None
            callback(value, message)


def export_report(
    task: BackgroundTask, label: QLabel, settings_key: str, folder: str,
    export: Callable[[], Path],
) -> None:
    """Export a stable report snapshot without holding up live acquisition controls."""
    if task.busy:
        label.setText("A report is already being exported.")
        return

    def write(_cancel: Event) -> Path:
        with _report_lock:
            return export()

    def saved(directory: Path) -> None:
        QSettings().setValue(settings_key, folder)
        label.setText(f"Report and data saved to {directory}")

    label.setText("Exporting report…")
    task.start(write, saved, lambda error: label.setText(f"Report export failed: {error}"))
