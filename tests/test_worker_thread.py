"""Shared worker-thread wiring and the never-terminate join policy."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QObject, QThread
from pytestqt.qtbot import QtBot

from nlab.workers.base_worker import BaseWorker
from nlab.workers.external_device_worker import ExternalDeviceWorker
from nlab.workers.mca_worker import MCAWorker
from nlab.workers.psu_worker import PSUWorker
from nlab.workers.worker_thread import create_worker_thread, join_worker_thread


@pytest.mark.parametrize("poller", [MCAWorker, PSUWorker, ExternalDeviceWorker])
def test_poller_accepts_stop_before_run_connects_its_timer(qtbot: QtBot, poller: type) -> None:
    owner = QObject()
    options = {"read_sipm": False} if poller is PSUWorker else {}
    worker = poller(Mock(), interval_ms=10_000, **options)
    thread = create_worker_thread(owner, worker, on_finished=lambda _: None)
    # Reproduce an immediate close after moveToThread, before run() gets CPU.
    worker.request_stop.emit()
    thread.start()
    try:
        assert thread.wait(2000)
    finally:
        if thread.isRunning():
            worker.request_stop.emit()
            join_worker_thread(thread, label="test poller")


class _BlockingWorker(BaseWorker):
    """run() blocks like an in-flight transport call, then finishes."""

    def __init__(self, release: threading.Event) -> None:
        super().__init__()
        self.release = release
        self.ran_on: QThread | None = None

    def run(self) -> None:
        self.ran_on = QThread.currentThread()
        self.release.wait(5)
        self.finished.emit()


def test_worker_runs_on_its_own_thread_and_owner_is_called_back(qtbot: QtBot) -> None:
    owner = QObject()
    release = threading.Event()
    release.set()
    worker = _BlockingWorker(release)
    finished: list[QThread] = []
    thread = create_worker_thread(owner, worker, on_finished=finished.append)
    thread.start()
    qtbot.waitUntil(lambda: finished == [thread], timeout=5000)
    assert worker.ran_on is not None and worker.ran_on is not owner.thread()


def test_join_waits_for_an_in_flight_call_instead_of_terminating(
    qtbot: QtBot, caplog: Any,
) -> None:
    owner = QObject()
    release = threading.Event()
    worker = _BlockingWorker(release)
    thread = create_worker_thread(owner, worker, on_finished=lambda _thread: None,
                                  delete_thread_on_finish=False)
    thread.start()
    threading.Timer(0.3, release.set).start()  # the "network call" returns later
    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="nlab.workers.worker_thread"):
        join_worker_thread(thread, label="test poller", warn_after_ms=50)
    assert time.monotonic() - started >= 0.25  # waited for the call to return
    assert thread.isFinished()
    assert any("never terminated" in record.getMessage() for record in caplog.records)


def test_join_tolerates_missing_or_deleted_threads(qtbot: QtBot) -> None:
    join_worker_thread(None, label="none")
    owner = QObject()
    release = threading.Event()
    release.set()
    worker = _BlockingWorker(release)  # owners keep their worker referenced
    finished: list[QThread] = []
    thread = create_worker_thread(owner, worker, on_finished=finished.append)
    thread.start()
    qtbot.waitUntil(lambda: finished == [thread], timeout=5000)
    qtbot.wait(50)  # let thread.deleteLater run
    join_worker_thread(thread, label="deleted")


class _RestartingOwner(QObject):
    """Owner pattern used by every poller: forget only its current worker."""

    def __init__(self) -> None:
        super().__init__()
        self.worker: _BlockingWorker | None = None
        self.thread: QThread | None = None

    def start(self, release: threading.Event) -> None:
        self.worker = _BlockingWorker(release)
        self.thread = create_worker_thread(
            self, self.worker, on_finished=self._finished, delete_thread_on_finish=False,
        )
        self.thread.start()

    def _finished(self, thread: QThread) -> None:
        if thread is not self.thread:
            return
        self.worker = None
        self.thread = None


def test_late_finish_of_a_replaced_worker_does_not_orphan_its_successor(
    qtbot: QtBot,
) -> None:
    owner = _RestartingOwner()
    done = threading.Event()
    done.set()
    owner.start(done)
    first = owner.thread
    assert first is not None
    join_worker_thread(first, label="first")  # its finished handler is now queued
    running = threading.Event()
    owner.start(running)  # restart (Stop then Start) before it is delivered
    second = owner.thread
    try:
        qtbot.wait(100)  # deliver the first worker's late finished
        assert owner.thread is second  # still owned, so it can be stopped
        assert owner.worker is not None
    finally:
        running.set()
    qtbot.waitUntil(lambda: owner.thread is None, timeout=5000)
