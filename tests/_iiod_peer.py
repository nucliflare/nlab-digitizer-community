"""In-memory socket used by Scope and list-mode transport tests."""

from __future__ import annotations

import io
import socket

import pytest


class _FakeSocket:
    def __init__(self, responses: bytes) -> None:
        self.input = io.BytesIO(responses)
        self.sent: list[bytes] = []
        self.options: list[tuple[int, int, int]] = []
        self.timeouts: list[float | None] = []
        self.shutdown_calls: list[int] = []
        self.closed = False

    def setsockopt(self, level: int, option: int, value: int) -> None:
        self.options.append((level, option, value))

    def settimeout(self, value: float | None) -> None:
        self.timeouts.append(value)

    def makefile(self, mode: str) -> io.BytesIO:
        assert mode == "rb"
        return self.input

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)

    def shutdown(self, how: int) -> None:
        self.shutdown_calls.append(how)

    def close(self) -> None:
        self.closed = True


def _patch_connection(
    monkeypatch: pytest.MonkeyPatch,
    fake: _FakeSocket,
) -> list[tuple[tuple[str, int], float | None]]:
    calls: list[tuple[tuple[str, int], float | None]] = []

    def connect(address: tuple[str, int], timeout: float | None = None) -> _FakeSocket:
        calls.append((address, timeout))
        return fake

    monkeypatch.setattr(socket, "create_connection", connect)
    return calls
