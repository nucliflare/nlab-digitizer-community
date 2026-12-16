"""Batched iiod READBUF transport for IIO MCA list mode (nlab #7).

Protocol behavior is source-derived from libiio 0.25 iiod (ADI 8fb78e0) and
modelled here with fake and loopback peers; it is not a hardware result.
"""

from __future__ import annotations

import errno
import socket
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import iio
import numpy as np
import pytest

import nlab.hardware.digitizer.backends.iio_backend as backend_module
from nlab.hardware.digitizer.backends.iio_backend import (
    _LM_EVENT_DTYPE,
    _LM_IIOD_BATCH_FRAMES,
    _LM_KERNEL_BUFFER_COUNT,
    IIODigitizerBackend,
)
from nlab.hardware.digitizer.iiod_stream import IiodListModeStream
from nlab.hardware.digitizer.listmode_timing import ListModeTiming
from tests._iiod_peer import _FakeSocket, _patch_connection

_FRAME = 16384
_MASK = b"00000001\r\n"


def _payload(seed: int) -> bytes:
    return bytes([seed]) * _FRAME


def _chunk(payload: bytes, *, first: bool) -> bytes:
    return f"{len(payload)}\r\n".encode() + (_MASK if first else b"") + payload


def _fake_stream(
    monkeypatch: pytest.MonkeyPatch, replies: bytes, *, batch_frames: int = 2,
) -> tuple[IiodListModeStream, _FakeSocket, list[tuple[tuple[str, int], float | None]]]:
    # VERSION, SET BUFFERS_COUNT and OPEN; the list-mode stream sends no TIMEOUT.
    fake = _FakeSocket(b"0.25.0\r\n0\r\n0\r\n" + replies)
    calls = _patch_connection(monkeypatch, fake)
    stream = IiodListModeStream(
        "ip:192.168.10.128:30431", "iio:device18", _LM_KERNEL_BUFFER_COUNT, batch_frames,
    )
    return stream, fake, calls


def _readbufs(fake: _FakeSocket) -> list[bytes]:
    return [command for command in fake.sent if command.startswith(b"READBUF")]


def test_stream_opens_the_listmode_geometry_without_changing_the_iiod_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream, fake, calls = _fake_stream(monkeypatch, _chunk(_payload(1), first=True))

    assert stream.refill() == _FRAME
    assert stream.read() == _payload(1)
    # iiod applies TIMEOUT to its one shared context (all clients), so the
    # stream sends none; it blocks without a socket timeout until cancel().
    assert fake.sent == [
        b"VERSION\r\n",
        b"SET iio:device18 BUFFERS_COUNT 64\r\n",
        b"OPEN iio:device18 1024 00000001\r\n",
        f"READBUF iio:device18 {_FRAME * 2}\r\n".encode(),
        f"READBUF iio:device18 {_FRAME * 2}\r\n".encode(),
    ]
    assert calls == [(("192.168.10.128", 30431), 5.0)]
    assert fake.timeouts == [None]
    assert fake.options == [(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)]
    stream.close()
    assert fake.shutdown_calls == [socket.SHUT_RDWR] and fake.closed


def test_server_timeout_ends_only_its_request_and_the_stream_keeps_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # iiod rw_thd() reports a refill timeout to the waiting READBUF, keeps the
    # buffer and parses the client's next (already queued) request.
    replies = (
        _chunk(_payload(1), first=True) + b"-110\r\n"  # request 1: prefix, timeout
        + b"-110\r\n"  # request 2: timeout before any frame
        + _chunk(_payload(2), first=True) + _chunk(_payload(3), first=False)  # request 3
    )
    stream, fake, _ = _fake_stream(monkeypatch, replies)

    assert stream.refill() == _FRAME and stream.read() == _payload(1)
    for _ in range(2):
        with pytest.raises(OSError) as timed_out:
            stream.refill()
        assert timed_out.value.errno == 110
        assert not stream.failed and stream.server_timed_out
    assert stream.refill() == _FRAME and stream.read() == _payload(2)
    assert stream.refill() == _FRAME and stream.read() == _payload(3)

    # One request stays queued behind the one being read throughout.
    assert len(_readbufs(fake)) == 4
    assert list(stream.requests) == [2]


@pytest.mark.parametrize("reply,expected", [
    (b"-5\r\n", errno.EIO),
    (b"8\r\n", errno.EPROTO),
    (b"not-a-length\r\n", errno.EPROTO),
    (b"16384\r\n00000002\r\n", errno.EPROTO),
])
def test_any_other_reply_faults_the_stream_permanently(
    monkeypatch: pytest.MonkeyPatch, reply: bytes, expected: int,
) -> None:
    stream, _, _ = _fake_stream(monkeypatch, reply)

    with pytest.raises(OSError) as fault:
        stream.refill()
    assert fault.value.errno == expected
    assert stream.failed and not stream.cancelled
    with pytest.raises(OSError) as reused:
        stream.refill()
    assert reused.value.errno == errno.EPIPE


@pytest.mark.parametrize("arguments", [
    ("usb:", "iio:device18", 64, 64),
    ("ip:board", "vdpp_lm_frame", 64, 64),
    ("ip:board", "iio:device18", 0, 64),
    ("ip:board", "iio:device18", 65, 64),
    ("ip:board", "iio:device18", 64, 0),
    ("ip:board", "iio:device18", 64, 65),
])
def test_stream_rejects_unsupported_parameters(arguments: tuple[str, str, int, int]) -> None:
    with pytest.raises(ValueError):
        IiodListModeStream(*arguments)


class _ScriptedIiod:
    """Loopback iiod 0.25 peer answering READBUFs in order, then blocking.

    A real socket matters: after a local shutdown the blocked receive fails
    with an OS-specific error (WSAECONNABORTED on Windows, EOF on Linux).
    """

    def __init__(self, replies: list[bytes] | None = None) -> None:
        self._server = socket.create_server(("127.0.0.1", 0))
        self.uri = f"ip:127.0.0.1:{self._server.getsockname()[1]}"
        self._replies = list(replies or [])
        self.blocked = threading.Event()
        self.disconnected = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        connection, _ = self._server.accept()
        with connection, connection.makefile("rb") as lines:
            for line in lines:
                command = line.strip()
                if command == b"VERSION":
                    connection.sendall(b"0.25.0\r\n")
                elif command.startswith(b"READBUF"):
                    if self._replies:
                        connection.sendall(self._replies.pop(0))
                        continue
                    # Wait for a trigger that never comes until the client
                    # goes away, as iiod does on an armed idle buffer.
                    self.blocked.set()
                    while connection.recv(4096):
                        pass
                    break
                else:
                    connection.sendall(b"0\r\n")
        self.disconnected.set()

    def stream(self, batch_frames: int = 2) -> IiodListModeStream:
        return IiodListModeStream(self.uri, "iio:device18", 64, batch_frames)

    def close(self) -> None:
        self._server.close()
        self._thread.join(2)


def test_cancel_of_a_blocked_refill_reports_ecanceled_and_close_disconnects() -> None:
    server = _ScriptedIiod()
    stream = server.stream()
    errors: list[int | None] = []

    def body() -> None:
        try:
            stream.refill()
        except OSError as exc:
            errors.append(exc.errno)

    reader = threading.Thread(target=body)
    try:
        reader.start()
        assert server.blocked.wait(2)
        assert stream.sock.gettimeout() is None

        stream.cancel()
        reader.join(2)

        assert not reader.is_alive()
        assert errors == [errno.ECANCELED] and stream.cancelled
        stream.close()
        # iiod destroys the remote buffer when its client connection ends.
        assert server.disconnected.wait(2)
    finally:
        stream.close()
        server.close()


def _stream_backend(
    monkeypatch: pytest.MonkeyPatch, stream: IiodListModeStream, *, idle: float = 0.2,
) -> Any:
    """Backend holding an armed batched stream; target gates always release."""
    monkeypatch.setattr(backend_module, "_LM_CLOSE_INACTIVITY_SECONDS", idle)
    backend: Any = object.__new__(IIODigitizerBackend)
    backend._ch = 0
    backend._uri = "ip:127.0.0.1"
    backend._mca_dma_buf = stream
    backend._mca_dma_transport = "iiod-batched"
    backend._mca_dma_stop_requested = threading.Event()
    backend._mca_dma_lifecycle_lock = threading.RLock()
    backend._mca_dma_control_lock = threading.RLock()
    backend._mca_dma_cancel_timer = None
    backend._mca_dma_cancel_explained = False
    backend._mca_dma_buf_cancelled = False
    backend._mca_dma_fault_latched = False
    backend._mca_dma_reader = None
    backend._mca_dma_refill_since = None
    backend._mca_dma_pp = SimpleNamespace(attrs={"enable": SimpleNamespace(value="1")})
    backend._lm_frame = SimpleNamespace(attrs={}, channels=[SimpleNamespace(enabled=True)])
    monkeypatch.setattr(backend, "_wait_for_mca_dma_release", lambda: None)
    monkeypatch.setattr(backend, "_assert_mca_idle", lambda pp, check_fault=True: None)
    return backend


def _events(payload: bytes) -> np.ndarray:
    return np.frombuffer(payload, dtype=_LM_EVENT_DTYPE)


def test_reader_keeps_waiting_across_server_timeouts_for_an_external_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream, _, _ = _fake_stream(
        monkeypatch, b"-110\r\n" + b"-110\r\n" + _chunk(_payload(7), first=True),
    )
    backend = _stream_backend(monkeypatch, stream)
    backend._mca_dma_timing = ListModeTiming()

    frame = backend.read_mca_dma_frame()

    np.testing.assert_array_equal(frame, _events(_payload(7)))
    assert not backend._mca_dma_fault_latched and backend._mca_dma_buf is stream
    timing = backend.get_mca_dma_capture_status()["refill_timing"]
    assert timing["frames"] == 1 and timing["idle_timeouts"] == 2
    assert timing["waiting"]["max_ns"] == timing["between_reads"]["max_ns"] == 0


def test_refill_timing_separates_wait_from_client_work_and_excludes_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream, _, _ = _fake_stream(monkeypatch, b"".join(
        _chunk(_payload(n), first=n % 2 == 0) for n in range(4)
    ))
    backend = _stream_backend(monkeypatch, stream)
    backend._mca_dma_timing = ListModeTiming()
    ticks = iter((0, 100, 102, 111, 121, 122, 200, 300))
    monkeypatch.setattr(backend_module, "time", SimpleNamespace(
        monotonic=lambda: 0.0, perf_counter_ns=lambda: next(ticks) * 1_000_000,
    ))
    for n in range(4):
        if n == 3:
            backend._mca_dma_stop_requested.set()
        assert backend._refill_mca_dma_buffer(stream) == _FRAME
    timing = backend.get_mca_dma_capture_status()["refill_timing"]
    assert timing["frames"] == 3
    assert timing["first_frame_ns"] == 100_000_000
    assert timing["last_frame_ns"] == 122_000_000
    assert timing["waiting"] == dict(max_ns=9_000_000, start_ns=102_000_000, frame=2, over_5ms=1)
    assert timing["between_reads"] == dict(
        max_ns=10_000_000, start_ns=111_000_000, frame=3, over_5ms=1,
    )
    stream.close()


def test_stop_watchdog_cancel_of_an_idle_stream_is_not_a_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The stream reports the host's ECANCELED (105 on Windows), which the
    # libiio errno set (target 125) does not contain; its flag identifies it.
    server = _ScriptedIiod()
    stream = server.stream()
    backend = _stream_backend(monkeypatch, stream, idle=0.05)
    stopper = threading.Thread(
        target=lambda: (server.blocked.wait(2), backend.request_mca_dma_stop()),
    )
    try:
        stopper.start()
        frame = backend.read_mca_dma_frame()

        assert frame.size == 0
        assert not backend._mca_dma_fault_latched
        assert backend._mca_dma_buf is None and stream.closed
        assert backend._mca_dma_pp.attrs["enable"].value == "0"
        assert server.disconnected.wait(2)
    finally:
        stopper.join(2)
        stream.close()
        server.close()


def test_close_drains_the_tail_across_server_timeouts_then_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _ScriptedIiod([
        _chunk(_payload(1), first=True) + b"-110\r\n",
        b"-110\r\n",
        _chunk(_payload(2), first=True),
    ])
    stream = server.stream()
    backend = _stream_backend(monkeypatch, stream)
    tail: list[np.ndarray] = []
    try:
        drained = backend.close_mca_dma_capture(on_frame=tail.append)

        assert drained == 2
        np.testing.assert_array_equal(tail[0], _events(_payload(1)))
        np.testing.assert_array_equal(tail[1], _events(_payload(2)))
        assert not backend._mca_dma_fault_latched
        assert backend._mca_dma_buf is None and stream.closed
        assert server.disconnected.wait(2)
    finally:
        stream.close()
        server.close()


def test_uncancelled_stream_error_latches_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    stream, fake, _ = _fake_stream(monkeypatch, b"-5\r\n")
    backend = _stream_backend(monkeypatch, stream)

    with pytest.raises(OSError) as fault:
        backend.read_mca_dma_frame()

    assert fault.value.errno == errno.EIO
    assert backend._mca_dma_fault_latched
    assert backend._mca_dma_buf is None and fake.closed


def test_server_timeout_after_stop_ends_the_session_without_a_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream, fake, _ = _fake_stream(monkeypatch, b"-110\r\n")
    backend = _stream_backend(monkeypatch, stream)
    backend._mca_dma_stop_requested.set()

    assert backend.read_mca_dma_frame().size == 0
    assert not backend._mca_dma_fault_latched and fake.closed


def _armable_remote_backend(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[tuple[Any, ...]]]:
    """Remote backend whose arm reaches the transport; records stream arguments."""

    def attr(value: object) -> SimpleNamespace:
        return SimpleNamespace(value=str(value))

    lm_frame = SimpleNamespace(
        id="iio:device18",
        attrs={
            "ip_version": attr(122), "frame_records": attr(1024), "frame_bytes": attr(16384),
            "channel_index": attr(0), "record_layout": attr("opaque[16]"),
            "buffer_active": attr(0), "kernel_buffer_blocks": attr(0),
        },
        channels=[SimpleNamespace(enabled=False)],
        sample_size=16,
        set_kernel_buffers_count=Mock(),
    )
    backend: Any = object.__new__(IIODigitizerBackend)
    backend._ch = 0
    backend._uri = "ip:192.168.10.128:30431"
    backend._mca_dma_buf = None
    backend._lm_frame = lm_frame
    backend._mca_dma_pp = SimpleNamespace(attrs={
        "enable": attr(0), "list_buffer_active": attr(0), "channel_index": attr(0),
    })
    backend._mca_dma_control_lock = threading.RLock()
    backend._mca_dma_stop_requested = threading.Event()
    backend._mca_dma_lifecycle_lock = threading.RLock()
    backend._mca_dma_cancel_timer = None
    monkeypatch.setattr(backend, "_require_mca_contract", lambda pp: None)
    monkeypatch.setattr(backend, "_pileup_limits", lambda pp: None)
    monkeypatch.setattr(backend_module, "validate_parameters", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "_mca_dma_pp_attr_get", lambda name: "0")
    created: list[tuple[Any, ...]] = []

    class RecordingStream(IiodListModeStream):
        def __init__(self, *args: Any) -> None:  # no socket
            created.append(args)
            lm_frame.attrs["kernel_buffer_blocks"].value = str(_LM_KERNEL_BUFFER_COUNT)

    monkeypatch.setattr(backend_module, "IiodListModeStream", RecordingStream)
    monkeypatch.setattr(iio, "Buffer", Mock(side_effect=AssertionError("libiio Buffer used")))
    return backend, created


def test_remote_arm_uses_the_batched_stream_and_reports_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, created = _armable_remote_backend(monkeypatch)

    backend._create_mca_dma_buffer()

    assert created == [(
        "ip:192.168.10.128:30431", "iio:device18",
        _LM_KERNEL_BUFFER_COUNT, _LM_IIOD_BATCH_FRAMES,
    )]
    backend._lm_frame.set_kernel_buffers_count.assert_called_once_with(_LM_KERNEL_BUFFER_COUNT)
    status = backend.get_mca_dma_capture_status()
    assert status["transport"] == "iiod-batched"
    assert status["readbuf_batch_frames"] == _LM_IIOD_BATCH_FRAMES == 64


@pytest.mark.parametrize("uri,native", [
    ("ip:192.168.10.128:30431", False),
    ("ip:board", False),
    ("ip:[2001:db8::1]:30431", False),
    ("ip:board_alias:30431", False),
    ("local:", True),
])
def test_only_the_libiio_transport_disables_the_stream_context_timeout(
    monkeypatch: pytest.MonkeyPatch, uri: str, native: bool,
) -> None:
    # A remote set_timeout(0) would send iiod TIMEOUT 0 to its shared context.
    contexts: list[SimpleNamespace] = []

    def context(_uri: str) -> SimpleNamespace:
        contexts.append(SimpleNamespace(set_timeout=Mock()))
        return contexts[-1]

    monkeypatch.setattr(iio, "Context", context)
    monkeypatch.setattr(
        backend_module, "_device_for_channel",
        lambda ctx, name, channel: SimpleNamespace(name=name),
    )
    backend: Any = object.__new__(IIODigitizerBackend)

    backend._init_mca_dma(uri, 0, open_contexts=True)

    stream_context, control_context = contexts
    assert stream_context.set_timeout.call_args_list == ([call(0)] if native else [])
    control_context.set_timeout.assert_not_called()
