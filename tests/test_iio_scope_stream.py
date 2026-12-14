from __future__ import annotations

import errno
import io
import json
import socket
import struct
import threading
from collections.abc import Callable
from types import SimpleNamespace

import h5py
import pytest

from nlab.hardware.digitizer.backends.iio_backend import IIODigitizerBackend
from nlab.hardware.digitizer.iio_scope_stream import IiodScopeStream
from nlab.hardware.digitizer.scope_sums import (
    MASK64,
    ScopeSumCapture,
    ScopeSumGeometry,
    read_sum_capture,
)
from tests._iiod_peer import _FakeSocket, _patch_connection


def _open_responses() -> bytes:
    return b"0.25.0\r\n0\r\n0\r\n0\r\n"


def test_batched_stream_opens_four_blocks_and_queues_one_readbuf_ahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = bytes(range(16))
    second = bytes(range(16, 32))
    fake = _FakeSocket(
        _open_responses()
        + b"16\r\n00000001\r\n"
        + first
        + b"16\r\n"
        + second
    )
    calls = _patch_connection(monkeypatch, fake)

    stream = IiodScopeStream(
        "ip:192.168.10.128:30431",
        "iio:device15",
        samples=8,
        buffers=4,
        batch_frames=2,
    )
    assert stream.refill() == 16
    assert stream.read() == first
    assert stream.refill() == 16
    assert stream.read() == second

    assert calls == [(('192.168.10.128', 30431), 4.0)]
    assert fake.sent == [
        b"VERSION\r\n",
        b"TIMEOUT 3000\r\n",
        b"SET iio:device15 BUFFERS_COUNT 4\r\n",
        b"OPEN iio:device15 8 00000001\r\n",
        b"READBUF iio:device15 32\r\n",
        b"READBUF iio:device15 32\r\n",
    ]
    assert fake.options == [(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)]

    stream.close()
    assert fake.shutdown_calls == [socket.SHUT_RDWR]
    assert fake.closed


def test_queued_readbuf_keeps_one_request_ahead_across_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each READBUF reply carries its own scan-mask line before its first
    # frame; the queued request's reply follows the previous one in order.
    frames = [bytes([i]) * 16 for i in range(5)]
    replies = (
        b"16\r\n00000001\r\n" + frames[0] + b"16\r\n" + frames[1]
        + b"16\r\n00000001\r\n" + frames[2] + b"16\r\n" + frames[3]
        + b"16\r\n00000001\r\n" + frames[4]
    )
    fake = _FakeSocket(_open_responses() + replies)
    _patch_connection(monkeypatch, fake)
    stream = IiodScopeStream("ip:board", "iio:device9", samples=8, batch_frames=2)

    queued = []
    for frame in frames:
        assert stream.refill() == 16
        assert stream.read() == frame
        queued.append(sum(cmd.startswith(b"READBUF") for cmd in fake.sent))
    # Two requests before the first frame; one more as each batch is entered.
    assert queued == [2, 2, 3, 3, 4]
    assert list(stream.requests) == [1, 2]


def test_batch_preserves_complete_prefix_before_server_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = b"x" * 16
    fake = _FakeSocket(
        _open_responses() + b"16\r\n00000001\r\n" + frame + b"-110\r\n"
    )
    _patch_connection(monkeypatch, fake)
    stream = IiodScopeStream(
        "ip:board",
        "iio:device9",
        samples=8,
        buffers=2,
        batch_frames=2,
    )

    assert stream.refill() == 16
    assert stream.read() == frame
    with pytest.raises(OSError) as caught:
        stream.refill()
    assert caught.value.errno == 110
    with pytest.raises(OSError) as reused:
        stream.refill()
    assert reused.value.errno == errno.EPIPE


def test_stream_rejects_partial_frame_and_cannot_be_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeSocket(_open_responses() + b"8\r\n")
    _patch_connection(monkeypatch, fake)
    stream = IiodScopeStream(
        "ip:board",
        "iio:device9",
        samples=8,
        batch_frames=1,
    )

    with pytest.raises(OSError, match="short/misaligned") as caught:
        stream.refill()
    assert caught.value.errno == errno.EPROTO
    with pytest.raises(OSError) as reused:
        stream.refill()
    assert reused.value.errno == errno.EPIPE


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ("usb:", "iio:device1", 8, 1, 1, 3000),
        lambda: ("ip:board", "vdpp_scope", 8, 1, 1, 3000),
        lambda: ("ip:board", "iio:device1", 6, 1, 1, 3000),
        lambda: ("ip:board", "iio:device1", 8, 3, 1, 3000),
    ],
)
def test_stream_rejects_unsupported_protocol_parameters(
    factory: Callable[[], tuple[str, str, int, int, int, int]],
) -> None:
    with pytest.raises(ValueError):
        IiodScopeStream(*factory())


class _BlockingIiod:
    """Minimal real-socket iiod 0.25 peer whose READBUF never completes.

    A real socket matters: after a local shutdown, the blocked receive fails
    with an OS-specific error (WSAECONNABORTED on Windows, EOF on Linux).
    ``reply`` replaces the blocking READBUF with a canned status line.
    """

    def __init__(self, reply: bytes | None = None) -> None:
        self._server = socket.create_server(("127.0.0.1", 0))
        self.port = self._server.getsockname()[1]
        self._reply = reply
        self.readbuf = threading.Event()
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
                    if self._reply is not None:
                        connection.sendall(self._reply)
                    self.readbuf.set()
                    # Block like a READBUF waiting for triggers until the
                    # client goes away.
                    while connection.recv(4096):
                        pass
                    return
                else:
                    connection.sendall(b"0\r\n")

    def stream(self) -> IiodScopeStream:
        return IiodScopeStream(
            f"ip:127.0.0.1:{self.port}", "iio:device12", samples=8, batch_frames=2,
        )

    def close(self) -> None:
        self._server.close()
        self._thread.join(2)


def _refill_in_thread(stream: IiodScopeStream) -> tuple[threading.Thread, list[BaseException]]:
    errors: list[BaseException] = []

    def body() -> None:
        try:
            stream.refill()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=body)
    thread.start()
    return thread, errors


def test_cancel_of_a_blocked_refill_reports_ecanceled_on_every_platform() -> None:
    server = _BlockingIiod()
    stream = server.stream()
    try:
        thread, errors = _refill_in_thread(stream)
        assert server.readbuf.wait(2)

        stream.cancel()
        thread.join(2)

        assert not thread.is_alive()
        assert [getattr(exc, "errno", None) for exc in errors] == [errno.ECANCELED]
        with pytest.raises(OSError) as again:
            stream.refill()
        assert again.value.errno == errno.ECANCELED
        stream.close()
        with pytest.raises(OSError) as closed:
            stream.refill()
        assert closed.value.errno == errno.EPIPE
    finally:
        stream.close()
        server.close()


def test_cancel_does_not_relabel_an_earlier_stream_fault() -> None:
    server = _BlockingIiod(reply=b"-5\r\n")
    stream = server.stream()
    try:
        with pytest.raises(OSError) as fault:
            stream.refill()
        assert fault.value.errno == errno.EIO

        stream.cancel()

        assert not stream.cancelled
        with pytest.raises(OSError) as reused:
            stream.refill()
        assert reused.value.errno == errno.EPIPE
    finally:
        stream.close()
        server.close()


def _closing_backend(
    monkeypatch: pytest.MonkeyPatch, stream: IiodScopeStream
) -> IIODigitizerBackend:
    import nlab.hardware.digitizer.backends.iio_backend as module

    monkeypatch.setattr(module, "_SCOPE_CLOSE_IDLE_SECONDS", 0.05)
    backend = object.__new__(IIODigitizerBackend)
    backend._ch = 0
    backend._dma_buf = stream
    backend._dma_buf_frame_samples = 8
    backend._dma_capture_geometry = None
    backend._dma_fault_latched = False
    backend._dma_stop_requested = threading.Event()
    backend._dma_scope = SimpleNamespace(attrs={})
    monkeypatch.setattr(backend, "_dma_get_enable", lambda: False)
    monkeypatch.setattr(backend, "_wait_for_dma_release", lambda: None)
    return backend


def test_frame_limited_close_drains_batched_stream_without_a_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _BlockingIiod()
    stream = server.stream()
    backend = _closing_backend(monkeypatch, stream)
    try:
        backend._close_dma_buffer()  # drain's own cancel ends the blocked READBUF

        assert not backend._dma_fault_latched
        assert backend._dma_buf is None
        assert stream.closed
    finally:
        stream.close()
        server.close()


def test_gui_stop_cancelling_during_close_drain_is_not_a_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _BlockingIiod()
    stream = server.stream()
    backend = _closing_backend(monkeypatch, stream)
    # request_dma_stop(): set the stop request, then cancel from the
    # controller thread while the DMA thread is inside the close drain.
    backend._dma_stop_requested.set()
    canceller = threading.Thread(
        target=lambda: (server.readbuf.wait(2), stream.cancel())
    )
    canceller.start()
    try:
        backend._close_dma_buffer()

        assert not backend._dma_fault_latched
        assert backend._dma_buf is None
    finally:
        canceller.join(2)
        stream.close()
        server.close()


def test_uncancelled_batched_drain_failure_is_still_a_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _BlockingIiod(reply=b"-5\r\n")
    stream = server.stream()
    backend = _closing_backend(monkeypatch, stream)
    try:
        with pytest.raises(OSError) as caught:
            backend._close_dma_buffer()

        assert caught.value.errno == errno.EIO
        assert backend._dma_fault_latched
    finally:
        stream.close()
        server.close()


def _sum_packet(sequence, *, count=508, stopped=False, missed=0):
    # Native uint64 wrap plus two skipped windows before packet 1.
    first = (MASK64 - 50 + (sequence * 508 + (2 if sequence else 0)) * 7) & MASK64
    raw = bytearray(4096)
    struct.pack_into(
        "<4Q", raw, 0, first, 0x32534D5553504456, 16 | (3 << 32) | (count << 48),
        sequence | (missed << 32) | (int(stopped) << 63),
    )
    for i in range(508):
        struct.pack_into("<Q", raw, 32 + 8 * i, 16 * 32768 + min(i, count - 1))
    return bytes(raw)


@pytest.mark.parametrize("batch_frames", [2, 64])
@pytest.mark.parametrize("ending,status_value", [
    ("server-timeout", 16), ("server-timeout", 2), ("server-timeout", 8),
    ("socket-timeout-linux", 16), ("socket-timeout-windows", 16),
    ("server-eio", 16), ("bad-reply", 16), ("truncated-frame", 16),
])
def test_sum_capture_retains_batched_tail_and_only_server_timeout_completes(
    tmp_path, monkeypatch, batch_frames, ending, status_value,
):
    packets = [
        _sum_packet(0), _sum_packet(1, missed=2),
        _sum_packet(2, count=3, stopped=True, missed=2),
    ]
    response = _open_responses()
    for i, packet in enumerate(packets):
        response += b"4096\r\n" + (b"00000001\r\n" if i % batch_frames == 0 else b"") + packet
    response += {
        "server-timeout": b"-110\r\n", "server-eio": b"-5\r\n",
        "bad-reply": b"not-a-length\r\n", "socket-timeout-linux": b"",
        "socket-timeout-windows": b"", "truncated-frame": b"4096\r\n" + b"x" * 128,
    }[ending]
    fake = _FakeSocket(response)
    if ending.startswith("socket-timeout"):
        class TimedInput(io.BytesIO):
            def readline(self, size=-1):
                if self.tell() == len(self.getbuffer()):
                    # Linux's local errno 110 equals the server errno, while
                    # Windows commonly reports WSAETIMEDOUT 10060.
                    code = 110 if ending.endswith("linux") else 10060
                    raise TimeoutError(code, "injected socket timeout")
                return super().readline(size)

        fake.input = TimedInput(response)
    _patch_connection(monkeypatch, fake)
    stream = IiodScopeStream("ip:board", "iio:device13", 2048, 4, batch_frames)
    backend = object.__new__(IIODigitizerBackend)
    backend._ch = 0
    backend._dma_buf = stream
    backend._dma_buf_frame_samples = 2048
    backend._dma_capture_geometry = ScopeSumGeometry(16, 124, 3)
    backend._dma_fault_latched = False
    backend._dma_stop_requested = threading.Event()
    backend._sum_draining = False
    backend._dma_scope = SimpleNamespace(attrs={})
    events = []
    monkeypatch.setattr(backend, "prepare_dma_capture", lambda: events.append("prepare"))
    monkeypatch.setattr(backend, "get_scope_dma_geometry", lambda: ScopeSumGeometry(16, 124, 3))
    monkeypatch.setattr(backend, "scope_sum_identity", lambda: {"uri": "fixture"})
    monkeypatch.setattr(backend, "_dma_get_enable", lambda: False)
    monkeypatch.setattr(backend, "_dma_set_enable", lambda val: events.append(("enable", val)))
    monkeypatch.setattr(backend, "_wait_for_dma_release", lambda: events.append("release"))

    def status(name):
        events.append(name)
        return {"sum_status": str(status_value), "sum_missed_windows": "2"}[name]

    monkeypatch.setattr(backend, "_dma_attr_get", status)
    runtime = {"transport": "iiod-batched", "kernel_buffers": 4,
               "readbuf_batch_frames": batch_frames}
    monkeypatch.setattr(backend, "get_scope_dma_runtime_metadata", lambda: runtime)
    path = tmp_path / "sum-tail.h5"
    capture = ScopeSumCapture(backend, 0)
    complete = ending == "server-timeout" and status_value == 16
    if complete:
        result = capture.run(path, max_packets=1)
        assert result["complete"] and result["final_missed_windows"] == 2
        assert result["windows"] == 1019 and result["skipped"] == 2
        assert events.index("sum_status") < events.index("release")
        assert not backend._dma_fault_latched
        assert stream.server_timed_out
    else:
        with pytest.raises(RuntimeError):
            capture.run(path, max_packets=1)
        assert backend._dma_fault_latched == (ending != "server-timeout")
        assert ("sum_status" in events) == (ending == "server-timeout")
        assert stream.server_timed_out == (ending == "server-timeout")
    assert stream.failed and stream.closed and fake.closed
    assert backend._dma_buf is None
    assert events[-1] in ("release", ("enable", False))
    assert [p.raw for p in read_sum_capture(path)] == packets
    with h5py.File(path, "r") as source:
        assert bool(source.attrs["complete"]) == complete
        assert bool(source.attrs["cleanup_error"]) == (not complete)
        if complete:
            assert json.loads(source.attrs["runtime_metadata_json"]) == runtime
        else:
            assert "runtime_metadata_json" not in source.attrs
    requests = [cmd for cmd in fake.sent if cmd.startswith(b"READBUF")]
    # One request is always queued behind the one being read: x2 batches need
    # a third request once the first ends; one x64 batch covers the session.
    assert len(requests) == (3 if batch_frames == 2 else 2)
    assert set(requests) == {f"READBUF iio:device13 {4096 * batch_frames}\r\n".encode()}
    assert fake.sent[3] == b"OPEN iio:device13 2048 00000001\r\n"
    sent = len(fake.sent)
    with pytest.raises(OSError) as caught:
        stream.refill()
    assert caught.value.errno == errno.EPIPE and len(fake.sent) == sent
