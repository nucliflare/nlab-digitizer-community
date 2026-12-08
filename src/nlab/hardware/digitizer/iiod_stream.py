# SPDX-License-Identifier: MIT
"""Batched iiod 0.25 transport for exact-frame IIO DMA reads.

The normal libiio buffer API sends one synchronous ``READBUF`` request for
each DMA block. The Scope and list-mode drivers keep one hardware frame per
IIO block and queue several blocks, so a bounded multi-frame ``READBUF`` can
amortize network request latency without changing DMA geometry. Stock iiod
already serves such a request: it refills block by block and sends each
completed frame with its own length line as soon as it is available.

This protocol client follows the Scope reference implementation shipped with
the authoritative PetaLinux tree. It returns complete prefix frames one at a
time. Unlike the reference, it keeps one ``READBUF`` queued behind the batch
being read. iiod 0.25 executes one client's commands in order, so the queued
request starts as soon as the previous one completes. Without it, iiod stops
draining the kernel queue at every batch boundary until the client's next
request arrives; live on .128 IP124 (256-sample sums, gap 0) that boundary was
where every missed-window stall fell. Replies stay strictly ordered, and an
error ends the stream before the queued request is read; closing the socket
ends that request on the target.

A negative ``READBUF`` status is the whole reply to that request. In libiio
0.25 (pinned ADI 8fb78e0, iiod/ops.c rw_thd()/rw_dev(), parser.y READBUF) a
failed refill is reported to the waiting reader, the IIO buffer is kept and
the client's next command is parsed normally. A server ``-ETIMEDOUT`` (no
block within the server's wait) therefore ends only that request at a frame
boundary. Scope sessions treat it as their end; a list-mode stream, which can
wait indefinitely for an external trigger, continues with its queued request.
"""

from __future__ import annotations

import errno
import re
import socket
from collections import deque
from typing import BinaryIO

# Linux ETIMEDOUT as carried in the iiod protocol, also on Windows clients.
_REMOTE_ETIMEDOUT = 110
_URI = re.compile(r"ip:([A-Za-z0-9.-]+)(?::([0-9]+))?")
_DEVICE_ID = re.compile(r"iio:device[0-9]+")


class IiodFrameStream:
    """One exact-frame IIO buffer read through batched, queued iiod ``READBUF``."""

    @staticmethod
    def supports_uri(uri: str) -> bool:
        """Whether *uri* is an ``ip:host[:port]`` form this client can open."""
        return _URI.fullmatch(uri) is not None

    def __init__(
        self,
        uri: str,
        device: str,
        *,
        scans: int,
        frame_bytes: int,
        buffers: int,
        batch_frames: int,
        server_timeout_ms: int | None,
        setup_timeout_s: float,
        read_timeout_s: float | None,
        server_timeout_ends_request: bool,
    ) -> None:
        """Open *device* with ``buffers`` kernel blocks of *scans* scans.

        ``server_timeout_ms`` sends iiod ``TIMEOUT``; None sends none. iiod
        applies it to its single shared context, so it changes every client's
        refill wait. ``read_timeout_s`` is the local socket timeout after the
        setup commands (None blocks until data or cancel()). With
        ``server_timeout_ends_request`` a server ``-ETIMEDOUT`` ends only that
        request and the stream stays usable.
        """
        match = _URI.fullmatch(uri)
        if match is None or _DEVICE_ID.fullmatch(device) is None:
            raise ValueError("requires ip:host[:port] and a mapped IIO device ID")
        if (
            type(scans) is not int
            or scans < 1
            or type(frame_bytes) is not int
            or frame_bytes < 1
            or type(buffers) is not int
            or buffers < 1
            or type(batch_frames) is not int
            or not 1 <= batch_frames <= 64
        ):
            raise ValueError("invalid stream geometry, depth or batch")
        if server_timeout_ms is not None and (
            type(server_timeout_ms) is not int or not 1 <= server_timeout_ms <= 60000
        ):
            raise ValueError("invalid iiod server timeout")

        self.device = device
        self.frame_bytes = frame_bytes
        self.batch_frames = batch_frames
        self._server_timeout_ends_request = server_timeout_ends_request
        # Frames still owed by each sent READBUF, oldest first. One request
        # is kept queued behind the one being read so iiod starts the next
        # batch at once instead of waiting a client round trip per batch.
        self.requests: deque[int] = deque()
        self.failed = False
        # Set by cancel() on a healthy stream. Socket errors after a deliberate
        # cancel are platform-specific (Windows WSAECONNABORTED 10053, Linux
        # EOF -> EPROTO), so refill() reports them uniformly as ECANCELED.
        self.cancelled = False
        # Only an explicit Linux -ETIMEDOUT READBUF reply proves the server
        # reached an empty tail. A local socket timeout can truncate a packet.
        self.server_timed_out = False
        self.closed = False
        self.payload: bytes | None = None
        host = match.group(1)
        port = int(match.group(2) or 30431)
        self.sock = socket.create_connection((host, port), timeout=setup_timeout_s)
        self.input: BinaryIO | None = None
        try:
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.input = self.sock.makefile("rb")
            self.sock.sendall(b"VERSION\r\n")
            self.version = self._line().decode("ascii")
            if not self.version.startswith("0.25."):
                raise ValueError("only the verified iiod 0.25 protocol is supported")
            if server_timeout_ms is not None:
                self._command(f"TIMEOUT {server_timeout_ms}")
            self._command(f"SET {device} BUFFERS_COUNT {buffers}")
            self._command(f"OPEN {device} {scans} 00000001")
            if read_timeout_s != setup_timeout_s:
                self.sock.settimeout(read_timeout_s)
        except BaseException:
            self.close()
            raise

    def _line(self) -> bytes:
        if self.input is None:
            raise OSError(errno.EPIPE, "iiod stream is closed")
        line = self.input.readline(65)
        if not line.endswith(b"\n") or len(line) > 64:
            raise OSError(errno.EPROTO, "missing or oversized iiod protocol line")
        return line.rstrip(b"\r\n")

    def _integer(self) -> int:
        line = self._line()
        if re.fullmatch(rb"-?[0-9]+", line) is None:
            raise OSError(errno.EPROTO, "invalid iiod byte count/status")
        return int(line)

    def _command(self, command: str) -> None:
        self.sock.sendall(command.encode("ascii") + b"\r\n")
        result = self._integer()
        if result:
            raise OSError(-result if result < 0 else errno.EPROTO, command)

    def refill(self) -> int:
        """Receive one complete frame, retaining the rest of its batch.

        A server ``-ETIMEDOUT`` that ends only its request raises
        ``OSError(110)`` without faulting the stream; call refill() again to
        keep waiting. Every other error faults the stream permanently.
        """
        if self.closed or (self.failed and not self.cancelled):
            raise OSError(errno.EPIPE, "stream is closed or faulted; close and rearm")
        if self.cancelled:
            raise OSError(errno.ECANCELED, "iiod stream was cancelled")
        self.payload = None
        try:
            while len(self.requests) < 2:
                self._request()
            first_chunk = self.requests[0] == self.batch_frames
            size = self._integer()
            if size < 0:
                self.server_timed_out = size == -_REMOTE_ETIMEDOUT
                if not (self.server_timed_out and self._server_timeout_ends_request):
                    raise OSError(
                        -size,
                        "iiod READBUF (earlier complete frames remain valid)",
                    )
                # The status is that request's complete reply; the queued
                # request is next on the wire and starts with its own mask.
                self.requests.popleft()
            else:
                if size != self.frame_bytes:
                    raise OSError(errno.EPROTO, f"short/misaligned batch chunk: {size}")
                if first_chunk and self._line() != b"00000001":
                    raise OSError(errno.EPROTO, "unexpected scan mask")
                if self.input is None:
                    raise OSError(errno.EPIPE, "iiod stream is closed")
                payload = self.input.read(size)
                if len(payload) != size:
                    raise OSError(errno.EPROTO, "connection ended within a frame")
                self.payload = payload
                self.requests[0] -= 1
                if not self.requests[0]:
                    self.requests.popleft()
                return size
        except BaseException:
            self.failed = True
            if self.cancelled:
                # The socket was shut down on purpose; the OS error that
                # interrupted this read carries no information.
                raise OSError(errno.ECANCELED, "iiod stream was cancelled") from None
            raise
        raise OSError(
            _REMOTE_ETIMEDOUT,
            "iiod READBUF timed out without a frame; the stream remains usable",
        )

    def _request(self) -> None:
        self.sock.sendall(
            f"READBUF {self.device} {self.frame_bytes * self.batch_frames}\r\n".encode("ascii")
        )
        self.requests.append(self.batch_frames)

    def read(self) -> bytes:
        """Return the payload from the most recent successful refill."""
        if self.payload is None:
            raise RuntimeError("no successfully refilled frame")
        return self.payload

    def cancel(self) -> None:
        """Interrupt a blocked refill; the stream cannot be reused.

        A refill interrupted by (or attempted after) a cancel of a healthy
        stream raises ECANCELED. A stream that had already faulted keeps
        reporting its fault, and a closed stream reports EPIPE.
        """
        if not self.failed:
            self.cancelled = True
        self.failed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def close(self) -> None:
        """Close the transport and let iiod destroy its IIO buffer."""
        if self.closed:
            return
        self.closed = True
        self.cancel()
        try:
            if self.input is not None:
                self.input.close()
        finally:
            self.sock.close()


# vdpp-lm-frame.c lm_channels[] (PetaLinux f84848c): one opaque scan element,
# scan_index 0 (mask 00000001), 16 bytes per record, 1024 records per block.
LM_FRAME_RECORDS = 1024
LM_RECORD_BYTES = 16


class IiodListModeStream(IiodFrameStream):
    """Remote ``vdpp_lm_frame`` buffer read through batched iiod ``READBUF``.

    An armed list-mode measurement can wait indefinitely for an external
    trigger or a low count rate, so a server ``-ETIMEDOUT`` only ends its
    request. The stream sends no ``TIMEOUT`` (iiod applies it to all
    clients) and its socket has no read timeout: cancel() ends a blocked
    refill, as Buffer.cancel() does for the libiio transport.
    """

    def __init__(
        self,
        uri: str,
        device: str,
        buffers: int,
        batch_frames: int = 64,
        setup_timeout_ms: int = 5000,
    ) -> None:
        if type(buffers) is not int or not 1 <= buffers <= 64:
            raise ValueError("invalid list-mode kernel block count")
        if type(setup_timeout_ms) is not int or not 1 <= setup_timeout_ms <= 60000:
            raise ValueError("invalid list-mode setup timeout")
        super().__init__(
            uri,
            device,
            scans=LM_FRAME_RECORDS,
            frame_bytes=LM_FRAME_RECORDS * LM_RECORD_BYTES,
            buffers=buffers,
            batch_frames=batch_frames,
            server_timeout_ms=None,
            setup_timeout_s=setup_timeout_ms / 1000,
            read_timeout_s=None,
            server_timeout_ends_request=True,
        )
