# SPDX-License-Identifier: MIT
"""Batched iiod 0.25 transport for exact-frame Scope DMA reads.

The current PetaLinux Scope driver keeps one hardware frame per IIO block and
supports four queued blocks. The protocol, including the ``READBUF`` kept
queued behind the batch being read, is shared with list mode in
``iiod_stream.py``. A Scope session treats every refill error as terminal,
including a server ``-ETIMEDOUT``: the periodic-sum STOP drain uses that
explicit reply as its end-of-tail proof (``server_timed_out``).
"""

from __future__ import annotations

from nlab.hardware.digitizer.iiod_stream import IiodFrameStream


class IiodScopeStream(IiodFrameStream):
    """One exact-frame Scope IIO buffer read through batched iiod ``READBUF``."""

    def __init__(
        self,
        uri: str,
        device: str,
        samples: int,
        buffers: int = 1,
        batch_frames: int = 32,
        timeout_ms: int = 3000,
    ) -> None:
        if (
            type(samples) is not int
            or not 4 <= samples <= 8188
            or samples % 4
            or type(buffers) is not int
            or buffers not in (1, 2, 4)
            or type(batch_frames) is not int
            or not 1 <= batch_frames <= 64
            or type(timeout_ms) is not int
            or not 1 <= timeout_ms <= 60000
        ):
            raise ValueError("invalid scope geometry, depth, batch or timeout")
        socket_timeout = timeout_ms / 1000 + 1
        super().__init__(
            uri,
            device,
            scans=samples,
            frame_bytes=samples * 2,
            buffers=buffers,
            batch_frames=batch_frames,
            server_timeout_ms=timeout_ms,
            setup_timeout_s=socket_timeout,
            read_timeout_s=socket_timeout,
            server_timeout_ends_request=False,
        )
