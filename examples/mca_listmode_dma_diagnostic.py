#!/usr/bin/env python
"""Measure a live MCA list-mode session with the current pulse settings.

START resets accumulation. Use an idle channel with a suitable signal. The
optional PSD widget needs Charge Comparison enabled before running this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from nlab.hardware.digitizer import Digitizer
from nlab.hardware.digitizer.dma import (
    IIO_LM_FILE_VERSION,
    IIO_LM_RECORD_BYTES,
    McaEventBuffer,
)
from nlab.utils.dma_converter import ndma_layout, read_file_header, validate_capture_geometry


def _verify(path: Path, channel: int, records: int) -> str:
    """Check the closed file independently of the timed capture, without decoding it."""
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.get("format") != "nlab-iio-mca-ndma-v2":
        raise ValueError("unexpected list-mode sidecar format")
    validate_capture_geometry(metadata, channel, records)
    if metadata.get("continuity_valid") is not True:
        raise ValueError("sidecar does not confirm continuity")
    with path.open("rb") as stream:
        header = read_file_header(stream)
        if (header["version"], header["channel"], header["frame_samples"]) != (
            IIO_LM_FILE_VERSION, channel, 0,
        ):
            raise ValueError("unexpected list-mode NDMA header")
        size = path.stat().st_size - stream.tell()
        ndma_layout(header, size)
        if size != records * IIO_LM_RECORD_BYTES:
            raise ValueError("NDMA length differs from the streamed record count")
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != metadata.get("capture_sha256"):
        raise ValueError("NDMA checksum mismatch")
    return digest


def _capture(
    uri: str, channel: int, duration_s: int, path: Path | None,
    stop: threading.Event, preview: McaEventBuffer | None,
) -> dict[str, Any]:
    if not 0 < duration_s <= threading.TIMEOUT_MAX:
        raise ValueError("invalid capture duration")
    if path is not None:
        if path.suffix.lower() != ".bin":
            raise ValueError("use a new .bin capture path")
        for target in (path, path.with_suffix(".json")):
            if target.exists():
                raise FileExistsError(target)

    digitizer = Digitizer.from_iio(channel, uri, with_ids=False)
    mca, streamer = digitizer.mca, digitizer.mca_dma
    owned = False
    started = 0.0

    def request_stop() -> None:
        stop.set()
        if streamer is not None:
            streamer.request_stop()

    timer = threading.Timer(duration_s, request_stop)

    def ready() -> None:
        nonlocal started
        started = time.monotonic()
        timer.start()

    try:
        if streamer is None:
            raise RuntimeError("no MCA list-mode device")
        if mca.get_global_enable() or mca.get_measurement_in_progress() or mca.dma_active():
            raise RuntimeError("MCA is already active")
        if preview is not None and not mca.filters.charge_comparison.get_enable():
            raise RuntimeError("enable Charge Comparison before requesting PSD")
        mca.validate_configuration()
        owned = True
        records = streamer.stream_events(stop, filepath=path, event_buffer=preview, on_ready=ready)
        closed = time.monotonic()
        status = streamer.last_capture_diagnostics
        if not started or not status or status.get("continuity_valid") is not True:
            raise RuntimeError(f"unverified list-mode capture: {status}")
        elapsed = closed - started
        # PetaLinux 98ced6f, user-api.md: enable_time_raw counts tenths
        # of a second at nominal clock, independent of the time-limit scale.
        enabled = mca.statistics.get_elapsed_time() / 10
        payload_mb = records * IIO_LM_RECORD_BYTES / 1e6
        report = {
            "duration_limit_s": duration_s,
            "ready_to_close_s": elapsed,
            "records": records,
            "ready_to_close_MB_s": payload_mb / elapsed,
            "enabled_s": enabled,
            "enabled_payload_MB_s": payload_mb / enabled if enabled else None,
            "energy_estimation_errors": mca.statistics.get_energy_estimation_error(),
            "throughput_errors": mca.statistics.get_throughput_error(),
            "diagnostics": status,
        }
    finally:
        timer.cancel()
        if timer.ident is not None:
            timer.join()
        try:
            if owned:
                mca.stop()
                if mca.get_global_enable() or mca.get_measurement_in_progress() or mca.dma_active():
                    raise RuntimeError("MCA did not return to idle")
        finally:
            digitizer.close()
    return report


def run(
    uri: str, channel: int, duration_s: int, path: Path | None = None, *, render_psd: bool = False,
) -> dict[str, Any]:
    """Run the same spawned reader with and without a live PSD consumer."""
    stop = threading.Event()
    if not render_psd:
        report = _capture(uri, channel, duration_s, path, stop, None)
    else:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from nlab.controllers.psd_controller import PSDController

        app = QApplication.instance() or QApplication([])
        buffer = McaEventBuffer()
        widget = PSDController(buffer, channel)
        widget.resize(1200, 850)
        widget.begin_capture(True)
        widget.show()
        report = {}

        def receive() -> None:
            try:
                report.update(_capture(uri, channel, duration_s, path, stop, buffer))
            except BaseException as exc:
                report["error"] = f"{type(exc).__name__}: {exc}"

        worker = threading.Thread(target=receive, name="mca-diagnostic")
        worker.start()
        try:
            while worker.is_alive():
                app.processEvents()
                worker.join(0.002)
            if "error" in report:
                raise RuntimeError(report["error"])
            widget.finish_capture()
            report["preview_records"] = widget._accumulator.statistics.received
            report["preview_drops"] = widget._last_dropped_records
            if report["preview_records"] + report["preview_drops"] != report["records"]:
                raise RuntimeError("preview accounting differs from the reader")
        finally:
            stop.set()
            worker.join()
            widget.stop_processing()
            widget.close()
    if path is not None:
        report["verified_sha256"] = _verify(path, channel, report["records"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=30431)
    parser.add_argument("--channel", type=int, choices=(0, 1), default=0)
    parser.add_argument("--duration-s", type=int, default=30)
    parser.add_argument("--output", type=Path, help="new .bin file, verified after STOP")
    parser.add_argument("--render-psd", action="store_true", help="show the production PSD widget")
    args = parser.parse_args()
    report = run(
        f"ip:{args.host}:{args.port}", args.channel, args.duration_s, args.output,
        render_psd=args.render_psd,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
