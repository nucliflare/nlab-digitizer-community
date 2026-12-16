from __future__ import annotations

import json
import queue
import time
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pytest

from nlab.hardware.digitizer.iio_listmode import VDPP_ZC_CALC_SCHEMA
from nlab.hardware.digitizer.mca_capture import (
    McaCaptureWriter,
    McaDmaOutputMode,
    McaRunSummary,
)
from nlab.workers.dma_workers import IIOMcaDmaWorker, _finish_mca_run

_IIO_EVENTS = np.dtype(
    [
        ("marker", "u1"),
        ("zc_offset", "u1"),
        ("zc_estimation", "<i2"),
        ("charge_energy", "<u2"),
        ("trapezoid_energy", "<u2"),
        ("timestamp", "<u8"),
    ]
)


def _events(offset: int) -> np.ndarray:
    events = np.zeros(4, dtype=_IIO_EVENTS)
    events["timestamp"] = np.arange(offset, offset + 4)
    events["trapezoid_energy"] = np.arange(100 + offset, 104 + offset)
    events["charge_energy"] = np.arange(10 + offset, 14 + offset)
    events["marker"] = 0x82
    events["zc_offset"] = 0xFD
    events["zc_estimation"] = -8192
    return events


def test_binary_writer_appends_raw_batches_without_changing_payload(tmp_path: Path) -> None:
    path = tmp_path / "capture.bin"
    first = _events(0)
    second = _events(4)
    writer = McaCaptureWriter(
        path=path,
        mode=McaDmaOutputMode.BINARY,
        configuration_yaml="ignored: true\n",
        binary_header=b"header",
    )
    writer.append(first.tobytes(), first)
    writer.append(second.tobytes(), second)
    writer.close(complete=True)

    assert path.read_bytes() == b"header" + first.tobytes() + second.tobytes()


def test_writer_samples_depth_without_changing_capture(tmp_path: Path) -> None:
    path = tmp_path / "sampled.bin"
    writer = McaCaptureWriter(
        path=path, mode=McaDmaOutputMode.BINARY, configuration_yaml="", binary_header=b"",
    )
    events = _events(0)
    try:
        for _ in range(63):
            writer.append(events.tobytes(), events)
        assert writer.queue_diagnostics() is None
        writer.append(events.tobytes(), events)
        stats = writer.queue_diagnostics()
        assert stats is not None and stats["samples"] == 1 and stats["put_timeouts"] == 0
        assert 0 <= stats["sampled_peak_frames"] <= stats["capacity_frames"]
    finally:
        writer.close(complete=True)
    assert path.read_bytes() == events.tobytes() * 64


def test_full_queue_timeout_retains_frame_and_retries_once_space_is_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "retried.bin"
    writer = McaCaptureWriter(
        path=path, mode=McaDmaOutputMode.BINARY, configuration_yaml="", binary_header=b"",
    )
    events = _events(0)
    original = writer._queue.put

    def full_once(item: object, timeout: float) -> None:
        monkeypatch.setattr(writer._queue, "put", original)
        raise queue.Full

    monkeypatch.setattr(writer._queue, "put", full_once)
    try:
        writer.append(events.tobytes(), events)
    finally:
        writer.close(complete=True)
    stats = writer.queue_diagnostics()
    assert stats is not None and stats["put_timeouts"] == 1
    assert stats["sampled_peak_frames"] == stats["capacity_frames"]
    assert stats["peak_ns"] > 0
    assert path.read_bytes() == events.tobytes()


def test_binary_writer_never_overwrites_an_existing_measurement(tmp_path: Path) -> None:
    path = tmp_path / "capture.bin"
    path.write_bytes(b"existing")

    with pytest.raises(RuntimeError, match="File exists"):
        McaCaptureWriter(
            path=path,
            mode=McaDmaOutputMode.BINARY,
            configuration_yaml="",
            binary_header=b"header",
        )

    assert path.read_bytes() == b"existing"


def test_hdf5_writer_appends_events_and_embeds_configuration(tmp_path: Path) -> None:
    path = tmp_path / "capture.h5"
    writer = McaCaptureWriter(
        path=path,
        mode=McaDmaOutputMode.HDF5,
        configuration_yaml="format_version: 3\n",
        binary_header=b"",
    )
    first = _events(0)
    second = np.frombuffer(_events(4).tobytes(), dtype=_IIO_EVENTS)
    writer.append(b"", first)
    writer.append(b"", second)
    first["timestamp"] = 0
    second.shape = (2, 2)
    writer.close(complete=True)

    with h5py.File(path, "r", swmr=True) as capture:
        assert capture["configuration_yaml"].asstr()[()] == "format_version: 3\n"
        assert int(capture["committed_events"][()]) == 8
        assert bool(capture["capture_complete"][()])
        np.testing.assert_array_equal(capture["events"]["timestamp"], np.arange(8))
        np.testing.assert_array_equal(
            capture["events"]["long_gate"], np.arange(100, 108)
        )
        np.testing.assert_array_equal(
            capture["events"]["short_gate"], np.arange(10, 18)
        )
        assert int(capture.attrs["format_version"]) == 2
        assert capture["events"].attrs["client_record_schema"] == VDPP_ZC_CALC_SCHEMA
        assert capture["events"].attrs["zc_offset_format"] == (
            "unsigned uint8; marker-selected units"
        )
        units = json.loads(capture["events"].attrs["zc_timing_units"])
        assert units["psd"]["unit_ns"] == 8
        assert units["cfd"]["unit_ns"] == 2
        assert units["precedence"].startswith("PSD")
        np.testing.assert_array_equal(capture["events"]["marker"], 0x82)
        np.testing.assert_array_equal(capture["events"]["zc_estimation"], -8192)


def test_root_writer_appends_to_real_ttree_and_embeds_configuration(tmp_path: Path) -> None:
    uproot = pytest.importorskip("uproot")
    path = tmp_path / "capture.root"
    writer = McaCaptureWriter(
        path=path,
        mode=McaDmaOutputMode.ROOT,
        configuration_yaml="format_version: 3\n",
        binary_header=b"",
    )
    writer.append(b"", _events(0))
    writer.append(b"", _events(4))
    writer.close(complete=True)

    with uproot.open(path) as capture:
        tree = capture["events"]
        assert tree.classname == "TTree"
        assert tree.num_entries == 8
        assert set(tree.keys()) == {
            "timestamp", "long_gate", "short_gate", "marker", "zc_offset", "zc_estimation"
        }
        np.testing.assert_array_equal(tree["timestamp"].array(library="np"), np.arange(8))
        np.testing.assert_array_equal(tree["zc_offset"].array(library="np"), 0xFD)
        assert str(capture["configuration_yaml"]) == "format_version: 3\n"
        assert VDPP_ZC_CALC_SCHEMA in str(capture["event_schema"])


@pytest.mark.parametrize(
    "mode", [McaDmaOutputMode.BINARY, McaDmaOutputMode.HDF5, McaDmaOutputMode.ROOT]
)
def test_run_summary_is_written_beside_each_capture_format(
    tmp_path: Path, mode: McaDmaOutputMode
) -> None:
    path = tmp_path / f"capture{mode.extension}"
    path.write_bytes(b"capture")
    summary = McaRunSummary(
        channel=1,
        mode=mode,
        path=path,
        started_utc="2026-09-17T10:00:00+00:00",
        finished_utc="2026-09-17T10:00:02+00:00",
        duration_s=2.0,
        records=2048,
        continuity="verified",
        diagnostics={
            "continuity_valid": True, "list_deadtime_raw": 0,
            "parameters": {"frame_samples": 124},
            "producer_identity": {
                "record_schema": "unknown", "decoder_selection": "deployment unverified",
            },
        },
    )

    sidecar = summary.write_sidecar()

    assert sidecar == path.with_suffix(".run.json")
    assert sidecar is not None
    document = json.loads(sidecar.read_text(encoding="utf-8"))
    assert document["format"] == "nlab-mca-run-summary-v1"
    assert document["average_rate_hz"] == 1024
    assert document["continuity"] == "verified"
    assert document["diagnostics"] == summary.diagnostics
    details = "\n".join(summary.diagnostic_lines())
    assert "parameters:" not in details and "deployment unverified" in details
    assert "Record schema unknown" in details
    with pytest.raises(FileExistsError):
        summary.write_sidecar()


def test_online_summary_without_diagnostics_is_unverified() -> None:
    summary = _finish_mca_run(
        channel=0,
        mode=McaDmaOutputMode.ONLINE,
        path=None,
        started_utc=datetime.now(UTC),
        started_monotonic=time.monotonic() - 2,
        records=100,
        diagnostics=None,
        error=None,
    )

    assert summary.continuity == "unverified"
    assert summary.sidecar_path is None
    assert summary.write_sidecar() is None


def test_iio_dropped_records_mark_run_incomplete(tmp_path: Path) -> None:
    path = tmp_path / "capture.h5"
    path.write_bytes(b"capture")
    summary = _finish_mca_run(
        channel=1,
        mode=McaDmaOutputMode.HDF5,
        path=path,
        started_utc=datetime.now(UTC),
        started_monotonic=time.monotonic() - 1,
        records=1024,
        diagnostics={"continuity_valid": False, "list_deadtime_raw": 3},
        error="3 dropped records",
    )

    assert summary.continuity == "invalid"
    assert "Incomplete" in summary.status_text()
    assert "3 dropped" in summary.status_text()
    assert summary.sidecar_path is not None
    assert json.loads(summary.sidecar_path.read_text(encoding="utf-8"))["diagnostics"][
        "list_deadtime_raw"
    ] == 3


def test_iio_worker_emits_verified_summary_for_online_run() -> None:
    received: dict[str, object] = {}

    class FakeStreamer:
        last_capture_diagnostics = {
            "continuity_valid": True,
            "completed_frames": 2,
            "list_deadtime_raw": 0,
        }

        def stream_events(self, **kwargs: object) -> int:
            received.update(kwargs)
            kwargs["on_progress"](2048)  # type: ignore[operator]
            return 2048

    worker = IIOMcaDmaWorker(
        streamer=FakeStreamer(),  # type: ignore[arg-type]
        output_mode=McaDmaOutputMode.ONLINE,
        channel=1,
        client_record_schema=VDPP_ZC_CALC_SCHEMA,
    )
    summaries: list[McaRunSummary] = []
    worker.summary.connect(summaries.append)

    worker.run()

    assert len(summaries) == 1
    assert summaries[0].records == 2048
    assert summaries[0].continuity == "verified"
    assert summaries[0].sidecar_path is None
    assert received["client_record_schema"] == VDPP_ZC_CALC_SCHEMA


def test_iio_worker_marks_connection_reset_as_connection_loss() -> None:
    class FakeStreamer:
        last_capture_diagnostics = None

        def stream_events(self, **_kwargs: object) -> int:
            raise ConnectionResetError(10054, "connection reset")

    worker = IIOMcaDmaWorker(streamer=FakeStreamer())  # type: ignore[arg-type]
    connection_losses: list[str] = []
    errors: list[str] = []
    worker.connection_lost.connect(connection_losses.append)
    worker.error.connect(errors.append)

    worker.run()

    assert len(connection_losses) == 1
    assert "connection reset" in connection_losses[0]
    assert len(errors) == 1
