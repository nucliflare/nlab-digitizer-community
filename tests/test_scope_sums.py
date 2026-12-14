"""Independent wire fixtures; these checks do not qualify detector response."""

import errno
import json
import random
import struct
import threading
from types import SimpleNamespace

import h5py
import pytest

from nlab.hardware.digitizer import scope_sums
from nlab.hardware.digitizer.scope_sums import (
    MASK64,
    ScopeSumAnalysis,
    ScopeSumCapture,
    ScopeSumContinuity,
    ScopeSumGeometry,
    ScopeSumRecorder,
    ScopeSumWriter,
    decode_sum_packet,
    decode_sum_packets,
    read_sum_capture,
)

# Wire facts from PetaLinux scope-periodic-sum-v123.md and -v125.md (ea76e58).
_MAGICS = {123: 0x31534D5553504456, 124: 0x32534D5553504456, 125: 0x33534D5553504456}
_CAPACITIES = {123: 254, 124: 508, 125: 1016}
# Bytes per window record: IP123 timestamp/sum pair, IP124 uint64, IP125 uint32.
_RECORD_BYTES = {123: 16, 124: 8, 125: 4}
_SUM_FORMATS = {123: "<Q", 124: "<Q", 125: "<I"}


def packet(
    version=124,
    n=16,
    gap=3,
    count=None,
    first=(1 << 60) + 7,
    sequence=0,
    total=0,
    stopped=False,
    missed=0,
):
    capacity = _CAPACITIES[version]
    count = capacity if count is None else count
    raw = bytearray(4096)
    struct.pack_into(
        "<4Q",
        raw,
        0,
        first,
        _MAGICS[version],
        n | gap << 32 | count << 48,
        sequence | missed << 32 | int(stopped) << 63,
    )
    for i in range(count if version == 123 else capacity):
        if version == 123:
            struct.pack_into("<QQ", raw, 32 + 16 * i, (first + i * (n // 4 + gap)) & MASK64, total)
        else:
            struct.pack_into(_SUM_FORMATS[version], raw, 32 + _RECORD_BYTES[version] * i, total)
    return bytes(raw)


@pytest.mark.parametrize("version,capacity", [(123, 254), (124, 508), (125, 1016)])
@pytest.mark.parametrize("total,mean", [(0, -32768.0), (16 * 32768, 0.0), (16 * 65535, 32767.0)])
def test_packet_formats_exclude_padding_and_keep_native_ticks(version, capacity, total, mean):
    raw = packet(version, total=total)
    decoded = decode_sum_packet(raw, ScopeSumGeometry(16, version, 3))
    assert len(decoded.records) == capacity
    assert decoded.records[0][0] == (1 << 60) + 7
    assert decoded.records[-1] == ((1 << 60) + 7 + (capacity - 1) * 7, total)
    assert decoded.signed_means == (mean,) * capacity


@pytest.mark.parametrize("version", [123, 124, 125])
def test_partial_stop_and_timestamp_wrap(version):
    raw = packet(version, count=3, first=MASK64 - 3, stopped=True)
    decoded = decode_sum_packet(raw)
    assert [t for t, _ in decoded.records] == [MASK64 - 3, 3, 10]
    assert decoded.stop_flush
    with pytest.raises(ValueError, match="STOP"):
        decode_sum_packet(packet(version, count=3))


@pytest.mark.parametrize("version", [124, 125])
@pytest.mark.parametrize("mutation", ["length", "magic", "count", "padding", "sum", "geometry"])
def test_corrupt_packets_are_rejected(version, mutation):
    raw = bytearray(packet(version, count=2, total=10, stopped=True))
    if mutation == "length":
        raw.pop()
    elif mutation == "magic":
        raw[8] ^= 1
    elif mutation == "count":
        raw[22:24] = b"\0\0"
    elif mutation == "padding":
        raw[-1] = 1
    elif mutation == "sum":
        struct.pack_into(_SUM_FORMATS[version], raw, 32, 16 * 65535 + 1)
    elif mutation == "geometry":
        struct.pack_into("<I", raw, 16, 17)
    with pytest.raises(ValueError):
        decode_sum_packet(bytes(raw))


@pytest.mark.parametrize("count", [1, 2, 3, 1015, 1016])
def test_ip125_decodes_uint32_sums_after_the_ip124_header(count):
    stopped = count != 1016
    raw = bytearray(packet(125, count=count, stopped=stopped, sequence=9, missed=4))
    expected = [16 * 32768 + 3 * i for i in range(count)]
    for i, total in enumerate(expected):
        struct.pack_into("<I", raw, 32 + 4 * i, total)
    for i in range(count, 1016):  # padding repeats the last valid sum
        struct.pack_into("<I", raw, 32 + 4 * i, expected[-1])
    decoded = decode_sum_packet(bytes(raw), ScopeSumGeometry(16, 125, 3))
    assert decoded.sums.dtype == "uint64" and not decoded.sums.flags.writeable
    assert decoded.sums.tolist() == expected
    assert decoded.timestamps.tolist() == [(1 << 60) + 7 + 7 * i for i in range(count)]
    assert (decoded.ip_version, decoded.sequence, decoded.missed_windows) == (125, 9, 4)
    assert decoded.stop_flush == stopped


def test_ip125_odd_stop_tail_repeats_the_last_sum_in_the_upper_half():
    raw = bytearray(packet(125, count=3, total=16 * 40000, stopped=True))
    assert struct.unpack_from("<II", raw, 32 + 8) == (16 * 40000, 16 * 40000)
    assert decode_sum_packet(bytes(raw)).sums.tolist() == [16 * 40000] * 3
    struct.pack_into("<I", raw, 32 + 4 * 3, 0)  # upper half of the final word
    with pytest.raises(ValueError, match="padding in IP125"):
        decode_sum_packet(bytes(raw))


def test_ip125_full_scale_at_the_longest_window_fits_uint32_exactly():
    full_scale = 8188 * 65535  # 536600580, the documented IP125 maximum
    assert full_scale < 1 << 32
    decoded = decode_sum_packet(packet(125, n=8188, gap=0, total=full_scale))
    assert decoded.sums.tolist() == [full_scale] * 1016
    assert decoded.signed_means[0] == 32767.0
    with pytest.raises(ValueError, match="full-scale"):
        decode_sum_packet(packet(125, n=8188, gap=0, total=full_scale + 1))


def test_ip125_session_totals_stay_exact_beyond_uint32():
    n, full_scale = 8188, 8188 * 65535
    packets = [
        decode_sum_packet(packet(125, n=n, gap=0, first=10 + i * 1016 * 2047,
                                 sequence=i, total=full_scale))
        for i in range(8)
    ]
    analysis = ScopeSumAnalysis()
    analysis.append_many(packets)
    snapshot = analysis.snapshot()
    windows = 8 * 1016
    assert snapshot["windows"] == windows and snapshot["skipped"] == 0
    assert snapshot["signed_sum"] == windows * (full_scale - n * 32768)
    assert snapshot["signed_sum"] > 1 << 32
    assert snapshot["mean"] == pytest.approx(32767.0)
    assert snapshot["ip_version"] == 125


@pytest.mark.parametrize("armed,received", [(124, 125), (125, 124), (125, 123)])
def test_ip_versions_are_never_decoded_as_each_other(armed, received):
    with pytest.raises(ValueError, match="armed IP"):
        decode_sum_packet(packet(received), ScopeSumGeometry(16, armed, 3))
    packets, error = decode_sum_packets([packet(received)], ScopeSumGeometry(16, armed, 3))
    assert packets == [] and error is not None and "armed IP" in str(error)


@pytest.mark.parametrize("version", [121, 122, 126])
def test_unknown_ip_versions_have_no_sum_geometry(version):
    with pytest.raises(ValueError, match="geometry"):
        ScopeSumGeometry(16, version, 3)


@pytest.mark.parametrize("suffix", [".h5", ".bin"])
def test_ip125_recording_roundtrips_raw_packets_and_wide_columns(tmp_path, suffix):
    raws = [
        packet(125, first=10 + i * 1016 * 7, sequence=i, total=16 * (32768 + i),
               count=3 if i == 2 else None, stopped=i == 2)
        for i in range(3)
    ]
    path = tmp_path / f"ip125{suffix}"
    capture = ScopeSumCapture(Backend(raws, geometry=ScopeSumGeometry(16, 125, 3)), 0)
    result = capture.run(path, max_packets=3)
    assert result["complete"] and result["windows"] == 2 * 1016 + 3
    assert [item.raw for item in read_sum_capture(path)] == raws
    if suffix == ".h5":
        with h5py.File(path, "r") as source:
            assert source["sums"].dtype == "<u8"
            assert source["valid_counts"][:].tolist() == [1016, 1016, 3]
            assert json.loads(source.attrs["metadata_json"])["ip_version"] == 125


def test_armed_geometry_is_checked_and_sums_are_not_waveforms():
    geometry = ScopeSumGeometry(16, 124, 3)
    assert (geometry.frame_bytes, geometry.buffer_samples) == (4096, 2048)
    assert (geometry.waveform_samples, geometry.sample_decimation) == (0, 0)
    assert not geometry.ndma_v1_compatible
    with pytest.raises(ValueError, match="armed"):
        decode_sum_packet(packet(), ScopeSumGeometry(20, 124, 3))


def test_sequence_wrap_gaps_and_terminal_flush():
    check = ScopeSumContinuity()
    check.append(decode_sum_packet(packet(sequence=0xFFFFFFFF, first=10)))
    check.append(decode_sum_packet(packet(sequence=0, first=10 + 510 * 7, count=1, stopped=True)))
    assert check.skipped_windows == 2
    with pytest.raises(ValueError, match="terminal"):
        check.append(decode_sum_packet(packet(sequence=1)))
    check = ScopeSumContinuity()
    check.append(decode_sum_packet(packet()))
    with pytest.raises(ValueError, match="sequence"):
        check.append(decode_sum_packet(packet(sequence=2)))


def test_mean_weights_windows_and_measured_samples_not_packet_count():
    analysis = ScopeSumAnalysis()
    first = 100
    analysis.append(decode_sum_packet(packet(first=first, total=16 * 32768)))
    analysis.append(
        decode_sum_packet(
            packet(first=first + 508 * 7, sequence=1, count=1, stopped=True, total=16 * 65535)
        )
    )
    result = analysis.snapshot()
    assert result["windows"] == 509
    assert result["samples"] == 509 * 16
    assert result["mean"] == pytest.approx(32767 / 509)
    assert result["coverage_ns"] == 509 * 16 * 2
    assert len(result["points"]) == 509


def test_lossless_recording_roundtrip_and_incomplete_status(tmp_path):
    path = tmp_path / "sums.h5"
    original = decode_sum_packet(packet(count=2, stopped=True, total=123456))
    writer = ScopeSumWriter(path, {"channel": 1})
    writer.append(original)
    writer.close(complete=False, error="injected release fault")
    writer.close(complete=True)  # Idempotent close cannot rewrite completion.
    assert list(read_sum_capture(path)) == [original]
    with h5py.File(path, "r+") as source:
        assert source["timestamps"][0] == (1 << 60) + 7
        assert not source.attrs["complete"]
        assert source.attrs["signal_origin"] == "measurement"
        source["sums"][0] = 123457
    with pytest.raises(ValueError, match="differs"):
        list(read_sum_capture(path))


class Backend:
    def __init__(self, raws, status=0, close_error=False, geometry=None):
        self.raws = iter(raws)
        self.events = []
        self.status = status
        self.close_error = close_error
        self.geometry = geometry or ScopeSumGeometry(16, 124, 3)

    def prepare_dma_capture(self):
        self.events.append("prepare")

    def get_scope_dma_geometry(self):
        return self.geometry

    def read_dma_raw_frame(self):
        self.events.append("read")
        try:
            return next(self.raws)
        except StopIteration:
            raise OSError(errno.ETIMEDOUT, "end") from None

    def request_scope_sum_stop(self):
        self.events.append("stop")

    def stop_scope_sum_from_reader(self):
        self.events.append("stop")

    def scope_sum_status(self):
        self.events.append("status")
        return self.status, 5

    def close_scope_sum_capture(self):
        self.events.append("close")
        if self.close_error:
            raise RuntimeError("release fault")

    def scope_sum_identity(self):
        return {"uri": "fixture", "channel": 0}

    def get_scope_dma_runtime_metadata(self):
        self.events.append("runtime")
        return {"transport": "fixture", "kernel_buffers": 4, "readbuf_batch_frames": 64}


def test_stop_keeps_tail_until_terminal_timeout_then_closes(tmp_path):
    backend = Backend(
        [packet(first=10), packet(sequence=1, first=10 + 508 * 7, count=1, stopped=True)]
    )
    capture = ScopeSumCapture(backend, 0)
    path = tmp_path / "tail.h5"
    result = capture.run(path, max_packets=1)
    assert result["windows"] == 509 and result["complete"]
    assert backend.events[-2:] == ["stop", "close"]
    assert backend.events.index("status") < backend.events.index("close")
    assert len(list(read_sum_capture(path))) == 2
    assert backend.events.index("status") < backend.events.index("runtime")
    assert backend.events.index("runtime") < backend.events.index("close")
    with h5py.File(path, "r") as source:
        assert json.loads(source.attrs["runtime_metadata_json"]) == {
            "transport": "fixture", "kernel_buffers": 4, "readbuf_batch_frames": 64,
        }


@pytest.mark.parametrize("status,close_error", [(2, False), (8, False), (0, True)])
def test_faults_keep_recorded_prefix_incomplete(tmp_path, status, close_error):
    backend = Backend([packet()], status, close_error)
    path = tmp_path / "partial.h5"
    with pytest.raises(RuntimeError):
        ScopeSumCapture(backend, 0).run(path, max_packets=1)
    assert backend.events[-1] == "close"
    with h5py.File(path, "r") as source:
        assert not source.attrs["complete"]
        assert len(source["packets"]) == 1
        assert source.attrs["cleanup_error"]


def test_unsolicited_timeout_is_not_a_successful_drain():
    backend = Backend([])
    with pytest.raises(RuntimeError, match="Timeout|timed|end"):
        ScopeSumCapture(backend, 0).run()
    assert "status" not in backend.events
    assert backend.events[-1] == "close"


def test_cancelled_before_arm_never_requests_a_frame():
    backend = Backend([])
    capture = ScopeSumCapture(backend, 0)
    capture.request_stop()
    result = capture.run()
    assert result["complete"] is False
    assert "read" not in backend.events and backend.events[-1] == "close"


def test_cancel_before_arm_still_reports_cleanup_failure():
    backend = Backend([], close_error=True)
    capture = ScopeSumCapture(backend, 0)
    capture.request_stop()
    with pytest.raises(RuntimeError, match="Cleanup: release fault"):
        capture.run()
    assert "read" not in backend.events


@pytest.mark.parametrize("version,capacity", [(123, 254), (124, 508)])
def test_batch_writer_preserves_wrap_partial_tail_and_exact_columns(tmp_path, version, capacity):
    first = MASK64 - 100
    originals = [
        decode_sum_packet(packet(
            version, first=(first + i * capacity * 7) & MASK64,
            sequence=(0xFFFFFFFE + i) & 0xFFFFFFFF,
            count=3 if i == 2 else capacity, stopped=i == 2, total=123456 + i,
        ))
        for i in range(3)
    ]
    path = tmp_path / "batch.h5"
    writer = ScopeSumWriter(path, {"channel": 0})
    writer.append_many(originals[:2])
    writer.append_many([])
    writer.append_many(originals[2:])
    writer.close(complete=True)
    assert list(read_sum_capture(path)) == originals
    with pytest.raises(RuntimeError, match="closed"):
        writer.append(originals[0])


def test_recorder_keeps_hdf5_off_producer_and_joins_queued_tail(tmp_path, monkeypatch):
    entered, release, closing = threading.Event(), threading.Event(), threading.Event()
    io_threads, batches = [], []
    original = ScopeSumWriter

    class HeldWriter(original):
        def __init__(self, *args, **kwargs):
            io_threads.append(threading.get_ident())
            super().__init__(*args, **kwargs)

        def append_many(self, packets):
            io_threads.append(threading.get_ident())
            batches.append(len(packets))
            entered.set()
            assert release.wait(5)
            super().append_many(packets)

        def close(self, **kwargs):
            io_threads.append(threading.get_ident())
            super().close(**kwargs)

    monkeypatch.setattr(scope_sums, "ScopeSumWriter", HeldWriter)
    path = tmp_path / "async.h5"
    recorder = ScopeSumRecorder(path, {}, queue_packets=8, batch_packets=2)
    packets = [
        decode_sum_packet(packet(first=10 + i * 508 * 7, sequence=i,
                                 count=3 if i == 5 else 508, stopped=i == 5, total=i))
        for i in range(6)
    ]
    closer = None
    errors = []

    def close():
        closing.set()
        try:
            recorder.close(complete=True, missed_windows=7)
        except Exception as exc:
            errors.append(str(exc))

    try:
        for p in packets[:2]:
            recorder.append(p)
        assert entered.wait(2)
        # Producer continues while the HDF5 sink is deliberately blocked.
        for p in packets[2:]:
            recorder.append(p)
        closer = threading.Thread(target=close)
        closer.start()
        assert closing.wait(2) and closer.is_alive()
    finally:
        release.set()
        if closer:
            closer.join(5)
        recorder.close(complete=False)
    assert not errors and not closer.is_alive() and not recorder._thread.is_alive()
    assert len(set(io_threads)) == 1 and io_threads[0] != threading.get_ident()
    assert batches == [2, 2, 2]
    assert list(read_sum_capture(path)) == packets
    with h5py.File(path, "r") as source:
        assert source.attrs["complete"] and source.attrs["final_missed_windows"] == 7
    with pytest.raises(RuntimeError, match="closed"):
        recorder.append(packets[0])


def test_low_rate_recorder_flushes_partial_batch_before_stop(tmp_path, monkeypatch):
    written = threading.Event()

    class NotifyingWriter(ScopeSumWriter):
        def append_many(self, packets):
            super().append_many(packets)
            written.set()

    monkeypatch.setattr(scope_sums, "ScopeSumWriter", NotifyingWriter)
    recorder = ScopeSumRecorder(tmp_path / "low-rate.h5", {}, batch_seconds=0.01)
    try:
        recorder.append(decode_sum_packet(packet()))
        assert written.wait(2)
    finally:
        recorder.close(complete=False)


def test_recording_queue_overflow_stops_capture_keeps_prefix_and_joins(tmp_path, monkeypatch):
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()

    class HeldWriter(ScopeSumWriter):
        def append_many(self, packets):
            entered.set()
            assert release.wait(5)
            super().append_many(packets)

    class SmallRecorder(ScopeSumRecorder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, queue_packets=1, batch_packets=1)

    class ObservedBackend(Backend):
        def read_dma_raw_frame(self):
            if "read" in self.events:
                assert entered.wait(2)
            return super().read_dma_raw_frame()

        def close_scope_sum_capture(self):
            super().close_scope_sum_capture()
            closed.set()

    monkeypatch.setattr(scope_sums, "ScopeSumWriter", HeldWriter)
    monkeypatch.setattr(scope_sums, "ScopeSumRecorder", SmallRecorder)
    raws = [packet(sequence=i, first=10 + i * 508 * 7) for i in range(3)]
    backend = ObservedBackend(raws)
    capture = ScopeSumCapture(backend, 0)
    path, errors = tmp_path / "overflow.h5", []

    def run():
        try:
            capture.run(path)
        except RuntimeError as exc:
            errors.append(str(exc))

    reader = threading.Thread(target=run)
    reader.start()
    try:
        assert closed.wait(2)
        assert reader.is_alive()  # Capture cannot finish while its writer is held.
    finally:
        release.set()
        reader.join(5)
    assert not reader.is_alive() and len(errors) == 1 and "queue is full" in errors[0]
    assert backend.events[-2:] == ["stop", "close"]
    assert [p.raw for p in read_sum_capture(path)] == raws[:2]
    with h5py.File(path, "r") as source:
        assert not source.attrs["complete"]
        assert "queue is full" in source.attrs["cleanup_error"]


def test_async_write_failure_is_reported_and_file_is_incomplete(tmp_path, monkeypatch):
    class FailingWriter(ScopeSumWriter):
        def append_many(self, packets):
            super().append_many(packets)
            raise OSError("injected disk failure")

    monkeypatch.setattr(scope_sums, "ScopeSumWriter", FailingWriter)
    path = tmp_path / "failed.h5"
    recorder = ScopeSumRecorder(path, {}, batch_packets=1)
    original = decode_sum_packet(packet())
    recorder.append(original)
    recorder._thread.join(2)
    assert not recorder._thread.is_alive()
    with pytest.raises(RuntimeError, match="injected disk failure"):
        recorder.append(original)
    with pytest.raises(RuntimeError, match="injected disk failure"):
        recorder.close(complete=True)
    assert list(read_sum_capture(path)) == [original]
    with h5py.File(path, "r") as source:
        assert not source.attrs["complete"]
        assert "injected disk failure" in source.attrs["cleanup_error"]


def test_capture_propagates_async_close_failure_after_dma_cleanup(tmp_path, monkeypatch):
    class FailingCloseWriter(ScopeSumWriter):
        def close(self, **kwargs):
            super().close(**(kwargs | {"complete": False, "error": "injected flush failure"}))
            raise OSError("injected flush failure")

    monkeypatch.setattr(scope_sums, "ScopeSumWriter", FailingCloseWriter)
    backend = Backend([packet()])
    path = tmp_path / "close-failure.h5"
    with pytest.raises(RuntimeError, match="injected flush failure"):
        ScopeSumCapture(backend, 0).run(path, max_packets=1)
    assert backend.events[-2:] == ["stop", "close"]
    with h5py.File(path, "r") as source:
        assert not source.attrs["complete"]


def test_recorder_open_failure_is_joined_and_existing_file_is_preserved(tmp_path):
    path = tmp_path / "existing.h5"
    path.write_bytes(b"original measurement")
    threads = {t.ident for t in threading.enumerate()}
    with pytest.raises(RuntimeError, match="HDF5 recording"):
        ScopeSumRecorder(path, {})
    assert path.read_bytes() == b"original measurement"
    assert {t.ident for t in threading.enumerate()} == threads


def test_capture_replaces_existing_recording_only_when_overwrite_is_explicit(tmp_path):
    path = tmp_path / "existing.h5"
    old = ScopeSumWriter(path, {"channel": 9})
    old.append(decode_sum_packet(packet(sequence=99)))
    old.close(complete=True)
    original = path.read_bytes()
    backend = Backend([packet()])
    with pytest.raises(RuntimeError, match="HDF5 recording"):
        ScopeSumCapture(backend, 0).run(path, max_packets=1)
    assert path.read_bytes() == original
    assert "read" not in backend.events
    assert backend.events[-2:] == ["stop", "close"]

    backend = Backend([packet()])
    result = ScopeSumCapture(backend, 0).run(path, max_packets=1, overwrite=True)
    assert result["complete"]
    assert [p.raw for p in read_sum_capture(path)] == [packet()]
    assert backend.events[-2:] == ["stop", "close"]
    with h5py.File(path, "r") as source:
        assert source.attrs["complete"]
        assert json.loads(source.attrs["metadata_json"])["channel"] == 0


def test_capture_setup_failure_does_not_replace_file_even_with_overwrite(tmp_path):
    class FailingBackend(Backend):
        def prepare_dma_capture(self):
            raise RuntimeError("injected prepare failure")

    path = tmp_path / "existing.h5"
    path.write_bytes(b"original measurement")
    with pytest.raises(RuntimeError, match="injected prepare failure"):
        ScopeSumCapture(FailingBackend([]), 0).run(path, overwrite=True)
    assert path.read_bytes() == b"original measurement"


def test_flush_failure_is_reported_and_completion_is_retracted(tmp_path, monkeypatch):
    class FailingFlushWriter(ScopeSumWriter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            flush = self._file.flush
            self.calls = 0

            def failing_flush():
                self.calls += 1
                # Fail the completion-marker flush after the data flush succeeded.
                if self.calls == 2:
                    raise OSError("injected completion flush failure")
                flush()

            self._file.flush = failing_flush

    monkeypatch.setattr(scope_sums, "ScopeSumWriter", FailingFlushWriter)
    backend = Backend([packet()])
    path = tmp_path / "flush-failure.h5"
    with pytest.raises(RuntimeError, match="injected completion flush failure"):
        ScopeSumCapture(backend, 0).run(path, max_packets=1)
    assert backend.events[-2:] == ["stop", "close"]
    assert len(list(read_sum_capture(path))) == 1
    with h5py.File(path, "r") as source:
        assert not source.attrs["complete"]
        assert "injected completion flush failure" in source.attrs["cleanup_error"]


def test_full_configuration_roundtrips_through_async_capture_before_first_read(tmp_path):
    configuration = "format_version: 5\nhardware:\n  channels:\n    '0': {scope: {edge_mode: 5}}\n"
    backend = Backend([packet()])
    capture = ScopeSumCapture(backend, 0, configuration_yaml=configuration)
    path = tmp_path / "full-config.h5"
    assert capture.run(path, max_packets=1)["complete"]
    with h5py.File(path, "r") as source:
        assert source["configuration_yaml"][()].decode("utf-8") == configuration
        metadata = json.loads(source.attrs["metadata_json"])
        assert metadata["configuration_snapshot"] == "before acquisition"
        assert "configuration_yaml" not in metadata
    assert list(read_sum_capture(path)) == [decode_sum_packet(packet())]


def test_vectorised_analysis_matches_per_window_reference_across_wrap():
    # The original ScopeSumAnalysis.append looped over (timestamp, sum)
    # records; recompute that model and compare exactly, across a u64 wrap.
    packets = [
        decode_sum_packet(packet(first=(MASK64 - 508 * 7 + 3 + i * 508 * 7) & MASK64,
                                 sequence=i, total=16 * (32768 + 13 * i)))
        for i in range(20)  # 10160 points: the display ring wraps
    ]
    analysis = ScopeSumAnalysis()
    for item in packets:
        analysis.append(item)

    points, last, elapsed, signed = [], None, 0, 0
    for item in packets:
        for timestamp, total in item.records:
            if last is not None:
                elapsed += (timestamp - last) & MASK64
            last = timestamp
            points.append((elapsed * 8e-9, total / 16 - 32768.0))
            signed += total - 16 * 32768
    snapshot = analysis.snapshot()
    assert snapshot["points"].tolist() == [list(point) for point in points[-8192:]]
    assert snapshot["signed_sum"] == signed
    assert snapshot["windows"] == 20 * 508 and snapshot["skipped"] == 0
    assert packets[1].records[0][0] < packets[0].records[0][0]  # the wrap happened


def _stream(count, first=10, start_sequence=0):
    return [
        packet(first=(first + i * 508 * 7) & MASK64, sequence=(start_sequence + i) & 0xFFFFFFFF,
               total=16 * (32768 + i), missed=i // 3, stopped=i == count - 1)
        for i in range(count)
    ]


def test_batch_analysis_equals_per_packet_analysis_and_keeps_error_prefix():
    packets = [decode_sum_packet(raw) for raw in _stream(30)]
    reference, batched = ScopeSumAnalysis(), ScopeSumAnalysis()
    for item in packets:
        reference.append(item)
    batched.append_many(packets[:7])
    batched.append_many(packets[7:])
    left, right = batched.snapshot(), reference.snapshot()
    # 30 x 508 points: both display rings have wrapped, at different offsets.
    assert left.pop("points").tolist() == right.pop("points").tolist()
    assert left == right

    gap = [decode_sum_packet(raw) for raw in _stream(5)]
    broken = gap[:3] + [gap[4]]  # sequence discontinuity at the fourth packet
    analysis = ScopeSumAnalysis()
    with pytest.raises(ValueError, match="sequence discontinuity"):
        analysis.append_many(broken)
    assert analysis.packet_count == 3
    assert analysis.window_count == 3 * 508


def _one_by_one(raws, geometry):
    packets = []
    for raw in raws:
        try:
            packets.append(decode_sum_packet(raw, geometry))
        except ValueError as exc:
            return packets, exc
    return packets, None


def _assert_batch_decodes_like_one_by_one(raws, geometry):
    expected, expected_error = _one_by_one(raws, geometry)
    packets, error = decode_sum_packets(raws, geometry)
    assert packets == expected
    assert repr(error) == repr(expected_error)
    for item in packets:
        assert not item.timestamps.flags.writeable and not item.sums.flags.writeable


def _valid_batch(version, count=5, first=(1 << 60) + 7, total=16 * 30000):
    capacity = _CAPACITIES[version]
    return [
        packet(version, first=(first + i * capacity * 7) & MASK64, sequence=i, total=total)
        for i in range(count)
    ]


def _faulty(version, fault):
    capacity = _CAPACITIES[version]
    raw = bytearray(_valid_batch(version)[2])
    words = (32 + _RECORD_BYTES[version] * 5, 32 + _RECORD_BYTES[version] * 4)
    if fault == "length":
        return bytes(raw[:-1])
    if fault == "magic":
        raw[8] ^= 1
    elif fault == "other ABI":
        struct.pack_into("<Q", raw, 8, _MAGICS[123 if version == 124 else 124])
    elif fault == "window":
        struct.pack_into("<I", raw, 16, 20)
    elif fault == "invalid window":
        struct.pack_into("<I", raw, 16, 18)
    elif fault == "gap":
        struct.pack_into("<H", raw, 20, 4)
    elif fault == "count 0":
        struct.pack_into("<H", raw, 22, 0)
        raw[31] |= 0x80
    elif fault == "count over capacity":
        struct.pack_into("<H", raw, 22, capacity + 1)
        raw[31] |= 0x80
    elif fault == "partial without STOP":
        struct.pack_into("<H", raw, 22, 3)
    elif fault == "partial with STOP":  # valid
        return packet(version, first=(1 << 60) + 7 + 2 * capacity * 7, sequence=2,
                      count=3, stopped=True, total=16 * 30000)
    elif fault == "padding":
        raw = bytearray(packet(version, count=3, stopped=True, total=16 * 30000))
        raw[-1] = 1
    elif fault == "sum over full scale":
        struct.pack_into(_SUM_FORMATS[version], raw, words[0] + (8 if version == 123 else 0),
                         16 * 65535 + 1)
    elif fault == "sum at full scale":  # valid
        struct.pack_into(_SUM_FORMATS[version], raw, words[0] + (8 if version == 123 else 0),
                         16 * 65535)
    elif version == 125 and fault == "odd tail upper half":
        raw = bytearray(packet(version, first=(1 << 60) + 7 + 2 * capacity * 7, sequence=2,
                               count=3, stopped=True, total=16 * 30000))
        struct.pack_into("<I", raw, 32 + 4 * 3, 16 * 30000 + 1)
    elif version == 123 and fault == "header timestamp":
        struct.pack_into("<Q", raw, 0, struct.unpack_from("<Q", raw, 0)[0] + 7)
    elif version == 123 and fault == "zero step":
        struct.pack_into("<Q", raw, words[0], struct.unpack_from("<Q", raw, words[1])[0])
    elif version == 123 and fault == "off-grid step":
        struct.pack_into("<Q", raw, words[0], struct.unpack_from("<Q", raw, words[0])[0] + 1)
    elif version == 123 and fault == "backward step":
        struct.pack_into("<Q", raw, words[0], struct.unpack_from("<Q", raw, words[1])[0] - 7)
    else:
        raise AssertionError(f"unhandled fault {fault} for IP{version}")
    return bytes(raw)


_FAULTS = [
    "length", "magic", "other ABI", "window", "invalid window", "gap", "count 0",
    "count over capacity", "partial without STOP", "partial with STOP", "padding",
    "sum over full scale", "sum at full scale",
]
_LAYOUT_FAULTS = {
    123: ["header timestamp", "zero step", "off-grid step", "backward step"],
    124: [],
    125: ["odd tail upper half"],
}


@pytest.mark.parametrize(
    "version,fault",
    [(version, fault) for version, extra in _LAYOUT_FAULTS.items() for fault in _FAULTS + extra],
)
def test_batch_decoder_reports_the_first_bad_packet_like_one_by_one(version, fault):
    raws = _valid_batch(version)
    raws[2] = _faulty(version, fault)
    raws[4] = raws[4][:8] + bytes(8) + raws[4][16:]  # a later bad packet is not reported
    _assert_batch_decodes_like_one_by_one(raws, ScopeSumGeometry(16, version, 3))


@pytest.mark.parametrize("version", [123, 124, 125])
def test_batch_decoder_matches_one_by_one_on_random_corruption(version):
    rng = random.Random(version)
    geometry = ScopeSumGeometry(16, version, 3)
    for _ in range(400):
        raws = [bytearray(raw) for raw in _valid_batch(
            version, count=4, first=rng.choice([10, MASK64 - 600]),
            total=16 * rng.choice([0, 30000, 65535]),
        )]
        for _ in range(rng.randint(1, 3)):
            item = rng.choice(raws)
            offset = rng.randrange(32) if rng.random() < 0.5 else rng.randrange(4096)
            item[offset] ^= rng.randrange(1, 256)
        _assert_batch_decodes_like_one_by_one([bytes(raw) for raw in raws], geometry)


@pytest.mark.parametrize("version", [123, 124, 125])
def test_valid_batches_never_fall_back_to_the_packet_decoder(version, monkeypatch):
    calls = []
    monkeypatch.setattr(scope_sums, "decode_sum_packet", lambda *args: calls.append(args))
    capacity = _CAPACITIES[version]
    raws = _valid_batch(version, count=3, first=MASK64 - 100)  # wraps in packet 0
    raws.append(packet(version, first=(MASK64 - 100 + 3 * capacity * 7) & MASK64,
                       sequence=3, count=2, stopped=True, total=16 * 65535))
    packets, error = decode_sum_packets(raws, ScopeSumGeometry(16, version, 3))
    assert error is None and not calls
    assert [item.raw for item in packets] == raws
    assert packets[0].timestamps[-1] < packets[0].timestamps[0]  # the wrap happened
    assert [item.timestamps.size for item in packets] == [capacity] * 3 + [2]
    assert packets[-1].stop_flush and packets[-1].sequence == 3


class _BatchLog(ScopeSumAnalysis):
    def __init__(self):
        super().__init__()
        self.batches = []

    def append_many(self, packets):
        self.batches.append(len(packets))
        super().append_many(packets)


@pytest.mark.parametrize("suffix", [".h5", ".bin"])
def test_capture_processes_the_first_packet_alone_then_readbuf_sized_batches(tmp_path, suffix):
    raws = _stream(150)
    backend = Backend(raws)
    capture = ScopeSumCapture(backend, 0)
    capture.analysis = _BatchLog()
    ready = []
    path = tmp_path / f"batched{suffix}"
    result = capture.run(path, ready=lambda: ready.append(capture.analysis.packet_count),
                         max_packets=150)
    assert result["complete"] and ready == [1]
    assert capture.analysis.batches == [1, 64, 64, 21]
    reference = ScopeSumAnalysis()
    for raw in raws:
        reference.append(decode_sum_packet(raw))
    left, right = capture.analysis.snapshot(), reference.snapshot()
    assert left.pop("points").tolist() == right.pop("points").tolist()
    assert left == right
    assert [item.raw for item in read_sum_capture(path)] == raws


def test_partial_batch_is_processed_once_its_first_packet_is_20_ms_old(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(scope_sums, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class ClockBackend(Backend):
        def read_dma_raw_frame(self):
            clock[0] += 0.007  # one packet every 7 ms
            return super().read_dma_raw_frame()

    capture = ScopeSumCapture(ClockBackend(_stream(12)), 0)
    capture.analysis = _BatchLog()
    assert capture.run(max_packets=12)["complete"]
    assert capture.analysis.batches == [1, 4, 4, 3]


@pytest.mark.parametrize("fault", ["sum", "sequence", "read"])
def test_error_inside_a_batch_keeps_the_prefix_and_reports_the_first_fault(tmp_path, fault):
    raws = _stream(10)
    kept, message = raws[:5], "Sum exceeds"
    if fault == "sum":
        bad = bytearray(raws[5])
        struct.pack_into("<Q", bad, 40, 16 * 65535 + 1)
        raws[5] = bytes(bad)
        raws[7] = raws[7][:8] + bytes(8) + raws[7][16:]  # later, not reported
    elif fault == "sequence":
        del raws[5]
        message = "sequence discontinuity"
    else:
        kept, message = raws, "injected EIO"

    class FaultingBackend(Backend):
        def read_dma_raw_frame(self):
            try:
                return super().read_dma_raw_frame()
            except OSError:
                raise OSError(errno.EIO, "injected EIO") from None

    # Without the read fault, the fixture's end of data is a timeout without
    # STOP, which also fails; the earlier packet fault is reported instead.
    backend = (FaultingBackend if fault == "read" else Backend)(raws)
    capture = ScopeSumCapture(backend, 0)
    path = tmp_path / "fault.bin"
    with pytest.raises(RuntimeError, match=message):
        capture.run(path)
    assert capture.analysis.packet_count == len(kept)
    assert [item.raw for item in read_sum_capture(path)] == kept
    assert backend.events[-2:] == ["stop", "close"] and "status" not in backend.events
