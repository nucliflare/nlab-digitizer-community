from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QLabel, QMainWindow
from pytestqt.qtbot import QtBot

from nlab.app import MainAppWindow
from nlab.hardware.digitizer.dma import (
    McaEventBuffer,
    ScopeDmaFrame,
    ScopeDmaGeometry,
    ScopeFrameBuffer,
)
from nlab.hardware.digitizer.iio_listmode import IIO_LM_EVENT_DTYPE
from nlab.session.recorder import SessionRecorder
from nlab.session.replay import (
    CoincidenceReplaySource,
    RecordedCoincidenceRun,
    SessionReplay,
)
from nlab.ui.ui_main_window import Ui_MainWindow
from nlab.workers.current_monitor_worker import CurrentSample, CurrentSampleBatch
from nlab.workers.mca_worker import MCAReadback


def _events() -> np.ndarray:
    events = np.zeros(5, dtype=IIO_LM_EVENT_DTYPE)
    # The first event is valid despite timestamp zero.  The last record is
    # intentionally all-zero DMA padding and must not enter the spectrum.
    events[0]["marker"] = 1
    events[0]["trapezoid_energy"] = 40
    events[1]["timestamp"] = 1
    events[1]["trapezoid_energy"] = 40
    events[2]["timestamp"] = 2
    events[2]["trapezoid_energy"] = 44
    events[3]["timestamp"] = 3
    events[3]["trapezoid_energy"] = 65535
    return events


def test_session_actions_are_available_from_file_menu(qtbot: QtBot) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    ui = Ui_MainWindow()
    ui.setupUi(window)

    actions = ui.menuFile.actions()
    assert ui.actionStartSessionRecording in actions
    assert ui.actionStopSessionRecording in actions
    assert ui.actionReplaySession in actions
    assert ui.actionExitReplay in actions
    assert ui.actionStartSessionRecording.isEnabled()
    assert not ui.actionStopSessionRecording.isEnabled()
    assert not ui.actionExitReplay.isEnabled()


def test_replay_indicator_is_persistent_and_warns_that_hardware_is_live(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    class IndicatorWindow(MainAppWindow):
        def __init__(self) -> None:
            QMainWindow.__init__(self)
            self._base_window_title = "Nuclear Lab Digitizer - test"
            actions = {}
            for name in (
                "actionExitReplay",
                "actionStartSessionRecording",
                "actionReconnectDevice",
                "actionRefreshModbus",
                "actionLoadSettings",
                "actionGeneralSettings",
            ):
                action = QAction(self)
                action.setObjectName(name)
                actions[name] = action
            self.ui = SimpleNamespace(**actions)
            self._replay_indicator = QLabel(self)

    window = IndicatorWindow()
    qtbot.addWidget(window)
    replay = SimpleNamespace(
        capture_complete=True,
        integrity="verified",
        manifest={"session_id": "session-123"},
    )
    path = tmp_path / "measurement.nlab-session"

    window._set_replay_indicator(replay, path)  # type: ignore[arg-type]

    assert window.ui.actionExitReplay.isEnabled()
    assert not window.ui.actionLoadSettings.isEnabled()
    assert not window.ui.actionReconnectDevice.isEnabled()
    assert not window.ui.actionStartSessionRecording.isEnabled()
    assert not window._replay_indicator.isHidden()
    assert "REPLAY" in window._replay_indicator.text()
    assert "Recorded Scope, Current, MCA, PSU, global, and external-module" in (
        window._replay_indicator.toolTip()
    )
    assert "all hardware-setting controls are locked" in (
        window._replay_indicator.toolTip()
    )
    assert window.windowTitle().endswith("[REPLAY]")

    window._set_replay_indicator(None, None)

    assert not window.ui.actionExitReplay.isEnabled()
    assert window.ui.actionLoadSettings.isEnabled()
    assert window.ui.actionReconnectDevice.isEnabled()
    assert window.ui.actionStartSessionRecording.isEnabled()
    assert window._replay_indicator.isHidden()
    assert window.windowTitle() == window._base_window_title


def test_session_records_streams_and_replays_mca_deterministically(tmp_path: Path) -> None:
    mca_publisher = McaEventBuffer()
    scope_publisher = ScopeFrameBuffer()
    scope_dma_only_publisher = ScopeFrameBuffer()
    path = tmp_path / "measurement.nlab-session"
    recorder = SessionRecorder(
        path,
        {"format_version": 4, "connection": {"backend": "iio"}},
        mca_event_buffers={0: mca_publisher},
        scope_frame_buffers={0: scope_publisher, 1: scope_dma_only_publisher},
        application_version="test",
    )
    recording_manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert recording_manifest["capture_complete"] is False
    assert recording_manifest["integrity"] == "recording"

    recorder.record_timeline("coincidence_started", "coincidence", {"session_id": "test"})
    mca_publisher.append(_events())
    recorder.record_timeline("coincidence_finished", "coincidence", {"session_id": "test"})
    recorder.record_mca_readback(
        0,
        MCAReadback(
            histogram=np.arange(8, dtype=np.uint32),
            debug1=np.array([-2, 3], dtype=np.int16),
            debug2=np.array([4], dtype=np.int16),
            count_rate=12,
            events_lost=None,
        ),
    )
    geometry = ScopeDmaGeometry.legacy(8)
    scope_publisher.append(
        ScopeDmaFrame(
            timestamp=123,
            received_ns=time.monotonic_ns(),
            samples=np.array([1, -2, 3, -4], dtype=np.int16),
            geometry=geometry,
        )
    )
    scope_dma_only_publisher.append(
        ScopeDmaFrame(
            timestamp=124,
            received_ns=time.monotonic_ns(),
            samples=np.array([7, -8, 9, -10], dtype=np.int16),
            geometry=geometry,
        )
    )
    recorder.record_scope_viewer(0, np.array([5, 6], dtype=np.int16), sample_period_ns=8)
    recorder.record_current_samples(
        0,
        CurrentSampleBatch(
            samples=(
                CurrentSample(
                    sequence=7,
                    timestamp_ns=99,
                    raw_code=12.5,
                    read_latency_ns=1000,
                    hardware_timestamp=42,
                ),
            ),
            dropped_samples=0,
            error=None,
        ),
    )
    recorder.record_command("mca.ch0", "start", {"mode": "list"})
    recorder.record_telemetry(
        "psu.ch0",
        {"readback": {"timestamp": 1.0, "hv_voltage": 42.5}},
    )
    recorder.record_telemetry(
        "external.sipm:3",
        {"worker_timestamp": 2.0, "values": {"cpu_temp": 31.5}},
    )
    recorder.stop(final_configuration={"format_version": 4})

    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["capture_complete"] is True
    assert manifest["integrity"] == "verified"
    assert manifest["stream_counts"]["mca_ch0_list_mode_events"] == 5
    assert set(manifest["sha256"]) == {
        "configuration.yaml",
        "streams.h5",
        "timeline.jsonl",
    }
    assert manifest["mutable_files"] == ["annotations.yaml"]

    replay = SessionReplay(path)
    assert replay.annotations()["label_status"] == "unlabeled"
    first = replay.mca_event_spectrum(0)
    second = replay.mca_event_spectrum(0)
    assert np.array_equal(first, second)
    assert first.dtype == np.uint64
    assert first[10] == 2
    assert first[11] == 1
    assert first[16383] == 1
    assert int(first.sum()) == 4
    assert np.array_equal(replay.mca_checkpoint(0), np.arange(8, dtype=np.uint32))
    replay_batches = replay.mca_event_batches()
    assert len(replay_batches) == 1
    assert replay_batches[0].channel == 0
    np.testing.assert_array_equal(replay_batches[0].events, _events())
    replay_readbacks = replay.mca_readbacks()
    assert len(replay_readbacks) == 1
    np.testing.assert_array_equal(
        replay_readbacks[0].readback.histogram,
        np.arange(8, dtype=np.uint32),
    )
    assert replay.replay_mca_spectra()[0].metadata["replay_source"] == "list_mode_events"
    scope_frames = replay.scope_frames()
    assert len(scope_frames) == 2
    scope_by_channel = {frame.channel: frame for frame in scope_frames}
    assert scope_by_channel[0].source == "viewer"
    assert scope_by_channel[0].sample_period_ns == 8
    np.testing.assert_array_equal(scope_by_channel[0].samples, [5, 6])
    assert scope_by_channel[1].source == "dma"
    assert scope_by_channel[1].sample_period_ns == 2
    np.testing.assert_array_equal(scope_by_channel[1].samples, [7, -8, 9, -10])

    with h5py.File(path / "streams.h5", "r") as h5:
        assert int(h5["capture_complete"][()]) == 1
        assert len(h5["scope/ch0/dma/frames"]) == 1
        assert len(h5["scope/ch0/viewer/frames"]) == 1
        assert len(h5["scope/ch1/dma/frames"]) == 1
        assert len(h5["current/ch0/samples"]) == 1
        assert h5["mca/ch0/list_mode/events"].attrs["committed_records"] == 5
        assert h5["mca/ch0/list_mode/batches"].attrs["committed_records"] == 1

    timeline = list(replay.timeline())
    assert [record["sequence"] for record in timeline] == list(range(len(timeline)))
    assert any(record["kind"] == "command" for record in timeline)
    assert any(record["kind"] == "configuration_snapshot" for record in timeline)
    assert replay.configuration_snapshot() == {"format_version": 4}
    telemetry = replay.telemetry_events()
    assert [event.source for event in telemetry] == ["psu.ch0", "external.sipm:3"]
    assert telemetry[0].payload["readback"]["hv_voltage"] == 42.5
    current = list(replay.iter_current_samples())
    assert len(current) == 1
    assert current[0].channel == 0
    assert current[0].sample.sequence == 7
    assert current[0].sample.raw_code == 12.5
    assert current[0].sample.hardware_timestamp == 42
    assert replay.current_summary().counts == {0: 1}
    assert set(replay.recorded_channels()) == {0, 1}
    assert [
        (item.channel, item.sequence, item.source)
        for item in replay.iter_scope_frames()
    ] == [(item.channel, item.sequence, item.source) for item in scope_frames]
    assert [
        (item.channel, item.sequence) for item in replay.iter_mca_event_batches()
    ] == [(item.channel, item.sequence) for item in replay_batches]
    assert [item.sequence for item in replay.iter_mca_readbacks()] == [0]
    assert [event.source for event in replay.iter_telemetry_events()] == [
        "psu.ch0",
        "external.sipm:3",
    ]
    assert replay.has_explicit_mca_batch_timing()
    coincidence_intervals = replay.coincidence_intervals()
    assert len(coincidence_intervals) == 1
    assert coincidence_intervals[0][1] is not None


def test_session_groups_dma_writes_without_merging_replay_entries(tmp_path, monkeypatch):
    # Supply a fixed burst in one drain, independent of writer scheduling.
    frames = [
        ScopeDmaFrame(i, 1000 + i, np.full(n, i), ScopeDmaGeometry.legacy(4 + n))
        for i, n in enumerate([4, 8] * 65)
    ]
    events = _events()
    scope_drains = iter([frames])
    monkeypatch.setattr("nlab.session.recorder._MCA_WRITE_BYTES", events.nbytes)
    mca_drains = iter([[(300, events[:2]), (701, events[2:]), (800, events[:1])]])
    monkeypatch.setattr(ScopeFrameBuffer, "drain", lambda self: (next(scope_drains, []), 0))
    monkeypatch.setattr(McaEventBuffer, "drain_timed", lambda self: (next(mca_drains, []), 0))
    writes = {}
    resize = h5py.Dataset.resize

    def track_resize(dataset, *args, **kwargs):
        writes.setdefault(dataset.name, []).append(dataset)
        return resize(dataset, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "resize", track_resize)
    path = tmp_path / "burst"
    SessionRecorder(
        path, {},
        scope_frame_buffers={0: ScopeFrameBuffer()},
        mca_event_buffers={1: McaEventBuffer()},
    ).stop()
    with h5py.File(path / "streams.h5") as h5:
        scope = h5["scope/ch0/dma"]
        rows = scope["frames"][:]
        np.testing.assert_array_equal(rows["sequence"], np.arange(len(frames)))
        np.testing.assert_array_equal(rows["host_monotonic_ns"], rows["sequence"] + 1000)
        np.testing.assert_array_equal(rows["device_timestamp"], rows["sequence"])
        np.testing.assert_array_equal(rows["sample_count"], [4, 8] * 65)
        np.testing.assert_array_equal(rows["frame_samples"], [8, 12] * 65)
        offsets = np.cumsum([0, *rows["sample_count"][:-1]])
        np.testing.assert_array_equal(rows["sample_offset"], offsets)
        expected = np.concatenate([f.samples for f in frames])
        np.testing.assert_array_equal(scope["samples"][:], expected)
        mca = h5["mca/ch1/list_mode"]
        np.testing.assert_array_equal(mca["events"][:], np.concatenate([events, events[:1]]))
        batches = mca["batches"][:]
        np.testing.assert_array_equal(batches["sequence"], [0, 1, 2])
        np.testing.assert_array_equal(batches["host_monotonic_ns"], [300, 701, 800])
        np.testing.assert_array_equal(batches["event_offset"], [0, 2, 5])
        np.testing.assert_array_equal(batches["event_count"], [2, 3, 1])
        for dataset in (scope["frames"], mca["events"], mca["batches"]):
            assert dataset.attrs["committed_records"] == len(dataset)
        assert 0 < len(writes[scope["samples"].name]) < len(frames)
        assert len(writes[mca["events"].name]) == 2
        for handles in writes.values():
            assert all(handle is handles[0] for handle in handles)


def test_session_reports_dropped_dma_counts_by_channel(tmp_path):
    mca, scope = McaEventBuffer(), ScopeFrameBuffer()
    path = tmp_path / "overrun"
    rec = SessionRecorder(path, {}, mca_event_buffers={1: mca}, scope_frame_buffers={0: scope})
    mca.add_dropped(1024)
    scope.add_dropped(7)
    rec.stop()

    doc = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert doc["integrity"] == "invalid"
    assert doc["stream_counts"]["mca_ch1_subscriber_dropped_records"] == 1024
    assert doc["stream_counts"]["scope_ch0_subscriber_dropped_frames"] == 7


def test_session_keeps_each_producer_declaration_separate_from_decoder(tmp_path):
    publishers = {0: McaEventBuffer(), 2: McaEventBuffer()}
    schema = "vdpp-zc-calc-q2.14-v1"
    identities = {
        "0": {"record_schema": "unknown", "record_schema_source": "unknown",
              "qualified_record_schema": schema, "decoder_selection": "unverified"},
        "2": {"record_schema": schema, "record_schema_source": "deployment",
              "qualified_record_schema": schema},
    }
    path = tmp_path / "session"
    recorder = SessionRecorder(path, {"mca_producers": identities}, mca_event_buffers=publishers)
    for publisher in publishers.values():
        publisher.append(_events())
    recorder.stop()
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["replay"]["mca_producers"] == identities
    with h5py.File(path / "streams.h5") as h5:
        for ch, expected in identities.items():
            attrs = h5[f"mca/ch{ch}/list_mode"].attrs
            assert attrs["record_schema"] == expected["record_schema"]
            assert attrs["record_schema_source"] == expected["record_schema_source"]
            assert attrs["client_record_schema"] == schema


def test_existing_session_directory_is_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "existing.nlab-session"
    path.mkdir()
    sentinel = path / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        SessionRecorder(path, {})

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_replay_rejects_tampered_finalized_member(tmp_path: Path) -> None:
    path = tmp_path / "tampered.nlab-session"
    recorder = SessionRecorder(path, {})
    recorder.stop()
    with (path / "timeline.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{}\n")

    with pytest.raises(ValueError, match="integrity check failed"):
        SessionReplay(path)


@pytest.mark.parametrize("change", ["empty", "partial", "redirect"])
def test_incomplete_hash_manifest_is_rejected(tmp_path, change):
    path = tmp_path / "session.nlab-session"
    SessionRecorder(path, {}).stop()
    manifest = path / "manifest.json"
    doc = json.loads(manifest.read_text())
    if change == "empty":
        doc["sha256"] = {}
    elif change == "partial":
        del doc["sha256"]["timeline.jsonl"]
    else:
        doc["files"]["timeline"] = "configuration.yaml"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        SessionReplay(path)


def test_gui_stop_detaches_subscribers_without_waiting_for_hashes(tmp_path, monkeypatch, qtbot):
    import threading
    from unittest.mock import Mock

    from nlab.session import recorder
    from tests._controller_harness import _bare_controller

    hashing, release = threading.Event(), threading.Event()
    hash_file = recorder._sha256

    def blocked_hash(path):
        hashing.set()
        if not release.wait(10):
            raise AssertionError("session stop waited for hashing on the GUI thread")
        return hash_file(path)

    monkeypatch.setattr(recorder, "_sha256", blocked_hash)
    window = _bare_controller()
    window.configuration_document = Mock(return_value={})
    mca = Mock()
    window._mca_controllers = [mca]
    path = tmp_path / "async.nlab-session"
    rec = SessionRecorder(path, {})
    window._session_recorder = rec
    app = Mock(
        _controller=window, _closing=False, _offline=False,
        _connection_busy=False, _modbus_refresh_running=False,
    )
    app._on_stop_session_recording = lambda: MainAppWindow._on_stop_session_recording(app)
    try:
        app._on_stop_session_recording()
        # Synchronize only with the writer here. Pumping the global Qt queue
        # can run unrelated deferred widget destruction before this assertion.
        assert hashing.wait(5)
        assert not rec.finished
        assert not rec.is_recording
        assert window.session_finalizing
        mca.set_session_capture_enabled.assert_called_once_with(False)
        app.ui.actionStopSessionRecording.setEnabled.assert_called_with(False)
        app.ui.actionStartSessionRecording.setEnabled.assert_called_with(False)
        with pytest.raises(RuntimeError, match="already active"):
            window.start_session_recording(tmp_path / "second")
    finally:
        release.set()
        rec._thread.join(5)
    assert rec.finished
    qtbot.waitUntil(lambda: not window.session_finalizing)
    app.ui.actionStartSessionRecording.setEnabled.assert_called_with(True)
    assert SessionReplay(path).integrity == "verified"


def test_recorder_timeout_remains_invalid_after_late_hash(tmp_path, monkeypatch):
    import threading

    from nlab.session import recorder

    release = threading.Event()
    hash_file = recorder._sha256
    monkeypatch.setattr(recorder, "_sha256", lambda p: (release.wait(5), hash_file(p))[1])
    path = tmp_path / "slow.nlab-session"
    rec = SessionRecorder(path, {})
    try:
        with pytest.raises(TimeoutError):
            rec.stop(timeout=0.25)
    finally:
        release.set()
        rec._thread.join(5)
    doc = json.loads((path / "manifest.json").read_text())
    assert doc["integrity"] == "invalid"
    assert "writer_stop_timeout" in doc["integrity_reasons"]


def test_mutable_annotations_do_not_invalidate_capture_hashes(tmp_path: Path) -> None:
    path = tmp_path / "annotations.nlab-session"
    recorder = SessionRecorder(path, {})
    recorder.stop()
    (path / "annotations.yaml").write_text(
        "format: nlab-session-annotations\n"
        "format_version: 1\n"
        "label_status: verified\n"
        "isotopes:\n"
        "  - nuclide: Cs-137\n",
        encoding="utf-8",
    )

    replay = SessionReplay(path)

    assert replay.annotations()["isotopes"] == [{"nuclide": "Cs-137"}]


def test_replay_rejects_unknown_session_schema(tmp_path: Path) -> None:
    path = tmp_path / "future.nlab-session"
    recorder = SessionRecorder(path, {})
    recorder.stop()
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported session format_version"):
        SessionReplay(path, verify_hashes=False)


@pytest.mark.parametrize(
    ("window", "gate"),
    [({"show_roi": False}, None), ({"show_roi": True}, (100, 200)), ({}, (100, 200))],
)
def test_replay_respects_mca_roi_visibility_and_native_energy_bins(tmp_path, window, gate):
    path = tmp_path / "coincidence"
    config = {
        "application": {
            "main_window": window,
            "coincidence": {"use_roi": [True, False]},
            "channels": {"0": {"mca": {"roi": [100, 200]}}},
        },
        "hardware": {"channels": {
            "0": {"mca": {"parameters": {"energy_bin": 7}}},
            "1": {"mca": {"acquisition": {"energy_bin": 3}}},
        }},
    }
    SessionRecorder(path, config).stop()
    settings, _ = SessionReplay(path).coincidence_settings((0, 1))
    assert (settings.roi_ch0, settings.roi_ch1) == (gate, None)
    assert (settings.energy_bin_ch0, settings.energy_bin_ch1) == (7, 3)
    assert not settings.filter_zero_zc_offset
    assert settings.fit_y0


def test_replay_restores_recorded_zero_offset_filter(tmp_path: Path) -> None:
    path = tmp_path / "filtered.nlab-session"
    display = {"timing_mode": "cfd", "filter_zero_zc_offset": True, "fit_y0": False}
    SessionRecorder(path, {"application": {"coincidence": display}}).stop()
    settings, _ = SessionReplay(path).coincidence_settings((0, 1))
    assert settings.fine_timing and settings.filter_zero_zc_offset
    assert not settings.fit_y0


def test_replay_reports_each_recorded_coincidence_run_and_its_outcome(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runs.nlab-session"
    recorder = SessionRecorder(path, {}, application_version="test")
    recorder.record_timeline(
        "coincidence_observation",
        "coincidence",
        {"state": "already_active", "coverage": "partial"},
    )
    recorder.record_timeline(
        "coincidence_finished",
        "coincidence",
        {"session_id": "first", "status": "complete", "error": None},
    )
    recorder.record_timeline("coincidence_started", "coincidence", {"session_id": "second"})
    recorder.record_timeline(
        "coincidence_finished",
        "coincidence",
        {"session_id": "second", "status": "failed", "error": "CH0 continuity gap"},
    )
    recorder.record_timeline("coincidence_started", "coincidence", {"session_id": "third"})
    recorder.stop()
    replay = SessionReplay(path)

    runs = replay.coincidence_runs()
    source = replay.coincidence_source((2, 3))

    # One run per replayed interval, in timeline order.
    assert len(runs) == len(replay.coincidence_intervals()) == 3
    assert runs == [
        RecordedCoincidenceRun("first", "complete", None, "partial"),
        RecordedCoincidenceRun("second", "failed", "CH0 continuity gap", "full"),
        RecordedCoincidenceRun("third", "incomplete", None, "full"),
    ]
    assert source.path == path
    assert source.session_id == replay.manifest["session_id"]
    assert source.channels == (2, 3)
    assert source.status == "failed"
    assert source.error == "CH0 continuity gap"
    metadata = source.metadata()
    assert metadata["integrity"] == "verified"
    assert metadata["coincidence_runs"] == [
        {"session_id": "first", "status": "complete", "error": None, "coverage": "partial"},
        {
            "session_id": "second",
            "status": "failed",
            "error": "CH0 continuity gap",
            "coverage": "full",
        },
        {"session_id": "third", "status": "incomplete", "error": None, "coverage": "full"},
    ]


_COMPLETE_RUN = RecordedCoincidenceRun("run", "complete", None, "full")


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({}, "complete"),
        ({"runs": ()}, "unknown"),
        ({"capture_complete": False}, "incomplete"),
        ({"integrity": "invalid"}, "incomplete"),
        ({"runs": (RecordedCoincidenceRun("run", "complete", None, "partial"),)}, "incomplete"),
        ({"runs": (RecordedCoincidenceRun("run", "incomplete", None, "full"),)}, "incomplete"),
        ({"runs": (RecordedCoincidenceRun("run", "unknown", None, "full"),)}, "unknown"),
        (
            {
                "capture_complete": False,
                "runs": (_COMPLETE_RUN, RecordedCoincidenceRun("b", "failed", "gap", "full")),
            },
            "failed",
        ),
    ],
)
def test_replayed_coincidence_status_is_never_better_than_the_recording(
    changes: dict[str, object], status: str,
) -> None:
    source = CoincidenceReplaySource(
        path=Path("session.nlab-session"),
        session_id="bundle",
        started_utc=None,
        finished_utc=None,
        capture_complete=True,
        integrity="verified",
        integrity_reasons=(),
        channels=(0, 1),
        runs=(_COMPLETE_RUN,),
    )

    assert replace(source, **changes).status == status
