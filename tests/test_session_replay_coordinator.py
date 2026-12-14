"""Playback routing, scheduling and interlock regression tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from nlab.controllers import main_window_controller as main_window_module
from nlab.controllers import session_replay_coordinator as replay_module
from nlab.session.replay import (
    CurrentReplaySample,
    McaReplayBatch,
    ReplayStreamSummary,
    ScopeReplayFrame,
    TelemetryReplayEvent,
)
from nlab.workers.current_monitor_worker import CurrentSample
from tests._controller_harness import _bare_controller


def test_replay_state_is_retained_until_explicitly_cleared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = None
    controller._session_replayer._session_replay_path = None
    controller._session_replayer._session_replay_spectrum_ids = set()
    spectra = [SimpleNamespace(spectrum_id="replay-a"), SimpleNamespace(spectrum_id="replay-b")]
    replay = SimpleNamespace(
        replay_mca_spectra=Mock(return_value=spectra),
        scope_frames=Mock(return_value=[]),
        manifest={"started_monotonic_ns": 1},
        integrity="verified",
    )
    monkeypatch.setattr(replay_module, "SessionReplay", Mock(return_value=replay))
    dialog = SimpleNamespace(
        show_workspace=Mock(),
        add_spectra=Mock(),
        remove_spectra=Mock(),
    )
    controller._mca_peak_analysis_dialog = dialog
    path = Path("measurement.nlab-session")

    assert controller.replay_session(path) is replay
    assert controller.session_replay is replay
    assert controller.session_replay_path == path
    dialog.add_spectra.assert_called_once_with(spectra)
    dialog.show_workspace.assert_not_called()

    controller.clear_session_replay()

    dialog.remove_spectra.assert_called_once_with({"replay-a", "replay-b"})
    assert controller.session_replay is None
    assert controller.session_replay_path is None


def test_replay_created_workbench_still_routes_compton_edges_to_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: replay used to construct the workbench itself without the
    # Compton-edge → energy-calibration connection, so the transfer was dropped.
    controller = _bare_controller()
    controller._session_replayer._session_replay = None
    controller._session_replayer._session_replay_path = None
    controller._session_replayer._session_replay_spectrum_ids = set()
    controller._mca_controllers = []
    controller._window = object()
    controller._mca_peak_analysis_dialog = None
    spectra = [SimpleNamespace(spectrum_id="replay-a")]
    replay = SimpleNamespace(
        replay_mca_spectra=Mock(return_value=spectra),
        scope_frames=Mock(return_value=[]),
        manifest={"started_monotonic_ns": 1},
        integrity="verified",
    )
    monkeypatch.setattr(replay_module, "SessionReplay", Mock(return_value=replay))
    workbench = SimpleNamespace(
        show_workspace=Mock(),
        add_spectra=Mock(),
        compton_calibration_requested=Mock(),
    )
    factory = Mock(return_value=workbench)
    monkeypatch.setattr(main_window_module, "McaPeakAnalysisDialog", factory)

    controller.replay_session(Path("measurement.nlab-session"))
    controller.show_mca_peak_analysis()

    factory.assert_called_once_with(controller._mca_controllers, parent=controller._window)
    workbench.add_spectra.assert_called_once_with(spectra)
    workbench.compton_calibration_requested.connect.assert_called_once_with(
        controller._receive_compton_calibration_points
    )
    workbench.show_workspace.assert_called_once_with()


def test_offline_replay_rejects_missing_channel_before_clearing_current_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    old_replay = object()
    controller._session_replayer._session_replay = old_replay
    controller._session_recorder = None
    controller._coincidence_controller = None
    controller._offline = True
    controller._channels = 1
    replay = SimpleNamespace(
        replay_mca_spectra=Mock(return_value=[]),
        recorded_channels=Mock(return_value=[0, 1]),
    )
    monkeypatch.setattr(replay_module, "SessionReplay", Mock(return_value=replay))

    with pytest.raises(RuntimeError, match="at least 2 channels"):
        controller.replay_session(Path("two-channel.nlab-session"))

    assert controller._session_replayer._session_replay is old_replay


def test_scope_replay_uses_recorded_timing_and_holds_at_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = None
    controller._session_replayer._session_replay_path = None
    controller._session_replayer._session_replay_spectrum_ids = set()
    timer = SimpleNamespace(start=Mock(), stop=Mock())
    controller._session_replayer._session_scope_replay_timer = timer  # type: ignore[assignment]
    scope = SimpleNamespace(
        channel=0,
        set_replay_hardware_interlock=Mock(),
        begin_session_replay=Mock(),
        display_session_replay_frame=Mock(),
        finish_session_replay=Mock(),
        end_session_replay=Mock(),
    )
    controller._scope_controllers = [scope]
    frames = [
        ScopeReplayFrame(
            channel=0,
            sequence=0,
            host_monotonic_ns=200,
            samples=np.array([1, 2], dtype=np.int16),
            sample_period_ns=8,
            source="viewer",
        ),
        ScopeReplayFrame(
            channel=0,
            sequence=1,
            host_monotonic_ns=300,
            samples=np.array([3, 4], dtype=np.int16),
            sample_period_ns=8,
            source="viewer",
        ),
    ]
    replay = SimpleNamespace(
        replay_mca_spectra=Mock(return_value=[]),
        scope_frames=Mock(return_value=frames),
        manifest={"started_monotonic_ns": 100},
        integrity="verified",
    )
    monkeypatch.setattr(replay_module, "SessionReplay", Mock(return_value=replay))
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100, 1_200]),
    )

    controller.replay_session(Path("measurement.nlab-session"))

    scope.begin_session_replay.assert_called_once_with(frame_count=2, duration_ns=200)
    scope.display_session_replay_frame.assert_not_called()
    timer.start.assert_called_once_with(1)

    controller._session_replayer._advance_session_scope_replay()

    assert scope.display_session_replay_frame.call_count == 1
    first_call = scope.display_session_replay_frame.call_args
    np.testing.assert_array_equal(first_call.args[0], [1, 2])
    assert first_call.kwargs["frame_index"] == 1
    scope.finish_session_replay.assert_not_called()

    controller._session_replayer._advance_session_scope_replay()

    assert scope.display_session_replay_frame.call_count == 2
    scope.finish_session_replay.assert_called_once_with(
        frame_count=2,
        duration_ns=200,
    )

    controller.clear_session_replay()
    scope.end_session_replay.assert_called_once_with()


def test_telemetry_replay_uses_recorded_timing_for_psu_and_external(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_telemetry_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    psu = SimpleNamespace(
        begin_session_replay=Mock(),
        display_session_replay_readback=Mock(),
    )
    external = SimpleNamespace(
        configuration_id="sipm:3",
        begin_session_replay=Mock(),
        display_session_replay_readback=Mock(),
    )
    controller._psu_controller_by_device = {0: psu}
    controller._external_controllers = [external]
    replay = SimpleNamespace(manifest={"started_monotonic_ns": 100})
    events = [
        TelemetryReplayEvent(
            sequence=1,
            host_monotonic_ns=200,
            source="psu.ch0",
            payload={"readback": {"timestamp": 1.0, "hv_voltage": 42.0}},
        ),
        TelemetryReplayEvent(
            sequence=2,
            host_monotonic_ns=300,
            source="external.sipm:3",
            payload={"worker_timestamp": 2.0, "values": {"cpu_temp": 31.5}},
        ),
    ]
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100, 1_200]),
    )

    controller._session_replayer._start_session_telemetry_replay(replay, events)

    psu.begin_session_replay.assert_called_once_with()
    external.begin_session_replay.assert_called_once_with()
    psu.display_session_replay_readback.assert_not_called()
    controller._session_replayer._advance_session_telemetry_replay()
    psu.display_session_replay_readback.assert_called_once_with(
        {"timestamp": 1.0, "hv_voltage": 42.0}
    )
    external.display_session_replay_readback.assert_not_called()
    controller._session_replayer._advance_session_telemetry_replay()
    external.display_session_replay_readback.assert_called_once_with(
        2.0,
        {"cpu_temp": 31.5},
    )


def test_current_replay_uses_recorded_timing_and_holds_at_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_current_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    current = SimpleNamespace(
        channel=0,
        begin_session_replay=Mock(),
        display_session_replay_samples=Mock(),
        finish_session_replay=Mock(),
    )
    controller._current_monitor_controllers = [current]
    samples = [
        CurrentReplaySample(0, 200, CurrentSample(0, 200, 10.0, 50)),
        CurrentReplaySample(0, 300, CurrentSample(1, 300, 11.0, 60)),
    ]
    replay = SimpleNamespace(
        manifest={"started_monotonic_ns": 100},
        current_summary=Mock(return_value=ReplayStreamSummary({0: 2}, 200, 300)),
        iter_current_samples=Mock(return_value=iter(samples)),
        current_dropped_samples=Mock(return_value=3),
        configuration_snapshot=Mock(
            return_value={
                "application": {
                    "channels": {"0": {"current_monitor": {"unit": "nA"}}}
                }
            }
        ),
    )
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100, 1_200]),
    )

    controller._session_replayer._start_session_current_replay(replay)

    current.begin_session_replay.assert_called_once_with(
        settings={"unit": "nA"},
        dropped_samples=3,
    )
    current.display_session_replay_samples.assert_not_called()
    controller._session_replayer._advance_session_current_replay()
    assert current.display_session_replay_samples.call_args.args[0][0].raw_code == 10.0
    controller._session_replayer._advance_session_current_replay()
    assert current.display_session_replay_samples.call_count == 2
    current.finish_session_replay.assert_called_once_with()


def test_global_telemetry_is_dispatched_during_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_telemetry_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    controller._psu_controller_by_device = {}
    controller._external_controllers = []
    global_controller = SimpleNamespace(
        begin_session_replay=Mock(),
        display_session_replay_temperature=Mock(),
        display_session_replay_diagnostics=Mock(),
        finish_session_replay=Mock(),
    )
    controller._global_controller = global_controller
    events = [
        TelemetryReplayEvent(
            0,
            100,
            "global.temperature_correction",
            {"readback": {"temperature": 68.0}},
        ),
        TelemetryReplayEvent(
            1,
            200,
            "global.diagnostics",
            {"readings": [{"key": "pll", "value": True}]},
        ),
    ]
    replay = SimpleNamespace(manifest={"started_monotonic_ns": 100})
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100]),
    )

    controller._session_replayer._start_session_telemetry_replay(replay, events)

    global_controller.begin_session_replay.assert_called_once_with()
    global_controller.display_session_replay_temperature.assert_called_once_with(
        {"temperature": 68.0}
    )
    controller._session_replayer._advance_session_telemetry_replay()
    global_controller.display_session_replay_diagnostics.assert_called_once_with(
        [{"key": "pll", "value": True}]
    )
    global_controller.finish_session_replay.assert_called_once_with()


def test_second_digitizer_global_telemetry_replays_to_its_own_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_telemetry_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    controller._psu_controller_by_device = {}
    controller._external_controllers = []
    globals_ = [
        SimpleNamespace(
            begin_session_replay=Mock(),
            display_session_replay_temperature=Mock(),
            display_session_replay_diagnostics=Mock(),
            finish_session_replay=Mock(),
        )
        for _index in range(2)
    ]
    controller._global_controller = globals_[0]
    controller._global_controllers = globals_
    events = [
        TelemetryReplayEvent(
            0,
            100,
            "digitizer.d2.temperature_correction",
            {"readback": {"temperature": 67.5}},
        ),
        TelemetryReplayEvent(
            1,
            200,
            "digitizer.d2.diagnostics",
            {"readings": [{"key": "pll", "value": True}]},
        ),
    ]
    replay = SimpleNamespace(manifest={"started_monotonic_ns": 100})
    monkeypatch.setattr(
        replay_module,
        "monotonic_ns",
        Mock(side_effect=[1_000, 1_000, 1_100]),
    )

    controller._session_replayer._start_session_telemetry_replay(replay, events)
    controller._session_replayer._advance_session_telemetry_replay()

    globals_[0].begin_session_replay.assert_not_called()
    globals_[1].begin_session_replay.assert_called_once_with()
    globals_[1].display_session_replay_temperature.assert_called_once_with(
        {"temperature": 67.5}
    )
    globals_[1].display_session_replay_diagnostics.assert_called_once_with(
        [{"key": "pll", "value": True}]
    )
    globals_[1].finish_session_replay.assert_called_once_with()


def test_analysis_replay_feeds_recorded_events_to_psd_and_coincidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    worker = Mock()
    factory = Mock(return_value=worker)
    monkeypatch.setattr(replay_module, "SessionAnalysisReplayThread", factory)
    controller._session_replayer._session_analysis_replay_timer = SimpleNamespace(start=Mock())
    psd = SimpleNamespace(
        channel=0, begin_session_replay=Mock(),
        session_replay_accumulator=Mock(return_value=object()),
        use_session_replay_worker=Mock(),
    )
    mca0 = SimpleNamespace(channel=0)
    mca1 = SimpleNamespace(channel=1)
    coincidence = SimpleNamespace(begin_session_replay=Mock())
    controller._psd_controllers = [psd]
    controller._mca_controllers = [mca0, mca1]
    controller._coincidence_controller = coincidence
    events = {
        0: np.array([1, 2], dtype=np.int16),
        1: np.array([3, 4], dtype=np.int16),
    }
    settings = object()
    replay = SimpleNamespace(
        mca_readbacks=Mock(return_value=[]),
        mca_event_batches=Mock(
            return_value=[
                McaReplayBatch(0, 0, 100, events[0]),
                McaReplayBatch(1, 0, 100, events[1]),
            ]
        ),
        configuration_snapshot=Mock(
            return_value={
                "application": {"channels": {"0": {"psd": {"energy_bins": 64}}}}
            }
        ),
        coincidence_settings=Mock(return_value=(settings, {"operator": "AND"})),
        manifest={"started_monotonic_ns": 100},
    )

    controller._session_replayer._start_session_analysis_replay(replay)

    psd.begin_session_replay.assert_called_once_with(settings={"energy_bins": 64})
    coincidence.begin_session_replay.assert_called_once()
    passed_settings, passed_display = coincidence.begin_session_replay.call_args.args
    assert passed_settings is settings
    assert passed_display == {"operator": "AND"}
    assert factory.call_args.kwargs["coincidence_settings"] is settings
    assert factory.call_args.kwargs["coincidence_channels"] == {0: 0, 1: 1}
    worker.start.assert_called_once_with()
    controller._session_replayer._session_analysis_replay_timer.start.assert_called_once_with(100)


def test_analysis_replay_names_the_replayed_session_to_coincidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_controller()
    monkeypatch.setattr(replay_module, "SessionAnalysisReplayThread", Mock())
    controller._session_replayer._session_analysis_replay_timer = SimpleNamespace(start=Mock())
    coincidence = SimpleNamespace(begin_session_replay=Mock())
    controller._psd_controllers = []
    controller._mca_controllers = [SimpleNamespace(channel=0), SimpleNamespace(channel=1)]
    controller._coincidence_controller = coincidence
    source = object()
    replay = SimpleNamespace(
        mca_readbacks=Mock(return_value=[]),
        mca_event_batches=Mock(
            return_value=[
                McaReplayBatch(channel, 0, 100, np.array([1], dtype=np.int16))
                for channel in (0, 1)
            ]
        ),
        configuration_snapshot=Mock(return_value={}),
        coincidence_settings=Mock(return_value=(object(), {})),
        coincidence_source=Mock(return_value=source),
        manifest={"started_monotonic_ns": 100},
    )

    controller._session_replayer._start_session_analysis_replay(replay)

    replay.coincidence_source.assert_called_once_with((0, 1))
    assert coincidence.begin_session_replay.call_args.kwargs["source"] is source


def test_analysis_replay_only_presents_latest_worker_snapshot() -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_analysis_replay_complete = False
    controller._session_replayer._session_analysis_replay_readback_sequences = {}
    controller._session_replayer._session_analysis_replay_timer = SimpleNamespace(
        start=Mock(), stop=Mock(),
    )
    mca = SimpleNamespace(
        channel=0, display_session_replay_readback=Mock(), finish_session_replay=Mock(),
    )
    psd = SimpleNamespace(channel=0, display_session_replay_snapshot=Mock())
    coincidence = SimpleNamespace(display_session_replay_snapshot=Mock())
    controller._mca_controllers = [mca]
    controller._psd_controllers = [psd]
    controller._coincidence_controller = coincidence
    controller._session_replayer._session_analysis_replay_mca_channels = {0}
    readback = SimpleNamespace()
    accumulator, result, fit = object(), object(), object()
    snapshot = SimpleNamespace(
        readbacks={0: SimpleNamespace(readback=readback, sequence=1)},
        psd={0: accumulator}, coincidence=result, timing_fit=fit,
        complete=True, processed=3664, error=None,
    )
    controller._session_replayer._session_analysis_replay_worker = SimpleNamespace(
        take_snapshot=Mock(side_effect=[snapshot, None]),
    )

    controller._session_replayer._advance_session_analysis_replay()
    controller._session_replayer._advance_session_analysis_replay()

    assert controller._session_replayer._session_analysis_replay_index == 3664
    mca.display_session_replay_readback.assert_called_once_with(readback)
    mca.finish_session_replay.assert_called_once_with()
    psd.display_session_replay_snapshot.assert_called_once_with(accumulator, True)
    coincidence.display_session_replay_snapshot.assert_called_once_with(result, fit, True)
    timer = controller._session_replayer._session_analysis_replay_timer
    assert timer.start.call_args_list == [call(100), call(100)]


def test_replay_hardware_interlock_reaches_every_hardware_controller() -> None:
    controller = _bare_controller()
    targets = [
        SimpleNamespace(set_replay_hardware_interlock=Mock())
        for _index in range(7)
    ]
    controller._coincidence_controller = targets[0]
    controller._current_monitor_controllers = [targets[1]]
    controller._scope_controllers = [targets[2]]
    controller._mca_controllers = [targets[3]]
    controller._global_controller = targets[4]
    controller._psu_controllers = [targets[5]]
    controller._external_controllers = [targets[6]]
    controller._replay_hardware_interlocked = False

    controller._set_replay_hardware_interlock(True)
    controller._set_replay_hardware_interlock(False)

    # One interlock contract (nlab.controllers.interlock.ReplayInterlock).
    for target in targets:
        assert target.set_replay_hardware_interlock.call_args_list == [
            call(True, resume_background=True),
            call(False, resume_background=True),
        ]


def test_replay_exit_joins_worker_before_restoring_views() -> None:
    controller = _bare_controller()
    sequence = Mock()
    worker = SimpleNamespace(request_stop=sequence.stop, join=sequence.join)
    controller._session_replayer._session_analysis_replay_worker = worker
    controller._session_replayer._session_replay_psd_channels = {0}
    controller._psd_controllers = [
        SimpleNamespace(channel=0, end_session_replay=sequence.restore),
    ]
    controller.clear_session_replay()

    assert sequence.mock_calls == [call.stop(), call.join(), call.restore()]
    assert controller._session_replayer._session_analysis_replay_worker is None


def test_worker_replay_failure_is_logged_and_displayed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    controller = _bare_controller()
    controller._session_replayer._session_replay = object()
    controller._session_replayer._session_replay_coincidence_active = True
    controller._session_replayer._session_replay_psd_channels = set()
    controller._session_replayer._session_analysis_replay_timer = SimpleNamespace(start=Mock())
    status = SimpleNamespace(setText=Mock())
    controller._coincidence_controller = SimpleNamespace(status=status)
    bar = SimpleNamespace(showMessage=Mock())
    controller._window = SimpleNamespace(statusBar=lambda: bar)
    snapshot = SimpleNamespace(
        processed=0, readbacks={}, psd={}, coincidence=None,
        error="OSError: corrupt recording", complete=False,
    )
    controller._session_replayer._session_analysis_replay_worker = SimpleNamespace(
        take_snapshot=lambda: snapshot,
    )

    controller._session_replayer._advance_session_analysis_replay()

    assert "Session analysis replay failed: OSError: corrupt recording" in caplog.text
    status.setText.assert_called_once()
    bar.showMessage.assert_called_once_with(status.setText.call_args.args[0])
    controller._session_replayer._session_analysis_replay_timer.start.assert_not_called()
