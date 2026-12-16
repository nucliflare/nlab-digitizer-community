from unittest.mock import Mock

import numpy as np
import pytest

from nlab.workers.mca_worker import MCAWorker


def test_connection_reset_reports_once_and_stops_readback() -> None:
    mca = Mock()
    mca.acquire_spectrum.side_effect = ConnectionResetError(10054, "connection reset")
    worker = MCAWorker(mca)
    errors: list[str] = []
    finished = Mock()
    worker.error.connect(errors.append)
    worker.finished.connect(finished)

    worker._tick()
    worker._tick()

    assert errors == ["[Errno 10054] connection reset"]
    finished.assert_called_once_with()
    mca.acquire_spectrum.assert_called_once_with()


def test_connection_reset_during_status_read_stops_readback() -> None:
    mca = Mock()
    mca.acquire_spectrum.return_value = np.zeros(4, dtype=np.uint32)
    mca.acquire_waveforms.return_value = (
        np.zeros(4, dtype=np.int16),
        np.zeros(4, dtype=np.int16),
    )
    statistics = mca.statistics
    statistics.get_pulse_deadtime_ms.return_value = 0.0
    for name in (
        "get_count_rate",
        "get_events_lost",
        "get_elapsed_time",
        "get_pulse_overrange",
        "get_pulse_pileup",
        "get_energy_overrange",
        "get_energy_estimation_error",
        "get_throughput_error",
    ):
        getattr(statistics, name).return_value = 0
    mca.get_measurement_in_progress.side_effect = ConnectionResetError(
        10054, "connection reset"
    )
    worker = MCAWorker(mca)
    errors: list[str] = []
    readbacks: list[object] = []
    finished = Mock()
    worker.error.connect(errors.append)
    worker.readback.connect(readbacks.append)
    worker.finished.connect(finished)

    worker._tick()

    assert len(errors) == 1
    assert "connection reset" in errors[0]
    assert readbacks == []
    finished.assert_called_once_with()


@pytest.mark.parametrize("manual", [False, True])
def test_hidden_dma_reads_counters_and_final_spectrum(monkeypatch, manual):
    from types import SimpleNamespace

    clock = [0.0]
    monkeypatch.setattr("nlab.workers.mca_worker.time", SimpleNamespace(
        monotonic=lambda: clock[0], monotonic_ns=lambda: int(clock[0] * 1_000_000_000),
    ))
    mca = Mock()
    mca.acquire_spectrum.side_effect = [np.array([n]) for n in (1, 2, 3)]
    mca.statistics = Mock(**{"get_pulse_deadtime_ms.return_value": 0.0})
    for name in (
        "count_rate", "events_lost", "elapsed_time", "pulse_overrange", "pulse_pileup",
        "energy_overrange", "energy_estimation_error", "throughput_error",
    ):
        getattr(mca.statistics, "get_" + name).return_value = 0
    mca.get_measurement_in_progress.side_effect = [True, True, True, False]
    worker = MCAWorker(mca)
    worker.read_debug_waveforms = False
    worker.throttle_histogram = True
    full, stats = [], []
    worker.readback.connect(full.append)
    worker.statistics_only.connect(stats.append)
    completed = Mock()
    worker.measurement_done.connect(completed)
    for clock[0] in (0.0, 0.2, 1.0):
        worker._tick()
    clock[0] = 1.2
    if manual:
        worker.request_final_readback.emit()
    else:
        worker._tick()
    assert completed.call_count == int(not manual)
    assert [int(r.histogram[0]) for r in full] == [1, 2, 3]
    assert len(stats) == 1 and not stats[0].histogram.size
    assert [r.histogram_read_at_ns for r in full] == [0, 1_000_000_000, 1_200_000_000]
    assert stats[0].histogram_read_at_ns is None
    assert mca.statistics.get_throughput_error.call_count == 4
    assert worker._finished


def test_debug_waveforms_are_read_only_while_wanted() -> None:
    mca = Mock()
    first = (np.arange(4, dtype=np.int16), np.arange(4, dtype=np.int16) * 2)
    mca.acquire_waveforms.return_value = first
    worker = MCAWorker(mca)

    assert worker._acquire_waveforms() == first
    worker.read_debug_waveforms = False
    mca.acquire_waveforms.return_value = (np.zeros(4), np.zeros(4))

    # Hidden plot and no session: no 8 KiB debug read, last banks retained.
    assert worker._acquire_waveforms() == first
    mca.acquire_waveforms.assert_called_once_with()
