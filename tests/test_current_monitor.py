from __future__ import annotations

import struct
import time
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QObject, Qt, QThread, Signal
from pytestqt.qtbot import QtBot

from nlab.controllers.current_monitor_controller import (
    CurrentAcquisition,
    CurrentMonitorController,
)
from nlab.hardware.digitizer.backends import iio_backend as iio_backend_module
from nlab.hardware.digitizer.backends.iio_backend import IIODigitizerBackend
from nlab.hardware.digitizer.current_monitor import (
    CurrentMonitorClient,
    ScopeCurrentAccumulator,
    ScopeCurrentRuntime,
)
from nlab.hardware.digitizer.dma import ScopeDmaGeometry
from nlab.hardware.digitizer.mca import MultiChannelAnalyzer
from nlab.workers.current_monitor_worker import (
    CurrentMonitorWorker,
    CurrentSample,
    CurrentSampleBuffer,
)


class _FakeCurrentClient(CurrentMonitorClient):
    def __init__(self) -> None:
        self.reads = 0
        self.closed = False

    def read_raw(self) -> int:
        self.reads += 1
        return self.reads

    def close(self) -> None:
        self.closed = True


def test_sample_buffer_retains_latest_values_and_reports_overflow() -> None:
    buffer = CurrentSampleBuffer(capacity=2)
    for sequence in range(1, 4):
        buffer.append(CurrentSample(sequence, sequence * 1000, sequence * 10, 50))

    batch = buffer.drain()

    assert [sample.sequence for sample in batch.samples] == [2, 3]
    assert batch.dropped_samples == 1
    assert buffer.drain().samples == ()


def test_worker_opens_reads_and_closes_transport_on_its_thread(qtbot: QtBot) -> None:
    client = _FakeCurrentClient()
    factory_thread: list[QThread] = []

    def factory() -> CurrentMonitorClient:
        factory_thread.append(QThread.currentThread())
        return client

    buffer = CurrentSampleBuffer()
    worker = CurrentMonitorWorker(factory, buffer, target_hz=500)
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
    thread.finished.connect(worker.deleteLater)
    thread.start()

    try:
        qtbot.waitUntil(lambda: client.reads >= 4, timeout=2000)
    finally:
        worker.request_shutdown()
        assert thread.wait(2000)

    batch = buffer.drain()
    assert factory_thread == [thread]
    assert client.closed
    assert len(batch.samples) >= 4
    assert [sample.sequence for sample in batch.samples] == list(range(1, len(batch.samples) + 1))
    assert all(sample.read_latency_ns >= 0 for sample in batch.samples)


def test_controller_renders_calibrated_latest_and_interval_values(qtbot: QtBot) -> None:
    mca = cast(MultiChannelAnalyzer, SimpleNamespace())
    controller = CurrentMonitorController(mca, channel=0, auto_start=False)
    qtbot.addWidget(controller)
    controller._display_timer.stop()
    controller.ui.spinZero.setValue(100.0)
    controller.ui.spinScale.setValue(0.5)
    controller.ui.comboUnit.setCurrentText("nA")

    now_ns = time.perf_counter_ns()
    for sequence, raw_code in enumerate((100, 110, 120), start=1):
        controller._sample_buffer.append(
            CurrentSample(
                sequence=sequence,
                timestamp_ns=now_ns - (3 - sequence) * 1_000_000,
                raw_code=raw_code,
                read_latency_ns=200_000,
            )
        )

    controller._render_pending()
    controller._display_timer.stop()

    assert controller.ui.lblCurrent.text() == "10 nA"
    assert controller.ui.lblRaw.text() == "120"
    assert "mean 5" in controller.ui.lblInterval.text()
    assert "min 0" in controller.ui.lblInterval.text()
    assert "max 10 nA" in controller.ui.lblInterval.text()
    assert "1,000.0 Hz" in controller.ui.lblAcquisition.text()
    assert "median read 0.200 ms" in controller.ui.lblAcquisition.text()

    controller._set_zero_from_recent()
    assert controller.ui.spinZero.value() == pytest.approx(110.0)
    assert controller.configuration_settings() == {
        "mode": "iir",
        "zero_code": 110.0,
        "scale_per_code": 0.5,
        "unit": "nA",
        "display_fps": 30,
        "dma_gap_cycles": 12_500,
        "analysis_bin_ms": 100,
        "sum_frame_samples": 1024,
        "sum_file_format": "binary",
        "pause_readbacks": False,
        "measurement_time_s": 0,
        "series_runs": 1,
    }
    controller.apply_configuration_settings(
        {
            "zero_code": -4.0,
            "scale_per_code": 0.125,
            "unit": "uA",
            "dma_gap_cycles": 10_453,
            "sum_file_format": "hdf5",
        }
    )
    assert controller.configuration_settings() == {
        "mode": "iir",
        "zero_code": -4.0,
        "scale_per_code": 0.125,
        "unit": "uA",
        "display_fps": 30,
        "dma_gap_cycles": 10_453,
        "analysis_bin_ms": 100,
        "sum_frame_samples": 1024,
        "sum_file_format": "hdf5",
        "pause_readbacks": False,
        "measurement_time_s": 0,
        "series_runs": 1,
    }
    assert controller.ui.spinDmaGap.value() == pytest.approx(83.624)
    controller._on_worker_finished(controller._worker_thread)
    qtbot.wait(60)
    assert not controller._display_timer.isActive()
    assert controller.status.text() == "Monitor stopped."


def test_current_time_axes_follow_zoom_without_changing_sample_times(qtbot: QtBot) -> None:
    controller = CurrentMonitorController(cast(MultiChannelAnalyzer, SimpleNamespace()), 0)
    qtbot.addWidget(controller)
    controller.resize(1000, 700)
    controller.show()
    timestamps_s = np.array([-2.0, -0.04002, -20e-6, 0.0])
    amplitudes = np.array([1.0, 2.0, 3.0, 4.0])
    controller._curve.setData(timestamps_s, amplitudes)
    plot = controller.ui.plotCurrent.getPlotItem()

    # Zoom in, pan away from zero, and zoom out again. Axis scaling must follow
    # the visible duration rather than the absolute age of the samples.
    for low, high, unit, tick_values, expected in (
        (-2.0, 0.0, "s", [-1.0, 0.0], ["-1", "0"]),
        (-0.004, 0.0, "ms", [-0.003, -0.001], ["-3", "-1"]),
        (-40e-6, 0.0, "\N{MICRO SIGN}s", [-30e-6, -10e-6], ["-30", "-10"]),
        (-400e-9, 0.0, "ns", [-300e-9, -100e-9], ["-300", "-100"]),
        (-0.04004, -0.04, "\N{MICRO SIGN}s", [-0.04003, -0.04001], ["-40030", "-40010"]),
        (-2.0, 0.0, "s", [-1.0, 0.0], ["-1", "0"]),
    ):
        plot.setXRange(low, high, padding=0)
        qtbot.waitUntil(lambda: plot.getAxis("bottom").labelUnits == unit)
        # Paint the linked axes so their tick generation uses the active scale.
        assert not controller.ui.plotCurrent.grab().isNull()
        bottom = plot.getAxis("bottom")
        assert bottom.labelText == "Time before newest sample"
        assert bottom.labelUnitPrefix == ""
        for side in ("bottom", "top"):
            axis = plot.getAxis(side)
            assert axis.tickStrings(
                tick_values, axis.scale * axis.autoSIPrefixScale, tick_values[1] - tick_values[0]
            ) == expected
        np.testing.assert_array_equal(controller._curve.xData, timestamps_s)
        np.testing.assert_array_equal(controller._curve.yData, amplitudes)


def test_controller_starts_stopped_by_default(qtbot: QtBot) -> None:
    mca = cast(MultiChannelAnalyzer, SimpleNamespace())

    controller = CurrentMonitorController(mca, channel=0)
    qtbot.addWidget(controller)

    assert controller._worker is None
    assert controller._worker_thread is None
    assert controller._acquisition is CurrentAcquisition.IDLE
    assert controller.ui.btnStart.isEnabled()
    assert not controller.ui.btnStop.isEnabled()
    assert controller.status.text() == "Monitor stopped."


class _FakeScopeController(QObject):
    current_dma_state_changed = Signal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        self.starts = 0
        self.start_gaps: list[int | None] = []
        self.stops = 0
        self.resets = 0
        self.last_dma_error: str | None = None

    def current_sum_supported(self) -> bool:
        return False

    def current_dma_supported(self) -> bool:
        return True

    def start_current_dma_monitor(self, *, gap_cycles: int | None = None) -> None:
        self.starts += 1
        self.start_gaps.append(gap_cycles)

    def stop_current_dma_monitor(self, *, wait: bool = False) -> None:
        self.stops += 1
        self.current_dma_state_changed.emit(False, "Scope DMA stopped.")

    def reset_defaults(self) -> None:
        self.resets += 1


def _scope_record(
    timestamp: int,
    values: np.ndarray,
    geometry: ScopeDmaGeometry,
) -> bytes:
    return (
        struct.pack("<Q", timestamp)
        + np.asarray(values, dtype="<i2").tobytes()
        + bytes(geometry.padding_bytes)
    )


def test_scope_current_accumulator_preserves_weighted_sums_and_bounded_bins() -> None:
    geometry = ScopeDmaGeometry.legacy(8)
    accumulator = ScopeCurrentAccumulator(bin_width_ms=1, history_seconds=1)
    accumulator.start_session(
        geometry,
        ScopeCurrentRuntime(
            channel=0,
            ip_version=121,
            gap_cycles=24_998,
            expected_interval_ticks=25_000,
        ),
    )
    accumulator.append_frame(
        _scope_record(1, np.full(4, 0, dtype="<i2"), geometry), geometry, 1_000
    )
    accumulator.append_frame(
        _scope_record(50_001, np.full(4, 10, dtype="<i2"), geometry),
        geometry,
        401_000,
    )
    accumulator.append_frame(
        _scope_record(125_001, np.full(4, 100, dtype="<i2"), geometry),
        geometry,
        1_001_000,
    )

    snapshot = accumulator.snapshot(now_ns=1_101_000)

    assert snapshot.received_frames == snapshot.analyzed_frames == 3
    assert snapshot.analyzed_raw_sum == 440
    assert snapshot.analyzed_sample_count == 12
    assert snapshot.discarded_analysis_frames == 0
    assert [
        int.from_bytes(record[:8], "little") for record in snapshot.waveform_records
    ] == [1, 50_001, 125_001]
    assert snapshot.latest_raw_sample == 100
    assert snapshot.latest_frame_minimum == 100
    assert snapshot.latest_frame_maximum == 100
    assert len(snapshot.bins) == 2
    assert snapshot.bins[0].raw_mean == pytest.approx(5.0)
    assert snapshot.bins[1].raw_mean == pytest.approx(100.0)
    assert sum(item.raw_sum for item in snapshot.bins) / sum(
        item.sample_count for item in snapshot.bins
    ) == pytest.approx(110 / 3)
    assert snapshot.skipped_opportunities == 3
    assert snapshot.off_grid_intervals == 0
    assert snapshot.analysis_queue_depth == 0
    assert snapshot.analysis_queue_high_water == 0


def test_scope_current_accumulator_rejects_nonzero_padding() -> None:
    geometry = ScopeDmaGeometry(
        frame_samples=16,
        buffer_samples=8,
        frame_bytes=16,
        waveform_samples=3,
        sample_decimation=4,
        padding_bytes=2,
    )
    accumulator = ScopeCurrentAccumulator()
    accumulator.start_session(
        geometry,
        ScopeCurrentRuntime(0, 122, 10, 14),
    )
    bad = struct.pack("<Q", 1) + np.arange(3, dtype="<i2").tobytes() + b"\x00\x01"

    with pytest.raises(ValueError, match="padding"):
        accumulator.append_frame(bad, geometry, 100)

    snapshot = accumulator.snapshot(now_ns=100)
    assert snapshot.rejected_frames == 1
    assert snapshot.protocol_errors == 1
    assert snapshot.analyzed_frames == 0


def test_scope_current_accumulator_gui_pause_keeps_all_analysis() -> None:
    geometry = ScopeDmaGeometry.legacy(8)
    accumulator = ScopeCurrentAccumulator(bin_width_ms=100, history_seconds=1)
    accumulator.start_session(
        geometry,
        ScopeCurrentRuntime(0, 121, 8, 10),
    )
    record_values = np.array([-32768, -1, 0, 32767], dtype="<i2")

    for index in range(750):
        accumulator.append_frame(
            _scope_record(1 + index * 10, record_values, geometry),
            geometry,
            1_000 + index * 80,
        )

    snapshot = accumulator.snapshot(now_ns=1_000_000)
    accumulator.note_display_update(snapshot.generation, 250_000_000)
    accumulator.finish_session()
    final = accumulator.snapshot(now_ns=1_000_000)

    assert final.received_frames == final.analyzed_frames == 750
    assert final.analyzed_raw_sum == -2 * 750
    assert final.analyzed_sample_count == 4 * 750
    assert final.discarded_analysis_frames == 0
    assert len(final.waveform_records) == 750
    assert sum(item.raw_sum for item in final.bins) == -2 * 750
    assert sum(item.sample_count for item in final.bins) == 4 * 750
    assert final.replaced_preview_frames == 749
    assert final.display_updates == 1
    assert final.last_display_duration_ns == 250_000_000
    assert not final.active


def test_controller_scope_dma_mode_renders_accumulated_summaries(qtbot: QtBot) -> None:
    mca = cast(MultiChannelAnalyzer, SimpleNamespace())
    scope = _FakeScopeController()
    accumulator = ScopeCurrentAccumulator()
    controller = CurrentMonitorController(
        mca,
        channel=0,
        auto_start=False,
        scope_controller=cast(Any, scope),
        scope_current_accumulator=accumulator,
    )
    qtbot.addWidget(controller)
    controller.ui.comboMode.setCurrentIndex(1)
    controller.ui.spinDmaGap.setValue(83.624)

    controller.start_monitor()

    assert scope.starts == 1
    assert scope.start_gaps == [10_453]
    assert not controller.ui.comboMode.isEnabled()
    assert not controller.ui.spinDmaGap.isEnabled()
    assert not controller.ui.btnResetScopeDefaults.isEnabled()
    geometry = ScopeDmaGeometry(
        frame_samples=8188,
        buffer_samples=2052,
        frame_bytes=4104,
        waveform_samples=2046,
        sample_decimation=4,
        padding_bytes=4,
    )
    accumulator.start_session(
        geometry,
        ScopeCurrentRuntime(0, 122, 12_500, 14_547, "iiod-batched", 4, 64),
    )
    received_ns = time.perf_counter_ns() - 20_000_000
    for timestamp, host_offset_ns in ((1234, 0), (47_359, 10_000_000)):
        accumulator.append_frame(
            _scope_record(timestamp, np.arange(2046, dtype="<i2"), geometry),
            geometry,
            received_ns + host_offset_ns,
        )
    controller._render_pending()
    controller._display_timer.stop()

    assert controller.ui.lblRaw.text() == "2,045"
    assert "% coverage" in controller.ui.lblAcquisition.text()
    # Diagnostic detail moved from the labels into their tooltips.
    assert "gap 0.100 ms" in controller.ui.lblAcquisition.toolTip()
    assert "nominal/median spacing 0.116/0.369 ms" in (
        controller.ui.lblAcquisition.toolTip()
    )
    assert "window 16.368 us" in controller.ui.lblAcquisition.toolTip()
    assert "2/2 frames" in controller.status.text()
    assert "Analyzed 2/2 received frames" in controller.status.toolTip()
    assert "iiod-batched, buffers=4, READBUF x64" in controller.status.toolTip()
    assert "queue=0/high 0" in controller.status.toolTip()
    assert controller.ui.labelInterval.text() == "Latest DMA fragment:"
    x_values, y_values = controller._curve.getData()
    assert x_values.size == y_values.size == 4_093
    assert x_values[[0, 2045, 2046, 2047, -1]].tolist() == pytest.approx(
        [-0.00038536, -0.000369, -0.000369, -0.00001636, 0.0]
    )
    assert np.isnan(y_values[2046])
    assert y_values[[0, 2045, 2047, -1]].tolist() == pytest.approx(
        [0.0, 2045.0, 0.0, 2045.0]
    )
    assert controller.configuration_settings()["mode"] == "scope_dma"

    controller.request_monitor_stop()
    assert scope.stops == 1
    assert controller.ui.comboMode.isEnabled()
    assert controller.ui.spinDmaGap.isEnabled()
    assert controller.ui.btnResetScopeDefaults.isEnabled()
    assert controller.status.text() == "Scope DMA stopped."

    controller.ui.btnResetScopeDefaults.click()
    assert scope.resets == 1
    assert controller.ui.spinDmaGap.value() == pytest.approx(100.0)
    assert controller.status.text() == "Scope defaults restored."
    assert controller.status.toolTip() == "Current DMA optimization is inactive."


def test_current_plot_preserves_raw_samples_and_gaps_at_large_tick_values():
    geometry = ScopeDmaGeometry.legacy(8)
    base = 2**63 + 13
    records = tuple(
        _scope_record(base + step, np.arange(start, start + 4, dtype="<i2"), geometry)
        for step, start in [(0, -2), (10, 4)]
    )
    curve = SimpleNamespace(setData=lambda x, y, **kw: plotted.append((x, y)))
    plotted = []
    view = SimpleNamespace(_curve=curve)
    snapshot = SimpleNamespace(geometry=geometry, waveform_records=records)
    CurrentMonitorController._render_dma_plot(view, snapshot, 1.0, 0.5)
    x, y = plotted[0]
    np.testing.assert_allclose(x * 1e9, [-86, -84, -82, -80, -80, -6, -4, -2, 0])
    np.testing.assert_equal(y, [-1.5, -1.0, -0.5, 0, np.nan, 1.5, 2, 2.5, 3])
    assert view._last_dma_plot_points == 8


def test_dense_current_overview_keeps_extrema_at_their_ticks_and_full_data_on_zoom(qtbot):
    view = CurrentMonitorController(Mock(), channel=0, auto_start=False)
    qtbot.addWidget(view)
    geometry = ScopeDmaGeometry.legacy(1024)
    samples = np.zeros(geometry.waveform_samples, dtype="<i2")
    samples[[0, 40, 41, -2, -1]] = [3, 32767, -32768, 11, 5]
    records = tuple(_scope_record(i * 500, samples, geometry) for i in range(40))
    snapshot = SimpleNamespace(geometry=geometry, waveform_records=records, active=True)
    view._render_dma_plot(snapshot, 0.0, 1.0)
    x, y = view._curve.getData()
    assert len(x) < 20_000
    assert np.isnan(y).sum() == 39
    assert np.count_nonzero(y == 32767) == np.count_nonzero(y == -32768) == 40
    assert np.all(np.diff(x) >= 0)
    np.testing.assert_allclose(x[y == 32767] * 1e9, np.arange(-39, 1) * 4000 - 1958)
    np.testing.assert_allclose(x[y == -32768] * 1e9, np.arange(-39, 1) * 4000 - 1956)
    assert (y[0], y[-1]) == (3, 5)
    assert np.count_nonzero(y == 11) == 40
    view._plot.setXRange(-0.000002, 0, padding=0)
    view._render_dma_plot(snapshot, 0.0, 1.0)
    assert len(view._curve.getData()[0]) == 40 * len(samples) + 39
    snapshot.active = False
    view._plot.enableAutoRange()
    view._render_dma_plot(snapshot, 0.0, 1.0)
    np.testing.assert_equal(view._curve.getData()[1][-len(samples):], samples)


def test_controller_throttles_bounded_raw_waveform_plot(
    qtbot: QtBot,
) -> None:
    controller = CurrentMonitorController(
        cast(MultiChannelAnalyzer, SimpleNamespace()),
        channel=0,
        auto_start=False,
    )
    qtbot.addWidget(controller)
    controller.ui.comboMode.setCurrentIndex(1)
    geometry = ScopeDmaGeometry.legacy(8)
    accumulator = ScopeCurrentAccumulator()
    accumulator.start_session(
        geometry,
        ScopeCurrentRuntime(0, 121, 8, 10),
    )
    for index in range(1_000):
        accumulator.append_frame(
            _scope_record(
                1 + index * 10,
                np.full(4, index % 101, dtype="<i2"),
                geometry,
            ),
            geometry,
            1_000 + index * 80,
        )

    controller._render_dma_snapshot(accumulator.snapshot())
    live_plot_points = controller._last_dma_plot_points
    live_x, _live_y = controller._curve.getData()

    assert live_plot_points == 4_000
    assert live_x.size == 4_999

    accumulator.append_frame(
        _scope_record(10_001, np.full(4, 50, dtype="<i2"), geometry),
        geometry,
        81_000,
    )
    controller._render_dma_snapshot(accumulator.snapshot())
    throttled_x, _throttled_y = controller._curve.getData()

    assert throttled_x.tolist() == live_x.tolist()

    accumulator.finish_session()
    controller._render_dma_snapshot(accumulator.snapshot())
    stopped_x, _stopped_y = controller._curve.getData()

    assert controller._last_dma_plot_points == 4_004
    assert stopped_x.size == 5_004


def test_iio_monitor_client_uses_a_new_context_and_channel_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_attr = SimpleNamespace(value="-1234")
    voltage = SimpleNamespace(attrs={"raw": raw_attr})

    def device(index: int, number: int) -> SimpleNamespace:
        return SimpleNamespace(
            name="vdpp_input_filter",
            id=f"iio:device{number}",
            attrs={"channel_index": SimpleNamespace(value=str(index))},
            find_channel=Mock(return_value=voltage),
        )

    context = SimpleNamespace(devices=[device(0, 8), device(1, 3)])
    context_factory = Mock(return_value=context)
    monkeypatch.setattr(iio_backend_module.iio, "Context", context_factory)
    backend = object.__new__(IIODigitizerBackend)
    backend._ch = 1
    backend._uri = "ip:board.local:30431"

    client = backend.create_current_monitor_client()

    context_factory.assert_called_once_with("ip:board.local:30431")
    assert client.read_raw() == -1234
    client.close()
    assert getattr(client, "_context") is None
