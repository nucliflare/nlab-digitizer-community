"""Waveform-derived PSD integration and histogram checks."""

from __future__ import annotations

import struct
import threading
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtGui import QKeyEvent, QPalette
from pytestqt.qtbot import QtBot

import nlab.views.waveform_analysis_dialog as waveform_dialog_module
from nlab.analysis.waveform_file import build_waveform_file_index
from nlab.analysis.waveform_psd import (
    WaveformPsdAccumulator,
    WaveformPsdResult,
    WaveformPsdSettings,
    infer_waveform_polarity,
    integrate_waveform,
)
from nlab.hardware.digitizer.dma import FILE_HEADER_STRUCT, FILE_MAGIC, FILE_VERSION
from nlab.views import theme
from nlab.views.offline_psd_plot import OfflinePsdPlot
from nlab.views.plot_viewbox import ModifierZoomViewBox
from nlab.views.waveform_analysis_dialog import WaveformAnalysisDialog
from nlab.workers.base_worker import BaseWorker
from nlab.workers.waveform_psd_worker import WaveformPsdWorker


def _settings(*, polarity: Literal[-1, 1] = -1) -> WaveformPsdSettings:
    return WaveformPsdSettings(
        baseline_start=0,
        baseline_end=4,
        gate_start=4,
        short_end=7,
        long_end=10,
        polarity=polarity,
        energy_bins=10,
        energy_range=(0.0, 100.0),
        ratio_bins=10,
        ratio_range=(0.0, 1.0),
    )


def test_negative_pulse_is_baselined_inverted_and_integrated() -> None:
    samples = np.asarray([100, 100, 100, 100, 90, 80, 70, 80, 90, 100])

    charge = integrate_waveform(samples, _settings())

    assert charge is not None
    assert charge.baseline == 100
    assert charge.baseline_rms == 0
    assert charge.short_charge == 60
    assert charge.long_charge == 90
    assert charge.ratio == pytest.approx(1 / 3)


def test_polarity_inference_uses_larger_excursion_after_baseline() -> None:
    negative = np.asarray([100, 100, 100, 100, 98, 70, 95])
    positive = np.asarray([100, 100, 100, 100, 102, 140, 105])

    assert infer_waveform_polarity(
        negative, baseline_start=0, baseline_end=4, search_start=4
    ) == -1
    assert infer_waveform_polarity(
        positive, baseline_start=0, baseline_end=4, search_start=4
    ) == 1


def test_accumulator_tracks_rejections_and_stored_gate_comparison() -> None:
    accumulator = WaveformPsdAccumulator(_settings())
    valid = np.asarray([100, 100, 100, 100, 90, 80, 70, 80, 90, 100])
    nonpositive = np.full(10, 100)

    accumulator.add_waveform(valid, stored_long=88, stored_short=58)
    accumulator.add_waveform(nonpositive)
    accumulator.add_waveform(valid[:8])
    result = accumulator.result()

    assert result.statistics.received == 3
    assert result.statistics.accepted == 1
    assert result.statistics.nonpositive_long == 1
    assert result.statistics.too_short == 1
    assert result.matrix.sum() == 1
    np.testing.assert_allclose(result.calculated_long, [90])
    np.testing.assert_allclose(result.stored_long, [88])
    np.testing.assert_allclose(result.calculated_short, [60])
    np.testing.assert_allclose(result.stored_short, [58])


def test_vectorized_batch_matches_per_waveform_accumulation() -> None:
    settings = _settings()
    valid = np.asarray([100, 100, 100, 100, 90, 80, 70, 80, 90, 100])
    nonpositive = np.full(10, 100)
    placeholder = np.zeros(10, dtype=np.int16)

    scalar = WaveformPsdAccumulator(settings)
    scalar.add_waveform(valid, stored_long=88, stored_short=58)
    scalar.add_waveform(nonpositive, stored_long=0, stored_short=0)
    scalar.add_waveform(placeholder[:8], stored_long=0, stored_short=0)

    vectorized = WaveformPsdAccumulator(settings)
    vectorized.add_waveforms(
        np.stack((valid, nonpositive, placeholder)),
        complete=np.asarray((True, True, False)),
        stored_long=np.asarray((88, 0, 0)),
        stored_short=np.asarray((58, 0, 0)),
    )

    scalar_result = scalar.result()
    vectorized_result = vectorized.result()
    assert vectorized_result.statistics == scalar_result.statistics
    np.testing.assert_array_equal(vectorized_result.matrix, scalar_result.matrix)
    np.testing.assert_array_equal(
        vectorized_result.calculated_long,
        scalar_result.calculated_long,
    )
    np.testing.assert_array_equal(vectorized_result.stored_long, scalar_result.stored_long)


def test_settings_require_nested_nonoverlapping_regions() -> None:
    with pytest.raises(ValueError, match="baseline"):
        WaveformPsdSettings(0, 5, 4, 7, 10, -1)
    with pytest.raises(ValueError, match="integration gates"):
        WaveformPsdSettings(0, 4, 4, 3, 10, -1)


def test_offline_psd_plot_keeps_requested_matrix_range(qtbot: QtBot) -> None:
    plot = OfflinePsdPlot()
    qtbot.addWidget(plot)
    plot.resize(1000, 500)
    plot.show()

    plot.set_data(
        np.ones((512, 256), dtype=np.uint64),
        energy_range=(0.0, 1_000_000.0),
        ratio_range=(-1.0, 1.0),
    )
    plot.matrix_plot.autoRange()

    x_range, y_range = plot.matrix_plot.viewRange()
    assert x_range == pytest.approx([0.0, 1_000_000.0])
    assert y_range == pytest.approx([-1.0, 1.0])


def test_offline_psd_matrix_makes_zero_and_one_count_bins_transparent(
    qtbot: QtBot,
) -> None:
    plot = OfflinePsdPlot()
    qtbot.addWidget(plot)
    matrix = np.zeros((3, 2), dtype=np.uint64)
    matrix[1, 0] = 1
    matrix[2, 0] = 2

    plot.set_data(
        matrix,
        energy_range=(0.0, 3.0),
        ratio_range=(0.0, 2.0),
    )

    image = np.asarray(plot.image.image)
    assert np.isnan(image[0, 0])
    assert np.isnan(image[0, 1])
    assert image[0, 2] == np.log1p(2)


def test_offline_psd_data_refresh_preserves_energy_region(qtbot: QtBot) -> None:
    plot = OfflinePsdPlot()
    qtbot.addWidget(plot)
    matrix = np.full((8, 4), 2, dtype=np.uint64)
    plot.set_data(matrix, energy_range=(0.0, 80.0), ratio_range=(-1.0, 1.0))
    plot.energy_region.setRegion((24.0, 56.0))

    plot.set_data(matrix + 1, energy_range=(0.0, 80.0), ratio_range=(-1.0, 1.0))

    assert plot.energy_region.getRegion() == pytest.approx((24.0, 56.0))


def test_offline_psd_plots_use_modifier_zoom(qtbot: QtBot) -> None:
    plot = OfflinePsdPlot()
    qtbot.addWidget(plot)

    for plot_item in (plot.matrix_plot, plot.ratio_plot, plot.energy_plot):
        assert isinstance(plot_item.getViewBox(), ModifierZoomViewBox)


def test_offline_psd_projection_axes_align_and_energy_l_toggles_log(qtbot: QtBot) -> None:
    plot = OfflinePsdPlot()
    qtbot.addWidget(plot)
    plot.resize(1000, 600)
    plot.show()
    plot.set_data(
        np.full((512, 256), 2, dtype=np.uint64),
        energy_range=(0.0, 1_000_000.0),
        ratio_range=(-1.0, 1.0),
    )
    qtbot.wait(10)

    matrix_rect = plot.matrix_plot.getViewBox().sceneBoundingRect()
    ratio_rect = plot.ratio_plot.getViewBox().sceneBoundingRect()
    energy_rect = plot.energy_plot.getViewBox().sceneBoundingRect()
    assert ratio_rect.top() == pytest.approx(matrix_rect.top())
    assert ratio_rect.bottom() == pytest.approx(matrix_rect.bottom())
    assert energy_rect.left() == pytest.approx(matrix_rect.left())
    assert energy_rect.right() == pytest.approx(matrix_rect.right())
    assert plot.ratio_plot.viewRange()[1] == pytest.approx([-1.0, 1.0])
    assert plot.energy_plot.viewRange()[0] == pytest.approx([0.0, 1_000_000.0])

    interface_background = plot.palette().color(QPalette.ColorRole.Window)
    for widget in (plot._matrix_widget, plot._ratio_widget, plot._energy_widget):
        assert widget.backgroundBrush().color() == interface_background
        assert (
            widget.getViewBox().background.brush().color().name().upper()
            == theme.colors().plot_background.upper()
        )

    plot._energy_widget.underMouse = lambda: True
    key = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_L,
        Qt.KeyboardModifier.NoModifier,
    )
    assert plot.eventFilter(plot._energy_widget, key)
    assert plot._energy_log_y
    assert plot.eventFilter(plot._energy_widget, key)
    assert not plot._energy_log_y


def test_worker_reconstructs_indexed_ndma_without_retaining_frames(tmp_path: Path) -> None:
    path = tmp_path / "waveforms.bin"
    frame_samples = 12
    header = FILE_HEADER_STRUCT.pack(
        FILE_MAGIC,
        FILE_VERSION,
        0,
        0,
        0.0,
        frame_samples,
    )
    first = np.asarray((100, 100, 100, 90, 70, 80, 90, 100), dtype="<i2")
    second = np.asarray((100, 100, 100, 80, 40, 60, 80, 100), dtype="<i2")
    path.write_bytes(
        header
        + struct.pack("<Q", 1)
        + first.tobytes()
        + struct.pack("<Q", 2)
        + second.tobytes()
    )
    index = build_waveform_file_index(path)
    settings = WaveformPsdSettings(
        baseline_start=0,
        baseline_end=3,
        gate_start=3,
        short_end=5,
        long_end=8,
        polarity=-1,
        energy_bins=32,
        energy_range=(0.0, 1000.0),
        ratio_bins=32,
        ratio_range=(-0.1, 1.0),
    )
    results: list[WaveformPsdResult] = []
    worker = WaveformPsdWorker(index, source_index=0, settings=settings)
    worker.loaded.connect(results.append)

    worker.run()

    assert len(results) == 1
    assert results[0].statistics.received == 2
    assert results[0].statistics.accepted == 2
    assert int(results[0].matrix.sum()) == 2


def test_waveform_workbench_indexes_and_reconstructs_ndma(
    tmp_path: Path,
    qtbot: QtBot,
) -> None:
    path = tmp_path / "workbench.bin"
    frame_samples = 12
    header = FILE_HEADER_STRUCT.pack(
        FILE_MAGIC,
        FILE_VERSION,
        0,
        0,
        0.0,
        frame_samples,
    )
    samples = np.asarray((100, 100, 100, 90, 60, 70, 90, 100), dtype="<i2")
    path.write_bytes(header + struct.pack("<Q", 1) + samples.tobytes())
    dialog = WaveformAnalysisDialog()
    qtbot.addWidget(dialog)

    dialog.open_path(path)
    qtbot.waitUntil(lambda: dialog._index_thread is None, timeout=5000)

    assert dialog._reader is not None
    assert dialog.frame_spin.maximum() == 0
    assert dialog.close_file_action.isEnabled()
    assert dialog.windowFilePath() == str(path)
    assert dialog.windowTitle().endswith(f"— {path.name}")
    assert "Qlong" in dialog.preview_status.text()
    assert dialog.raw_curve.opts["stepMode"] == "right"
    assert dialog.oriented_curve.opts["stepMode"] == "right"
    assert dialog.waveform_widget.minimumHeight() >= 200
    assert dialog.psd_plot.minimumHeight() >= 360
    assert dialog.psd_plot.fom_widget.copy_button.text() == "Copy table"
    assert dialog.report_button.text() == "Download report..."
    assert not dialog.report_button.isEnabled()
    assert dialog.ratio_min.value() == -1.0
    assert "20th" in dialog.auto_recalculate.toolTip()
    assert isinstance(dialog.waveform_widget.getViewBox(), ModifierZoomViewBox)

    dialog._start_analysis()
    qtbot.waitUntil(lambda: dialog._analysis_thread is None, timeout=5000)

    assert int(dialog.psd_plot._matrix.sum()) == 1
    assert "PSD complete" in dialog.status.text()
    indexed = dialog._last_psd_result
    assert indexed is not None and indexed.event_frames.size == 1
    dialog.histogram_only.setChecked(True)
    dialog._start_analysis()
    qtbot.waitUntil(lambda: dialog._analysis_thread is None, timeout=5000)
    compact = dialog._last_psd_result
    assert compact is not None and compact.statistics == indexed.statistics
    np.testing.assert_array_equal(compact.matrix, indexed.matrix)
    assert not (compact.event_frames.size or compact.event_energy.size or compact.event_ratio.size)
    assert not dialog.cluster_selection.has_events
    dialog.histogram_only.setChecked(False)

    dialog._request_sparse_analysis()
    qtbot.waitUntil(lambda: dialog._analysis_thread is None, timeout=5000)
    assert "Sparse PSD preview complete" in dialog.status.text()

    energy_low, energy_high = dialog.psd_plot._energy_range
    selected_energy_region = (
        energy_low + 0.3 * (energy_high - energy_low),
        energy_low + 0.6 * (energy_high - energy_low),
    )
    dialog.psd_plot.energy_region.setRegion(selected_energy_region)
    dialog._on_gate_moved()
    assert dialog._auto_preview_timer.isActive()
    dialog._on_gate_change_finished()
    assert not dialog._auto_preview_timer.isActive()
    qtbot.waitUntil(lambda: dialog._analysis_thread is None, timeout=5000)
    assert "PSD complete" in dialog.status.text()
    assert dialog.psd_plot.energy_region.getRegion() == pytest.approx(selected_energy_region)

    ratio_edges = np.linspace(-0.2, 0.8, 257)
    ratio = (ratio_edges[:-1] + ratio_edges[1:]) * 0.5
    expectation = (
        8.0
        + 260.0 * np.exp(-0.5 * np.square((ratio - 0.12) / 0.035))
        + 180.0 * np.exp(-0.5 * np.square((ratio - 0.48) / 0.055))
    )
    matrix = np.random.default_rng(15).poisson(expectation, size=(32, 256))
    dialog.psd_plot.set_data(
        matrix,
        energy_range=(0.0, 32.0),
        ratio_range=(-0.2, 0.8),
    )
    dialog.psd_plot.energy_region.setRegion((0.0, 32.0))
    dialog.psd_plot._render_projections()
    dialog.psd_plot.fom_widget.fit_region.setRegion((-0.05, 0.65))
    dialog.psd_plot.fom_widget.centroid_lines[0].setPos(0.1)
    dialog.psd_plot.fom_widget.centroid_lines[1].setPos(0.5)
    assert dialog.psd_plot.fom_widget.fit_current_projection() is not None
    assert dialog.report_button.isEnabled()
    assert dialog.optimize_button.isEnabled()
    assert "short- and long-gate endpoints" in dialog.optimize_button.toolTip()

    dialog.close_file_action.trigger()
    assert dialog.windowFilePath() == ""
    assert dialog.windowTitle() == "Waveform Analysis Workbench — No file loaded"
    assert not dialog.close_file_action.isEnabled()
    assert not dialog.optimize_button.isEnabled()


def test_waveform_worker_is_deleted_by_its_finished_thread(
    tmp_path: Path,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "worker-lifetime.bin"
    frame_samples = 12
    header = FILE_HEADER_STRUCT.pack(
        FILE_MAGIC,
        FILE_VERSION,
        0,
        0,
        0.0,
        frame_samples,
    )
    samples = np.asarray((100, 100, 100, 90, 60, 70, 90, 100), dtype="<i2")
    path.write_bytes(header + struct.pack("<Q", 1) + samples.tobytes())

    class BlockingWorker(BaseWorker):
        progress = Signal(object, object)
        loaded = Signal(object)
        cancelled = Signal()

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            super().__init__()
            self.release = threading.Event()

        def run(self) -> None:
            assert self.release.wait(5)
            self.finished.emit()

        def stop(self) -> None:
            self.release.set()

    finish_threads: list[QThread] = []

    class TrackingDialog(WaveformAnalysisDialog):
        def _analysis_thread_finished(self) -> None:
            finish_threads.append(QThread.currentThread())
            super()._analysis_thread_finished()

    dialog = TrackingDialog()
    qtbot.addWidget(dialog)
    dialog.open_path(path)
    qtbot.waitUntil(lambda: dialog._index_thread is None, timeout=5000)
    monkeypatch.setattr(waveform_dialog_module, "WaveformPsdWorker", BlockingWorker)

    dialog._start_analysis()
    worker = dialog._analysis_worker
    assert isinstance(worker, BlockingWorker)
    destroyed: list[bool] = []
    worker.destroyed.connect(lambda: destroyed.append(True))
    worker.release.set()

    qtbot.waitUntil(lambda: dialog._analysis_thread is None, timeout=5000)

    assert destroyed == [True]
    assert finish_threads == [dialog.thread()]


def test_worker_threads_retire_without_relying_on_qt_sender(
    tmp_path: Path, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On GitHub's Linux runners the queued finish slot sometimes got None from
    # QObject.sender(): the index thread then never quit and the dialog waited
    # forever (the CI stack dump showed no live worker thread). Each thread
    # must be retired from what was bound at wiring time.
    path = tmp_path / "sender-free.bin"
    samples = np.asarray((100, 100, 100, 90, 60, 70, 90, 100), dtype="<i2")
    path.write_bytes(
        FILE_HEADER_STRUCT.pack(FILE_MAGIC, FILE_VERSION, 0, 0, 0.0, 12)
        + struct.pack("<Q", 1) + samples.tobytes()
    )
    monkeypatch.setattr(WaveformAnalysisDialog, "sender", lambda _self: None)
    dialog = WaveformAnalysisDialog()
    qtbot.addWidget(dialog)
    dialog.open_path(path)
    qtbot.waitUntil(lambda: dialog._index_thread is None, timeout=5000)
    assert dialog._index is not None

    dialog._start_analysis()
    assert dialog._analysis_thread is not None
    qtbot.waitUntil(lambda: dialog._analysis_thread is None, timeout=5000)


@pytest.mark.parametrize(
    "outcome,action",
    [("loaded", "display"), ("failed", "display"), ("cancelled", "display"),
     ("loaded", "cancel"), ("loaded", "close")],
)
def test_psd_terminal_display_waits_for_worker_cleanup_and_discards_stale_results(
    tmp_path: Path, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
    outcome: str, action: str,
) -> None:
    path = tmp_path / "deferred-result.bin"
    samples = np.asarray((100, 100, 100, 90, 60, 70, 90, 100), dtype="<i2")
    path.write_bytes(
        FILE_HEADER_STRUCT.pack(FILE_MAGIC, FILE_VERSION, 0, 0, 0.0, 12)
        + struct.pack("<Q", 1) + samples.tobytes()
    )
    published = threading.Event()
    destroyed = threading.Event()
    result = WaveformPsdAccumulator(_settings()).result()

    class BlockingWorker(BaseWorker):
        progress = Signal(object, object)
        loaded = Signal(object)
        cancelled = Signal()

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            super().__init__()
            self.release = threading.Event()

        def run(self) -> None:
            try:
                assert QThread.currentThread() is self.thread()
                if outcome == "loaded":
                    self.loaded.emit(result)
                elif outcome == "failed":
                    self.error.emit("simulated reconstruction error")
                else:
                    self.cancelled.emit()
                published.set()
                assert self.release.wait(5)
            finally:
                self.finished.emit()

        def stop(self) -> None:
            self.release.set()

    dialog = WaveformAnalysisDialog()
    qtbot.addWidget(dialog)
    dialog.auto_recalculate.setChecked(False)
    dialog.open_path(path)
    qtbot.waitUntil(lambda: dialog._index_thread is None, timeout=5000)
    monkeypatch.setattr(waveform_dialog_module, "WaveformPsdWorker", BlockingWorker)
    displayed: list[tuple[str, bool]] = []
    original_draw = dialog.psd_plot.set_data

    def draw(*args: object, **kwargs: object) -> None:
        assert QThread.currentThread() is dialog.thread()
        displayed.append(("loaded", destroyed.is_set()))
        original_draw(*args, **kwargs)

    monkeypatch.setattr(dialog.psd_plot, "set_data", draw)
    monkeypatch.setattr(
        waveform_dialog_module.QMessageBox, "critical",
        lambda *_args: displayed.append(("failed", destroyed.is_set())),
    )
    dialog._start_analysis()
    worker = dialog._analysis_worker
    assert isinstance(worker, BlockingWorker)
    worker.destroyed.connect(destroyed.set, Qt.ConnectionType.DirectConnection)
    try:
        qtbot.waitUntil(published.is_set, timeout=5000)
        qtbot.waitUntil(lambda: dialog._analysis_outcome is not None, timeout=5000)
        assert displayed == []
        assert "cancelled." not in dialog.status.text()
        if action == "cancel":
            dialog._cancel_analysis()
        elif action == "close":
            dialog.close_file()
    finally:
        worker.release.set()
    qtbot.waitUntil(lambda: dialog._analysis_thread is None, timeout=5000)
    assert destroyed.is_set()
    if action != "display" or outcome == "cancelled":
        assert displayed == []
    else:
        assert displayed == [(outcome, True)]
    dialog.close_file()
