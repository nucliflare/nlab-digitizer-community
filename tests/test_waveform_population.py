from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from nlab.analysis import waveform_population as population
from nlab.analysis.waveform_file import build_waveform_file_index
from nlab.analysis.waveform_population import PopulationRequest, compute_population
from nlab.analysis.waveform_psd import WaveformPsdSettings
from nlab.hardware.digitizer.dma import FILE_HEADER_STRUCT, FILE_MAGIC
from nlab.help.context import resolve_context
from nlab.utils.dma_converter import convert_scope
from nlab.views import waveform_population_panel
from nlab.views.waveform_analysis_dialog import WaveformAnalysisDialog


def _capture(path: Path, rows: np.ndarray) -> None:
    with path.open("wb") as stream:
        stream.write(FILE_HEADER_STRUCT.pack(FILE_MAGIC, 1, 0, 0, 0.0, rows.shape[1] + 4))
        for i, row in enumerate(rows):
            stream.write(struct.pack("<Q", i))
            stream.write(row.astype("<i2").tobytes())


_GATES = WaveformPsdSettings(0, 4, 4, 9, 14, -1)
# The later pulse is deliberately taller than the primary.
_PULSE = np.array([0, 0, 0, 0, 10, 30, 40, 20, 10, 5, 0, 0, 100, 0, 0, 0])


@pytest.mark.parametrize("hdf5", [False, True])
def test_alignment_preserves_secondary_pulses_and_uses_only_common_time(
    tmp_path: Path, hdf5: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "pairs.bin"
    delayed = np.r_[0, _PULSE[:-1]]
    _capture(path, np.stack([100 - _PULSE, _PULSE, -1000 - 2 * delayed, np.zeros(16)]))
    if hdf5:
        convert_scope(path, path.with_suffix(".h5"))
        path = path.with_suffix(".h5")
        # A sparse selection crossing the read budget must still use batches.
        monkeypatch.setattr(population, "_BATCH_VALUES", 48)

        def no_single_reads(*_args: object) -> None:
            pytest.fail("Sparse HDF5 selection decompressed individual frames")

        monkeypatch.setattr(population.MappedWaveformFile, "frame", no_single_reads)
    before = path.read_bytes()
    req = PopulationRequest(build_waveform_file_index(path), 0, np.array([0, 2, 3]),
                            _GATES, "overlay", "peak")
    peak = compute_population(req)
    assert (peak.count, peak.unresolved, peak.first, peak.width) == (2, 1, -6, 15)
    np.testing.assert_array_equal(peak.traces, np.stack([_PULSE[:-1], 2 * _PULSE[:-1]]))
    fraction = compute_population(replace(req, alignment="fraction"))
    assert (fraction.first, fraction.width) == (-4, 14)
    expected = (_PULSE[1:] + _PULSE[:-1])[:-1] / 2
    np.testing.assert_allclose(fraction.traces, [expected, 2 * expected])
    trigger = compute_population(replace(req, alignment="threshold", threshold=20))
    np.testing.assert_allclose(trigger.traces[:, -trigger.first], 20)
    assert trigger.unresolved == 1
    with pytest.raises(ValueError, match="No alignment"):
        compute_population(replace(req, alignment="threshold", threshold=99))
    assert path.read_bytes() == before


def test_tiled_percentiles_and_density_include_every_selected_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "events.bin"
    pulses = np.arange(1, 13)[:, None] * _PULSE
    raw = 500 - pulses
    raw[:, 0] += 11
    _capture(path, raw)
    # Force multiple reads, percentile tiles, and compressed time bins on tiny data.
    monkeypatch.setattr(population, "_CACHE_VALUES", 1)
    monkeypatch.setattr(population, "_BATCH_VALUES", 32)
    monkeypatch.setattr(population, "_STAT_VALUES", 19)
    monkeypatch.setattr(population, "_TIME_BINS", 5)
    frames = np.array([0, 2, 3, 5, 11])
    req = PopulationRequest(build_waveform_file_index(path), 0, frames,
                            replace(_GATES, baseline_method="mean"), "statistics")
    expected = 502.75 - raw[frames]
    result = compute_population(req)
    np.testing.assert_allclose(result.mean, expected.mean(axis=0))
    np.testing.assert_allclose([result.lower, result.median, result.upper],
                               np.percentile(expected, [10, 50, 90], axis=0))
    density = compute_population(replace(req, mode="persistence"))
    assert density.count == len(frames)
    times = np.tile(np.arange(16), len(frames))
    reference = np.histogram2d(
        expected.ravel(), times, bins=(512, 5), range=(density.amplitude_range, (-.5, 15.5)),
    )[0]
    np.testing.assert_array_equal(density.density, reference)
    checks = 0

    def cancel() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 3

    with pytest.raises(InterruptedError):
        compute_population(req, cancel)
    path.rename(tmp_path / "closed.bin")


def test_variable_caen_frames_keep_common_aligned_tail_and_skip_short(tmp_path: Path) -> None:
    path = tmp_path / "caen.bin"
    payload = struct.pack("<H", 0xCAED)
    for i, pulse in enumerate((_PULSE, _PULSE[:10], np.r_[0, 0, _PULSE])):
        payload += struct.pack("<HHQHHIBi", 1, 2, i, 50, 25, 0, 7, len(pulse))
        payload += (-pulse).astype("<i2").tobytes()
    path.write_bytes(payload)
    req = PopulationRequest(build_waveform_file_index(path), 0, range(3), _GATES,
                            "statistics", "peak")
    stats = compute_population(req)
    assert stats.too_short == 1 and stats.count == 2 and stats.first == -6
    np.testing.assert_array_equal(stats.mean, _PULSE)


def test_group_views_follow_psd_selection_and_ignore_cancelled_jobs(
    tmp_path: Path, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "groups.bin"
    pulses = np.arange(1, 65)[:, None] * _PULSE
    pulses[::2] *= 3
    _capture(path, 100 - pulses)
    dialog = WaveformAnalysisDialog()
    qtbot.addWidget(dialog)
    dialog.auto_recalculate.setChecked(False)
    panel = dialog.population
    for control in (panel.mode, panel.alignment, panel.widget):
        assert resolve_context(control).topic == "waveform-clusters"
    assert not panel.mode.isEnabled()
    dialog.open_path(path)
    qtbot.waitUntil(lambda: dialog._index_thread is None)
    dialog.polarity_combo.setCurrentIndex(dialog.polarity_combo.findData(-1))
    dialog.baseline_region.setRegion((0, 8))
    dialog.gate_start_line.setPos(8)
    dialog.short_end_line.setPos(18)
    dialog.long_end_line.setPos(28)
    gates = dialog._gate_indices()
    assert panel.mode.currentText() == "Single"
    panel.mode.setCurrentText("Overlay")
    qtbot.waitUntil(lambda: panel.stack.currentWidget() is panel.widget)
    assert sum(c.isVisible() for c in panel.overlays) == 50
    np.testing.assert_array_equal(panel.overlays[0].yData, pulses[0])
    panel.show_single()
    dialog._start_analysis()
    qtbot.waitUntil(lambda: dialog._analysis_thread is None)
    selection = dialog.cluster_selection
    selection.add_region("rectangle")
    selection._roi.setPos((0, 0))
    selection._roi.setSize((1721, 1))
    selection.apply_selection()
    expected = np.flatnonzero(pulses.sum(axis=1) <= 1721)
    np.testing.assert_array_equal(selection._selected, expected)
    selection.next_button.click()
    panel.mode.setCurrentText("Overlay")
    panel.events.setValue(2)
    panel.alignment.setCurrentIndex(panel.alignment.findData("peak"))
    qtbot.waitUntil(lambda: panel.stack.currentWidget() is panel.widget)
    assert sum(c.isVisible() for c in panel.overlays) == 2
    x, y = panel.overlays[1].getData()
    assert x[6] == 0
    np.testing.assert_array_equal(y, pulses[expected[2]])
    selection.next_button.click()
    qtbot.waitUntil(lambda: panel.stack.currentWidget() is panel.widget)
    np.testing.assert_array_equal(panel.overlays[0].yData, pulses[expected[2]])

    panel.mode.setCurrentText("Statistics")
    qtbot.waitUntil(lambda: panel.stack.currentWidget() is panel.widget)
    assert panel.all_events.isChecked() and panel.band.isVisible()
    selection.previous_button.click()
    assert not panel._timer.isActive()  # Navigating in All keeps the same population.
    selection.next_button.click()
    np.testing.assert_allclose(panel.mean.yData, pulses[expected].mean(axis=0))
    np.testing.assert_allclose(panel.median.yData, np.median(pulses[expected], axis=0))
    panel.mode.setCurrentText("Persistence")
    qtbot.waitUntil(lambda: panel.stack.currentWidget() is panel.widget)
    assert panel.image.isVisible() and not panel.band.isVisible()
    np.testing.assert_allclose(np.expm1(panel.image.image).sum(axis=0), len(expected))
    assert dialog._gate_indices() == gates
    np.testing.assert_array_equal(selection._selected, expected)
    assert dialog.frame_spin.value() == expected[2]
    panel.show_single()
    assert panel.stack.currentWidget() is dialog.waveform_widget

    started, cancelled = Event(), Event()

    def delayed(
        request: PopulationRequest, stop: Callable[[], bool],
    ) -> population.PopulationResult:
        started.set()
        for _ in range(300):
            if stop():
                cancelled.set()
                break
            cancelled.wait(0.01)
        return compute_population(request)

    monkeypatch.setattr(waveform_population_panel, "compute_population", delayed)
    panel.mode.setCurrentText("Overlay")
    qtbot.waitUntil(started.is_set)
    selection.clear_selection()
    qtbot.waitUntil(cancelled.is_set)
    assert panel.mode.currentText() == "Single"
    assert panel.stack.currentWidget() is dialog.waveform_widget
    dialog.close_file()
    assert not panel.mode.isEnabled()
