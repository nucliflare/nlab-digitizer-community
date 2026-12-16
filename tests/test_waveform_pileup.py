"""Resolved secondary peaks, offline tagging and navigation to original frames."""

from __future__ import annotations

import csv
import struct
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog
from pytestqt.qtbot import QtBot

from nlab.analysis.waveform_file import build_waveform_file_index
from nlab.analysis.waveform_pileup import (
    Detection,
    PileupSource,
    PileupThresholds,
    compute_pileup,
    write_pileup_csv,
)
from nlab.analysis.waveform_psd import WaveformPsdSettings
from nlab.hardware.digitizer.dma import FILE_HEADER_STRUCT, FILE_MAGIC
from nlab.help.context import resolve_context
from nlab.utils.dma_converter import convert_scope
from nlab.views import waveform_pileup_panel
from nlab.views.waveform_analysis_dialog import WaveformAnalysisDialog

_GATES = WaveformPsdSettings(0, 4, 4, 9, 15, -1)
_PAIR = np.array([0, 0, 0, 0, 20, 50, 100, 60, 40, 30, 55, 35, 20, 8, 0, 0])
_SINGLE = np.array([0, 0, 0, 0, 20, 50, 100, 60, 40, 30, 25, 20, 10, 5, 0, 0])


def _capture(path: Path, rows: np.ndarray) -> None:
    with path.open("wb") as stream:
        stream.write(FILE_HEADER_STRUCT.pack(FILE_MAGIC, 1, 0, 0, 0.0, rows.shape[1] + 4))
        for i, row in enumerate(rows):
            stream.write(struct.pack("<Q", i))
            stream.write(row.astype("<i2").tobytes())


@pytest.mark.parametrize(("polarity", "hdf5"), [(-1, False), (1, True)])
def test_resolved_rise_on_tail_is_not_absolute_height(
    tmp_path: Path, polarity: int, hdf5: bool,
) -> None:
    path = tmp_path / "pairs.bin"
    stronger = _PAIR.copy()
    stronger[9:12] = [-10, 150, 100]
    noisy = _PAIR.copy()
    noisy[:4] = [-6, 6, -6, 6]
    edge = _SINGLE.copy()
    edge[14:] = [60, 70]  # Still rising at Long. No artificial fall at the next row.
    rows = np.stack([_PAIR, _SINGLE, stronger, noisy, edge, np.zeros(16), _PAIR])
    _capture(path, np.arange(len(rows))[:, None] * 123 + polarity * rows)
    if hdf5:
        convert_scope(path, path.with_suffix(".h5"))
        path = path.with_suffix(".h5")
    before = path.read_bytes()
    gates = replace(_GATES, polarity=polarity, short_end=12)
    source = PileupSource(build_waveform_file_index(path), 0, range(len(rows)), gates, 2)
    limits = PileupThresholds(ratio=0.25)
    result = compute_pileup(source, limits)
    np.testing.assert_array_equal(result.pair_frames, [0, 2, 6])
    np.testing.assert_array_equal(result.events["tag"][1:6], [
        Detection.SINGLE, Detection.PILEUP, Detection.SINGLE, Detection.SINGLE,
        Detection.NO_PRIMARY,
    ])
    np.testing.assert_allclose(result.delay_ns, [8, 8, 8])
    np.testing.assert_allclose(result.ratio, [0.25, 1.5, 0.25])
    assert result.density.sum() == 3 and result.density.max() == 2
    assert result.events["p1"][2] == 6 and result.events["p2"][2] == 10
    selected = replace(source, frames=np.array([0, 2, 5]))
    limited = compute_pileup(selected, replace(limits, ratio=0.251))
    np.testing.assert_array_equal(limited.pair_frames, [2])
    np.testing.assert_array_equal(limited.events["frame"], [0, 2, 5])
    assert not compute_pileup(source, replace(limits, delay_ns=8.01)).density.any()
    with pytest.raises(ValueError, match="No waveforms"):
        compute_pileup(replace(source, frames=range(0)), limits)
    with pytest.raises(InterruptedError):
        compute_pileup(source, limits, lambda: True)
    assert path.read_bytes() == before


def test_variable_caen_frames_and_csv_keep_unresolved_events(tmp_path: Path) -> None:
    path = tmp_path / "caen.bin"
    payload = struct.pack("<H", 0xCAED)
    for i, row in enumerate((_PAIR[:10], _PAIR, _SINGLE, np.zeros(16))):
        payload += struct.pack("<HHQHHIBi", 1, 2, i, 50, 25, 0, 7, len(row))
        payload += (-row).astype("<i2").tobytes()
    path.write_bytes(payload)
    source = PileupSource(build_waveform_file_index(path), 0, range(4), _GATES, 2.5)
    result = compute_pileup(source, PileupThresholds())
    target = tmp_path / "tags.csv"
    write_pileup_csv(target, result, {"Review, later": np.array([1])})
    with target.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["detection"] for r in rows] == ["too_short", "pileup", "single", "no_primary"]
    assert rows[1]["manual_tag"] == "Review, later" and rows[1]["frame"] == "1"
    assert rows[1]["board"] == "1" and rows[1]["channel"] == "2"
    assert float(rows[1]["delta_t_ns"]) == 10 and float(rows[1]["a2_adc"]) == 25
    assert rows[2]["a2_adc"] == "" and rows[3]["p1_sample"] == ""
    before = target.read_bytes()
    with pytest.raises(InterruptedError):
        write_pileup_csv(target, result, {}, lambda: True)
    assert target.read_bytes() == before
    with pytest.raises(ValueError, match="separate"):
        write_pileup_csv(path, result, {})
    assert path.read_bytes() == payload


def _open(tmp_path: Path, qtbot: QtBot) -> WaveformAnalysisDialog:
    path = tmp_path / "events.bin"
    stronger = _PAIR.copy()
    stronger[10] = 100
    rows = np.stack([_SINGLE, _PAIR, _PAIR, _PAIR, stronger, _SINGLE, _PAIR, _PAIR])
    _capture(path, 200 - rows)
    dialog = WaveformAnalysisDialog()
    qtbot.addWidget(dialog)
    dialog.auto_recalculate.setChecked(False)
    dialog.open_path(path)
    qtbot.waitUntil(lambda: dialog._index_thread is None)
    dialog.polarity_combo.setCurrentIndex(dialog.polarity_combo.findData(-1))
    dialog.baseline_region.setRegion((0, 8))
    dialog.gate_start_line.setPos(8)
    dialog.short_end_line.setPos(18)
    dialog.long_end_line.setPos(30)
    dialog.event_stride.setValue(2)
    return dialog


def test_pileup_map_narrows_psd_group_without_changing_original_selection(
    tmp_path: Path, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = _open(tmp_path, qtbot)
    dialog._start_analysis()
    qtbot.waitUntil(lambda: dialog._analysis_thread is None)
    psd = dialog.cluster_selection
    psd.add_region("rectangle")
    psd._roi.setPos((400, 0))
    psd._roi.setSize((200, 1))
    psd.apply_selection()
    np.testing.assert_array_equal(psd._selected, [2, 4, 6])
    panel = dialog.pileup_panel
    dialog.analysis_tabs.setCurrentWidget(panel)
    original = dialog._gate_indices()
    panel.gates_button.click()
    assert dialog._gate_indices() == original and "Clear the PSD" in panel.status.text()
    panel.run_button.click()
    qtbot.waitUntil(lambda: panel.result is not None)
    np.testing.assert_array_equal(panel.result.pair_frames, [2, 4, 6])
    assert np.expm1(panel.image.image).sum() == pytest.approx(3)
    selection = panel.selection
    assert resolve_context(panel.run_button).topic == "waveform-pileup"
    assert resolve_context(selection.rectangle_button).topic == "waveform-pileup"
    assert not dialog._menu_button_actions[psd.rectangle_button].isVisible()
    dialog._menu_button_actions[selection.rectangle_button].trigger()
    selection._roi.setPos((7, 0.2))
    selection._roi.setSize((2, 0.1))
    selection.apply_selection()
    np.testing.assert_array_equal(panel.selected, [2, 6])
    panel.zoom.click()
    qtbot.waitUntil(lambda: panel.inset.image is not None)
    assert np.expm1(panel.inset.image).sum() == pytest.approx(2)
    panel.reset.click()
    assert panel.inset.image is None
    assert [m.value() for m in panel.markers] == [12, 20]
    assert all(m.isVisible() for m in panel.markers)
    panel.tag.setCurrentText("Delayed")
    panel.tag_group.click()
    selection.next_button.click()
    assert dialog.frame_spin.value() == 6 and "Delayed" in panel.detail.text()
    assert psd.match_spin.value() == 3
    panel.tag.setCurrentText("Review")
    panel.tag_frame.click()
    dialog.population.mode.setCurrentText("Statistics")
    qtbot.waitUntil(lambda: dialog.population.band.isVisible())
    np.testing.assert_array_equal(dialog.population.mean.yData, _PAIR)
    dialog.analysis_tabs.setCurrentIndex(0)
    assert dialog._menu_button_actions[psd.rectangle_button].isVisible()
    assert dialog.population.mode.currentText() == "Single"
    assert not any(m.isVisible() for m in panel.markers)
    np.testing.assert_array_equal(psd._selected, [2, 4, 6])
    dialog.analysis_tabs.setCurrentWidget(panel)
    panel.ratio.setValue(12)
    assert panel.result is None and not panel.export_button.isEnabled()
    panel.run_button.click()
    qtbot.waitUntil(lambda: panel.result is not None)
    assert "Review" in panel.detail.text()
    target = tmp_path / "selection.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(target), ""))
    panel.export_button.click()
    qtbot.waitUntil(lambda: panel.export_button.isEnabled())
    with target.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["manual_tag"] for r in rows] == ["Delayed", "", "Review"]
    selection.add_region("rectangle")
    selection._roi.setPos((50, 0))
    selection.apply_selection()
    assert not panel.tag_frame.isEnabled() and not dialog.raw_curve.isVisible()
    selection.clear_selection()
    assert dialog.raw_curve.isVisible()
    psd._roi.setPos((2000, 0))
    psd.apply_selection()
    panel.run_button.click()
    assert panel.result is None and "no waveforms" in panel.status.text()
    dialog.close_file()


def test_early_pulse_gate_suggestion_is_explicit_and_uses_first_peak(
    tmp_path: Path, qtbot: QtBot,
) -> None:
    dialog = _open(tmp_path, qtbot)
    dialog.frame_spin.setValue(2)
    dialog.baseline_region.setRegion((0, 2))
    dialog.gate_start_line.setPos(14)
    before = dialog._gate_indices()
    panel = dialog.pileup_panel
    dialog.analysis_tabs.setCurrentWidget(panel)
    panel.run_button.click()
    qtbot.waitUntil(lambda: panel.result is not None)
    assert "zero RMS" in panel.status.text()
    assert dialog._gate_indices() == before
    panel.gates_button.click()
    assert panel.result is None
    low, high, start, short, end = dialog._gate_indices()
    assert 2 <= high - low <= 4 and high <= start <= 6 < short <= 10
    assert end == len(_PAIR)
    panel.run_button.click()
    qtbot.waitUntil(lambda: panel.result is not None)
    np.testing.assert_array_equal(panel.result.pair_frames, [2, 4, 6])
    assert "zero RMS" not in panel.status.text()
    dialog.close_file()


def test_strided_scan_cancels_on_gate_change(
    tmp_path: Path, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = _open(tmp_path, qtbot)
    dialog.maximum_events.setValue(3)
    panel = dialog.pileup_panel
    dialog.analysis_tabs.setCurrentWidget(panel)
    panel.run_button.click()
    qtbot.waitUntil(lambda: panel.result is not None)
    np.testing.assert_array_equal(panel.result.events["frame"], [0, 2, 4])
    panel.selection.all_button.click()
    assert dialog.frame_spin.value() == 2
    assert dialog.frame_spin.isReadOnly()
    started, cancelled = Event(), Event()

    def delayed(source, limits, stop):
        started.set()
        for _ in range(200):
            if stop():
                cancelled.set()
                break
            cancelled.wait(0.01)
        return compute_pileup(source, limits)

    monkeypatch.setattr(waveform_pileup_panel, "compute_pileup", delayed)
    panel.run_button.click()
    qtbot.waitUntil(started.is_set)
    dialog.short_end_line.setPos(20)
    qtbot.waitUntil(cancelled.is_set)
    assert panel.result is None and not panel.selection.has_events
    assert not dialog.frame_spin.isReadOnly()
    assert not any(m.isVisible() for m in panel.markers)
    dialog.close_file()
