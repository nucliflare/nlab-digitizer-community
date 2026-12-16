"""Cross-format, offline event pairing and isolation from acquisition controls."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml
from PySide6.QtWidgets import QFileDialog, QMainWindow
from pytestqt.qtbot import QtBot

from nlab.analysis import offline_coincidence as offline
from nlab.analysis.coincidence import CoincidenceAnalyzer
from nlab.analysis.timing_validation import validate_two_channel_timing
from nlab.hardware.digitizer.dma import IIO_LM_FILE_VERSION, _file_header_bytes
from nlab.hardware.digitizer.iio_listmode import (
    IIO_LM_EVENT_DTYPE,
    MARKER_CFD_VALID,
    VDPP_ZC_CALC_SCHEMA,
)
from nlab.hardware.digitizer.mca_capture import McaCaptureWriter, McaDmaOutputMode
from nlab.ui.ui_main_window import Ui_MainWindow
from nlab.views.offline_coincidence_dialog import OfflineCoincidenceDialog


def _events(channel: int) -> np.ndarray:
    events = np.zeros(1024, dtype=IIO_LM_EVENT_DTYPE)
    events["timestamp"][0] = 1
    events["marker"][0] = 0xc0
    events["timestamp"][1:4] = np.array([100, 200, 300]) + channel
    events["marker"][1:4] = MARKER_CFD_VALID
    events["trapezoid_energy"][1:4] = [400, 800, 1200]
    events["zc_offset"][1:4] = [1, 0, 3]
    events["zc_estimation"][1:4] = -2048 * channel
    return events


def _pair(folder: Path, suffix: str = ".bin") -> Path:
    names = {f"ch{i}": f"ch{i}{suffix}" for i in range(2)}
    for ch, name in enumerate(names.values()):
        path = folder / name
        config = (
            f"connection:\n  ip: 192.0.2.1\nmeasurement:\n  channel: {ch}\n"
            "  coincidence:\n    session_id: same\n"
        )
        events = _events(ch)
        if suffix == ".bin":
            path.write_bytes(
                _file_header_bytes(ch, version=IIO_LM_FILE_VERSION) + events.tobytes()
            )
            path.with_suffix(".yaml").write_text(config, encoding="utf-8")
        else:
            mode = McaDmaOutputMode.HDF5 if suffix == ".h5" else McaDmaOutputMode.ROOT
            writer = McaCaptureWriter(
                path=path, mode=mode, configuration_yaml=config, binary_header=b""
            )
            writer.append(b"", events)
            writer.close(complete=True)
    manifest = folder / "test_session.yaml"
    manifest.write_text(yaml.safe_dump({
        "kind": "two_channel_coincidence_session", "session_id": "same",
        "status": "complete", "files": names,
        "analysis": {
            "timing_source": VDPP_ZC_CALC_SCHEMA,
            "channel_delay_ch1_minus_ch0_ns": 7.75,
            "filter_zero_zc_offset": True, "fit_y0": False,
            "roi_bins": {"ch0": [50, 350]}, "window_ns": [-10, 10],
        },
    }), encoding="utf-8")
    return manifest


@pytest.mark.parametrize("suffix", [".bin", ".h5", ".root"])
def test_offline_matches_online_across_block_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str,
) -> None:
    if suffix == ".root":
        pytest.importorskip("uproot")
    pair = offline.load_pair(_pair(tmp_path, suffix))
    assert pair.recorded.roi_ch0 == (50, 350)
    assert pair.recorded.fine_timing and not pair.recorded.fit_y0
    monkeypatch.setattr(offline, "_BLOCK", 2)
    progress: list[int] = []
    result = offline.analyze_pair(pair, pair.recorded, progress=progress.append)
    assert progress[-1] == 100
    assert result.snapshot.pairs == 2
    assert result.snapshot.zero_offset_rejected == (1, 1)
    reference = CoincidenceAnalyzer(pair.recorded)
    for channel in range(2):
        reference.add_batch(channel, _events(channel))
    reference.finish()
    expected = reference.snapshot()
    for key in vars(expected):
        np.testing.assert_array_equal(getattr(result.snapshot, key), getattr(expected, key))
    unfiltered = offline.analyze_pair(pair, replace(pair.recorded, filter_zero_zc_offset=False))
    assert unfiltered.snapshot.pairs == 3
    timing = validate_two_channel_timing(*pair.files)
    assert timing.channel_a.first_tick == 100
    assert timing.channel_a.usable_events == 3
    assert timing.peak_delay_ns == 8


def test_reject_foreign_session_changed_file_partial_or_missing_start(tmp_path: Path) -> None:
    manifest = _pair(tmp_path)
    pair = offline.load_pair(*offline.load_pair(manifest).files)
    with pytest.raises(InterruptedError):
        offline.analyze_pair(pair, pair.recorded, cancelled=lambda: True)
    source = pair.files[0]
    metadata = source.with_suffix(".yaml")
    text = metadata.read_text(encoding="utf-8")
    metadata.write_text(text.replace("same", "other"), encoding="utf-8")
    with pytest.raises(ValueError, match="different coincidence sessions"):
        offline.load_pair(manifest)
    metadata.write_text(text, encoding="utf-8")
    source.write_bytes(source.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed"):
        offline.analyze_pair(pair, pair.recorded)
    with pytest.raises(ValueError, match="incomplete"):
        offline.load_pair(manifest)
    events = _events(0)
    events["charge_energy"][0] = 1
    source.write_bytes(_file_header_bytes(0, version=IIO_LM_FILE_VERSION) + events.tobytes())
    with pytest.raises(ValueError, match="START"):
        offline.analyze_pair(offline.load_pair(manifest), pair.recorded)


def test_open_recalculate_export_and_cancel(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = QMainWindow()
    ui = Ui_MainWindow()
    ui.setupUi(window)
    qtbot.addWidget(window)
    assert ui.actionOfflineCoincidence in ui.menuTools.actions()
    dialog = OfflineCoincidenceDialog()
    qtbot.addWidget(dialog)
    dialog.show()
    path = _pair(tmp_path)
    original = path.read_bytes()
    dialog.open_pair(path)
    qtbot.waitUntil(lambda: not dialog._job.busy, timeout=10000)
    assert dialog.analysis_result is not None, dialog.status.text()
    assert dialog.analysis_result.snapshot.pairs == 2
    dialog.filter_zc.setChecked(False)
    dialog.run_button.click()
    qtbot.waitUntil(lambda: not dialog._job.busy)
    assert dialog.analysis_result.snapshot.pairs == 3
    dialog.tabs.setCurrentIndex(1)
    dialog.mode.setCurrentIndex(2)
    assert dialog.image.image.shape == (512, 512)
    output = tmp_path / "matrix.h5"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(output), "HDF5"))
    dialog.save.click()
    qtbot.waitUntil(lambda: not dialog._export.busy)
    with h5py.File(output) as capture:
        assert int(capture["prompt_counts"][:].sum()) == 3
        assert json.loads(capture.attrs["metadata_json"])["session_id"] == "same"
    dialog.restore()
    assert dialog.filter_zc.isChecked()
    dialog.run_button.click()
    dialog.cancel_button.click()
    assert not dialog._job.busy
    assert dialog.analysis_result.snapshot.pairs == 3
    assert path.read_bytes() == original
    assert dialog.pair is not None
    recorded = replace(dialog.pair.recorded, low_q=-8193, high_q=8193)
    dialog.pair = replace(dialog.pair, recorded=recorded)
    dialog.restore()
    assert dialog._settings(dialog.pair) == recorded


def test_converted_pair_keeps_continuity_verdict(tmp_path: Path) -> None:
    from nlab.utils.dma_converter import convert_listmode

    _pair(tmp_path)
    a, b = tmp_path / "ch0.h5", tmp_path / "ch1.h5"
    for path in (a, b):
        convert_listmode(path.with_suffix(".bin"), path)
    pair = offline.load_pair(a, b)
    assert offline.analyze_pair(pair, pair.recorded).snapshot.pairs == 3
    with h5py.File(a, "r+") as data:
        data.attrs["capture_metadata_json"] = json.dumps({
            "channel_index": 0, "records": 1024, "continuity_valid": False,
        })
    with pytest.raises(ValueError, match="incomplete"):
        offline.load_pair(a, b)
