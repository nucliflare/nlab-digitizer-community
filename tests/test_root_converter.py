from __future__ import annotations

import builtins
import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import uproot
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox
from pytestqt.qtbot import QtBot

from nlab.app import MainAppWindow
from nlab.hardware.digitizer.dma import (
    _EVENT_DTYPE,
    _LM_EVENT_DTYPE,
    FILE_HEADER_STRUCT,
    FILE_MAGIC,
    IIO_LM_FRAME_RECORDS,
)
from nlab.ui.ui_main_window import Ui_MainWindow
from nlab.utils import root_converter
from nlab.utils.root_converter import ConversionCancelledError, convert_binary_to_root
from nlab.views import root_conversion_dialog
from nlab.views.log_panel import LogConsole
from nlab.views.root_conversion_dialog import RootConversionDialog


def _capture(path: Path, payload: bytes, *, version: int = 1, frame_samples: int = 0) -> None:
    path.write_bytes(FILE_HEADER_STRUCT.pack(FILE_MAGIC, version, 1, 0, 123.5, frame_samples)
                     + payload)


def _events(version: int, count: int) -> np.ndarray:
    events = np.zeros(count, dtype=_EVENT_DTYPE if version == 1 else _LM_EVENT_DTYPE)
    events["timestamp"] = np.arange(count, dtype=np.uint64) + 2**63
    events["marker"] = 255
    events["zc_offset"] = 200
    events["zc_estimation"] = 65535 if version == 1 else -4096
    events["short_energy" if version == 1 else "charge_energy"] = 65535
    events["energy" if version == 1 else "trapezoid_energy"] = 32768
    return events


def _sidecar(src: Path, records: int) -> dict[str, object]:
    metadata: dict[str, object] = {
        "format": "nlab-iio-mca-ndma-v2",
        "capture_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "channel_index": 1,
        "record_bytes": 16,
        "frame_records": 1024,
        "frame_bytes": 16384,
        "frames": records // 1024,
        "records": records,
        "client_record_schema": "vdpp-zc-calc-q2.14-v1",
        "continuity_valid": False,
        "list_deadtime_raw": 7,
    }
    src.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    return metadata


@pytest.mark.parametrize("version,count", [(1, 7), (2, IIO_LM_FRAME_RECORDS * 2), (1, 0), (2, 0)])
def test_listmode_root_preserves_raw_fields_and_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int, count: int,
) -> None:
    src, dst = tmp_path / "events.bin", tmp_path / "events.root"
    events = _events(version, count)
    if count:
        events[-1] = np.zeros((), dtype=events.dtype)  # padding must not be dropped
    _capture(src, events.tobytes(), version=version)
    monkeypatch.setattr(root_converter, "_BATCH_BYTES", 16384)
    progress: list[int] = []
    result = convert_binary_to_root(src, dst, progress=progress.append)
    assert result.count == count
    assert result.kind == "list-mode events"
    assert progress[0] == 0 and progress[-1] == 100
    assert progress == sorted(set(progress))
    with uproot.open(dst) as root:
        tree = root["events"]
        assert tree.classname == "TTree"
        assert tree.num_entries == count
        assert set(tree.keys()) == set(events.dtype.names or ())
        for name in events.dtype.names or ():
            values = tree[name].array(library="np")
            assert values.dtype.kind == events[name].dtype.kind
            assert values.dtype.itemsize == events[name].dtype.itemsize
            np.testing.assert_array_equal(values, events[name])
        metadata = json.loads(str(root["metadata_json"]))
        assert metadata["version"] == version
        assert metadata["channel"] == 1
        assert metadata["timestamp"] == 123.5
        assert metadata["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
        assert "8 ns ticks" in str(root["event_schema"])
        if version == 2:
            assert metadata["client_record_schema"] == "unqualified-opaque[16]"


@pytest.mark.parametrize("count", [0, 3])
def test_waveform_root_preserves_fixed_arrays_and_uint64_timestamps(
    tmp_path: Path, count: int,
) -> None:
    src, dst = tmp_path / "scope.bin", tmp_path / "scope.root"
    frames = np.zeros(count, dtype=[("timestamp", "<u8"), ("samples", "<i2", (5,))])
    frames["timestamp"] = np.arange(count, dtype=np.uint64) + 2**63
    frames["samples"] = [-32768, -1, 0, 1, 32767]
    _capture(src, frames.tobytes(), frame_samples=9)
    assert convert_binary_to_root(src, dst).count == count
    with uproot.open(dst) as root:
        tree = root["waveforms"]
        assert tree.classname == "TTree"
        assert tree.num_entries == count
        np.testing.assert_array_equal(tree["samples"].array(library="np"), frames["samples"])
        np.testing.assert_array_equal(tree["timestamp"].array(library="np"), frames["timestamp"])
        metadata = json.loads(str(root["metadata_json"]))
        assert metadata["samples_per_frame"] == 5
        assert metadata["sample_period_ns"] is None


def test_root_embeds_verified_iio_diagnostics_and_configuration(tmp_path: Path) -> None:
    src, dst = tmp_path / "events.bin", tmp_path / "events.root"
    _capture(src, _events(2, 1024).tobytes(), version=2)
    metadata = _sidecar(src, 1024)
    config = "connection:\n  ip: 10.0.0.1\nmeasurement:\n  channel: 1\n"
    src.with_suffix(".yaml").write_text(config, encoding="utf-8")
    convert_binary_to_root(src, dst)
    with uproot.open(dst) as root:
        assert json.loads(str(root["capture_metadata_json"])) == metadata
        assert str(root["configuration_yaml"]) == config
        assert json.loads(str(root["metadata_json"]))["client_record_schema"] == (
            "vdpp-zc-calc-q2.14-v1"
        )
    # The converted raw branches remain usable by the existing PSD reader.
    from nlab.analysis.psd_file import inspect_psd_event_file, iter_psd_event_batches

    assert inspect_psd_event_file(dst).channel == 1
    assert sum(len(batch) for batch in iter_psd_event_batches(dst)) == 1024


@pytest.mark.parametrize("fault", ["hash", "geometry", "json"])
def test_reject_invalid_sidecars_before_creating_output(tmp_path: Path, fault: str) -> None:
    src, dst = tmp_path / "events.bin", tmp_path / "events.root"
    _capture(src, _events(2, 1024).tobytes(), version=2)
    metadata = _sidecar(src, 1024)
    metadata["capture_sha256" if fault == "hash" else "records"] = "wrong"
    src.with_suffix(".json").write_text(
        "not JSON" if fault == "json" else json.dumps(metadata), encoding="utf-8",
    )
    with pytest.raises(ValueError):
        convert_binary_to_root(src, dst)
    assert not dst.exists()


@pytest.mark.parametrize("version,frame_samples,payload", [
    (3, 0, b""), (2, 8, bytes(16)), (1, 4, b""),
    (1, 0, bytes(17)), (2, 0, bytes(16)), (1, 9, bytes(19)),
])
def test_reject_bad_versions_geometry_and_partial_frames(
    tmp_path: Path, version: int, frame_samples: int, payload: bytes,
) -> None:
    src, dst = tmp_path / "bad.bin", tmp_path / "bad.root"
    _capture(src, payload, version=version, frame_samples=frame_samples)
    with pytest.raises(ValueError):
        convert_binary_to_root(src, dst)
    assert not dst.exists()


@pytest.mark.parametrize("raw", [b"", bytes(24)])
def test_reject_short_or_foreign_header(tmp_path: Path, raw: bytes) -> None:
    src, dst = tmp_path / "bad.bin", tmp_path / "bad.root"
    src.write_bytes(raw)
    with pytest.raises(ValueError):
        convert_binary_to_root(src, dst)
    assert not dst.exists()


def test_never_overwrites_source_or_existing_destination(tmp_path: Path) -> None:
    src, dst = tmp_path / "source.bin", tmp_path / "existing.root"
    _capture(src, _events(1, 1).tobytes())
    original = src.read_bytes()
    with pytest.raises(ValueError, match="different"):
        convert_binary_to_root(src, src)
    dst.write_bytes(b"existing data")
    with pytest.raises(FileExistsError):
        convert_binary_to_root(src, dst)
    assert src.read_bytes() == original
    assert dst.read_bytes() == b"existing data"


@pytest.mark.parametrize("cancel_after", [0, 1, 50])
def test_cancel_removes_only_its_incomplete_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_after: int,
) -> None:
    src, dst = tmp_path / "source.bin", tmp_path / "cancelled.root"
    _capture(src, _events(1, 10000).tobytes())
    monkeypatch.setattr(root_converter, "_BATCH_BYTES", 16384)
    stop = threading.Event()

    def progress(percent: int) -> None:
        if percent >= cancel_after:
            stop.set()

    with pytest.raises(ConversionCancelledError):
        convert_binary_to_root(src, dst, progress=progress, cancelled=stop.is_set)
    assert not dst.exists()
    assert src.exists()


def test_changed_source_is_rejected_and_partial_export_removed(tmp_path: Path) -> None:
    src, dst = tmp_path / "source.bin", tmp_path / "changed.root"
    _capture(src, _events(1, 1).tobytes())

    def change_source(percent: int) -> None:
        if percent == 30:
            src.write_bytes(src.read_bytes() + bytes(16))

    with pytest.raises(ValueError, match="Source changed"):
        convert_binary_to_root(src, dst, progress=change_source)
    assert not dst.exists()


def test_writer_error_removes_partial_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    src, dst = tmp_path / "source.bin", tmp_path / "failed.root"
    _capture(src, _events(1, 1).tobytes())
    monkeypatch.setattr(uproot, "recreate", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        convert_binary_to_root(src, dst)
    assert not dst.exists()


def test_hdf5_export_is_chunked_and_cancellation_removes_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nlab.utils import dma_converter

    src, dst = tmp_path / "input.bin", tmp_path / "output.h5"
    _capture(src, _events(2, 3072).tobytes(), version=2)
    monkeypatch.setattr(dma_converter, "_BATCH_BYTES", 16384)
    reports = []
    with pytest.raises(ConversionCancelledError):
        dma_converter.convert_binary_to_hdf5(
            src, dst, progress=reports.append, cancelled=lambda: bool(reports),
        )
    assert list(tmp_path.iterdir()) == [src]
    assert 0 < reports[0] < 100
    assert dma_converter.convert_listmode(src, dst) == 3072
    with dma_converter.h5py.File(dst) as h5:
        np.testing.assert_array_equal(h5["events"][:], _events(2, 3072))
        assert h5.attrs["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()


def test_hdf5_dialog_runs_off_the_gui_thread(qtbot, tmp_path, monkeypatch):
    main = threading.get_ident()
    seen = []
    original = root_conversion_dialog.convert_binary_to_hdf5

    def convert(*args, **kwargs):
        seen.append(threading.get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(root_conversion_dialog, "convert_binary_to_hdf5", convert)
    src, dst = tmp_path / "input.bin", tmp_path / "output.h5"
    _capture(src, _events(1, 2).tobytes())
    dialog = root_conversion_dialog.BinaryConversionDialog(src, dst, hdf5=True)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: not dialog._running)
    assert seen and seen[0] != main
    assert dialog.error == "" and dialog.conversion_result.count == 2


def test_conversion_dialog_completes_real_conversion(qtbot: QtBot, tmp_path: Path) -> None:
    src, dst = tmp_path / "source.bin", tmp_path / "source.root"
    _capture(src, _events(1, 2).tobytes())
    dialog = RootConversionDialog(src, dst)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: not dialog._running)
    assert dialog.error == ""
    assert dialog.conversion_result is not None
    assert dialog.conversion_result.count == 2
    assert not dialog._thread.isRunning()


def test_dialog_cancellation_keeps_event_loop_responsive_and_waits_for_worker(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gui_thread = threading.get_ident()
    worker_threads: list[int] = []

    def slow_convert(src: Path, dst: Path, *, progress: object, cancelled: object) -> None:
        worker_threads.append(threading.get_ident())
        assert callable(progress) and callable(cancelled)
        progress(50)
        while not cancelled():
            threading.Event().wait(0.01)
        raise ConversionCancelledError()

    monkeypatch.setattr(root_conversion_dialog, "convert_binary_to_root", slow_convert)
    dialog = RootConversionDialog(tmp_path / "source.bin", tmp_path / "cancelled.root")
    qtbot.addWidget(dialog)
    dialog._thread.progress.connect(lambda _value: dialog.reject())
    dialog.show()
    qtbot.waitUntil(lambda: not dialog._running)
    assert worker_threads and worker_threads[0] != gui_thread
    assert dialog.conversion_result is None
    assert dialog.error == ""
    assert not dialog._thread.isRunning()


def test_file_menu_and_handler_convert_without_hardware(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    ui = Ui_MainWindow()
    ui.setupUi(window)  # type: ignore[no-untyped-call]  # Generated Qt form.
    assert ui.actionConvertToRoot in ui.menuFile.actions()
    src, dst = tmp_path / "source.bin", tmp_path / "export.root"
    _capture(src, _events(1, 2).tobytes())
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(src), ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(dst), ""))
    ui.actionConvertToRoot.triggered.connect(
        lambda: MainAppWindow._on_convert_to_root(cast(MainAppWindow, window)),
    )
    ui.actionConvertToRoot.trigger()
    dialog = window.findChild(RootConversionDialog)
    assert dialog is not None and not dialog.isModal()
    ui.actionConvertToRoot.trigger()
    assert window.findChildren(RootConversionDialog) == [dialog]
    qtbot.waitUntil(lambda: window.findChild(QMessageBox) is not None)
    assert dst.exists()
    notices = window.findChildren(QMessageBox)
    assert len(notices) == 1 and not notices[0].isModal()
    assert "2 list-mode events" in notices[0].text()


@pytest.mark.parametrize("stage", ["source", "destination", "invalid"])
def test_menu_cancel_and_conversion_error_paths(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    src, dst = tmp_path / "invalid.bin", tmp_path / "export.root"
    src.write_bytes(b"not an NDMA file")
    open_dialog = Mock(return_value=("" if stage == "source" else str(src), ""))
    save_dialog = Mock(return_value=("" if stage == "destination" else str(dst), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", open_dialog)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", save_dialog)
    MainAppWindow._on_convert_to_root(cast(MainAppWindow, window))
    if stage == "invalid":
        qtbot.waitUntil(lambda: window.findChild(QMessageBox) is not None)
    assert not dst.exists()
    notices = window.findChildren(QMessageBox)
    assert len(notices) == (1 if stage == "invalid" else 0)
    assert all(item.icon() == QMessageBox.Icon.Critical for item in notices)
    if stage == "source":
        save_dialog.assert_not_called()


@pytest.mark.parametrize("close", [False, True])
def test_cancelling_dialog_before_worker_starts_is_safe(
    qtbot: QtBot, tmp_path: Path, close: bool,
) -> None:
    src, dst = tmp_path / "source.bin", tmp_path / "cancelled.root"
    _capture(src, _events(1, 1).tobytes())
    dialog = RootConversionDialog(src, dst)
    qtbot.addWidget(dialog)
    dialog.show()
    if close:
        dialog.close()
    else:
        dialog.reject()
    qtbot.waitUntil(lambda: not dialog._running)
    assert not dialog._thread.isRunning()
    assert dialog.error == ""
    assert dialog.conversion_result is None
    assert not dst.exists()


def test_missing_root_dependency_is_reported_by_worker(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    original_import = builtins.__import__

    def missing_uproot(name: str, *args: Any, **kwargs: Any) -> object:
        if name == "uproot":
            raise OSError("awkward-cpu-kernels.dll is missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_uproot)
    caplog.set_level(logging.INFO)
    destination = tmp_path / "never-created.root"
    dialog = RootConversionDialog(tmp_path / "source.bin", destination)
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitUntil(lambda: not dialog._running)
    assert "awkward-cpu-kernels.dll" in dialog.error
    assert dialog.conversion_result is None
    assert not destination.exists()
    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "OSError: awkward-cpu-kernels.dll is missing" in errors[0].getMessage()
    assert str(destination) in errors[0].getMessage()
    assert "Traceback" in errors[0].getMessage()
    assert errors[0].exc_info is None
    assert "ROOT conversion completed" not in caplog.text


def test_menu_reports_dialog_import_failure_instead_of_ignoring_click(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    original_import = builtins.__import__

    def missing_dialog(name: str, *args: Any, **kwargs: Any) -> object:
        if name == "nlab.views.root_conversion_dialog":
            raise ImportError("a bundled dependency is missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_dialog)
    window = QMainWindow()
    qtbot.addWidget(window)
    critical, open_dialog = Mock(), Mock()
    monkeypatch.setattr(QMessageBox, "critical", critical)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", open_dialog)
    MainAppWindow._on_convert_to_root(cast(MainAppWindow, window))
    critical.assert_called_once()
    assert "a bundled dependency is missing" in critical.call_args.args[2]
    open_dialog.assert_not_called()
    assert "ROOT conversion dialog could not be loaded" in caplog.text


@pytest.mark.parametrize("outcome", ["success", "cancelled"])
def test_worker_logs_normal_outcome_without_error(
    qtbot: QtBot, tmp_path: Path, caplog: pytest.LogCaptureFixture, outcome: str,
) -> None:
    caplog.set_level(logging.INFO)
    src, dst = tmp_path / "events.bin", tmp_path / "events.root"
    _capture(src, _events(1, 2).tobytes())
    dialog = RootConversionDialog(src, dst)
    qtbot.addWidget(dialog)
    dialog.show()
    if outcome == "cancelled":
        dialog.reject()
    qtbot.waitUntil(lambda: not dialog._running)
    assert "ROOT conversion started" in caplog.text
    assert f"ROOT conversion {'completed' if outcome == 'success' else 'cancelled'}" in caplog.text
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


def test_worker_failure_reaches_system_log_without_console_or_debug_mode(
    qtbot: QtBot, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    console = LogConsole()
    qtbot.addWidget(console)
    src, dst = tmp_path / "invalid.bin", tmp_path / "output.root"
    src.write_bytes(b"invalid capture")
    dialog = RootConversionDialog(src, dst)
    qtbot.addWidget(dialog)
    try:
        dialog.show()
        qtbot.waitUntil(lambda: not dialog._running)
        qtbot.waitUntil(lambda: "ROOT conversion failed" in console.toPlainText())
        text = console.toPlainText()
        assert "ERROR" in text
        assert "ValueError: File too short for header" in text
        assert str(src) in text and str(dst) in text
        assert "Traceback" in text
    finally:
        logging.getLogger().removeHandler(console.handler)


def test_dialog_initialization_failure_is_logged_and_reported(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    src, dst = tmp_path / "source.bin", tmp_path / "output.root"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(src), ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(dst), ""))
    monkeypatch.setattr(
        root_conversion_dialog, "RootConversionDialog",
        Mock(side_effect=RuntimeError("Qt dialog initialization failed")),
    )
    critical = Mock()
    monkeypatch.setattr(QMessageBox, "critical", critical)
    MainAppWindow._on_convert_to_root(cast(MainAppWindow, window))
    critical.assert_called_once()
    assert "ROOT conversion dialog initialization failed" in caplog.text
    assert "RuntimeError: Qt dialog initialization failed" in caplog.text
    assert str(src) in caplog.text and str(dst) in caplog.text
