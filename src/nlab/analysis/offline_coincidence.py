"""Read-only, bounded replay of a pair of recorded MCA list-mode streams."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import closing
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from nlab.analysis.capture_metadata import capture_measurement, capture_session_id
from nlab.analysis.coincidence import (
    CoincidenceAnalyzer,
    CoincidencePeakFit,
    CoincidenceSettings,
    CoincidenceSnapshot,
    fit_coincidence_peak,
)
from nlab.analysis.psd_file import inspect_psd_event_file, iter_psd_event_batches
from nlab.analysis.timing_validation import capture_device, native_events, require_native_file
from nlab.hardware.digitizer.iio_listmode import (
    TIME_Q_PER_NS,
    VDPP_ZC_CALC_SCHEMA,
    listmode_start_index,
)
from nlab.utils.dma_converter import read_capture_sidecar, require_decodable_schema

_BLOCK = 32_768


@dataclass(frozen=True)
class CapturePair:
    files: tuple[Path, Path]
    records: tuple[int, int]
    stamps: tuple[tuple[int, int], tuple[int, int]]
    session_id: str | None
    recorded: CoincidenceSettings
    warnings: tuple[str, ...]
    manifest: Path | None = None


@dataclass(frozen=True)
class OfflineResult:
    pair: CapturePair
    settings: CoincidenceSettings
    snapshot: CoincidenceSnapshot
    fit: CoincidencePeakFit | None


def time_q(value: object, rounding: str = ROUND_HALF_UP) -> int:
    amount = Decimal(str(value))
    if not amount.is_finite() or abs(amount) > 1_000_000:
        raise ValueError("Invalid timing value")
    return int((amount * TIME_Q_PER_NS).to_integral_value(rounding=rounding))


def _settings(data: Mapping[str, Any]) -> CoincidenceSettings:
    window = data.get("window_ns", [-48, 48])
    rois = data.get("roi_bins", {})
    energy = data.get("energy_bin", {})
    matrix = data.get("coincidence_matrix", {})
    timing = data.get("timing_source", "coarse")
    if timing not in ("coarse", VDPP_ZC_CALC_SCHEMA):
        raise ValueError("Unknown coincidence timing source")

    def roi(name: str) -> tuple[int, int] | None:
        bounds = rois.get(name)
        if bounds is None:
            return None
        low, high = map(int, bounds)
        if not 0 <= low <= high < 16_384:
            raise ValueError(f"Invalid energy gate on {name}")
        return low, high

    return CoincidenceSettings(
        operator=str(data.get("operator", "AND")),
        not_ch0=bool(data.get("not_ch0", False)),
        not_ch1=bool(data.get("not_ch1", False)),
        low_q=time_q(window[0], ROUND_CEILING),
        high_q=time_q(window[1], ROUND_FLOOR),
        channel_delay_q=time_q(data.get("channel_delay_ch1_minus_ch0_ns", 0)),
        roi_ch0=roi("ch0"), roi_ch1=roi("ch1"),
        energy_bin_ch0=int(energy.get("ch0", 0)), energy_bin_ch1=int(energy.get("ch1", 0)),
        fine_timing=timing == VDPP_ZC_CALC_SCHEMA,
        filter_zero_zc_offset=bool(data.get("filter_zero_zc_offset", False)),
        fit_y0=bool(data.get("fit_y0", True)),
        random_sidebands=bool(matrix.get("random_sidebands", True)),
        random_sideband_gap_q=time_q(matrix.get("random_sideband_gap_ns", 0)),
        record_schema=str(data.get("record_schema", VDPP_ZC_CALC_SCHEMA)),
    )


def _stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _member(folder: Path, name: object) -> Path:
    if not isinstance(name, str) or Path(name).name != name or not name:
        raise ValueError("Expected local channel filenames in the coincidence manifest")
    path = (folder / name).resolve()
    if path.parent != folder or path.suffix.lower() not in {".bin", ".h5", ".hdf5", ".root"}:
        raise ValueError("Invalid coincidence channel file")
    return path


def load_pair(first: Path, second: Path | None = None) -> CapturePair:
    """Inspect an application session YAML or a manually selected pair, without writing."""
    manifest = None
    doc: dict[str, Any] = {}
    if second is None:
        manifest = first.resolve()
        if manifest.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError("Select a coincidence session YAML or both channel files")
        payload = yaml.safe_load(manifest.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or (
            payload.get("kind") != "two_channel_coincidence_session"
        ):
            raise ValueError("Select a two-channel coincidence session YAML")
        doc = payload
        if doc.get("status") != "complete" or doc.get("error"):
            raise ValueError("The recorded session did not finish successfully")
        if not isinstance(doc.get("session_id"), str) or not doc["session_id"]:
            raise ValueError("Missing coincidence session ID")
        members = doc.get("files")
        if not isinstance(members, dict):
            raise ValueError("Missing coincidence channel files")
        first = _member(manifest.parent, members.get("ch0"))
        second = _member(manifest.parent, members.get("ch1"))
    files = (first.resolve(), second.resolve())
    if files[0] == files[1]:
        raise ValueError("Select two different channel files")
    ids = tuple(capture_session_id(p) for p in files)
    known = {value for value in (*ids, doc.get("session_id")) if value}
    if len(known) > 1:
        raise ValueError("Channel files belong to different coincidence sessions")
    devices = [capture_device(p) for p in files]
    if any(d and d[0] not in (None, "iio") for d in devices):
        raise ValueError("Only native IIO list-mode captures are supported")
    if devices[0] and devices[1] and devices[0][1:] != devices[1][1:]:
        raise ValueError("Channel files identify different digitizer endpoints")

    notes: list[str] = []
    if not all(ids):
        notes.append("Shared acquisition unverified")
    if not all(devices):
        notes.append("Endpoint unverified")
    if len(doc.get("analysis_epochs", [])) > 1:
        notes.append("Multiple live settings. Reanalysis covers both entire files")
    counts: list[int] = []
    recorded = doc.get("analysis")
    entries = doc.get("channels", {})
    if not isinstance(entries, dict):
        raise ValueError("Invalid channel metadata in the session manifest")
    channels: list[int] = []
    for i, path in enumerate(files):
        channel = require_native_file(path)
        channels.append(channel)
        info = inspect_psd_event_file(path)
        if not info.total_events or info.complete is False:
            raise ValueError(f"{path.name}: incomplete or empty capture")
        measurement = capture_measurement(path)
        require_decodable_schema(measurement)
        if "channel" in measurement and measurement["channel"] != channel:
            raise ValueError(f"{path.name}: conflicting channel identity")
        sidecar = read_capture_sidecar(path) if path.suffix.lower() == ".bin" else None
        identity = (sidecar or measurement).get("producer_identity", {})
        if identity.get("record_schema", "unknown") == "unknown":
            notes.append(f"CH{i} producer schema unverified")
        if recorded is None:
            recorded = measurement.get("coincidence", {}).get("analysis")
        entry = entries.get(f"ch{i}", {})
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid CH{i} metadata in the session manifest")
        if entry.get("error") or entry.get("continuity") not in (None, "verified"):
            raise ValueError(f"CH{i} has a recorded continuity failure")
        if entry.get("records", info.total_events) != info.total_events:
            raise ValueError(f"CH{i} record count disagrees with the manifest")
        if info.complete is None and entry.get("continuity") != "verified":
            notes.append(f"CH{i} completion unverified")
        counts.append(info.total_events)

    if channels[0] % 2 or channels[1] != channels[0] + 1:
        raise ValueError("Select CH0 followed by CH1 of the same digitizer")
    if not isinstance(recorded, Mapping):
        notes.append("No recorded analysis settings. Using defaults")
        recorded = {}
    return CapturePair(
        files, (counts[0], counts[1]), (_stamp(files[0]), _stamp(files[1])),
        next(iter(known), None), _settings(recorded), tuple(notes), manifest,
    )


def _blocks(path: Path) -> Generator[np.ndarray, None, None]:
    first = True
    for raw in iter_psd_event_batches(path):
        for start in range(0, len(raw), _BLOCK):
            data = native_events(raw[start:start + _BLOCK])
            if first:
                if listmode_start_index(data[:1].tobytes()) != 0:
                    raise ValueError(f"{path.name}: missing initial START record")
                first = False
            yield data


def analyze_pair(
    pair: CapturePair, settings: CoincidenceSettings, *,
    cancelled: Callable[[], bool] | None = None,
    progress: Callable[[int], None] | None = None,
) -> OfflineResult:
    """Feed the earlier stream frontier first, bounding pending events at unequal rates."""
    if (settings.high_q - settings.low_q) // settings.bin_width_q > 1_000_000:
        raise ValueError("Reduce the time window to at most one million bins")
    analyzer = CoincidenceAnalyzer(settings)
    totals = [0, 0]
    last_percent = -1
    frontier = [0, 0]
    ended = [False, False]
    with closing(_blocks(pair.files[0])) as a, closing(_blocks(pair.files[1])) as b:
        streams = (a, b)
        while not all(ended):
            if cancelled and cancelled():
                raise InterruptedError("Analysis cancelled")
            if any(ended):
                channel = int(ended[0])
            else:
                channel = int(frontier[1] < frontier[0])
            block = next(streams[channel], None)
            if block is None:
                if (
                    totals[channel] != pair.records[channel]
                    or _stamp(pair.files[channel]) != pair.stamps[channel]
                ):
                    raise ValueError(f"CH{channel} changed during analysis. Reopen the files.")
                ended[channel] = True
                analyzer.finish_channel(channel)
                continue
            analyzer.add_batch(channel, block)
            ticks = block["timestamp"]
            if len(ticks):
                frontier[channel] = max(frontier[channel], int(ticks.max()))
            totals[channel] += len(block)
            percent = min(99, 100 * sum(totals) // sum(pair.records))
            if progress and percent != last_percent:
                progress(percent)
                last_percent = percent
    analyzer.finish()
    snapshot = analyzer.snapshot()
    fit = fit_coincidence_peak(snapshot.delay_counts, settings) if snapshot.pairs else None
    if progress:
        progress(100)
    return OfflineResult(pair, settings, snapshot, fit)
