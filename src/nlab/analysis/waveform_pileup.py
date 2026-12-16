"""Identify resolved, same-polarity secondary pulses in saved waveforms."""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from nlab.analysis.waveform_file import MappedWaveformFile, WaveformFileIndex
from nlab.analysis.waveform_population import read_waveform_batches
from nlab.analysis.waveform_psd import WaveformPsdSettings, infer_waveform_polarity


class Detection(IntEnum):
    TOO_SHORT = 0
    NO_PRIMARY = 1
    SINGLE = 2
    PILEUP = 3


_EVENT = np.dtype([
    ("frame", "<i8"), ("tag", "u1"), ("p1", "<i4"), ("p2", "<i4"),
    ("a1", "<f8"), ("a2", "<f8"),
])


@dataclass(frozen=True)
class PileupSource:
    index: WaveformFileIndex
    source: int
    frames: range | np.ndarray
    settings: WaveformPsdSettings
    period_ns: float


@dataclass(frozen=True)
class PileupThresholds:
    delay_ns: float = 8.0
    ratio: float = 0.1
    noise_sigma: float = 5.0
    minimum_adc: float = 5.0

    def __post_init__(self) -> None:
        values = (self.delay_ns, self.ratio, self.noise_sigma, self.minimum_adc)
        if not np.isfinite(values).all() or min(values) < 0 or self.minimum_adc == 0:
            raise ValueError("Invalid pile-up thresholds. The ADC floor must be positive.")


@dataclass(frozen=True)
class PileupResult:
    source: PileupSource
    thresholds: PileupThresholds
    events: np.ndarray  # All scanned frames, including invalid or unresolved events.
    pair_frames: np.ndarray
    delay_ns: np.ndarray
    ratio: np.ndarray
    density: np.ndarray  # ratio rows, delay columns
    extent: tuple[float, float, float, float]  # x, y, width, height


def suggest_pileup_gates(
    samples: np.ndarray, polarity: int, method: str, limits: PileupThresholds,
) -> tuple[int, int, int, int, int]:
    """Estimate shared gates from the first excursion on one representative frame."""
    n = len(samples)
    if n < 6:
        raise ValueError("This frame is too short to estimate gates.")
    probe = min(8, max(2, n // 8))
    if not polarity:
        polarity = infer_waveform_polarity(
            samples, baseline_start=0, baseline_end=probe, search_start=probe,
        )
    estimate = np.median if method == "median" else np.mean
    pulse = polarity * (samples.astype(float) - estimate(samples[:probe]))
    rms = float(np.sqrt(np.mean(pulse[:probe] ** 2)))
    floor = max(limits.minimum_adc, limits.noise_sigma * rms)
    crossings = np.flatnonzero(pulse[probe:] >= floor)
    if not len(crossings):
        raise ValueError("No clear rise. Check polarity, noise and the first samples.")
    lead = probe + int(crossings[0])
    tail = pulse[lead:]
    drop = np.flatnonzero(np.maximum.accumulate(tail) - tail >= floor)
    if not len(drop):
        raise ValueError("No clear fall after the first rise. Try another frame.")
    peak = lead + int(tail[:drop[0]].argmax())
    start = max(probe, lead - 2)
    # Short has an exclusive upper edge. Keep its tail as wide as the
    # leading side without including the sample just beyond that interval.
    short = min(n - 1, peak + max(3, peak - start))
    return max(0, start - 64), start, start, short, n


def _detect(
    batch: np.ndarray, out: np.ndarray, source: PileupSource, limits: PileupThresholds,
) -> None:
    from scipy.signal import find_peaks

    gates = source.settings
    if batch.shape[1] < gates.long_end:
        out["tag"] = Detection.TOO_SHORT
        return
    baseline = batch[:, gates.baseline_start:gates.baseline_end]
    estimator = np.median if gates.baseline_method == "median" else np.mean
    batch -= estimator(baseline, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(baseline ** 2, axis=1))
    floors = np.maximum(limits.minimum_adc, limits.noise_sigma * rms)
    batch *= gates.polarity
    # Include the rising edge before Gate start to establish left prominence.
    # No synthetic trailing sample. A peak must actually fall before Long ends.
    start = gates.baseline_end - 1
    # A higher neighbour at each boundary stops the prominence search at the
    # last real sample. Exclude these separators by height, so neither an edge
    # nor a peak in the next frame can contribute. One SciPy call per batch.
    span = gates.long_end - start
    traces = np.full((len(batch), span + 2), np.inf)
    traces[:, 1:-1] = batch[:, start:gates.long_end]
    levels = np.repeat(floors, span + 2)
    flat = traces.ravel()
    peaks, _ = find_peaks(flat, height=(levels, np.finfo(float).max), prominence=levels)
    rows, columns = np.divmod(peaks, span + 2)
    samples = columns + start - 1
    inside = samples >= gates.gate_start
    peaks, rows, samples = peaks[inside], rows[inside], samples[inside]
    out["tag"] = Detection.NO_PRIMARY
    if not len(rows):
        return

    # Peaks are chronological. A taller delayed pulse must not displace P1.
    first = np.r_[True, rows[1:] != rows[:-1]]
    primary = first & (samples < gates.short_end)
    indices = rows[primary]
    out["p1"][indices] = samples[primary]
    out["a1"][indices] = flat[peaks[primary]]
    out["tag"][indices] = Detection.SINGLE
    # Each interval starts at the preceding resolved maximum. Only intervals
    # within a frame are used. Undershoot below the baseline adds no amplitude.
    valley = np.maximum(0, np.minimum.reduceat(flat, peaks))
    rise = flat[peaks[1:]] - valley[:-1]
    later = rows[1:]
    valid = (
        ~first[1:] & (out["p1"][later] >= 0)
        & ((samples[1:] - out["p1"][later]) * source.period_ns >= limits.delay_ns)
        & (rise >= floors[later]) & (rise >= out["a1"][later] * limits.ratio)
    )
    candidates = np.flatnonzero(valid)
    if len(candidates):
        ids = later[candidates]
        chosen = candidates[np.r_[True, ids[1:] != ids[:-1]]]
        indices = later[chosen]
        out["p2"][indices] = samples[1:][chosen]
        out["a2"][indices] = rise[chosen]
        out["tag"][indices] = Detection.PILEUP


def compute_pileup(
    source: PileupSource, limits: PileupThresholds, cancelled: Callable[[], bool] = lambda: False,
) -> PileupResult:
    """Scan once in bounded batches. Preserve channel-local IDs for navigation and export."""
    def check() -> None:
        if cancelled():
            raise InterruptedError("Pile-up analysis cancelled")

    check()
    frames = source.frames
    if not len(frames):
        raise ValueError("No waveforms in this selection.")
    if not np.isfinite(source.period_ns) or source.period_ns <= 0:
        raise ValueError("Sample period must be positive.")
    if isinstance(frames, range):
        frames = np.arange(frames.start, frames.stop, frames.step, dtype=np.int64)
    if (frames.ndim != 1 or frames.dtype.kind not in "iu" or frames[0] < 0
            or frames[-1] >= source.index.channels[source.source].frame_count
            or np.any(frames[1:] <= frames[:-1])):
        raise ValueError("Expected increasing frame numbers within this channel.")
    events = np.zeros(len(frames), dtype=_EVENT)
    events["frame"] = frames
    events["p1"] = events["p2"] = -1
    reader = MappedWaveformFile(source.index)
    try:
        pos = 0
        for batch in read_waveform_batches(reader, source.source, frames, check):
            check()
            _detect(batch, events[pos:pos + len(batch)], source, limits)
            pos += len(batch)
    finally:
        reader.close()
    check()
    pairs = events["tag"] == Detection.PILEUP
    samples = events["p2"][pairs] - events["p1"][pairs]
    delay = samples * source.period_ns
    ratio = events["a2"][pairs] / events["a1"][pairs]
    height = max(1.0, 1.05 * float(ratio.max(initial=0)))
    bounds = (0.0, float(delay.max(initial=0)), 0.0, height)
    density, extent = pileup_density(delay, ratio, source.period_ns, bounds)
    return PileupResult(
        source, limits, events, events["frame"][pairs], delay, ratio, density, extent,
    )


def pileup_density(
    delay: np.ndarray, ratio: np.ndarray, period: float,
    bounds: tuple[float, float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Bin the full map or a zoomed region directly from unrounded pair coordinates."""
    x0, x1, y0, y1 = bounds
    # Centre native delay bins on sample multiples, grouping only for long spans.
    first = int(np.floor(x0 / period))
    span = int(np.ceil(x1 / period)) - first
    step = span // 512 + 1
    nx = span // step + 1
    left = (first - 0.5) * period
    width = nx * step * period
    density = np.histogram2d(
        ratio, delay, bins=(256, nx), range=((y0, y1), (left, left + width)),
    )[0]
    return density, (left, y0, width, y1 - y0)


def write_pileup_csv(
    path: Path, result: PileupResult, tags: dict[str, np.ndarray],
    cancelled: Callable[[], bool] = lambda: False,
) -> Path:
    """Write all scanned rows and their manual labels, atomically, away from the input."""
    src, limits = result.source, result.thresholds
    if path.suffix.lower() != ".csv" or path.resolve() == src.index.path.resolve():
        raise ValueError("Choose a separate .csv file for the pile-up tags.")
    channel, gates = src.index.channels[src.source], src.settings
    labels = np.full(len(result.events), "", dtype=object)
    for name, frames in tags.items():
        labels[np.isin(result.events["frame"], frames, assume_unique=True)] = name
    header = (
        "file", "board", "channel", "frame", "detection", "manual_tag",
        "p1_sample", "p2_sample", "a1_adc", "a2_adc", "delta_t_ns", "a2_over_a1",
        "period_ns", "polarity", "baseline_method", "baseline_start", "baseline_end",
        "gate_start", "short_end", "long_end", "min_delay_ns", "min_ratio", "noise_sigma",
        "min_adc",
    )
    settings = (
        src.period_ns, gates.polarity, gates.baseline_method, gates.baseline_start,
        gates.baseline_end, gates.gate_start, gates.short_end, gates.long_end,
        limits.delay_ns, limits.ratio, limits.noise_sigma, limits.minimum_adc,
    )
    temp = NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False)
    try:
        with temp:
            writer = csv.writer(temp)
            writer.writerow(header)
            for i, row in enumerate(result.events):
                if i % 1024 == 0 and cancelled():
                    raise InterruptedError("Tag export cancelled")
                detection = Detection(row["tag"])
                pair = detection == Detection.PILEUP
                primary = detection >= Detection.SINGLE
                writer.writerow((
                    src.index.path.name, channel.board, channel.channel, row["frame"],
                    detection.name.lower(), labels[i],
                    row["p1"] if primary else "", row["p2"] if pair else "",
                    row["a1"] if primary else "", row["a2"] if pair else "",
                    (row["p2"] - row["p1"]) * src.period_ns if pair else "",
                    row["a2"] / row["a1"] if pair else "", *settings,
                ))
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return path
