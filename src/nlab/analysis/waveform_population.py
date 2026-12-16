"""Offline pulse alignment and population plots for the waveform workbench."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np

from nlab.analysis.waveform_file import MappedWaveformFile, WaveformFileIndex
from nlab.analysis.waveform_psd import WaveformPsdSettings
from nlab.hardware.digitizer.dma import SCOPE_TIMESTAMP_WORDS

PopulationMode = Literal["overlay", "persistence", "statistics"]
Alignment = Literal["frame", "peak", "fraction", "threshold"]
MAX_OVERLAY = 200
_BATCH_VALUES = 1 << 19
_CACHE_VALUES = 1 << 22
_STAT_VALUES = 1 << 23
_TIME_BINS = 2048
_ADC_BINS = 512


@dataclass(frozen=True)
class PopulationRequest:
    index: WaveformFileIndex
    source: int
    frames: range | np.ndarray
    settings: WaveformPsdSettings
    mode: PopulationMode
    alignment: Alignment = "frame"
    fraction: float = 0.5
    threshold: float = 100.0


@dataclass(frozen=True)
class PopulationResult:
    """Time is in sample periods relative to frame start or the chosen pulse feature."""

    first: int
    width: int
    count: int
    too_short: int
    unresolved: int
    traces: np.ndarray | None = None
    density: np.ndarray | None = None  # amplitude rows, time columns
    amplitude_range: tuple[float, float] | None = None
    mean: np.ndarray | None = None
    median: np.ndarray | None = None
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None


def _references(pulses: np.ndarray, request: PopulationRequest) -> np.ndarray:
    """Locate the primary pulse inside Short, keeping delayed pile-up out of the peak search."""
    if request.alignment == "frame":
        return np.zeros(len(pulses))
    gates = request.settings
    start, stop = gates.gate_start, gates.short_end
    peak = start + pulses[:, start:stop].argmax(axis=1)
    rows = np.arange(len(pulses))
    amplitude = pulses[rows, peak]
    if request.alignment == "peak":
        return np.where(amplitude > 0, peak, np.nan)

    # Include the last pedestal sample so a step at the gate start can cross.
    left = gates.baseline_end - 1
    rising = pulses[:, left:stop]
    if request.alignment == "fraction":
        level = amplitude * request.fraction
    else:
        level = np.full(len(pulses), request.threshold)
    above = rising >= level[:, None]
    crossings = ~above[:, :-1] & above[:, 1:]
    if request.alignment == "fraction":
        # Last rising crossing up to the Short peak (software constant fraction).
        crossings &= np.arange(left, stop - 1) < peak[:, None]
        edge = stop - 2 - crossings[:, ::-1].argmax(axis=1)
    else:
        # First rising crossing of a fixed level relative to each event's baseline.
        edge = left + crossings.argmax(axis=1)
    valid = crossings.any(axis=1) & (level > 0)
    result = np.full(len(pulses), np.nan)
    i, j = rows[valid], edge[valid]
    low = pulses[i, j]
    result[valid] = j + (level[valid] - low) / (pulses[i, j + 1] - low)
    return result


@dataclass(frozen=True)
class _Block:
    pulses: np.ndarray
    references: np.ndarray

    def aligned(self, start: int, stop: int) -> np.ndarray:
        """Interpolate only inside the common support. No wrap or padded tails."""
        if not self.references.any():
            return self.pulses[:, start:stop]
        left = self.references.astype(np.int64)
        fraction = (self.references - left)[:, None]
        columns = left[:, None] + np.arange(start, stop)
        values = np.take_along_axis(self.pulses, columns, axis=1)
        if fraction.any():
            # A row aligned to an integer may already touch the final sample.
            following = np.minimum(columns + 1, self.pulses.shape[1] - 1)
            right = np.take_along_axis(self.pulses, following, axis=1)
            values += fraction * (right - values)
        return values


def read_waveform_batches(
    reader: MappedWaveformFile, source: int, frames: range | np.ndarray,
    check: Callable[[], None],
) -> Iterator[np.ndarray]:
    """Yield owned float matrices for sorted, unique frame IDs in the requested order."""
    if reader.index.caen_info is None:
        width = reader.index.ndma_frame_samples - SCOPE_TIMESTAMP_WORDS
        step = max(1, min(1024, _BATCH_VALUES // width))
        # Read each file span once, even for irregular ROI matches. Individual
        # HDF5 row reads can repeatedly decompress the same multi-row chunks.
        # NDMA returns a mapped view, so only its completeness mask needs a cap.
        span = step if reader.index.hdf5 else _BATCH_VALUES
        pos = 0
        while pos < len(frames):
            check()
            indices = np.asarray(frames[pos:pos + step], dtype=np.int64)
            first = int(indices[0])
            indices = indices[:np.searchsorted(indices, first + span)]
            length = int(indices[-1]) - first + 1
            batch = reader.batch(first, length, source_index=source, sample_count=width)
            try:
                if length == len(indices):
                    data = batch.samples.astype(float)
                else:
                    data = batch.samples[indices - first].astype(float)
            finally:
                del batch
            yield data
            pos += len(indices)
        return

    # CAEN events can vary in length. Keep all samples until alignment has
    # established the shared time interval, including different pretrigger spans.
    pending: list[np.ndarray] = []
    for frame in frames:
        check()
        samples = reader.frame(int(frame), source).samples
        if pending and (len(pending[0]) != len(samples)
                        or len(pending) * len(samples) >= _BATCH_VALUES):
            yield np.stack(pending, dtype=float)
            pending.clear()
        pending.append(samples)
    if pending:
        yield np.stack(pending, dtype=float)


def _blocks(
    reader: MappedWaveformFile, request: PopulationRequest, check: Callable[[], None],
) -> Iterator[_Block]:
    gates = request.settings
    for pulses in read_waveform_batches(reader, request.source, request.frames, check):
        if pulses.shape[1] < gates.long_end:
            continue
        baseline = pulses[:, gates.baseline_start:gates.baseline_end]
        estimator = np.median if gates.baseline_method == "median" else np.mean
        pulses -= estimator(baseline, axis=1, keepdims=True)
        pulses *= gates.polarity
        refs = _references(pulses, request)
        yield _Block(pulses, refs)


def _add_density(
    density: np.ndarray, values: np.ndarray, limits: tuple[float, float],
) -> None:
    low, high = limits
    columns = density.shape[1]
    rows = ((values - low) * (_ADC_BINS / (high - low))).astype(np.int64)
    np.clip(rows, 0, _ADC_BINS - 1, out=rows)
    rows *= columns
    # Centre each time sample in its interval even for compressed time bins.
    rows += ((np.arange(values.shape[1]) + 0.5) * columns / values.shape[1]).astype(np.int64)
    # Variable-length CAEN batches may contain just one event. Avoid allocating
    # a full matrix per event when only a few of its bins will change.
    if rows.size < density.size // 16:
        np.add.at(density.ravel(), rows.ravel(), 1)
    else:
        density += np.bincount(rows.ravel(), minlength=density.size).reshape(density.shape)


def compute_population(
    request: PopulationRequest, cancelled: Callable[[], bool] = lambda: False,
) -> PopulationResult:
    """Calculate an exact view of the requested frames with bounded working batches."""
    if not len(request.frames):
        raise ValueError("No waveforms in this selection.")
    if request.mode == "overlay" and len(request.frames) > MAX_OVERLAY:
        raise ValueError(f"Overlay supports up to {MAX_OVERLAY} frames.")
    if not 0 < request.fraction < 1 or not 0 < request.threshold <= 65535:
        raise ValueError("Invalid pulse alignment level.")

    def check() -> None:
        if cancelled():
            raise InterruptedError("Waveform display cancelled")

    check()
    reader = MappedWaveformFile(request.index)
    try:
        return _compute(reader, request, check)
    finally:
        reader.close()


def _compute(
    reader: MappedWaveformFile, request: PopulationRequest, check: Callable[[], None],
) -> PopulationResult:
    # First establish a common sample grid and a fixed amplitude scale. Cache
    # small populations, then switch to file-backed passes for large selections.
    cache: list[_Block] | None = []
    size = complete = count = 0
    before = after = int(np.iinfo(np.int64).max)
    low, high = np.inf, -np.inf
    for block in _blocks(reader, request, check):
        complete += len(block.pulses)
        valid = np.isfinite(block.references)
        if not valid.any():
            continue
        refs = block.references[valid]
        count += len(refs)
        before = min(before, int(np.floor(refs.min())))
        after = min(after, block.pulses.shape[1] - 1 - int(np.ceil(refs.max())))
        if request.mode == "persistence":
            pulses = block.pulses if valid.all() else block.pulses[valid]
            low = min(low, float(pulses.min()))
            high = max(high, float(pulses.max()))
        size += block.pulses.size
        if size > _CACHE_VALUES:
            cache = None
        if cache is not None:
            cache.append(block)
    if not complete:
        raise ValueError("All frames are shorter than the long gate. Adjust gates in Single.")
    if not count:
        raise ValueError(f"No alignment found in {complete:,} pulses. Check Short and the level.")

    def aligned(start: int, stop: int) -> Iterator[np.ndarray]:
        source = cache if cache is not None else _blocks(reader, request, check)
        for block in source:
            check()
            valid = np.isfinite(block.references)
            if not valid.any():
                continue
            if not valid.all():
                block = _Block(block.pulses[valid], block.references[valid])
            yield block.aligned(start, stop)

    first, end = -before, after + 1
    width = end - first
    args = (first, width, count, len(request.frames) - complete, complete - count)
    if request.mode == "persistence":
        columns = min(width, _TIME_BINS)
        limits = (low - 0.5, high + 0.5)
        density = np.zeros((_ADC_BINS, columns), dtype=np.int64)
        for values in aligned(first, end):
            _add_density(density, values, limits)
        return PopulationResult(*args, density=density, amplitude_range=limits)

    if request.mode == "overlay":
        traces = np.concatenate(list(aligned(first, end)))
        return PopulationResult(*args, traces=traces)

    # Exact per-sample percentiles need every contributing pulse. Tile in
    # time so a large selection never requires the full event × sample matrix.
    summary = np.empty((4, width))
    step = max(1, _STAT_VALUES // count)
    for offset in range(0, width, step):
        length = min(step, width - offset)
        tile = np.empty((length, count))
        pos = 0
        for values in aligned(first + offset, first + offset + length):
            tile[:, pos:pos + len(values)] = values.T
            pos += len(values)
        if pos != count:
            raise ValueError("Waveform population changed while computing statistics.")
        check()
        summary[0, offset:offset + length] = tile.mean(axis=1)
        summary[1:, offset:offset + length] = np.percentile(
            tile, [10, 50, 90], axis=1, overwrite_input=True,
        )
        del tile
    mean, lower, median, upper = summary
    return PopulationResult(*args, mean=mean, median=median, lower=lower, upper=upper)
