"""Bounded two-channel list-mode coincidence analysis.

Fine timing follows PetaLinux's explicitly selected
``vdpp-zc-calc-q2.14-v1`` profile. The kernel still transports opaque records;
the producer schema, common epoch, and channel-delay calibration remain
measurement qualifications rather than properties of the IIO transport.

Fine timing places the constant-fraction zero crossing (Gedcke and McDonald
1968) to a fraction of a sample, as digital CFD does by interpolating between
samples (Fallu-Labruyere et al. 2007); Moszyński and Bengtson (1979) review
timing with plastic scintillators. Chance coincidences of uncorrelated events
occur at a rate proportional to the window width, and a window delayed well
away from the prompt peak measures them alone (Knoll 2010, ch. 17), so
equal-width delayed sidebands estimate the random background under the
prompt window.

References
----------
Gedcke, D. A., McDonald, W. J. (1968). Design of the constant fraction of
    pulse height trigger for optimum time resolution. Nucl. Instrum. Methods
    58, 253-260. doi:10.1016/0029-554X(68)90473-4
Fallu-Labruyere, A., Tan, H., Hennig, W., Warburton, W. K. (2007). Time
    resolution studies using digital constant fraction discrimination.
    Nucl. Instrum. Methods Phys. Res. A 579, 247-251.
    doi:10.1016/j.nima.2007.04.048
Moszyński, M., Bengtson, B. (1979). Status of timing with plastic
    scintillation detectors. Nucl. Instrum. Methods 158, 1-31.
    doi:10.1016/S0029-554X(79)90170-8
Knoll, G. F. (2010). Radiation Detection and Measurement, 4th ed.
    Wiley, Hoboken NJ. ISBN 978-0-470-13148-0
"""

from __future__ import annotations

import math
import warnings
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from heapq import merge

import numpy as np

from nlab.hardware.digitizer.iio_listmode import (
    ADC_SAMPLE_Q,
    COARSE_TICK_NS,
    COARSE_TICK_Q,
    FINE_RAW_MAX,
    FINE_RAW_MIN,
    IIO_LM_EVENT_DTYPE,
    MARKER_CFD_VALID,
    MARKER_PSD_ZC_VALID,
    TIME_Q_PER_NS,
    VDPP_ZC_CALC_SCHEMA,
    cfd_correction_q,
    listmode_start_index,
)

TICK_NS = COARSE_TICK_NS
FINE_BIN_DIVISOR = 16
FINE_BIN_Q = TIME_Q_PER_NS // FINE_BIN_DIVISOR
FINE_BIN_NS = FINE_BIN_Q / TIME_Q_PER_NS
COARSE_BIN_Q = COARSE_TICK_Q
HISTOGRAM_BINS = 16_384
DMA_ENERGY_TO_MCA_SHIFT = 2
COINCIDENCE_MATRIX_BINS = 512
COINCIDENCE_MATRIX_CHANNELS_PER_BIN = HISTOGRAM_BINS // COINCIDENCE_MATRIX_BINS
PEAK_FIT_MIN_PAIRS = 100
# The fit window follows the peak: +/-5 estimated widths, at least +/-8 bins
# and at most +/-4 ns. A fixed +/-4 ns window let broad structure a few ns
# away outweigh a peak only one or two 62.5 ps bins wide.
PEAK_FIT_HALF_WINDOW_NS = 4.0
PEAK_FIT_WINDOW_WIDTHS = 5.0
PEAK_FIT_MIN_HALF_BINS = 8
# A Gaussian narrower than half a bin puts nearly all its counts in one or two
# bins, so the histogram bounds its width without measuring it.
RESOLVED_SIGMA_BINS = 0.5
_GAUSSIAN_FWHM_FACTOR = 2.0 * math.sqrt(2.0 * math.log(2.0))


@dataclass(frozen=True)
class CoincidenceSettings:
    operator: str = "AND"
    not_ch0: bool = False
    not_ch1: bool = False
    low_q: int = -48 * TIME_Q_PER_NS
    high_q: int = 48 * TIME_Q_PER_NS
    channel_delay_q: int = 0
    roi_ch0: tuple[int, int] | None = None
    roi_ch1: tuple[int, int] | None = None
    energy_bin_ch0: int = 0
    energy_bin_ch1: int = 0
    fine_timing: bool = False
    random_sidebands: bool = True
    random_sideband_gap_q: int = 0
    record_schema: str = VDPP_ZC_CALC_SCHEMA
    filter_zero_zc_offset: bool = False
    fit_y0: bool = True

    @property
    def bin_width_ns(self) -> float:
        return FINE_BIN_NS if self.fine_timing else TICK_NS

    @property
    def bin_width_q(self) -> int:
        return FINE_BIN_Q if self.fine_timing else COARSE_BIN_Q

    @property
    def low_ns(self) -> float:
        return self.low_q / TIME_Q_PER_NS

    @property
    def high_ns(self) -> float:
        return self.high_q / TIME_Q_PER_NS

    @property
    def channel_delay_ns(self) -> float:
        return self.channel_delay_q / TIME_Q_PER_NS

    def __post_init__(self) -> None:
        if self.operator not in {"AND", "OR", "XOR"}:
            raise ValueError("operator must be AND, OR, or XOR")
        if self.low_q >= self.high_q:
            raise ValueError("coincidence low boundary must precede high boundary")
        if self.operator != "AND" and (self.not_ch0 or self.not_ch1):
            raise ValueError("NOT is only supported with AND")
        if self.not_ch0 and self.not_ch1:
            raise ValueError("both coincidence inputs cannot be negated")
        if self.record_schema != VDPP_ZC_CALC_SCHEMA:
            raise ValueError(f"unsupported coincidence record schema {self.record_schema!r}")
        for energy_bin in (self.energy_bin_ch0, self.energy_bin_ch1):
            if not 0 <= energy_bin <= 9:
                raise ValueError("energy_bin must be in 0..9")
        if self.random_sideband_gap_q < 0:
            raise ValueError("random sideband gap cannot be negative")

    @property
    def random_scale(self) -> float:
        """Scale two equal-width sidebands to one prompt-window width.

        Chance coincidences scale with window width (Knoll 2010), so the
        mean of the two sidebands estimates the random prompt background.
        """
        return 0.5 if self.random_sidebands else 0.0


@dataclass
class _Event:
    tick: int
    energy: int
    zc_offset: int | None = None
    evaluated: bool = False
    paired: bool = False
    accepted: bool = False


@dataclass(frozen=True)
class CoincidenceSnapshot:
    delay_counts: np.ndarray
    energy_ch0: np.ndarray
    energy_ch1: np.ndarray
    prompt_matrix: np.ndarray
    random_matrix: np.ndarray
    rate_seconds: np.ndarray
    rate_counts: np.ndarray
    pairs: int
    random_pairs: int
    accepted_ch0: int
    accepted_ch1: int
    ambiguous: int
    zero_timestamps: int
    cfd_valid: int
    psd_zc_valid: int
    cfd_skipped: int
    fine_out_of_range: int
    offset_boundary_pairs: int
    outside_roi: int
    energy_overflow: int
    zero_offset_rejected: tuple[int, int] = (0, 0)
    # Fine mode only, after ROI and before the optional zero-offset cut.
    cfd_candidates: tuple[int, int] = (0, 0)
    cfd_usable: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class CoincidencePeakFit:
    """Gaussian fit of the central coincidence peak with optional constant background.

    The result describes the fitted Gaussian core, not automatically the
    complete detector CTR distribution. ``reduced_chi_square`` exposes broad
    tails or multiple components that make that distinction important.
    ``amplitude_per_bin`` is the expected count above background in a bin
    centred on the peak. When ``width_resolved`` is false the Gaussian is
    narrower than half a bin: the centre is measured, but the FWHM is only
    bounded by ``fwhm_upper_limit_ns``.
    """

    center_ns: float
    sigma_ns: float
    fwhm_ns: float
    fwhm_uncertainty_ns: float
    amplitude_per_bin: float
    background_per_bin: float
    signal_counts: float
    reduced_chi_square: float
    fit_low_ns: float
    fit_high_ns: float
    bin_width_ns: float = FINE_BIN_NS
    width_resolved: bool = True

    @property
    def fwhm_upper_limit_ns(self) -> float:
        """Largest FWHM consistent with an unresolved (sub-bin) fit."""
        return _GAUSSIAN_FWHM_FACTOR * RESOLVED_SIGMA_BINS * self.bin_width_ns

    def envelope_delays(self, points: int = 401) -> np.ndarray:
        """Delays at which to draw the envelope.

        The fit window evenly, plus sigma/20 steps over +/-6 sigma of the core,
        so a peak narrower than the window spacing still draws as a Gaussian.
        """
        window = np.linspace(self.fit_low_ns, self.fit_high_ns, points)
        core = np.linspace(
            self.center_ns - 6.0 * self.sigma_ns, self.center_ns + 6.0 * self.sigma_ns, 241
        )
        core = core[(core > self.fit_low_ns) & (core < self.fit_high_ns)]
        return np.union1d(window, core)

    def envelope(self, delay_ns: np.ndarray) -> np.ndarray:
        """Gaussian envelope over the background, in counts per bin.

        Its height is the expected count in a bin centred on the peak, so a
        sub-bin core never rises above the fitted signal; for a resolved peak
        it equals the usual density times bin width.
        """
        values = np.asarray(delay_ns, dtype=np.float64)
        return self.background_per_bin + self.amplitude_per_bin * np.exp(
            -0.5 * np.square((values - self.center_ns) / self.sigma_ns)
        )


def _binned_gaussian_with_background(
    values: np.ndarray,
    signal: float,
    center: float,
    sigma: float,
    background: float = 0.0,
    *,
    bin_width: float,
) -> np.ndarray:
    """Constant background plus a Gaussian integrated over each bin.

    Sampling the Gaussian at bin centres fails once sigma approaches the bin
    width; the integral holds for any width and makes ``signal`` the total
    peak count.
    """
    # scipy (~0.3 s) is imported when a fit runs, not at app start.
    from scipy.special import ndtr

    half = 0.5 * bin_width
    in_bin = np.asarray(
        ndtr((values + half - center) / sigma) - ndtr((values - half - center) / sigma),
        dtype=np.float64,
    )
    return background + signal * in_bin


def _bins_above_half_maximum(counts: np.ndarray, peak_index: int, baseline: float) -> int:
    """Contiguous bins around the maximum above half its height over baseline."""
    half = baseline + 0.5 * (float(counts[peak_index]) - baseline)
    left = right = peak_index
    while left > 0 and counts[left - 1] > half:
        left -= 1
    while right < len(counts) - 1 and counts[right + 1] > half:
        right += 1
    return right - left + 1


def fit_coincidence_peak(
    delay_counts: np.ndarray,
    settings: CoincidenceSettings,
) -> CoincidencePeakFit | None:
    """Fit the dominant fine-timing peak, or return ``None`` if unqualified.

    The bin-integrated Gaussian has a fitted constant background by default.
    With fit_y0 disabled, the background is fixed at zero. The fit uses a
    local window of +/-5 estimated peak widths (at least +/-8 bins, at most
    +/-4 ns) around the highest bin. At least 100 total pairs, about 50
    fitted signal counts, and a 3-sigma peak-height significance are
    required. These guards prevent sparse or background-only histograms from
    being reported as timing resolution measurements. A peak narrower than
    half a bin is reported with its centre and an FWHM upper limit.
    """
    if not settings.fine_timing or delay_counts.ndim != 1:
        return None
    counts = np.asarray(delay_counts, dtype=np.float64)
    if len(counts) < 8 or float(np.sum(counts)) < PEAK_FIT_MIN_PAIRS:
        return None

    bin_width_ns = settings.bin_width_ns
    centers = settings.low_ns + (np.arange(len(counts), dtype=np.float64) + 0.5) * bin_width_ns
    peak_index = int(np.argmax(counts))
    peak_center = float(centers[peak_index])
    neighbourhood = np.abs(centers - peak_center) <= PEAK_FIT_HALF_WINDOW_NS
    baseline = float(np.percentile(counts[neighbourhood], 25.0))
    width_bins = _bins_above_half_maximum(counts, peak_index, baseline)
    half_window = min(
        PEAK_FIT_HALF_WINDOW_NS,
        max(PEAK_FIT_MIN_HALF_BINS, PEAK_FIT_WINDOW_WIDTHS * width_bins) * bin_width_ns,
    )
    selected = np.abs(centers - peak_center) <= half_window + 1e-9
    x = centers[selected]
    y = counts[selected]
    if len(x) < 8:
        return None

    background_guess = float(np.percentile(y, 25.0))
    signal_guess = float(np.sum(np.clip(y - background_guess, 0.0, None)))
    if signal_guess <= 0.0:
        return None
    sigma_low = 0.05 * bin_width_ns
    sigma_guess = min(
        half_window,
        max(width_bins * bin_width_ns / _GAUSSIAN_FWHM_FACTOR, RESOLVED_SIGMA_BINS * bin_width_ns),
    )
    center_span = max(width_bins, 2) * bin_width_ns
    lower = (0.0, max(float(x[0]), peak_center - center_span), sigma_low, 0.0)
    upper = (np.inf, min(float(x[-1]), peak_center + center_span), half_window, np.inf)
    # Omitting the fourth parameter fixes the model's background at zero
    # and gives the covariance and fit statistic the correct parameter count.
    initial = (signal_guess, peak_center, sigma_guess, background_guess)
    n_params = 4 if settings.fit_y0 else 3
    model = partial(_binned_gaussian_with_background, bin_width=bin_width_ns)
    # scipy.optimize (~0.3 s) is imported when a fit runs, not at app start.
    from scipy.optimize import OptimizeWarning, curve_fit

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", OptimizeWarning)
            parameters, covariance = curve_fit(
                model,
                x,
                y,
                p0=initial[:n_params],
                bounds=(lower[:n_params], upper[:n_params]),
                sigma=np.sqrt(np.maximum(y, 1.0)),
                absolute_sigma=True,
                maxfev=20_000,
            )
    except (RuntimeError, TypeError, ValueError):
        return None

    signal, center, sigma = map(float, parameters[:3])
    background = float(parameters[3]) if settings.fit_y0 else 0.0
    if not all(math.isfinite(value) for value in (signal, center, sigma, background)):
        return None
    width_resolved = sigma >= RESOLVED_SIGMA_BINS * bin_width_ns
    variance = float(covariance[2, 2])
    covariance_failed = any(issubclass(item.category, OptimizeWarning) for item in caught)
    if width_resolved and (covariance_failed or not math.isfinite(variance) or variance < 0.0):
        # A resolved width needs a usable uncertainty; a sub-bin width has a
        # flat sigma direction, so only its upper limit is reported.
        return None
    peak_height = signal * float(
        _binned_gaussian_with_background(np.array([center]), 1.0, center, sigma, 0.0,
                                         bin_width=bin_width_ns)[0]
    )
    peak_significance = peak_height / math.sqrt(max(peak_height + background, 1.0))
    if signal < 50.0 or peak_significance < 3.0:
        return None

    fitted = model(x, signal, center, sigma, background)
    degrees_of_freedom = max(len(y) - n_params, 1)
    reduced_chi_square = float(
        np.sum(np.square(y - fitted) / np.maximum(fitted, 1.0)) / degrees_of_freedom
    )
    return CoincidencePeakFit(
        center_ns=center,
        sigma_ns=sigma,
        fwhm_ns=_GAUSSIAN_FWHM_FACTOR * sigma,
        fwhm_uncertainty_ns=(
            _GAUSSIAN_FWHM_FACTOR * math.sqrt(variance) if width_resolved else math.nan
        ),
        amplitude_per_bin=peak_height,
        background_per_bin=background,
        signal_counts=signal,
        reduced_chi_square=reduced_chi_square,
        fit_low_ns=float(x[0]) - 0.5 * bin_width_ns,
        fit_high_ns=float(x[-1]) + 0.5 * bin_width_ns,
        bin_width_ns=bin_width_ns,
        width_resolved=width_resolved,
    )


@dataclass
class _PairLane:
    """Sorted events. Marked CH0 anchors are closed, marked CH1 partners counted."""

    time: np.ndarray
    energy: np.ndarray
    offset: np.ndarray
    marked: np.ndarray

    @classmethod
    def empty(cls) -> _PairLane:
        return cls(np.empty(0, "i8"), np.empty(0, "u2"), np.empty(0, "i2"), np.empty(0, "?"))

    def take(self, index: slice | np.ndarray) -> _PairLane:
        return _PairLane(
            self.time[index], self.energy[index], self.offset[index], self.marked[index]
        )

    def append(self, times: np.ndarray, energies: np.ndarray, offsets: np.ndarray) -> _PairLane:
        if not times.size:
            return self
        lane = _PairLane(
            np.concatenate((self.time, times)),
            np.concatenate((self.energy, energies)),
            np.concatenate((self.offset, offsets)),
            np.concatenate((self.marked, np.zeros(len(times), dtype=bool))),
        )
        # Fine timing can reorder events even across a block boundary.
        tail = lane.time[max(0, len(self.time) - 1) :]
        if np.any(tail[1:] < tail[:-1]):
            return lane.take(lane.time.argsort(kind="stable"))
        return lane


def _pair_indices(left: np.ndarray, right: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expand half-open partner ranges with bounded scratch space even for dense gates."""
    anchors = np.flatnonzero(right > left)
    if not anchors.size:
        return
    counts = right[anchors] - left[anchors]
    if counts.max() == 1:
        yield anchors, left[anchors]
        return
    ends = np.cumsum(counts)
    # A single dense block can contain quadratically many pairs.
    for start in range(0, int(ends[-1]), 131_072):
        slots = np.arange(start, min(start + 131_072, int(ends[-1])))
        groups = ends.searchsorted(slots, side="right")
        i = anchors[groups]
        yield i, right[i] - (ends[groups] - slots)


class CoincidenceAnalyzer:
    """Incremental matcher with exact integer event-time coordinates.

    Ordinary AND emits every pair inside the inclusive time gate. One event
    may therefore participate in several pairs; accepted event histograms and
    counts contain unique participating events. Veto and XOR accept an event
    only after the opposite stream's event-time watermark proves that its
    inclusive partner window is complete.
    """

    def __init__(self, settings: CoincidenceSettings, *, max_pending: int = 1_000_000):
        self.settings = settings
        self.max_pending = max_pending
        self._lanes: list[_PairLane] | None = None
        if settings.operator == "AND" and not (settings.not_ch0 or settings.not_ch1):
            self._lanes = [_PairLane.empty(), _PairLane.empty()]
        self._events: tuple[list[_Event], list[_Event]] = ([], [])
        self._times: tuple[list[int], list[int]] = ([], [])
        self._cursor = [0, 0]
        self._watermark: list[int | None] = [None, None]
        self._raw_last: list[int | None] = [None, None]
        self._low_units = settings.low_q
        self._high_units = settings.high_q
        self._bin_units = settings.bin_width_q
        delay_bins = (self._high_units - self._low_units) // self._bin_units + 1
        self.delay_counts = np.zeros(delay_bins, dtype=np.uint64)
        self.energy_counts = (
            np.zeros(HISTOGRAM_BINS, dtype=np.uint64),
            np.zeros(HISTOGRAM_BINS, dtype=np.uint64),
        )
        self.prompt_matrix = np.zeros(
            (COINCIDENCE_MATRIX_BINS, COINCIDENCE_MATRIX_BINS), dtype=np.uint64
        )
        self.random_matrix = np.zeros_like(self.prompt_matrix)
        self.pairs = 0
        self.random_pairs = 0
        self.accepted = [0, 0]
        self.ambiguous = 0
        self.zero_timestamps = 0
        self.cfd_valid = 0
        self.psd_zc_valid = 0
        self.cfd_skipped = 0
        self.zero_offset_rejected = [0, 0]
        self.cfd_candidates = [0, 0]
        self.cfd_usable = [0, 0]
        self.fine_out_of_range = 0
        self.offset_boundary_pairs = 0
        self.outside_roi = 0
        self.energy_overflow = 0
        self._rate_origin: int | None = None
        self._rate: dict[int, int] = {}

    def add_batch(self, channel: int, events: np.ndarray) -> None:
        if channel not in (0, 1):
            raise ValueError("coincidence channel must be 0 or 1")
        names = events.dtype.names or ()
        if not {"timestamp", "marker", "trapezoid_energy"}.issubset(names):
            raise ValueError("IIO list-mode timestamp, marker, and energy are required")
        if self.settings.fine_timing and not {"zc_offset", "zc_estimation"}.issubset(names):
            raise ValueError("CFD timing requires offset and signed Q2.14 fields")
        ticks = events["timestamp"]
        if not len(ticks):
            return

        zero = ticks == 0
        self.zero_timestamps += int(np.count_nonzero(zero))
        valid = ticks[~zero]
        if not len(valid):
            return
        first, last = int(valid[0]), int(valid[-1])
        previous = self._raw_last[channel]
        if previous is not None and first < previous:
            raise ValueError(f"channel {channel} list-mode timestamps reversed")
        if np.any(valid[1:] < valid[:-1]):
            raise ValueError(f"channel {channel} list-mode timestamps reversed within frame")
        self._raw_last[channel] = last

        calibration_q = -self.settings.channel_delay_q if channel == 1 else 0
        # A valid fine correction has a minimum of -1 ADC sample. Unsigned
        # whole-sample offsets only move an event later in the encoded profile.
        earliest_correction = -ADC_SAMPLE_Q if self.settings.fine_timing else 0
        self._watermark[channel] = last * COARSE_TICK_Q + calibration_q + earliest_correction

        marker = events["marker"]
        psd_valid = (marker & MARKER_PSD_ZC_VALID) != 0
        cfd_valid = ((marker & MARKER_CFD_VALID) != 0) & ~psd_valid
        self.cfd_valid += int(np.count_nonzero(cfd_valid & ~zero))
        self.psd_zc_valid += int(np.count_nonzero(psd_valid & ~zero))

        selected = ~zero
        # Preserve START in the capture and timestamp checks. Pairing both
        # channels' control records would add a false zero-delay coincidence.
        if (
            previous is None
            and events.dtype == IIO_LM_EVENT_DTYPE
            and listmode_start_index(events[:1].tobytes()) == 0
        ):
            selected[0] = False
        # Capture-validated application mapping. The producer calls this the
        # selected energy estimator; it is not guaranteed to be trapezoidal.
        energies = np.right_shift(events["trapezoid_energy"], DMA_ENERGY_TO_MCA_SHIFT)
        roi = self.settings.roi_ch0 if channel == 0 else self.settings.roi_ch1
        if roi is not None:
            inside = (energies >= roi[0]) & (energies <= roi[1])
            self.outside_roi += int(np.count_nonzero(selected & ~inside))
            selected &= inside

        if self.settings.fine_timing:
            candidates = int(np.count_nonzero(selected))
            self.cfd_candidates[channel] += candidates
            estimates = events["zc_estimation"]
            fine_in_range = (estimates >= FINE_RAW_MIN) & (estimates <= FINE_RAW_MAX)
            self.fine_out_of_range += int(np.count_nonzero(selected & cfd_valid & ~fine_in_range))
            selected &= cfd_valid & fine_in_range
            usable = int(np.count_nonzero(selected))
            self.cfd_usable[channel] += usable
            self.cfd_skipped += candidates - usable
            if self.settings.filter_zero_zc_offset:
                # The optional cut tests the whole-sample offset. A zero
                # interpolation fraction alone is a valid sample crossing.
                zero_offset = events["zc_offset"] == 0
                rejected = int(np.count_nonzero(selected & zero_offset))
                self.zero_offset_rejected[channel] += rejected
                self.cfd_skipped += rejected
                selected &= ~zero_offset

        if self._lanes is not None:
            # Reserve signed headroom for fixed-point conversion, calibration,
            # both sidebands and the pruning horizon. Other layouts retain the
            # original arbitrary-precision path, including overflow diagnostics.
            if events.dtype != IIO_LM_EVENT_DTYPE or last >= 1 << 46 or max(
                abs(calibration_q), abs(self._low_units), abs(self._high_units),
                self.settings.random_sideband_gap_q,
            ) >= 1 << 58:
                self._use_scalar_events()
            else:
                times = ticks[selected].astype(np.int64) * COARSE_TICK_Q + calibration_q
                offsets = events["zc_offset"][selected].astype(np.int16)
                if self.settings.fine_timing:
                    times += offsets.astype(np.int64) * ADC_SAMPLE_Q + estimates[selected]
                self._lanes[channel] = self._lanes[channel].append(
                    times, energies[selected], offsets
                )
                self._advance_pairs()
                return

        if self.settings.fine_timing:
            incoming: list[_Event] = []
            for tick, energy, zc_offset, zc_estimation in zip(
                ticks[selected],
                energies[selected],
                events["zc_offset"][selected],
                estimates[selected],
                strict=True,
            ):
                offset = int(zc_offset)
                corrected = (
                    int(tick) * COARSE_TICK_Q
                    + calibration_q
                    + cfd_correction_q(offset, int(zc_estimation))
                )
                incoming.append(_Event(corrected, int(energy), offset))
            # Fine corrections can reorder nearby records and block edges.
            incoming.sort(key=lambda event: event.tick)
            pending = self._events[channel]
            if pending and incoming and incoming[0].tick < pending[-1].tick:
                pending[:] = merge(pending, incoming, key=lambda event: event.tick)
                self._times[channel][:] = [event.tick for event in pending]
                self._cursor[channel] = next(
                    (index for index, event in enumerate(pending) if not event.evaluated),
                    len(pending),
                )
            else:
                pending.extend(incoming)
                self._times[channel].extend(event.tick for event in incoming)
        else:
            for tick, energy in zip(ticks[selected], energies[selected], strict=True):
                corrected = int(tick) * COARSE_TICK_Q + calibration_q
                self._events[channel].append(_Event(corrected, int(energy)))
                self._times[channel].append(corrected)

        if sum(map(len, self._events)) > self.max_pending:
            raise RuntimeError("coincidence pending-event limit exceeded; results are invalid")
        self._advance()

    def finish_channel(self, channel: int) -> None:
        """Advance an exhausted file's watermark while the other file still has data.

        Offline readers know EOF independently. Without this proof, a long tail
        would accumulate unresolved events until the pending-event limit.
        """
        self._watermark[channel] = (1 << 64) * COARSE_TICK_Q + 256 * ADC_SAMPLE_Q + 1

    def finish(self) -> None:
        """Finalize only after both producer streams have stopped and drained."""
        terminal = (1 << 64) * COARSE_TICK_Q + 256 * ADC_SAMPLE_Q + 1
        self._watermark = [terminal, terminal]
        if self._lanes is not None:
            self._advance_pairs(final=True)
        else:
            self._advance()

    def snapshot(self) -> CoincidenceSnapshot:
        if self._rate:
            latest = max(self._rate)
            absolute_seconds = range(max(min(self._rate), latest - 599), latest + 1)
            origin = self._rate_origin or 0
            seconds = np.array([second - origin for second in absolute_seconds], dtype=np.int64)
            rate_counts = np.array(
                [self._rate.get(second, 0) for second in absolute_seconds], dtype=np.uint64
            )
        else:
            seconds = np.array([], dtype=np.int64)
            rate_counts = np.array([], dtype=np.uint64)
        return CoincidenceSnapshot(
            self.delay_counts.copy(),
            self.energy_counts[0].copy(),
            self.energy_counts[1].copy(),
            self.prompt_matrix.copy(),
            self.random_matrix.copy(),
            seconds,
            rate_counts,
            self.pairs,
            self.random_pairs,
            self.accepted[0],
            self.accepted[1],
            self.ambiguous,
            self.zero_timestamps,
            self.cfd_valid,
            self.psd_zc_valid,
            self.cfd_skipped,
            self.fine_out_of_range,
            self.offset_boundary_pairs,
            self.outside_roi,
            self.energy_overflow,
            (self.zero_offset_rejected[0], self.zero_offset_rejected[1]),
            (self.cfd_candidates[0], self.cfd_candidates[1]),
            (self.cfd_usable[0], self.cfd_usable[1]),
        )

    def _use_scalar_events(self) -> None:
        """Transfer pending AND events before using unbounded Python integer times."""
        assert self._lanes is not None
        for channel, lane in enumerate(self._lanes):
            for tick, energy, offset, marked in zip(
                lane.time, lane.energy, lane.offset, lane.marked, strict=True
            ):
                event = _Event(
                    int(tick), int(energy), int(offset) if self.settings.fine_timing else None
                )
                event.evaluated = not channel and bool(marked)
                event.accepted = bool(marked)
                self._events[channel].append(event)
                self._times[channel].append(event.tick)
        self._lanes = None

    def _accept_batch(self, channel: int, lane: _PairLane, indices: np.ndarray) -> None:
        if not indices.size:
            return
        self.accepted[channel] += len(indices)
        # Native unsigned 16-bit energies shifted by two always fit the histogram.
        np.add.at(self.energy_counts[channel], lane.energy[indices].astype(np.intp), np.uint64(1))
        seconds = lane.time[indices] // (TIME_Q_PER_NS * 1_000_000_000)
        # Both sets of participants are sorted. Most batches span just one second.
        boundaries = np.flatnonzero(seconds[1:] != seconds[:-1]) + 1
        for start, end in zip([0, *boundaries], [*boundaries, len(seconds)], strict=True):
            key, count = seconds[start], end - start
            second = int(key)
            if self._rate_origin is None or second < self._rate_origin:
                self._rate_origin = second
            self._rate[second] = self._rate.get(second, 0) + int(count)
            if len(self._rate) > 600:
                del self._rate[min(self._rate)]

    def _count_windows(
        self, a: _PairLane, b: _PairLane, left: np.ndarray, right: np.ndarray, *, prompt: bool
    ) -> None:
        if prompt:
            self.ambiguous += int(np.count_nonzero(right - left > 1))
            self._accept_batch(0, a, np.flatnonzero(right > left))
        matrix = self.prompt_matrix if prompt else self.random_matrix
        scale = COINCIDENCE_MATRIX_CHANNELS_PER_BIN
        for i, j in _pair_indices(left, right):
            rows = b.energy[j].astype(np.intp) // scale
            cells = rows * COINCIDENCE_MATRIX_BINS + a.energy[i] // scale
            np.add.at(matrix.ravel(), cells, np.uint64(1))
            if not prompt:
                self.random_pairs += len(i)
                continue
            self.pairs += len(i)
            bins = (b.time[j] - a.time[i] - self._low_units) // self._bin_units
            np.add.at(self.delay_counts, bins, np.uint64(1))
            if self.settings.fine_timing:
                diff = np.abs(b.offset[j] - a.offset[i])
                self.offset_boundary_pairs += int(np.count_nonzero(diff > 128))
            partners = j if np.all(j[1:] > j[:-1]) else np.unique(j)
            fresh = partners[~b.marked[partners]]
            b.marked[fresh] = True
            self._accept_batch(1, b, fresh)

    def _advance_pairs(self, *, final: bool = False) -> None:
        assert self._lanes is not None
        a, b = self._lanes
        if len(a.time) + len(b.time) > self.max_pending:
            raise RuntimeError("coincidence pending-event limit exceeded; results are invalid")
        w0, w1 = self._watermark
        if w0 is None or w1 is None:
            return
        gap = self.settings.random_sideband_gap_q
        guard = self._high_units - self._low_units + gap if self.settings.random_sidebands else 0
        # The inclusive upper edge must lie strictly before the opposite watermark.
        stop = len(a.time) if final else int(a.time.searchsorted(w1 - self._high_units - guard))
        ready = np.flatnonzero(~a.marked[:stop])
        if ready.size and b.time.size:
            anchors = a.take(ready)
            low = anchors.time + self._low_units
            high = anchors.time + self._high_units
            search = b.time.searchsorted
            left, right = search(low), search(high, "right")
            self._count_windows(anchors, b, left, right, prompt=True)
            if self.settings.random_sidebands:
                lower_end = search(low - gap) if gap else left
                upper_start = search(high + gap, "right") if gap else right
                self._count_windows(anchors, b, search(low - guard), lower_end, prompt=False)
                self._count_windows(
                    anchors, b, upper_start, search(high + guard, "right"), prompt=False
                )
        a.marked[:stop] = True
        if final:
            self._lanes = [_PairLane.empty(), _PairLane.empty()]
            return
        span = max(abs(self._low_units - guard), abs(self._high_units + guard))
        cutoff = min(w0, w1) - 2 * span - 1
        self._lanes[0] = a.take(slice(min(stop, int(a.time.searchsorted(cutoff))), None))
        self._lanes[1] = b.take(slice(int(b.time.searchsorted(cutoff)), None))

    def _opposite_candidates(self, channel: int, event: _Event) -> list[_Event]:
        opposite = 1 - channel
        if channel == 0:
            low = event.tick + self._low_units
            high = event.tick + self._high_units
        else:
            low = event.tick - self._high_units
            high = event.tick - self._low_units
        times = self._times[opposite]
        return self._events[opposite][bisect_left(times, low) : bisect_right(times, high)]

    def _random_candidates(self, event: _Event) -> list[_Event]:
        """Return CH1 events in two non-overlapping delayed sidebands.

        Each sideband has the same physical width as the inclusive prompt
        window. Their combined counts are therefore scaled by one half before
        subtraction from the prompt matrix. Prompt boundary events are never
        also classified as random events.
        """
        if not self.settings.random_sidebands:
            return []
        width = self._high_units - self._low_units
        gap = self.settings.random_sideband_gap_q
        lower_start = event.tick + self._low_units - gap - width
        lower_stop = event.tick + self._low_units - gap
        upper_start = event.tick + self._high_units + gap
        upper_stop = event.tick + self._high_units + gap + width
        times = self._times[1]
        events = self._events[1]
        lower = events[bisect_left(times, lower_start) : bisect_left(times, lower_stop)]
        upper = events[bisect_right(times, upper_start) : bisect_right(times, upper_stop)]
        return [*lower, *upper]

    def _can_finalize(self, channel: int, event: _Event) -> bool:
        other = self._watermark[1 - channel]
        if other is None:
            return False
        if (
            channel == 0
            and self.settings.operator == "AND"
            and not (self.settings.not_ch0 or self.settings.not_ch1)
            and self.settings.random_sidebands
        ):
            width = self._high_units - self._low_units
            limit = (
                event.tick
                + self._high_units
                + self.settings.random_sideband_gap_q
                + width
            )
        else:
            limit = event.tick + self._high_units if channel == 0 else event.tick - self._low_units
        # Gate edges are inclusive, so only a strictly later watermark closes it.
        return other > limit

    def _accept(self, channel: int, event: _Event) -> None:
        if event.accepted:
            return
        event.accepted = True
        self.accepted[channel] += 1
        if 0 <= event.energy < HISTOGRAM_BINS:
            self.energy_counts[channel][event.energy] += 1
        else:
            self.energy_overflow += 1
        second = event.tick // (TIME_Q_PER_NS * 1_000_000_000)
        if self._rate_origin is None or second < self._rate_origin:
            self._rate_origin = second
        self._rate[second] = self._rate.get(second, 0) + 1
        if len(self._rate) > 600:
            del self._rate[min(self._rate)]

    def _accept_all_pairs(self, event: _Event, candidates: list[_Event]) -> None:
        if candidates:
            self.ambiguous += int(len(candidates) > 1)
            event.paired = True
            self._accept(0, event)
        for partner in candidates:
            partner.paired = True
            self._accept(1, partner)
            self.pairs += 1
            if (
                event.zc_offset is not None
                and partner.zc_offset is not None
                and abs(partner.zc_offset - event.zc_offset) > 128
            ):
                # Diagnostic only. The contract forbids guessing a modular
                # unwrap; the encoded pair remains at its decoded time.
                self.offset_boundary_pairs += 1
            delay_bin = (partner.tick - event.tick - self._low_units) // self._bin_units
            self.delay_counts[delay_bin] += 1
            self._increment_matrix(self.prompt_matrix, event, partner)
        for partner in self._random_candidates(event):
            self.random_pairs += 1
            self._increment_matrix(self.random_matrix, event, partner)

    @staticmethod
    def _increment_matrix(matrix: np.ndarray, ch0: _Event, ch1: _Event) -> None:
        x = ch0.energy // COINCIDENCE_MATRIX_CHANNELS_PER_BIN
        y = ch1.energy // COINCIDENCE_MATRIX_CHANNELS_PER_BIN
        if 0 <= x < COINCIDENCE_MATRIX_BINS and 0 <= y < COINCIDENCE_MATRIX_BINS:
            matrix[y, x] += 1

    def _advance(self) -> None:
        settings = self.settings
        if settings.operator == "OR":
            for channel in (0, 1):
                events = self._events[channel]
                while self._cursor[channel] < len(events):
                    event = events[self._cursor[channel]]
                    if not event.evaluated:
                        self._accept(channel, event)
                        event.evaluated = True
                    self._cursor[channel] += 1
        else:
            for channel in (0, 1):
                if settings.operator == "AND" and not settings.not_ch0 and channel == 1:
                    continue
                if settings.operator == "AND" and settings.not_ch0 and channel == 0:
                    continue
                if settings.operator == "AND" and settings.not_ch1 and channel == 1:
                    continue
                events = self._events[channel]
                while self._cursor[channel] < len(events):
                    event = events[self._cursor[channel]]
                    if event.evaluated:
                        self._cursor[channel] += 1
                        continue
                    if not self._can_finalize(channel, event):
                        break
                    candidates = self._opposite_candidates(channel, event)
                    if settings.operator == "AND" and not (settings.not_ch0 or settings.not_ch1):
                        self._accept_all_pairs(event, candidates)
                    elif not candidates:
                        self._accept(channel, event)
                    event.evaluated = True
                    self._cursor[channel] += 1
        self._prune()

    def _prune(self) -> None:
        if None in self._watermark:
            return
        assert self._watermark[0] is not None and self._watermark[1] is not None
        if self.settings.random_sidebands:
            width = self._high_units - self._low_units
            gap = self.settings.random_sideband_gap_q
            span = max(
                abs(self._low_units - gap - width),
                abs(self._high_units + gap + width),
            )
        else:
            span = max(abs(self._low_units), abs(self._high_units))
        cutoff = min(self._watermark[0], self._watermark[1]) - 2 * span - 1
        for channel in (0, 1):
            times = self._times[channel]
            removable = min(bisect_left(times, cutoff), self._cursor[channel])
            if self.settings.operator == "AND" and not self.settings.not_ch0 and channel == 1:
                removable = bisect_left(times, cutoff)
            if self.settings.operator == "AND" and self.settings.not_ch0 and channel == 0:
                removable = bisect_left(times, cutoff)
            if self.settings.operator == "AND" and self.settings.not_ch1 and channel == 1:
                removable = bisect_left(times, cutoff)
            if removable:
                del times[:removable]
                del self._events[channel][:removable]
                self._cursor[channel] = max(0, self._cursor[channel] - removable)
