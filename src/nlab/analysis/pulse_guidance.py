"""Read-only Scope Auto Setup guidance for the same channel's MCA controls.

The examples in nlab-digitizer-qa c764901, findings D2 and D16–17, are
bench observations. The checks here screen candidates for a manual trial.
They neither identify a detector nor change acquisition settings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from nlab.hardware.digitizer.mca_parameters import PARAMETERS
from nlab.hardware.digitizer.scope import (
    SCOPE_ADC_HIGH,
    SCOPE_ADC_LOW,
    SCOPE_ADC_SAMPLE_PERIOD_NS,
    SCOPE_DATAPATH_CLOCK_PERIOD_NS,
)

_POINT_NS = SCOPE_DATAPATH_CLOCK_PERIOD_NS
_SPAN = SCOPE_ADC_HIGH - SCOPE_ADC_LOW
_MIN_F, _MAX_F, _STEP_F = PARAMETERS["crrc2_fdelay_samples"]


@dataclass(frozen=True)
class PulseProfile:
    polarity: int
    amplitude: float
    noise_sigma: float
    rise_ns: float | None = None
    decay_ns: float | None = None
    caution: str = ""

    def summary(self) -> str:
        if self.caution:
            return self.caution
        sign = "negative" if self.polarity < 0 else "positive"
        parts = [sign, f"peak {self.amplitude:,.0f} ADC counts", f"noise σ {self.noise_sigma:.0f}"]
        if self.rise_ns is not None:
            parts.append(
                f"10–90% rise unresolved at {_POINT_NS} ns/point"
                if self.rise_ns < _POINT_NS else f"10–90% rise ≈ {self.rise_ns:.0f} ns"
            )
        if self.decay_ns is not None:
            parts.append(f"tail τ ≈ {self.decay_ns:.0f} ns")
        return "  ·  ".join(parts)


def _rise_ns(pulse: np.ndarray, peak: int, amplitude: float) -> float | None:
    # Last crossings before the peak of an isolated, baseline-subtracted pulse.
    def crossing(fraction: float) -> float | None:
        level = fraction * amplitude
        below = np.flatnonzero(pulse[:peak] <= level)
        if not len(below):
            return None
        i = int(below[-1])
        return i + float((level - pulse[i]) / (pulse[i + 1] - pulse[i]))

    start, end = crossing(0.1), crossing(0.9)
    if start is None or end is None or start < 1:
        return None
    if np.any(np.diff(pulse[int(start):peak + 1]) < -0.05 * amplitude):
        return None
    return (end - start) * _POINT_NS


def _decay_ns(tail: np.ndarray, amplitude: float) -> float | None:
    """Fit the 80–20% tail only when it looks like a single exponential."""
    end = np.flatnonzero(tail <= 0.20 * amplitude)
    if not len(end):
        return None
    section = tail[:int(end[0])]
    start = np.flatnonzero(section <= 0.8 * amplitude)
    if not len(start) or np.any(np.diff(section) > 0.04 * amplitude):
        return None
    values = section[int(start[0]):]
    if len(values) < 6 or values[-1] > 0.30 * amplitude:
        return None
    y = np.log(values / amplitude)
    x = np.arange(len(y), dtype=float) * _POINT_NS
    x -= x.mean()
    slope = float(x @ (y - y.mean()) / (x @ x))
    if slope >= 0 or np.max(np.abs(y - y.mean() - slope * x)) > 0.08:
        return None
    return -1.0 / slope


def _consistent(values: list[float], *, tolerance: float) -> float | None:
    if len(values) < 3:
        return None
    median = float(np.median(values))
    return median if all(abs(value - median) <= tolerance * median for value in values) else None


def pulse_profile(
    frames: Sequence[np.ndarray], *, baseline: float, noise_sigma: float,
    polarity: int, verified: bool,
) -> PulseProfile:
    """Use existing post-DAC viewer frames only, including the final trigger check."""
    def unavailable(reason: str) -> PulseProfile:
        return PulseProfile(polarity, 0.0, noise_sigma, caution=reason)

    if not verified:
        return unavailable("Trigger unverified. Repeat Auto Setup before tuning MCA.")
    rises: list[float] = []
    decays: list[float] = []
    amplitudes: list[float] = []
    for frame in frames:
        if not frame.size:
            continue
        if frame.min() <= SCOPE_ADC_LOW or frame.max() >= SCOPE_ADC_HIGH:
            return unavailable("ADC saturation. Check the input range before tuning MCA.")
        pulse = polarity * (np.asarray(frame, dtype=float) - baseline)
        peak = int(np.argmax(pulse))
        amplitude = float(pulse[peak])
        if amplitude < max(20 * noise_sigma, 256) or -pulse.min() > 0.25 * amplitude:
            continue
        rise = _rise_ns(pulse, peak, amplitude)
        if rise is None:
            continue
        amplitudes.append(amplitude)
        rises.append(rise)
        decay = _decay_ns(pulse[peak:], amplitude)
        if decay is not None:
            decays.append(decay)
    if len(rises) < 3:
        return unavailable("Too few clean pulses. Check the baseline and repeat Auto Setup.")
    return PulseProfile(
        polarity, float(np.median(amplitudes)), noise_sigma,
        _consistent(rises, tolerance=0.5),
        _consistent(decays, tolerance=0.15) if 2 * len(decays) > len(rises) else None,
    )


def mca_guidance(
    profile: PulseProfile, *, positive: bool, trigger_source: int, f_delay_ns: int,
    pzc: int, cfd_enabled: bool, pretrigger_ns: int, low_ns: int, high_ns: int, frame_ns: int,
) -> str:
    """Compare the last survey with displayed MCA values. All timings here are in ns."""
    if profile.caution:
        return profile.caution
    if positive != (profile.polarity > 0):
        sign = "Positive" if profile.polarity > 0 else "Negative"
        return f"Scope saw {sign.lower()} pulses. Check MCA polarity ({sign}) first."

    advice: list[str] = []
    if cfd_enabled:
        # PetaLinux 98ced6f docs/user-api.md P2 and ABI2 inclusive window.
        # D2 does not support a universal +8 ns default, especially for small pulses.
        valid_window = (
            0 <= low_ns <= high_ns < frame_ns and 0 <= pretrigger_ns <= high_ns
            and all(ns % _POINT_NS == 0 for ns in (pretrigger_ns, low_ns, high_ns, frame_ns))
        )
        later = pretrigger_ns + _POINT_NS
        if not valid_window:
            advice.append(
                "Check CFD timing. Use pretrigger ≤ TW low ≤ TW high < frame on the 8 ns grid."
            )
        elif low_ns < pretrigger_ns:
            advice.append(f"Check TW low at {pretrigger_ns} ns to exclude pretrigger crossings.")
        elif profile.amplitude < 0.1 * _SPAN:
            advice.append(
                f"Small pulses. Compare CFD coverage at TW low {pretrigger_ns} ns."
                if low_ns > pretrigger_ns else
                "Small pulses. Delaying TW low may reduce CFD coverage."
            )
        elif (
            profile.rise_ns is not None and profile.rise_ns <= 2 * _POINT_NS
            and profile.amplitude >= 0.20 * _SPAN and low_ns == pretrigger_ns
            and later <= high_ns
        ):
            advice.append(
                f"Fast pulses. Compare TW low {low_ns} vs {later} ns. "
                "Check CFD coverage and peak width, including small pulses."
            )
    if trigger_source in (1, 2):
        delay, remainder = divmod(f_delay_ns, SCOPE_ADC_SAMPLE_PERIOD_NS)
        if profile.decay_ns is None:
            advice.append("No repeatable exponential tail for PZC.")
        elif not remainder and _MIN_F <= delay <= _MAX_F and (delay - _MIN_F) % _STEP_F == 0:
            # QA D16, single exponential only. PZC is displayed as signed raw Q15.
            candidate = round(32768 * math.exp(-f_delay_ns / profile.decay_ns))
            if 0 < candidate <= PARAMETERS["crrc2_pzc_raw"][1] and candidate != pzc:
                advice.append(
                    f"At F delay {f_delay_ns} ns, compare PZC {pzc} with ≈ {candidate} "
                    f"(τ ≈ {profile.decay_ns:.0f} ns). Check for repeated triggers and pile-up."
                )
    return " ".join(advice) or "No change suggested for the current trigger and CFD settings."
