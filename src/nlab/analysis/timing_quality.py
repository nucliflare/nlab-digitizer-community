"""Advisory timing checks from existing coincidence products, without event matching."""

from __future__ import annotations

from dataclasses import dataclass

from nlab.analysis.coincidence import (
    TICK_NS,
    CoincidencePeakFit,
    CoincidenceSettings,
    CoincidenceSnapshot,
)

# Display heuristics, not device specifications or acquisition cuts.
_MIN_EVENTS = 100
_TICK_TOLERANCE_NS = 0.5


@dataclass(frozen=True)
class TimingReference:
    """One drained live peak from the same pair of MCA panels."""

    settings: CoincidenceSettings
    controls: tuple[tuple[float, ...], ...]
    center_ns: float


def comparable_peak(fit: CoincidencePeakFit) -> bool:
    # A broad peak cannot reliably distinguish a one-tick change.
    return fit.signal_counts >= _MIN_EVENTS and fit.fwhm_ns < TICK_NS / 2


def _percentage(count: int, total: int) -> str:
    if not total:
        return "—"
    if 0 < count * 10000 < total:
        return f"{100 * count / total:.2g}%"
    return f"{count / total:.2%}" if 0 < count * 100 < total else f"{count / total:.1%}"


def timing_quality(
    snapshot: CoincidenceSnapshot,
    settings: CoincidenceSettings,
    fit: CoincidencePeakFit | None,
    previous_center_ns: float | None = None,
) -> tuple[str, str]:
    """Return a short readout and any cautions. Never infer true-pair efficiency."""
    if not settings.fine_timing:
        return "", ""
    fractions: list[str] = []
    warnings: list[str] = []
    for channel, (usable, total) in enumerate(
        zip(snapshot.cfd_usable, snapshot.cfd_candidates, strict=True)
    ):
        fractions.append(f"CH{channel} {_percentage(usable, total)}")
        if total >= _MIN_EVENTS and 2 * usable < total:
            warnings.append(f"CH{channel} low CFD coverage")
    if warnings:
        warnings.append("Check MCA polarity, CFD window and PSD ZC")
    if snapshot.fine_out_of_range:
        warnings.append(f"{snapshot.fine_out_of_range:,} out-of-range CFD estimates")
    summary = "CFD after ROI  ·  " + "  /  ".join(fractions)
    if settings.operator == "AND" and not (settings.not_ch0 or settings.not_ch1):
        # A participant may have several partners. Raw pair counts could give >100%.
        participants = (snapshot.accepted_ch0, snapshot.accepted_ch1)
        paired = [
            _percentage(
                participants[ch], snapshot.cfd_usable[ch] - snapshot.zero_offset_rejected[ch],
            )
            for ch in (0, 1)
        ]
        summary += "  ·  Paired after cuts (CH0/CH1)  " + " / ".join(paired)
        if fit is not None and comparable_peak(fit):
            if min(fit.center_ns - settings.low_ns, settings.high_ns - fit.center_ns) < max(
                fit.fwhm_ns, settings.bin_width_ns
            ):
                warnings.append("Peak near Δt gate edge. Check the timing window")
            if previous_center_ns is not None:
                # nlab-digitizer-qa c764901, findings D13. A changed input delay
                # or a different peak can also move the centre by one tick.
                shift = fit.center_ns - previous_center_ns
                if abs(abs(shift) - TICK_NS) <= _TICK_TOLERANCE_NS:
                    warnings.append(
                        f"Peak moved {shift:+.2f} ns since last START. Check sync and input delay"
                    )
    return summary, "  ·  ".join(warnings)
