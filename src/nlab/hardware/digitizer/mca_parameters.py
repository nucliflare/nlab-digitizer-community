"""MCA parameter ABI2 domains from PetaLinux c546f14; no transport access.

Sample fields are original ADC positions (2 ns each), not encoded registers.
This module validates requests; it does not infer detector calibration.

The blocks whose domains are listed here belong to standard digital
pulse-processing families: trapezoidal shaping (Jordanov and Knoll 1994;
Jordanov et al. 1994), recursive CR-(RC)^n shaping (Nakhostin 2011) and
constant-fraction timing (Gedcke and McDonald 1968; digital form in
Fallu-Labruyere et al. 2007). The PetaLinux driver and firmware remain the
authority on their exact implementation.

References
----------
Jordanov, V. T., Knoll, G. F. (1994). Digital synthesis of pulse shapes in
    real time for high resolution radiation spectroscopy. Nucl. Instrum.
    Methods Phys. Res. A 345, 337-345. doi:10.1016/0168-9002(94)91011-1
Jordanov, V. T., Knoll, G. F., Huber, A. C., Pantazis, J. A. (1994).
    Digital techniques for real-time pulse shaping in radiation measurements.
    Nucl. Instrum. Methods Phys. Res. A 353, 261-264.
    doi:10.1016/0168-9002(94)91652-7
Nakhostin, M. (2011). Recursive algorithms for real-time digital
    CR-(RC)^n pulse shaping. IEEE Trans. Nucl. Sci. 58, 2378-2381.
    doi:10.1109/TNS.2011.2164556
Gedcke, D. A., McDonald, W. J. (1968). Design of the constant fraction of
    pulse height trigger for optimum time resolution. Nucl. Instrum. Methods
    58, 253-260. doi:10.1016/0029-554X(68)90473-4
Fallu-Labruyere, A., Tan, H., Hennig, W., Warburton, W. K. (2007). Time
    resolution studies using digital constant fraction discrimination.
    Nucl. Instrum. Methods Phys. Res. A 579, 247-251.
    doi:10.1016/j.nima.2007.04.048
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

PARAMETER_ABI_VERSION = 2
PARAMETER_UNITS = "adc_samples"
# vdpp-pulse-processor.c PP_FRAME_SAMPLES_MIN (PetaLinux a866a13): a frame
# store below 16 ADC samples (32 ns) returns ERANGE, and START or list-mode
# arming refuses the inactive reset readback of 4. The reference preflight
# applies this floor to older ABI2 drivers too; drivers report it as
# read-only frame_samples_min, and a stricter reported floor is honoured.
FRAME_SAMPLES_MIN = 16
PARAMETERS: dict[str, tuple[int, int, int]] = {
    "external_trigger_enable": (0, 1, 1),
    "measurement_time_raw": (0, 4294967295, 1),
    "trigger_source": (0, 2, 1),
    "trigger_level_raw": (-32768, 32767, 1),
    "pulse_polarity": (0, 1, 1),
    "baseline_window": (0, 6, 1),
    "pileup_window_raw": (0, 255, 1),
    "energy_bin": (0, 9, 1),
    "pretrigger_samples": (0, 2044, 4),
    "frame_samples": (FRAME_SAMPLES_MIN, 4096, 4),
    "cfd_enable": (0, 1, 1),
    "cfd_factor_raw": (0, 32767, 1),
    "cfd_delay_samples": (5, 132, 1),
    "cfd_window_low_samples": (0, 32764, 4),
    "cfd_window_high_samples": (0, 32764, 4),
    "charge_comparison_enable": (0, 1, 1),
    "charge_comparison_samples": (4, 32768, 4),
    "crrc2_cdelay": (0, 6, 1),
    "crrc2_fdelay_samples": (4, 508, 4),
    "crrc2_pzc_raw": (-32768, 32767, 1),
    "trapezoid_enable": (0, 1, 1),
    "trapezoid_r_samples": (8, 2044, 4),
    "trapezoid_m_samples": (0, 2044, 4),
    "trapezoid_beta_raw": (0, 4294967295, 1),
    "trapezoid_start_offset_samples": (0, 8188, 4),
    "trapezoid_flat_top_window": (0, 6, 1),
    "psd_zero_crossing_enable": (0, 1, 1),
    "psd_zero_crossing_mode": (0, 2, 1),
    "psd_window_low_samples": (0, 32764, 4),
    "psd_window_high_samples": (0, 32764, 4),
}



@dataclass(frozen=True)
class PileupLimits:
    """Pile-up admission limits of one pulse-processor driver.

    pp_validate_config_locked() (PetaLinux 03f312d) admits
    ``pileup_window_raw`` only up to ``window_raw_max`` and, when it is
    nonzero, only while ``(frame_samples/4 - 1) * (pileup_window_raw + 1)``
    fits ``nonfinal_beats_max`` non-final processing beats. Drivers report both
    as read-only ``pileup_window_raw_max`` and ``pileup_nonfinal_beats_max``:
    31 and 32736 on HW101 SW103024/SW103025 (16-bit local counter), 255 and
    511 on other builds since b187253. Older ABI-v2 drivers report neither and
    enforce 255 and 255, the defaults. A budget is not a raw counter maximum,
    and zero is not an "unlimited" sentinel.
    """

    window_raw_max: int = 255
    nonfinal_beats_max: int = 255

    def __post_init__(self) -> None:
        field_max = PARAMETERS["pileup_window_raw"][1]
        for name, value in (
            ("pileup_window_raw_max", self.window_raw_max),
            ("pileup_nonfinal_beats_max", self.nonfinal_beats_max),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"MCA {name} must be a positive integer; got {value!r}")
        if self.window_raw_max > field_max:
            raise ValueError(
                f"MCA pileup_window_raw_max {self.window_raw_max} exceeds the "
                f"{field_max} field maximum"
            )


LEGACY_PILEUP_LIMITS = PileupLimits()

# Explicit, disabled-algorithm startup configuration, not a detector calibration.
DEFAULT_PARAMETERS = {name: bounds[0] for name, bounds in PARAMETERS.items()}
DEFAULT_PARAMETERS.update(
    {
        "trigger_level_raw": -512,
        "baseline_window": 3,
        "pretrigger_samples": 12,
        "frame_samples": 128,
        "cfd_factor_raw": 13107,
        "cfd_delay_samples": 5,
        # Window starts at the trigger beat (low >= pretrigger, P2).
        "cfd_window_low_samples": 12,
        "cfd_window_high_samples": 44,
        "crrc2_cdelay": 3,
        "crrc2_pzc_raw": 32761,
        "trapezoid_r_samples": 32,
        "trapezoid_m_samples": 32,
        "trapezoid_start_offset_samples": 64,
        "psd_window_high_samples": 8,
    }
)


def contract_pileup_limits(contract: Mapping[str, object]) -> PileupLimits:
    """Pile-up admission limits a backend's parameter contract reports."""

    def reported(name: str, default: int) -> int:
        value = contract.get(name, default)
        if type(value) is not int:
            raise ValueError(f"MCA {name} must be a positive integer; got {value!r}")
        return value

    return PileupLimits(
        window_raw_max=reported("pileup_window_raw_max", LEGACY_PILEUP_LIMITS.window_raw_max),
        nonfinal_beats_max=reported(
            "pileup_nonfinal_beats_max", LEGACY_PILEUP_LIMITS.nonfinal_beats_max
        ),
    )


def contract_frame_samples_min(contract: Mapping[str, object]) -> int:
    """Frame floor a backend's parameter contract reports, never below 16."""
    value = contract.get("frame_samples_min", FRAME_SAMPLES_MIN)
    field_max = PARAMETERS["frame_samples"][1]
    if type(value) is not int or not 0 < value <= field_max:
        raise ValueError(
            f"MCA frame_samples_min must be a positive integer up to {field_max}; "
            f"got {value!r}"
        )
    return max(value, FRAME_SAMPLES_MIN)


def validate_frame_floor(frame_samples: int, frame_samples_min: int) -> None:
    """Refuse a window shorter than the driver's floor before any write."""
    if frame_samples < frame_samples_min:
        raise ValueError(
            f"MCA window {2 * frame_samples} ns ({frame_samples} samples) is shorter "
            f"than this driver's minimum of {2 * frame_samples_min} ns "
            f"({frame_samples_min} samples, frame_samples_min)."
        )


def validate_parameters(
    values: Mapping[str, object],
    *,
    complete: bool = False,
    pileup_limits: PileupLimits = LEGACY_PILEUP_LIMITS,
) -> dict[str, int]:
    result: dict[str, int] = {}
    for name, value in values.items():
        if name not in PARAMETERS:
            raise ValueError(f"Unknown or obsolete MCA parameter: {name}")
        lo, hi, step = PARAMETERS[name]
        if type(value) is not int or not lo <= value <= hi or (value - lo) % step:
            raise ValueError(f"{name}: expected integer {lo}..{hi}, step {step}; got {value!r}")
        result[name] = value
    if result.get("pileup_window_raw", 0) > pileup_limits.window_raw_max:
        # The driver refuses the attribute write itself with ERANGE.
        raise ValueError(
            f"Pile-ups {result['pileup_window_raw']} exceeds this driver's maximum of "
            f"{pileup_limits.window_raw_max} (pileup_window_raw_max)."
        )
    if complete:
        missing = set(PARAMETERS) - set(result)
        if missing:
            raise ValueError(f"Incomplete MCA configuration: {sorted(missing)}")
        validate_active_configuration(result, pileup_limits=pileup_limits)
    return result


def validate_active_configuration(
    values: Mapping[str, int],
    *,
    pileup_limits: PileupLimits = LEGACY_PILEUP_LIMITS,
) -> None:
    """Mirror kernel admission, without claiming downstream STOP completion.

    Pass the connected driver's ``pileup_limits``; the default is the limits
    of drivers that do not report them.
    """
    frame = values["frame_samples"]
    for prefix, enable in (("cfd", "cfd_enable"), ("psd", "psd_zero_crossing_enable")):
        if values[enable]:
            low, high = (
                values[f"{prefix}_window_low_samples"],
                values[f"{prefix}_window_high_samples"],
            )
            if not 0 <= low <= high < frame:
                raise ValueError(
                    f"Active {prefix.upper()} window must satisfy low <= high < pulse length"
                )
    if values["cfd_enable"] and values["cfd_delay_samples"] >= frame:
        raise ValueError("Active CFD delay must be shorter than the pulse length")
    if values["charge_comparison_enable"] and values["charge_comparison_samples"] > frame:
        raise ValueError("Active CC integration must fit the pulse length")
    if values["trapezoid_enable"]:
        extent = values["trapezoid_start_offset_samples"] + 4 * (
            1 << values["trapezoid_flat_top_window"]
        )
        if extent > frame:
            raise ValueError("Trapezoid start plus averaging window must fit the pulse length")
    pileup = values["pileup_window_raw"]
    if pileup > pileup_limits.window_raw_max:
        raise ValueError(
            f"Pile-ups {pileup} exceeds this driver's maximum of "
            f"{pileup_limits.window_raw_max} (pileup_window_raw_max)."
        )
    budget = pileup_limits.nonfinal_beats_max
    # pp_validate_config_locked(): each pile-up extension adds frame/4 - 1
    # beats, and the HLS pile-up counter must not wrap before the frame ends.
    beats = (frame // 4 - 1) * (pileup + 1)
    if pileup and beats > budget:
        longest = 4 * (budget // (pileup + 1) + 1)
        raise ValueError(
            f"Pile-ups {pileup} with a {2 * frame} ns window ({frame} samples) exceeds "
            f"the driver's pile-up limit: ({frame}/4 - 1) x ({pileup} + 1) = {beats} > "
            f"{budget}. Use a window of at most {2 * longest} ns or fewer pile-ups."
        )


def validate_document(
    document: Mapping[str, object],
    *,
    pileup_limits: PileupLimits = LEGACY_PILEUP_LIMITS,
) -> dict[str, int]:
    if (
        type(document.get("parameter_abi_version")) is not int
        or document["parameter_abi_version"] != 2
    ):
        raise ValueError(
            "MCA settings require parameter_abi_version=2; review older presets explicitly"
        )
    if document.get("parameter_units") != PARAMETER_UNITS:
        raise ValueError("MCA settings require parameter_units=adc_samples")
    values = document.get("parameters")
    if not isinstance(values, dict) or not values:
        raise ValueError("MCA settings require a nonempty parameters mapping")
    return validate_parameters(values, complete=True, pileup_limits=pileup_limits)
