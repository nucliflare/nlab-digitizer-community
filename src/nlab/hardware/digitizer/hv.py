from __future__ import annotations

import logging
from contextlib import AbstractContextManager, nullcontext
from enum import IntEnum
from typing import TypedDict

from .backends.base import IDSBackend
from .diagnostics import GlobalDiagnosticReading
from .scope import ListSpec, ParameterSpec, RangeSpec

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HV parameter enum — values equal hw_def.json "hv" section register ids
# ---------------------------------------------------------------------------

class HVParam(IntEnum):
    # --- write-only (setters) ---
    SIPM_ENABLE         = 101  # uint32_t, 0–1
    SIPM_VOLTAGE        = 102  # float, 30–70 V
    HV_VOLTAGE          = 103  # float, 0–1250 V requested magnitude
    SIPM_COMPENS_CT     = 113  # float, -0.1–0.1
    SIPM_COMPENS_TREF   = 114  # float, 0–100
    SIPM_COMPENS_MODE   = 115  # temp_compens_mode_t, 0–3
    HV_COMPENS_CT       = 116  # float, -0.1–0.1
    HV_COMPENS_TREF     = 117  # float, 0–100
    HV_COMPENS_MODE     = 118  # 0 = disabled, 1 = channel probe TMP117
    TEMP_DIGITAL_ENABLE = 119  # temp_digital_mode_t, 0–2
    # --- read-only (getters) ---
    SIPM_ADC_VOLTAGE    = 104  # float, 30–70 V
    SIPM_ADC_CURRENT    = 105  # float, 0–2 A
    SIPM_OVERLOAD       = 106  # uint32_t, 0–1
    SIPM_COMPENS_OUTPUT = 107  # float, 0–70 V
    HV_ADC_VOLTAGE      = 108  # float, 0–1250 V measured
    HV_COMPENS_OUTPUT   = 109  # float, 0–1250 V
    TEMP_ANALOG         = 110  # float, -40–400
    TEMP_DIGITAL_STATUS = 111  # uint32_t, 0–1
    TEMP_DIGITAL        = 112  # float, -40–400


HV_PARAMETER_SPECS: dict[HVParam, ParameterSpec] = {
    # --- setters (validated before write) ---
    # hw_def: uint32_t, 0–1
    HVParam.SIPM_ENABLE:         ListSpec(items=(0, 1),        default=0),
    # hw_def: float, 30–70, step 0.1
    HVParam.SIPM_VOLTAGE:        RangeSpec(min_val=30.0,  max_val=70.0,   step=0.1,  default=30.0),
    # Requested magnitude; 0 is a valid setpoint (PetaLinux 48affdb user-api.md).
    HVParam.HV_VOLTAGE:          RangeSpec(min_val=0.0,   max_val=1250.0, step=0.1,  default=0.0),
    # hw_def: float, -0.1–0.1, step 0.01
    HVParam.SIPM_COMPENS_CT:     RangeSpec(min_val=-0.1,  max_val=0.1,    step=0.01, default=0.0),
    HVParam.HV_COMPENS_CT:       RangeSpec(min_val=-0.1,  max_val=0.1,    step=0.01, default=0.0),
    # hw_def: float, 0–100, step 0.01
    HVParam.SIPM_COMPENS_TREF:   RangeSpec(min_val=0.0,   max_val=100.0,  step=0.01, default=20.0),
    HVParam.HV_COMPENS_TREF:     RangeSpec(min_val=0.0,   max_val=100.0,  step=0.01, default=20.0),
    # hw_def: temp_compens_mode_t, 0–3; 0=disabled, 1=digital, 2=analog, 3=?
    HVParam.SIPM_COMPENS_MODE:   ListSpec(items=(0, 1, 2, 3), default=0),
    # HV: 0 = disabled, 1 = the channel's probe TMP117. The analog mode read
    # the MCP3564 die temperature, not the probe; it and mode 3 are removed.
    HVParam.HV_COMPENS_MODE:     ListSpec(items=(0, 1), default=0),
    # hw_def: temp_digital_mode_t, 0–2
    HVParam.TEMP_DIGITAL_ENABLE: ListSpec(items=(0, 1, 2),    default=0),
}


class HVSettingEntry(TypedDict):
    id: int
    value: int | float


# ---------------------------------------------------------------------------
# HVSupply — high-level interface to the IDS subsystem
# ---------------------------------------------------------------------------

class HVSupply:
    """High-voltage / SiPM bias supply and temperature monitoring.

    Wraps the digitizer's IDS IIO devices. SiPM and HV command sets have
    independent voltage control and temperature compensation.
    """

    specs: dict[HVParam, ParameterSpec] = HV_PARAMETER_SPECS

    def __init__(self, backend: IDSBackend) -> None:
        self._b = backend
        self._sipm_available: bool | None = None
        self.off_unconfirmed = False

    def sipm_available(self) -> bool:
        """Check whether a SiPM module is present on this channel.

        Probes the overload register — valid hardware returns 0 or 1,
        absent hardware returns garbage (uninitialized register).
        Result is cached after first call.
        """
        if self._sipm_available is None:
            overload = self._b.get_sipm_overload()
            self._sipm_available = overload in (0, 1)
        return self._sipm_available

    def _require_sipm(self) -> None:
        if not self.sipm_available():
            raise RuntimeError("SiPM module not available on this channel")

    # ---- versions / info ----

    def get_versions(self) -> list[int]:
        return self._b.get_versions()

    def get_ads_temp(self) -> float:
        return self._b.get_ads_temp()

    def get_ads_temp_for_correction(self) -> float:
        """Read ADS5407 through a worker-dedicated backend path when available."""
        reader = getattr(self._b, "get_ads_temp_for_correction", None)
        return float(reader()) if reader is not None else self.get_ads_temp()

    def get_global_diagnostics(self) -> list[GlobalDiagnosticReading]:
        return self._b.get_global_diagnostics()

    # ---- SiPM bias supply ----

    def set_sipm_enable(self, val: int) -> None:
        self._require_sipm()
        HV_PARAMETER_SPECS[HVParam.SIPM_ENABLE].validate(val, "sipm_enable")
        self._b.set_sipm_enable(val)

    def set_sipm_voltage(self, val: float) -> None:
        self._require_sipm()
        HV_PARAMETER_SPECS[HVParam.SIPM_VOLTAGE].validate(val, "sipm_voltage")
        self._b.set_sipm_voltage(val)

    def get_sipm_adc_voltage(self) -> float:
        self._require_sipm()
        return self._b.get_sipm_adc_voltage()

    def get_sipm_adc_current(self) -> float:
        self._require_sipm()
        return self._b.get_sipm_adc_current()

    def get_sipm_overload(self) -> int:
        self._require_sipm()
        return self._b.get_sipm_overload()

    # ---- SiPM temperature compensation ----
    # The SiPM breakdown voltage rises about linearly with temperature, by tens
    # of mV per degree C depending on the device (Otte et al., NIM A 846 (2017)
    # 106, doi:10.1016/j.nima.2016.09.053; Grodzicka et al., JINST 9 (2014)
    # P08004, doi:10.1088/1748-0221/9/08/P08004). Gain follows the
    # overvoltage, so at a fixed bias it falls as the temperature rises.
    # Moving the bias with the breakdown voltage keeps overvoltage and gain
    # constant; Licciulli & Marzocca (IEEE TNS 62 (2015) 228,
    # doi:10.1109/TNS.2015.2388580) do this in a closed loop on a dark SiPM.
    # Ct (bias temperature coefficient) and Tref parameterize an open-loop
    # linear correction, so Ct should match the device's coefficient.

    def set_sipm_compens_ct(self, val: float) -> None:
        self._require_sipm()
        HV_PARAMETER_SPECS[HVParam.SIPM_COMPENS_CT].validate(val, "sipm_compens_ct")
        self._b.set_sipm_compens_ct(val)

    def set_sipm_compens_tref(self, val: float) -> None:
        self._require_sipm()
        HV_PARAMETER_SPECS[HVParam.SIPM_COMPENS_TREF].validate(val, "sipm_compens_tref")
        self._b.set_sipm_compens_tref(val)

    def set_sipm_compens_mode(self, val: int) -> None:
        self._require_sipm()
        HV_PARAMETER_SPECS[HVParam.SIPM_COMPENS_MODE].validate(val, "sipm_compens_mode")
        self._b.set_sipm_compens_mode(val)

    def get_sipm_compens_output(self) -> float:
        self._require_sipm()
        return self._b.get_sipm_compens_output()

    # ---- HV bias supply ----

    def batch_hv_settings(self) -> AbstractContextManager[None]:
        batch = getattr(self._b, "batch_hv_settings", None)
        if batch is None:
            return nullcontext()
        transaction: AbstractContextManager[None] = batch()
        return transaction

    def set_hv_voltage(self, val: float) -> None:
        """Store the requested magnitude; it drives the output only while ON."""
        HV_PARAMETER_SPECS[HVParam.HV_VOLTAGE].validate(val, "hv_voltage")
        self._b.set_hv_voltage(val)

    def get_hv_voltage_setpoint(self) -> float:
        return self._b.get_hv_voltage_setpoint()

    def set_hv_output_enabled(self, enabled: bool) -> None:
        """Explicit ON, or OFF: latched, DAC raw 0, no temperature read.

        OFF commands zero output. The Hamamatsu modules keep their unswitched
        12 V feed, so it does not prove physical discharge.
        """
        if not enabled:
            self.off_unconfirmed = True
        self._b.set_hv_output_enabled(bool(enabled))
        self.off_unconfirmed = False

    def reconnect_off(self, previous: HVSupply | None) -> None:
        """Keep both handles inhibited even if opening a later channel fails."""
        if previous is not None:
            previous.off_unconfirmed = True
            previous._b.inhibit_hv_for_reconnect()
        self.set_hv_output_enabled(False)
        if previous is not None:
            previous.off_unconfirmed = False

    def get_hv_output_enabled(self) -> bool:
        return self._b.get_hv_output_enabled()

    def probe_temperature_available(self) -> bool:
        """The channel's probe TMP117 exists, so probe compensation can run."""
        return bool(self._b.get_temp_digital_status())

    def get_hv_adc_voltage(self) -> float:
        return self._b.get_hv_adc_voltage()

    # ---- HV temperature compensation ----

    def set_hv_compens_ct(self, val: float) -> None:
        HV_PARAMETER_SPECS[HVParam.HV_COMPENS_CT].validate(val, "hv_compens_ct")
        self._b.set_hv_compens_ct(val)

    def set_hv_compens_tref(self, val: float) -> None:
        HV_PARAMETER_SPECS[HVParam.HV_COMPENS_TREF].validate(val, "hv_compens_tref")
        self._b.set_hv_compens_tref(val)

    def set_hv_compens_mode(self, val: int) -> None:
        HV_PARAMETER_SPECS[HVParam.HV_COMPENS_MODE].validate(val, "hv_compens_mode")
        self._b.set_hv_compens_mode(val)

    def get_hv_compens_output(self) -> float:
        return self._b.get_hv_compens_output()

    # ---- temperature sensors ----

    def get_temp_analog(self) -> float:
        return self._b.get_temp_analog()

    def set_temp_digital_enable(self, val: int) -> None:
        HV_PARAMETER_SPECS[HVParam.TEMP_DIGITAL_ENABLE].validate(val, "temp_digital_enable")
        self._b.set_temp_digital_enable(val)

    def get_temp_digital_status(self) -> int:
        return self._b.get_temp_digital_status()

    def get_temp_digital(self) -> float:
        return self._b.get_temp_digital()

    # ---- safety ----

    def safe_shutdown(self) -> None:
        """Switch the HV output OFF and disable SiPM before closing the connection."""
        try:
            log.info("Shutting down HV supply: HV output OFF")
            self._b.set_hv_output_enabled(False)
        except Exception:
            log.exception("Failed to switch the HV output off")
        if self.sipm_available():
            try:
                log.info("Shutting down HV supply: disabling SiPM")
                self._b.set_sipm_enable(0)
            except Exception:
                log.exception("Failed to disable SiPM")

    # ---- GUI helpers ----

    def get_settings(self) -> list[HVSettingEntry]:
        """Return current IDS state for GUI consumption.

        IDs match hw_def.json "hv" section register ids (101–119).
        Write-only parameters (setters with no readback) are excluded.
        """
        def entry(param: HVParam, value: int | float) -> HVSettingEntry:
            return HVSettingEntry(id=int(param), value=value)

        entries = [
            entry(HVParam.HV_ADC_VOLTAGE, self.get_hv_adc_voltage()),
            entry(HVParam.HV_COMPENS_OUTPUT, self.get_hv_compens_output()),
            entry(HVParam.TEMP_ANALOG, self.get_temp_analog()),
            entry(HVParam.TEMP_DIGITAL_STATUS, self.get_temp_digital_status()),
            entry(HVParam.TEMP_DIGITAL, self.get_temp_digital()),
        ]
        if self.sipm_available():
            entries.extend([
                entry(HVParam.SIPM_ADC_VOLTAGE, self._b.get_sipm_adc_voltage()),
                entry(HVParam.SIPM_ADC_CURRENT, self._b.get_sipm_adc_current()),
                entry(HVParam.SIPM_OVERLOAD, self._b.get_sipm_overload()),
                entry(HVParam.SIPM_COMPENS_OUTPUT, self._b.get_sipm_compens_output()),
            ])
        return entries
