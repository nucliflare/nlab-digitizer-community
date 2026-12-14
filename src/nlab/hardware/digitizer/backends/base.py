from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ..diagnostics import GlobalDiagnosticReading

if TYPE_CHECKING:
    from ..current_monitor import CurrentMonitorClient
    from ..device_information import DigitizerInformation


class ScopeBackend(ABC):
    """Scope hardware access in hardware-native samples and ADC counts."""

    def get_device_information(self) -> "DigitizerInformation | None":
        """Return cached connection metadata, without hardware I/O."""
        return None

    def supports_dac(self) -> bool:
        return True

    def acquisition_profile(self) -> dict[str, object]:
        return {}

    def apply_acquisition_profile(self, values: dict[str, object]) -> None:
        raise NotImplementedError("This backend cannot select wiring/producer provenance")

    def create_isolated_scope_backend(self) -> "ScopeBackend":
        """Return a new connection suitable for a background scope operation.

        Backends that support Scope Auto Setup override this. A separate
        connection is required because remote hardware transports are not
        generally safe to share between the GUI and worker threads.
        """
        raise NotImplementedError("this backend does not support isolated scope access")

    def close(self) -> None:
        """Close this backend's transport resources."""

    @abstractmethod
    def get_ip_version(self) -> int: ...

    @abstractmethod
    def get_mem_frame_size(self) -> int: ...

    @abstractmethod
    def get_enable(self) -> bool: ...

    @abstractmethod
    def set_enable(self, val: bool) -> None: ...

    @abstractmethod
    def scope_dma_active(self) -> bool:
        """Return the driver-owned Scope buffer ownership gate."""
        ...

    @abstractmethod
    def get_trigger_level(self) -> int: ...

    @abstractmethod
    def set_trigger_level(self, val: int) -> None: ...

    @abstractmethod
    def get_edge(self) -> int: ...

    @abstractmethod
    def set_edge(self, val: int) -> None: ...

    @abstractmethod
    def get_pretrigger_samples(self) -> int: ...

    @abstractmethod
    def set_pretrigger_samples(self, val: int) -> None: ...

    @abstractmethod
    def get_frame_samples(self) -> int: ...

    @abstractmethod
    def set_frame_samples(self, val: int) -> None: ...

    @abstractmethod
    def get_dac_value(self) -> int: ...

    @abstractmethod
    def set_dac_value(self, val: int) -> None: ...

    @abstractmethod
    def read_frame(self) -> np.ndarray:
        """Returns int16 array of shape (n_samples,)."""
        ...


class MCABackend(ABC):
    """Abstract interface for MCA / DPP hardware access."""

    def get_psd_zc_modes(self) -> tuple[int, ...]:
        return (0, 1)

    def create_current_monitor_client(self) -> "CurrentMonitorClient":
        """Return an independent connection for background IIR polling.

        A transport must opt in explicitly.  Falling back to ``self`` would
        share one remote connection between the GUI and worker threads, which
        is not safe for libiio.
        """
        raise NotImplementedError(
            "this backend does not support isolated current-monitor access"
        )

    # ---- device info ----
    def mca_parameter_contract(self) -> dict[str, object]:
        return {}

    def prepare_mca_configuration(self, values: dict[str, int]) -> None:
        from ..mca_parameters import contract_pileup_limits, validate_parameters
        validate_parameters(
            values,
            complete=True,
            pileup_limits=contract_pileup_limits(self.mca_parameter_contract()),
        )

    def mca_parameter_snapshot(self) -> dict[str, int]:
        raise NotImplementedError("Backend does not expose native ABI2 settings")

    def configure_mca_parameters(self, values: dict[str, int]) -> None:
        raise NotImplementedError("Backend does not expose native ABI2 settings")

    def supports_dc_blocker(self) -> bool:
        return False

    def get_dc_blocker_bypass(self) -> bool:
        raise NotImplementedError("DC-blocker status is not advertised")

    def set_dc_blocker_bypass(self, value: bool) -> None:
        raise NotImplementedError("DC-blocker control is not advertised")

    @abstractmethod
    def get_hw_version(self) -> int: ...

    @abstractmethod
    def get_sw_version(self) -> int: ...

    @abstractmethod
    def get_id_number(self) -> int: ...

    # ---- signal parameters ----
    @abstractmethod
    def get_dpp_trigger_level(self) -> int: ...

    @abstractmethod
    def set_dpp_trigger_level(self, val: int) -> None: ...

    @abstractmethod
    def get_pulse_polarity(self) -> int: ...

    @abstractmethod
    def set_pulse_polarity(self, val: int) -> None: ...

    @abstractmethod
    def get_bsln_window(self) -> int: ...

    @abstractmethod
    def set_bsln_window(self, val: int) -> None: ...

    @abstractmethod
    def get_dpp_pretrigger_samples(self) -> int: ...

    @abstractmethod
    def set_dpp_pretrigger_samples(self, val: int) -> None: ...

    @abstractmethod
    def get_dpp_frame_samples(self) -> int: ...

    @abstractmethod
    def set_dpp_frame_samples(self, val: int) -> None: ...

    # ---- acquisition control ----
    @abstractmethod
    def get_global_enable(self) -> bool: ...

    @abstractmethod
    def set_global_enable(self, val: bool) -> None: ...

    @abstractmethod
    def mca_dma_active(self) -> bool:
        """Return the driver-owned MCA list-buffer ownership gate."""
        ...

    @abstractmethod
    def get_time_limit(self) -> int: ...

    @abstractmethod
    def set_time_limit(self, val: int) -> None: ...

    @abstractmethod
    def get_ext_trig_enable(self) -> bool: ...

    @abstractmethod
    def set_ext_trig_enable(self, val: bool) -> None: ...

    @abstractmethod
    def get_trg_source(self) -> int: ...

    @abstractmethod
    def set_trg_source(self, val: int) -> None: ...

    @abstractmethod
    def get_energy_bin(self) -> int: ...

    @abstractmethod
    def set_energy_bin(self, val: int) -> None: ...

    @abstractmethod
    def get_pileup_window(self) -> int: ...

    @abstractmethod
    def set_pileup_window(self, val: int) -> None: ...

    @abstractmethod
    def get_measurement_in_progress(self) -> bool: ...

    # ---- statistics (all read-only) ----
    @abstractmethod
    def get_pulse_deadtime(self) -> int: ...

    @abstractmethod
    def get_events_lost(self) -> int: ...

    @abstractmethod
    def get_count_rate(self) -> int: ...

    @abstractmethod
    def get_elapsed_time(self) -> int: ...

    @abstractmethod
    def get_pulse_overrange_counter(self) -> int: ...

    @abstractmethod
    def get_pulse_pileup_counter(self) -> int: ...

    @abstractmethod
    def get_energy_overrange_counter(self) -> int: ...

    @abstractmethod
    def get_energy_estimation_error(self) -> int: ...

    @abstractmethod
    def get_throughput_error_counter(self) -> int: ...

    # ---- FIR input LP filter ----
    @abstractmethod
    def get_lp_coeffs_size(self) -> int: ...

    @abstractmethod
    def set_lp_coeffs_preset(self, val: int) -> None: ...

    @abstractmethod
    def get_lp_coeffs(self) -> np.ndarray:
        """Returns int32 array of FIR coefficients."""
        ...

    @abstractmethod
    def set_lp_coeffs(self, coeffs: list[int]) -> None: ...

    # ---- IIR LP filter (read-only hardware register) ----
    @abstractmethod
    def get_iir_lp_average(self) -> int: ...

    # ---- temperature compensation ----
    @abstractmethod
    def get_temp_coeff(self) -> float: ...

    @abstractmethod
    def set_temp_coeff(self, val: float) -> None: ...

    @abstractmethod
    def get_temp_offset(self) -> int: ...

    @abstractmethod
    def set_temp_offset(self, val: int) -> None: ...

    # ---- edge detector ----
    @abstractmethod
    def get_edge_det_coeff(self) -> int: ...

    @abstractmethod
    def set_edge_det_coeff(self, val: int) -> None: ...

    # ---- CRRC2 shaping filter ----
    def supports_crrc2_reciprocal_raw(self) -> bool:
        """Whether the driver exposes the optional unsigned 16-bit 1/C register."""
        return False

    def get_crrc2_reciprocal_raw(self) -> int:
        raise NotImplementedError("the driver does not expose CR-RC2 1/C")

    def set_crrc2_reciprocal_raw(self, val: int) -> None:
        raise NotImplementedError("the driver does not expose CR-RC2 1/C")

    @abstractmethod
    def get_crrc2_Cdelay(self) -> int: ...

    @abstractmethod
    def set_crrc2_Cdelay(self, val: int) -> None: ...

    @abstractmethod
    def get_crrc2_Fdelay(self) -> int: ...

    @abstractmethod
    def set_crrc2_Fdelay(self, val: int) -> None: ...

    @abstractmethod
    def get_crrc2_pzc_coeff(self) -> int: ...

    @abstractmethod
    def set_crrc2_pzc_coeff(self, val: int) -> None: ...

    # ---- trapezoidal filter ----
    def supports_trapezoid_reciprocal_raw(self) -> bool:
        """Whether the driver exposes its derived, read-only 1/R register."""
        return False

    def get_trapezoid_reciprocal_raw(self) -> int:
        raise NotImplementedError("the driver does not expose trapezoid 1/R")

    @abstractmethod
    def get_trapez_enable(self) -> bool: ...

    @abstractmethod
    def set_trapez_enable(self, val: bool) -> None: ...

    @abstractmethod
    def get_trapez_R(self) -> int: ...

    @abstractmethod
    def set_trapez_R(self, val: int) -> None: ...

    @abstractmethod
    def get_trapez_M(self) -> int: ...

    @abstractmethod
    def set_trapez_M(self, val: int) -> None: ...

    @abstractmethod
    def get_trapez_T(self) -> int: ...

    @abstractmethod
    def set_trapez_T(self, val: int) -> None: ...

    @abstractmethod
    def get_trapez_E(self) -> int: ...

    @abstractmethod
    def set_trapez_E(self, val: int) -> None: ...

    @abstractmethod
    def get_trapez_FT(self) -> int: ...

    @abstractmethod
    def set_trapez_FT(self, val: int) -> None: ...

    # ---- CFD ----
    @abstractmethod
    def get_cfd_enable(self) -> bool: ...

    @abstractmethod
    def set_cfd_enable(self, val: bool) -> None: ...

    @abstractmethod
    def get_cfd_factor(self) -> float: ...

    @abstractmethod
    def set_cfd_factor(self, val: float) -> None: ...

    @abstractmethod
    def get_cfd_delay(self) -> int: ...

    @abstractmethod
    def set_cfd_delay(self, val: int) -> None: ...

    @abstractmethod
    def get_cfd_time_window_low(self) -> int: ...

    @abstractmethod
    def set_cfd_time_window_low(self, val: int) -> None: ...

    @abstractmethod
    def get_cfd_time_window_high(self) -> int: ...

    @abstractmethod
    def set_cfd_time_window_high(self, val: int) -> None: ...

    # ---- Charge Comparison ----
    @abstractmethod
    def get_cc_enable(self) -> bool: ...

    @abstractmethod
    def set_cc_enable(self, val: bool) -> None: ...

    @abstractmethod
    def get_cc_time(self) -> int: ...

    @abstractmethod
    def set_cc_time(self, val: int) -> None: ...

    # ---- PSD Zero Crossing ----
    @abstractmethod
    def get_psd_zc_enable(self) -> bool: ...

    @abstractmethod
    def set_psd_zc_enable(self, val: bool) -> None: ...

    @abstractmethod
    def get_psd_zc_mode(self) -> int: ...

    @abstractmethod
    def set_psd_zc_mode(self, val: int) -> None: ...

    @abstractmethod
    def get_psd_zc_time_window_low(self) -> int: ...

    @abstractmethod
    def set_psd_zc_time_window_low(self, val: int) -> None: ...

    @abstractmethod
    def get_psd_zc_time_window_high(self) -> int: ...

    @abstractmethod
    def set_psd_zc_time_window_high(self, val: int) -> None: ...

    # ---- pulse memory ----
    @abstractmethod
    def get_debug_signal_selectors(self) -> tuple[int, ...]:
        """Return debug-memory selector codes supported by this backend."""
        ...

    @abstractmethod
    def get_mem1_sig_select(self) -> int: ...

    @abstractmethod
    def set_mem1_sig_select(self, val: int) -> None: ...

    @abstractmethod
    def get_mem2_sig_select(self) -> int: ...

    @abstractmethod
    def set_mem2_sig_select(self, val: int) -> None: ...

    @abstractmethod
    def get_mem_amount(self) -> int: ...

    @abstractmethod
    def get_mem_frame_sizes(self) -> np.ndarray:
        """Returns uint32 array of per-channel frame sizes."""
        ...

    @abstractmethod
    def read_waveform_banks(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns (bank1, bank2) as int16 arrays."""
        ...

    # ---- histogram ----
    @abstractmethod
    def read_histogram(self) -> np.ndarray:
        """Returns uint32 array of shape (n_bins,)."""
        ...

    @abstractmethod
    def clear_histogram(self) -> None: ...

    @abstractmethod
    def get_histogram_size(self) -> int: ...

    # ---- sync trigger (channel-independent / global) ----
    @abstractmethod
    def get_sync_enable(self) -> bool: ...

    @abstractmethod
    def set_sync_enable(self, val: bool) -> None: ...

    @abstractmethod
    def get_sync_sw_trig(self) -> int: ...

    @abstractmethod
    def set_sync_sw_trig(self, val: int) -> None: ...

    @abstractmethod
    def get_sync_trig_src(self) -> int: ...

    @abstractmethod
    def set_sync_trig_src(self, val: int) -> None: ...

    @abstractmethod
    def get_sync_timestamp(self) -> int: ...


class IDSBackend(ABC):
    """Abstract interface for the IDS subsystem.

    Power-supply and temperature-sensor access provided by IIO devices.
    """

    # ---- versions ----
    @abstractmethod
    def get_versions(self) -> list[int]: ...

    @abstractmethod
    def get_ads_temp(self) -> float: ...

    @abstractmethod
    def get_global_diagnostics(self) -> list[GlobalDiagnosticReading]:
        """Read channel-independent board sensors and health indicators."""
        ...

    # ---- SiPM bias supply ----
    @abstractmethod
    def set_sipm_enable(self, val: int) -> None: ...

    @abstractmethod
    def set_sipm_voltage(self, val: float) -> None: ...

    @abstractmethod
    def get_sipm_adc_voltage(self) -> float: ...

    @abstractmethod
    def get_sipm_adc_current(self) -> float: ...

    @abstractmethod
    def get_sipm_overload(self) -> int: ...

    # ---- SiPM temperature compensation ----
    @abstractmethod
    def set_sipm_compens_ct(self, val: float) -> None: ...

    @abstractmethod
    def set_sipm_compens_tref(self, val: float) -> None: ...

    @abstractmethod
    def set_sipm_compens_mode(self, val: int) -> None: ...

    @abstractmethod
    def get_sipm_compens_output(self) -> float: ...

    # ---- HV bias supply ----
    @abstractmethod
    def set_hv_voltage(self, val: float) -> None:
        """Store the requested HV magnitude; drive it only while the output is on."""
        ...

    @abstractmethod
    def get_hv_voltage_setpoint(self) -> float:
        """The requested HV magnitude, independent of the ADC readback."""
        ...

    @abstractmethod
    def set_hv_output_enabled(self, enabled: bool) -> None:
        """Explicit HV output ON, or a latched OFF that commands DAC zero."""
        ...

    @abstractmethod
    def get_hv_output_enabled(self) -> bool: ...

    def inhibit_hv_for_reconnect(self) -> None:
        """Block compensation before a replacement connection commands OFF."""
        self.set_hv_output_enabled(False)

    @abstractmethod
    def get_hv_adc_voltage(self) -> float: ...

    # ---- HV temperature compensation ----
    @abstractmethod
    def set_hv_compens_ct(self, val: float) -> None: ...

    @abstractmethod
    def set_hv_compens_tref(self, val: float) -> None: ...

    @abstractmethod
    def set_hv_compens_mode(self, val: int) -> None:
        """0 = disabled, 1 = the channel's own probe temperature sensor."""
        ...

    @abstractmethod
    def get_hv_compens_output(self) -> float:
        """The commanded (compensated) HV; 0 while the output is off."""
        ...

    # ---- temperature sensors ----
    @abstractmethod
    def get_temp_analog(self) -> float: ...

    @abstractmethod
    def set_temp_digital_enable(self, val: int) -> None: ...

    @abstractmethod
    def get_temp_digital_status(self) -> int: ...

    @abstractmethod
    def get_temp_digital(self) -> float: ...

    def close(self) -> None:
        pass


class DigitizerBackend(ScopeBackend, MCABackend, ABC):
    """Combined backend that satisfies both scope and MCA interfaces.

    Concrete backends should inherit from this class. IDSBackend remains
    separate because the IDS converters and sensors have their own handles.
    """

    def close(self) -> None:
        pass
