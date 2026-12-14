"""IIO backend for the high-voltage control and temperature hardware.

The device/attribute mapping comes from the PetaLinux project's small reference
clients ``iio_mcp3564.c``, ``iio_ad5686r.c`` and ``iio_tmp117.c``:

* AD5686R output ``voltageN.raw`` programs the HV set point;
* MCP3564(R) channels are selected by their ``label`` attribute and expose
  raw HV feedback and the ADC's internal temperature sensor;
* TMP117 instances are selected by their device label and expose
  ``temp.raw`` plus ``temp.scale``. Only the channel's own ``cha_temp`` or
  ``chb_temp`` probe sensor feeds HV temperature compensation; the shared
  ``HAT_temp`` board sensor is a board diagnostic, never a substitute.

HV output control follows PetaLinux 48affdb ``hat-hv-control-review-2026-11-26.md``
and ``user-api.md`` "HAT HV control and scintillation-probe temperature":
direct mode drives the DAC from the requested voltage without a feedback
loop; OFF latches before any I/O and commands DAC raw 0; only an explicit ON
drives the output again. P5.1/P7.1 feed the Hamamatsu modules unswitched
12 V, so OFF is a zero-output command, not proof of physical discharge.

The legacy IDS service also exposed a SiPM supply. That hardware is no
longer present, so the corresponding abstract-interface methods deliberately
do not attempt to alias another DAC/ADC channel.

Device discovery and all read paths were confirmed live on both channels on
2026-08-10. The optional channel-temperature topology was confirmed on
2026-09-14 against 192.168.10.128 (three TMP117s) and 192.168.10.135 plus
10.7.0.121 (only HAT_temp). DAC writes, the OFF latch and software
compensation were boundary/unit tested only; they were not exercised against
live HV hardware during implementation.
"""

from __future__ import annotations

import errno
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import iio

from ..diagnostics import GlobalDiagnosticReading
from .base import IDSBackend

log = logging.getLogger(__name__)

_ADC_DEVICE_NAMES = ("mcp3564", "mcp3564r")
_DAC_DEVICE_NAME = "ad5686r"
_TMP_DEVICE_NAME = "tmp117"
_ADS_DEVICE_NAME = "ads5407"
_XADC_DEVICE_NAME = "xadc"
_CLOCK_DEVICE_NAME = "ltc6951"

_HV_FEEDBACK_LABELS = ("CHA_HV_get_Vout", "CHB_HV_get_Vout")
# Scintillation-probe TMP117s (DT labels; probe I2C at P10/P11 through mux
# channels 3/5 per PetaLinux hat-hv-control-review-2026-11-26.md).
_TMP_LABELS = ("cha_temp", "chb_temp")
_GLOBAL_TMP_LABEL = "HAT_temp"

# IIO voltage scales are expressed in mV. The board's 2.5 V DAC/ADC span
# represents the legacy IDS interface's 0..1250 V HV span, hence 0.5 V of
# HV per millivolt at the converter pin. Keep this constructor-configurable
# because the three generic converter drivers cannot describe an external
# board-level divider/gain in their channel attributes.
_DEFAULT_HV_GAIN_V_PER_MV = 0.5
_HV_MIN_VOLTAGE = 0.0
_HV_MAX_VOLTAGE = 1250.0
_DAC_MIN_RAW = 0
_DAC_MAX_RAW = 65535

# MCP3561/2/4R data sheet, Equation 5-1 (first-order fit):
# VIN(mV) = 0.2973 * TEMP(degC) + 80.
_MCP_TEMP_OFFSET_MV = 80.0
_MCP_TEMP_SLOPE_MV_PER_C = 0.2973

_SIPM_UNSUPPORTED = (
    "IIO IDS backend: SiPM voltage-control hardware is not present; no "
    "AD5686R/MCP3564/TMP117 attribute is a valid replacement"
)
# 0 = disabled, 1 = the channel's probe TMP117. The former analog mode read
# the MCP3564's internal die sensor, not a probe; it and mode 3 are removed.
HV_COMPENSATION_MODES = (0, 1)


def _compensation_mode_error(mode: int) -> ValueError:
    return ValueError(
        f"HV temperature-compensation mode {mode} is not supported: 0 disables "
        "compensation and 1 uses the channel's probe TMP117 (cha_temp/chb_temp). "
        "The former analog mode read the MCP3564 die temperature, not the probe, "
        "and was removed with mode 3."
    )


class IIOIDSUnavailableError(RuntimeError):
    """Required IIO devices or HV readbacks for one channel are unavailable."""


# Startup-probe errors that disable this channel's PSU instead of the whole
# connection; see the probe in IIOIDSBackend.__init__.
_PSU_UNAVAILABLE_ERRNOS = frozenset({
    errno.EINVAL, errno.EIO, errno.ENODEV, errno.ENXIO, errno.ETIMEDOUT, errno.EBUSY,
})


def _find_device(context: iio.Context, *names: str) -> iio.Device | None:
    """Find the first device whose IIO name matches one of *names*."""
    for name in names:
        device = context.find_device(name)
        if device is not None:
            return device
    return None


def _find_labelled_channel(device: iio.Device, label: str) -> iio.Channel | None:
    """Match a channel by the ``label`` attribute used by iio_mcp3564.c."""
    for channel in device.channels:
        attr = channel.attrs.get("label")
        if attr is not None and attr.value.strip() == label:
            return channel
    return None


def _find_labelled_device(
    context: iio.Context,
    name: str,
    label: str,
) -> iio.Device | None:
    """Match same-name devices by their IIO device label, not probe order."""
    matches = [
        device
        for device in context.devices
        if device.name == name and getattr(device, "label", None) == label
    ]
    if len(matches) > 1:
        raise RuntimeError(
            f"expected at most one '{name}' device labelled '{label}', "
            f"found {len(matches)}"
        )
    return matches[0] if matches else None


@dataclass(frozen=True)
class _IDSDevices:
    adc: iio.Device
    hv_feedback: iio.Channel
    adc_temperature: iio.Channel
    dac: iio.Device
    hv_output: iio.Channel
    digital_temp_input: iio.Channel | None
    digital_temp_label: str | None
    ads_temp_input: iio.Channel | None


@dataclass(frozen=True)
class _GlobalDevices:
    hat_temp_input: iio.Channel | None
    ads: iio.Device | None
    ads_temp_input: iio.Channel | None
    xadc_temp_input: iio.Channel | None
    xadc_rails: tuple[tuple[str, iio.Channel], ...]
    clock: iio.Device | None


def _discover_global_devices(context: iio.Context) -> _GlobalDevices:
    hat = _find_labelled_device(context, _TMP_DEVICE_NAME, _GLOBAL_TMP_LABEL)
    hat_temp_input = hat.find_channel("temp") if hat is not None else None

    ads = _find_device(context, _ADS_DEVICE_NAME)
    ads_temp_input = ads.find_channel("temp") if ads is not None else None

    # Two xadc devices are present on the currently deployed image despite
    # user-api.md documenting one. Their common rails agree within ADC noise.
    # Select the first context device deterministically and identify rails by
    # their channel label, never by voltageN numbering.
    xadc = _find_device(context, _XADC_DEVICE_NAME)
    xadc_temp_input = xadc.find_channel("temp0") if xadc is not None else None
    xadc_rails: list[tuple[str, iio.Channel]] = []
    if xadc is not None:
        for channel in xadc.channels:
            label_attr = channel.attrs.get("label")
            if label_attr is None or "raw" not in channel.attrs or "scale" not in channel.attrs:
                continue
            label = label_attr.value.strip()
            if label.startswith("vcc"):
                xadc_rails.append((label, channel))

    return _GlobalDevices(
        hat_temp_input=hat_temp_input,
        ads=ads,
        ads_temp_input=ads_temp_input,
        xadc_temp_input=xadc_temp_input,
        xadc_rails=tuple(sorted(xadc_rails, key=lambda item: item[0])),
        clock=_find_device(context, _CLOCK_DEVICE_NAME),
    )


def _discover_devices(
    context: iio.Context,
    channel: int,
    dac_channel: int,
) -> _IDSDevices:
    adc = _find_device(context, *_ADC_DEVICE_NAMES)
    if adc is None:
        raise IIOIDSUnavailableError(
            "IIO IDS backend: no mcp3564/mcp3564r device found"
        )

    feedback_label = _HV_FEEDBACK_LABELS[channel]
    hv_feedback = _find_labelled_channel(adc, feedback_label)
    if hv_feedback is None:
        raise IIOIDSUnavailableError(
            f"IIO IDS backend: {adc.name} has no channel labelled "
            f"'{feedback_label}'"
        )

    adc_temperature = _find_labelled_channel(adc, "temperature")
    if adc_temperature is None:
        raise IIOIDSUnavailableError(
            f"IIO IDS backend: {adc.name} has no channel labelled 'temperature'"
        )

    dac = _find_device(context, _DAC_DEVICE_NAME)
    if dac is None:
        raise IIOIDSUnavailableError(
            f"IIO IDS backend: no {_DAC_DEVICE_NAME} device found"
        )
    hv_output = dac.find_channel(f"voltage{dac_channel}", True)
    if hv_output is None:
        raise IIOIDSUnavailableError(
            f"IIO IDS backend: {_DAC_DEVICE_NAME} has no output channel "
            f"voltage{dac_channel}"
        )

    # Live audits: 192.168.10.128 exposes cha_temp/chb_temp and HAT_temp,
    # while .134 (2026-11-27), .135 and 10.7.0.121 expose only HAT_temp. A
    # missing probe sensor leaves direct HV control available but makes probe
    # compensation unavailable; the board sensor measures something else.
    probe_label = _TMP_LABELS[channel]
    probe = _find_labelled_device(context, _TMP_DEVICE_NAME, probe_label)
    digital_temp_input = probe.find_channel("temp") if probe is not None else None
    digital_temp_label = probe_label if digital_temp_input is not None else None

    ads = _find_device(context, _ADS_DEVICE_NAME)
    ads_temp_input = ads.find_channel("temp") if ads is not None else None

    return _IDSDevices(
        adc=adc,
        hv_feedback=hv_feedback,
        adc_temperature=adc_temperature,
        dac=dac,
        hv_output=hv_output,
        digital_temp_input=digital_temp_input,
        digital_temp_label=digital_temp_label,
        ads_temp_input=ads_temp_input,
    )


class _ScaleCache:
    """Driver-fixed ``scale`` attributes, read once per IIO channel/device handle.

    IIO ``scale`` values are constants of the loaded driver; a driver reload
    requires a new context, which creates new handles and a new backend. Raw
    values and user-writable corrections (``calibbias``) are never cached.
    Handles are kept alive by the backend's discovered device sets, so their
    ids are stable for its lifetime. Polling threads share the cache; a dict
    store/load is atomic under the GIL and racing first reads agree.
    """

    def __init__(self) -> None:
        self._values: dict[int, float] = {}

    def get(self, owner: iio.Channel | iio.Device) -> float:
        key = id(owner)
        value = self._values.get(key)
        if value is None:
            value = float(owner.attrs["scale"].value)
            self._values[key] = value
        return value


class IIOIDSBackend(IDSBackend):
    """Implement the non-SiPM IDS interface through network IIO devices.

    ``channel`` is zero-based, matching the IIO digitizer backend. The
    AD5686R driver exposes four unlabelled outputs; by default channel 0/1
    uses voltage0/1. ``dac_channel`` permits an explicit board routing when
    a deployment uses a different output.

    Two IIO contexts are used so periodic PSU readback can run independently
    from GUI-thread writes. This follows the same thread-isolation rule as
    :class:`IIODigitizerBackend`.
    """

    def __init__(
        self,
        channel: int,
        uri: str = "ip:192.168.10.128:30431",
        *,
        dac_channel: int | None = None,
        hv_gain_v_per_mv: float = _DEFAULT_HV_GAIN_V_PER_MV,
    ) -> None:
        if channel not in (0, 1):
            raise ValueError("IIO IDS channel must be 0 or 1")
        if hv_gain_v_per_mv <= 0:
            raise ValueError("hv_gain_v_per_mv must be positive")

        selected_dac_channel = channel if dac_channel is None else dac_channel
        if selected_dac_channel < 0:
            raise ValueError("dac_channel must be non-negative")

        self._ch = channel
        self._uri = uri
        self._hv_gain_v_per_mv = float(hv_gain_v_per_mv)
        self._scales = _ScaleCache()
        self._ctx = iio.Context(uri)
        self._devices = _discover_devices(
            self._ctx, channel, selected_dac_channel,
        )
        # Discovery confirms the exported IIO topology, not working hardware.
        # Probe the required ADC/DAC paths before GUI defaults or shutdown can
        # write to the supply. A failed read means PSU unavailable, not proof
        # that the module is physically absent. This fallback is unit-tested;
        # EINVAL handling is based on the reported startup failure, not a
        # driver-defined module-presence flag. Since PetaLinux 1a63dfe
        # mcp3564_read_raw() returns the conversion's own errno instead of
        # EINVAL: ETIMEDOUT when data-ready never comes, EBUSY when the
        # conversion does not finish. ETIMEDOUT is also libiio's network
        # timeout, so it counts only while the target still answers a read
        # that starts no conversion. Transport errors still propagate.
        try:
            self._read_hv_feedback(self._devices)
            initial_dac_raw = int(self._devices.hv_output.attrs["raw"].value)
            dac_scale_mv = self._scales.get(self._devices.hv_output)
        except OSError as exc:
            if exc.errno not in _PSU_UNAVAILABLE_ERRNOS or (
                exc.errno == errno.ETIMEDOUT and not self._target_responds()
            ):
                raise
            raise IIOIDSUnavailableError(
                f"IIO IDS backend ch{channel}: required HV ADC/DAC readback "
                f"unavailable: {exc}"
            ) from None

        self._monitor_ctx = iio.Context(uri)
        self._monitor_devices = _discover_devices(
            self._monitor_ctx, channel, selected_dac_channel,
        )
        # GlobalController polls this context from its own QThread. It must
        # not share either GUI/config I/O or the per-channel PSU monitor's
        # context; remote libiio contexts are not thread-safe.
        self._global_ctx = iio.Context(uri)
        self._global_devices = _discover_global_devices(self._global_ctx)
        # Created lazily by TemperatureCorrectionWorker on its own thread.
        # Remote IIO contexts are not thread-safe, so this ADS5407 read must
        # not reuse either monitoring context above.
        self._temperature_correction_ctx: iio.Context | None = None
        self._temperature_correction_ads: iio.Channel | None = None

        self._state_lock = threading.RLock()
        self._batch_hv_settings = False
        self._monitor_lock = threading.RLock()
        self._hv_compens_ct = 0.0
        self._hv_compens_tref = 20.0
        self._hv_compens_mode = 0
        self._temp_digital_mode = 0
        # Connecting preserves the supply's state: a nonzero DAC code is a
        # running output whose voltage becomes the setpoint; code 0 is OFF.
        # Nothing is written until an explicit setting, ON or OFF.
        self._hv_output_enabled = initial_dac_raw > _DAC_MIN_RAW
        self._nominal_hv_voltage = (
            initial_dac_raw * dac_scale_mv * self._hv_gain_v_per_mv
        )
        self._compensated_hv_voltage = self._nominal_hv_voltage
        # Last DAC code written or read back; None forces the next refresh.
        self._last_dac_raw: int | None = initial_dac_raw

        if self._devices.digital_temp_label is None:
            log.info(
                "IIO IDS backend ch%d: no %s probe TMP117; HV probe-temperature "
                "compensation is unavailable, direct HV control remains available",
                channel,
                _TMP_LABELS[channel],
            )

        log.info(
            "IIO IDS backend: connected ch%d (DAC voltage%d, %s, %s) to %s",
            channel,
            selected_dac_channel,
            _HV_FEEDBACK_LABELS[channel],
            _TMP_LABELS[channel],
            uri,
        )

    def close(self) -> None:
        # pylibiio Context has no public close() in the supported 0.25/0.26
        # bindings. Owned contexts are released with this backend object.
        log.info("IIO IDS backend: closing ch%d", self._ch)

    def _target_responds(self) -> bool:
        """Whether the context still answers a read that starts no conversion.

        mcp3564_read_raw() serves ``scale`` from its table without SPI
        traffic, so this succeeds while the target is reachable even when a
        converter times out, and fails when the transport itself timed out.
        """
        try:
            float(self._devices.adc.attrs["scale"].value)
        except (OSError, KeyError, ValueError):
            return False
        return True

    # ---- scaled IIO helpers ----

    def _write_dac_voltage(
        self, devices: _IDSDevices, voltage: float, *, force: bool = True
    ) -> float:
        """Write the DAC code for *voltage*; return the voltage it represents.

        With ``force=False`` (periodic compensation refresh) an unchanged
        code is not rewritten: in mode 0, or while the temperature is
        stable, the poll would otherwise rewrite the HV DAC every tick.
        Explicit setpoint/compensation changes and safe shutdown always write.
        """
        bounded = min(max(float(voltage), _HV_MIN_VOLTAGE), _HV_MAX_VOLTAGE)
        scale_mv = self._scales.get(devices.hv_output)
        raw = round(bounded / (scale_mv * self._hv_gain_v_per_mv))
        raw = min(max(raw, _DAC_MIN_RAW), _DAC_MAX_RAW)
        if force or raw != self._last_dac_raw:
            devices.hv_output.attrs["raw"].value = str(raw)
            self._last_dac_raw = raw
        return raw * scale_mv * self._hv_gain_v_per_mv

    def _read_hv_feedback(self, devices: _IDSDevices) -> float:
        raw = int(devices.hv_feedback.attrs["raw"].value)
        scale_mv = self._scales.get(devices.adc)
        return raw * scale_mv * self._hv_gain_v_per_mv

    def _read_digital_temperature(self, devices: _IDSDevices) -> float:
        if devices.digital_temp_input is None:
            return float("nan")
        raw = int(devices.digital_temp_input.attrs["raw"].value)
        # The TMP117 IIO scale is millidegrees Celsius per raw count.
        scale_millidegrees = self._scales.get(devices.digital_temp_input)
        return raw * scale_millidegrees / 1000.0

    def _read_analog_temperature(self, devices: _IDSDevices) -> float:
        """MCP3564 die temperature: a converter diagnostic, not a probe sensor."""
        raw = int(devices.adc_temperature.attrs["raw"].value)
        scale_mv = self._scales.get(devices.adc)
        sensor_mv = raw * scale_mv
        return (
            sensor_mv - _MCP_TEMP_OFFSET_MV
        ) / _MCP_TEMP_SLOPE_MV_PER_C

    @staticmethod
    def _read_ads_temperature(devices: _IDSDevices) -> float:
        if devices.ads_temp_input is None:
            raise RuntimeError(
                f"IIO IDS backend: no {_ADS_DEVICE_NAME} temp channel found"
            )
        # The board-specific ADS5407 IIO device exposes an already-converted
        # integer temperature as temp.raw and no scale attribute.
        return float(devices.ads_temp_input.attrs["raw"].value)

    def _probe_sensor_error(self) -> RuntimeError:
        return RuntimeError(
            f"IIO IDS backend ch{self._ch}: HV probe-temperature compensation "
            f"requires the {_TMP_LABELS[self._ch]} TMP117 probe sensor, which "
            "this board does not expose"
        )

    def _temperature_for_compensation(self, devices: _IDSDevices) -> float | None:
        if self._hv_compens_mode == 0:
            return None
        if devices.digital_temp_input is None:
            raise self._probe_sensor_error()
        # A failed probe read raises here, before any DAC write: a missing
        # measurement never produces a new correction.
        return self._read_digital_temperature(devices)

    def _apply_compensation(self, devices: _IDSDevices, *, force: bool = True) -> float:
        """Drive the compensated setpoint while the output is ON.

        Callers hold ``_state_lock``, so a poll or a parameter edit racing an
        OFF either completes before it or sees the latch and writes nothing.
        """
        if not self._hv_output_enabled:
            return self._compensated_hv_voltage
        temperature = self._temperature_for_compensation(devices)
        target = self._nominal_hv_voltage
        if temperature is not None:
            target += self._hv_compens_ct * (
                temperature - self._hv_compens_tref
            )
        self._compensated_hv_voltage = self._write_dac_voltage(devices, target, force=force)
        return self._compensated_hv_voltage

    @contextmanager
    def batch_hv_settings(self) -> Iterator[None]:
        """Publish a complete saved configuration in a single DAC update."""
        with self._state_lock:
            if self._batch_hv_settings:
                raise RuntimeError("nested HV configuration")
            previous = (self._nominal_hv_voltage, self._hv_compens_ct, self._hv_compens_tref,
                        self._hv_compens_mode, self._temp_digital_mode)
            self._batch_hv_settings = True
            try:
                yield
                self._apply_compensation(self._devices)
            except BaseException:
                (self._nominal_hv_voltage, self._hv_compens_ct, self._hv_compens_tref,
                 self._hv_compens_mode, self._temp_digital_mode) = previous
                raise
            finally:
                self._batch_hv_settings = False

    def _set_and_apply(self, name: str, value: float) -> None:
        """Store one control value; restore it when it cannot be applied."""
        with self._state_lock:
            previous = getattr(self, name)
            setattr(self, name, value)
            if self._batch_hv_settings:
                return
            try:
                self._apply_compensation(self._devices)
            except Exception:
                setattr(self, name, previous)
                raise

    # ---- versions ----

    def get_versions(self) -> list[int]:
        """Return no legacy IDS IP versions; these IIO drivers expose none."""
        return []

    def get_ads_temp(self) -> float:
        with self._monitor_lock:
            return self._read_ads_temperature(self._monitor_devices)

    def get_ads_temp_for_correction(self) -> float:
        """Read ADS5407 only through the correction worker's IIO context."""
        if self._temperature_correction_ctx is None:
            context = iio.Context(self._uri)
            ads = _find_device(context, _ADS_DEVICE_NAME)
            ads_temp = ads.find_channel("temp") if ads is not None else None
            if ads_temp is None:
                raise RuntimeError(
                    f"IIO IDS backend: no {_ADS_DEVICE_NAME} temp channel found"
                )
            self._temperature_correction_ctx = context
            self._temperature_correction_ads = ads_temp
        if self._temperature_correction_ads is None:
            raise RuntimeError(
                f"IIO IDS backend: no {_ADS_DEVICE_NAME} temp channel found"
            )
        return float(self._temperature_correction_ads.attrs["raw"].value)

    def _read_scaled_temperature(self, channel: iio.Channel) -> float:
        raw = float(channel.attrs["raw"].value)
        scale = self._scales.get(channel)
        # offset/calibbias stay live reads: calibbias is user-writable.
        correction_attr = channel.attrs.get("offset") or channel.attrs.get("calibbias")
        correction = float(correction_attr.value) if correction_attr is not None else 0.0
        # IIO temperature scales are millidegrees Celsius per raw count.
        return (raw + correction) * scale / 1000.0

    def get_global_diagnostics(self) -> list[GlobalDiagnosticReading]:
        """Read common board diagnostics through the dedicated context.

        Attribute names and units follow user-api.md plus live discovery on
        2026-08-11. ADS5407 temperature remains a raw register code because
        the driver and data sheet expose no conversion function.
        """
        devices = self._global_devices
        readings: list[GlobalDiagnosticReading] = []

        if devices.hat_temp_input is not None:
            readings.append(GlobalDiagnosticReading(
                "hat_temperature", "HAT temperature",
                self._read_scaled_temperature(devices.hat_temp_input), "°C", 1,
            ))
        if devices.xadc_temp_input is not None:
            readings.append(GlobalDiagnosticReading(
                "fpga_temperature", "FPGA temperature",
                self._read_scaled_temperature(devices.xadc_temp_input), "°C", 1,
            ))
        if devices.ads_temp_input is not None:
            readings.append(GlobalDiagnosticReading(
                "ads_temperature_raw", "ADS5407 temperature code",
                int(devices.ads_temp_input.attrs["raw"].value), "raw",
            ))
        if devices.ads is not None and "sampling_frequency" in devices.ads.attrs:
            readings.append(GlobalDiagnosticReading(
                "sampling_frequency", "ADC sampling frequency",
                int(devices.ads.attrs["sampling_frequency"].value), "Hz",
            ))

        if devices.clock is not None:
            for key, label, healthy_value in (
                ("pll_locked", "PLL locked", True),
                ("ref_ok", "Clock reference present", True),
                ("pll_unlock", "PLL unlock indicator", False),
            ):
                if key not in devices.clock.attrs:
                    continue
                value = bool(int(devices.clock.attrs[key].value))
                readings.append(GlobalDiagnosticReading(
                    key, label, value, healthy=value is healthy_value,
                ))

        for label, channel in devices.xadc_rails:
            raw = float(channel.attrs["raw"].value)
            scale_mv = self._scales.get(channel)
            readings.append(GlobalDiagnosticReading(
                f"rail_{label}", label.upper(), raw * scale_mv / 1000.0, "V", 3,
            ))

        return readings

    # ---- removed SiPM bias supply ----

    def set_sipm_enable(self, val: int) -> None:
        raise NotImplementedError(_SIPM_UNSUPPORTED)

    def set_sipm_voltage(self, val: float) -> None:
        raise NotImplementedError(_SIPM_UNSUPPORTED)

    def get_sipm_adc_voltage(self) -> float:
        raise NotImplementedError(_SIPM_UNSUPPORTED)

    def get_sipm_adc_current(self) -> float:
        raise NotImplementedError(_SIPM_UNSUPPORTED)

    def get_sipm_overload(self) -> int:
        # HVSupply.sipm_available() treats only 0/1 as present. A sentinel is
        # preferable to aliasing an unrelated raw channel and lets the GUI
        # hide the removed controls without handling an exception.
        return -1

    def set_sipm_compens_ct(self, val: float) -> None:
        raise NotImplementedError(_SIPM_UNSUPPORTED)

    def set_sipm_compens_tref(self, val: float) -> None:
        raise NotImplementedError(_SIPM_UNSUPPORTED)

    def set_sipm_compens_mode(self, val: int) -> None:
        raise NotImplementedError(_SIPM_UNSUPPORTED)

    def get_sipm_compens_output(self) -> float:
        raise NotImplementedError(_SIPM_UNSUPPORTED)

    # ---- HV bias supply ----

    def set_hv_voltage(self, val: float) -> None:
        voltage = float(val)
        if not _HV_MIN_VOLTAGE <= voltage <= _HV_MAX_VOLTAGE:
            raise ValueError(
                f"HV setpoint {voltage:g} V is outside "
                f"{_HV_MIN_VOLTAGE:g}..{_HV_MAX_VOLTAGE:g} V"
            )
        self._set_and_apply("_nominal_hv_voltage", voltage)

    def get_hv_voltage_setpoint(self) -> float:
        with self._state_lock:
            return self._nominal_hv_voltage

    def inhibit_hv_for_reconnect(self) -> None:
        # The old transport may be dead. Serialize with its last monitor
        # refresh, then let the replacement issue the actual zero command.
        with self._state_lock:
            self._hv_output_enabled = False
            self._last_dac_raw = None
            self._compensated_hv_voltage = 0.0

    def set_hv_output_enabled(self, enabled: bool) -> None:
        with self._state_lock:
            if enabled:
                self._hv_output_enabled = True
                try:
                    self._apply_compensation(self._devices)
                except Exception:
                    self._hv_output_enabled = False
                    raise
                log.info(
                    "IIO IDS backend ch%d: HV output ON at %.1f V",
                    self._ch, self._compensated_hv_voltage,
                )
                return
            # Latch first: no temperature read, and a failed zero write
            # still leaves every later poll/edit unable to drive the output.
            self._hv_output_enabled = False
            self._last_dac_raw = None
            self._write_dac_voltage(self._devices, 0.0)
            self._compensated_hv_voltage = 0.0
            log.info("IIO IDS backend ch%d: HV output OFF (DAC raw 0)", self._ch)

    def get_hv_output_enabled(self) -> bool:
        with self._state_lock:
            return self._hv_output_enabled

    def get_hv_adc_voltage(self) -> float:
        with self._monitor_lock:
            return self._read_hv_feedback(self._monitor_devices)

    # ---- software HV temperature compensation ----

    def set_hv_compens_ct(self, val: float) -> None:
        self._set_and_apply("_hv_compens_ct", float(val))

    def set_hv_compens_tref(self, val: float) -> None:
        self._set_and_apply("_hv_compens_tref", float(val))

    def set_hv_compens_mode(self, val: int) -> None:
        if val not in HV_COMPENSATION_MODES:
            raise _compensation_mode_error(val)
        if val == 1 and self._devices.digital_temp_input is None:
            raise self._probe_sensor_error()
        self._set_and_apply("_hv_compens_mode", int(val))

    def get_hv_compens_output(self) -> float:
        # The IIO drivers expose no autonomous compensation register. Refresh
        # and apply the software correction during the PSU worker's normal
        # polling cycle, using its dedicated context. Nothing is written
        # while the output is OFF.
        with self._state_lock, self._monitor_lock:
            return self._apply_compensation(self._monitor_devices, force=False)

    # ---- temperature sensors ----

    def get_temp_analog(self) -> float:
        with self._monitor_lock:
            return self._read_analog_temperature(self._monitor_devices)

    def set_temp_digital_enable(self, val: int) -> None:
        if val not in (0, 1, 2):
            raise ValueError("temp_digital_enable must be 0, 1 or 2")
        # iio_tmp117.c exposes only raw and scale: the sensor continuously
        # converts and has no enable/mode attribute. Retain the requested
        # legacy mode as software state while leaving the hardware untouched.
        self._temp_digital_mode = int(val)

    def get_temp_digital_status(self) -> int:
        # iio_tmp117.c exposes no communication-status attribute. Presence
        # of the channel's probe sensor is the only available status.
        return int(self._monitor_devices.digital_temp_input is not None)

    def get_temp_digital(self) -> float:
        with self._monitor_lock:
            return self._read_digital_temperature(self._monitor_devices)
