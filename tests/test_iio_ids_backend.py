from __future__ import annotations

import errno
import math
import threading
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import iio
import pytest

from nlab.hardware.digitizer.backends import iio_ids_backend
from nlab.hardware.digitizer.backends.base import DigitizerBackend, IDSBackend
from nlab.hardware.digitizer.backends.iio_ids_backend import (
    IIOIDSBackend,
    IIOIDSUnavailableError,
)
from nlab.hardware.digitizer.hv import HVSupply


class _Attr:
    def __init__(self, value: str | int | float) -> None:
        self.value = str(value)


class _ReadErrorAttr:
    def __init__(self, error_number: int) -> None:
        self.error_number = error_number
        self.reads = 0

    @property
    def value(self) -> str:
        self.reads += 1
        raise OSError(self.error_number, "HV converter read failed")


class _Channel:
    def __init__(
        self,
        channel_id: str,
        *,
        output: bool = False,
        **attrs: str | int | float,
    ) -> None:
        self.id = channel_id
        self.output = output
        self.attrs = {name: _Attr(value) for name, value in attrs.items()}


class _Device:
    def __init__(
        self,
        name: str,
        channels: list[_Channel],
        *,
        label: str | None = None,
        **attrs: str | int | float,
    ) -> None:
        self.name = name
        self.label = label
        self.channels = channels
        self.attrs = {attr_name: _Attr(value) for attr_name, value in attrs.items()}

    def find_channel(self, name: str, is_output: bool = False) -> _Channel | None:
        return next(
            (
                channel
                for channel in self.channels
                if channel.id == name and channel.output == is_output
            ),
            None,
        )


class _Context:
    def __init__(self, devices: list[_Device]) -> None:
        self.devices = devices

    def find_device(self, name: str) -> _Device | None:
        return next((device for device in self.devices if device.name == name), None)


def _make_context() -> _Context:
    # Deliberately shuffle same-name TMP devices and MCP channels: selection
    # must use the labels documented by the source clients, not probe order.
    adc = _Device(
        "mcp3564r",
        [
            _Channel("voltage1", label="CHB_HV_get_Vout", raw=200_000),
            _Channel("temp", label="temperature", raw=87_433),
            _Channel("voltage0", label="CHA_HV_get_Vout", raw=100_000),
        ],
        scale=0.001,
    )
    dac = _Device(
        "ad5686r",
        [
            _Channel("voltage0", output=True, raw=0, scale=0.04),
            _Channel("voltage1", output=True, raw=2500, scale=0.04),
            _Channel("voltage2", output=True, raw=0, scale=0.04),
            _Channel("voltage3", output=True, raw=0, scale=0.04),
        ],
    )
    temp_b = _Device(
        "tmp117",
        [_Channel("temp", raw=4000, scale=7.8125)],
        label="chb_temp",
    )
    temp_hat = _Device(
        "tmp117",
        [_Channel("temp", raw=6000, scale=7.8125)],
        label="HAT_temp",
    )
    temp_a = _Device(
        "tmp117",
        [_Channel("temp", raw=3000, scale=7.8125)],
        label="cha_temp",
    )
    ads = _Device(
        "ads5407",
        [_Channel("temp", raw=71)],
        sampling_frequency=500_000_000,
    )
    xadc = _Device(
        "xadc",
        [
            _Channel("temp0", raw=2750, offset=-2219, scale=123.040771484),
            _Channel("voltage0", label="vccint", raw=1342, scale=0.732421875),
        ],
    )
    clock = _Device("ltc6951", [], pll_locked=1, ref_ok=1, pll_unlock=0)
    return _Context([temp_b, dac, temp_hat, adc, ads, temp_a, xadc, clock])


def _without_channel_temperatures() -> _Context:
    context = _make_context()
    context.devices = [
        device
        for device in context.devices
        if device.label not in ("cha_temp", "chb_temp")
    ]
    return context


def _without_any_tmp117() -> _Context:
    context = _make_context()
    context.devices = [device for device in context.devices if device.name != "tmp117"]
    return context


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> IIOIDSBackend:
    contexts: list[_Context] = []

    def context_factory(uri: str) -> _Context:
        assert uri == "ip:test"
        context = _make_context()
        contexts.append(context)
        return context

    monkeypatch.setattr(iio, "Context", context_factory)
    result = IIOIDSBackend(1, "ip:test")
    assert len(contexts) == 3
    return result


def test_labelled_discovery_and_scaled_readback(backend: IIOIDSBackend) -> None:
    assert backend.get_hv_adc_voltage() == pytest.approx(100.0)
    assert backend.get_temp_digital() == pytest.approx(31.25)
    assert backend.get_temp_analog() == pytest.approx(25.0017)
    assert backend.get_ads_temp() == pytest.approx(71.0)
    assert backend.get_temp_digital_status() == 1
    assert backend.get_ads_temp_for_correction() == pytest.approx(71.0)


def test_board_sensor_never_replaces_the_missing_probe_sensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(iio, "Context", lambda uri: _without_channel_temperatures())

    backend = IIOIDSBackend(1, "ip:test")

    # HAT_temp measures the board, not the scintillation probe.
    assert backend._devices.digital_temp_label is None
    assert backend.get_temp_digital_status() == 0
    assert math.isnan(backend.get_temp_digital())
    dac = backend._devices.hv_output.attrs["raw"]
    with pytest.raises(RuntimeError, match="requires the chb_temp TMP117"):
        backend.set_hv_compens_mode(1)
    assert backend._hv_compens_mode == 0
    assert dac.value == "2500"
    # Direct HV control stays available.
    backend.set_hv_voltage(200.0)
    assert dac.value == "10000"


def test_psu_remains_available_without_any_tmp117(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(iio, "Context", lambda uri: _without_any_tmp117())

    backend = IIOIDSBackend(0, "ip:test")

    assert backend.get_temp_digital_status() == 0
    assert math.isnan(backend.get_temp_digital())
    assert backend.get_hv_adc_voltage() == pytest.approx(50.0)
    with pytest.raises(RuntimeError, match="requires the cha_temp TMP117"):
        backend.set_hv_compens_mode(1)


def test_global_diagnostics_use_dedicated_context_and_physical_units(
    backend: IIOIDSBackend,
) -> None:
    readings = {reading.key: reading for reading in backend.get_global_diagnostics()}

    assert readings["hat_temperature"].value == pytest.approx(46.875)
    assert readings["fpga_temperature"].value == pytest.approx(65.33465)
    assert readings["ads_temperature_raw"].value == 71
    assert readings["sampling_frequency"].value == 500_000_000
    assert readings["pll_locked"].healthy is True
    assert readings["ref_ok"].healthy is True
    assert readings["pll_unlock"].healthy is True
    assert readings["rail_vccint"].value == pytest.approx(0.98291015625)


@pytest.mark.parametrize("voltage", [-0.1, 1250.1])
def test_backend_rejects_hv_setpoints_outside_zero_to_1250(
    backend: IIOIDSBackend, voltage: float,
) -> None:
    with pytest.raises(ValueError, match="outside 0..1250 V"):
        backend.set_hv_voltage(voltage)
    assert backend.get_hv_voltage_setpoint() == pytest.approx(50.0)


def test_hv_setpoint_uses_channel_dac_scale(backend: IIOIDSBackend) -> None:
    backend.set_hv_voltage(100.0)

    assert backend._devices.hv_output.id == "voltage1"
    assert backend._devices.hv_output.attrs["raw"].value == "5000"

    backend.set_hv_voltage(0.0)
    assert backend._devices.hv_output.attrs["raw"].value == "0"
    backend.set_hv_voltage(1250.0)
    assert backend._devices.hv_output.attrs["raw"].value == "62500"


def test_hv_temperature_compensation_is_applied_during_poll(
    backend: IIOIDSBackend,
) -> None:
    backend.set_hv_voltage(100.0)
    backend.set_hv_compens_ct(0.1)
    backend.set_hv_compens_tref(20.0)
    backend.set_hv_compens_mode(1)

    # Digital temperature is 31.25 C, so the target is 101.125 V. The DAC
    # resolution is 0.02 V/code and therefore rounds to 101.12 V.
    assert backend._devices.hv_output.attrs["raw"].value == "5056"
    assert backend.get_hv_compens_output() == pytest.approx(101.12)

    # A temperature drift seen by the polling connection changes the code,
    # so the poll writes it: 41.25 C -> 102.125 V -> code 5106 (102.12 V).
    monitor = backend._monitor_devices
    assert monitor.digital_temp_input is not None
    monitor.digital_temp_input.attrs["raw"].value = "5280"
    assert backend.get_hv_compens_output() == pytest.approx(102.12)
    assert monitor.hv_output.attrs["raw"].value == "5106"


def test_poll_does_not_rewrite_an_unchanged_hv_dac_code(backend: IIOIDSBackend) -> None:
    backend.set_hv_voltage(100.0)  # explicit setpoint: always written
    monitor_dac = backend._monitor_devices.hv_output.attrs["raw"]
    monitor_dac.value = "sentinel"

    # Mode 0 has a constant target, so periodic refreshes must not keep
    # rewriting the HV DAC over the network.
    assert backend.get_hv_compens_output() == pytest.approx(100.0)
    assert backend.get_hv_compens_output() == pytest.approx(100.0)
    assert monitor_dac.value == "sentinel"

    backend.set_hv_voltage(100.0)  # an explicit write is never skipped
    assert backend._devices.hv_output.attrs["raw"].value == "5000"


def test_driver_scales_are_read_once_per_context_but_raw_stays_live(
    backend: IIOIDSBackend,
) -> None:
    monitor = backend._monitor_devices
    first = backend.get_hv_adc_voltage()
    # A scale is a driver constant; a later change would need a reconnect.
    monitor.adc.attrs["scale"].value = "999"
    raw = int(monitor.hv_feedback.attrs["raw"].value)
    monitor.hv_feedback.attrs["raw"].value = str(raw * 2)

    assert backend.get_hv_adc_voltage() == pytest.approx(first * 2)


def test_removed_sipm_is_unavailable(backend: IIOIDSBackend) -> None:
    assert backend.get_sipm_overload() == -1
    with pytest.raises(NotImplementedError, match="not present"):
        backend.set_sipm_voltage(50.0)


@pytest.mark.parametrize("mode", [2, 3])
def test_removed_compensation_modes_are_rejected_before_any_write(
    backend: IIOIDSBackend, mode: int,
) -> None:
    dac = backend._devices.hv_output.attrs["raw"]
    dac.value = "sentinel"

    with pytest.raises(ValueError, match=f"mode {mode} is not supported"):
        backend.set_hv_compens_mode(mode)

    assert backend._hv_compens_mode == 0
    assert dac.value == "sentinel"


def test_tmp117_enable_is_compatibility_state_only(backend: IIOIDSBackend) -> None:
    backend.set_temp_digital_enable(2)
    assert backend._temp_digital_mode == 2
    with pytest.raises(ValueError, match="0, 1 or 2"):
        backend.set_temp_digital_enable(3)


def test_safe_shutdown_latches_off_with_compensation_enabled(backend: IIOIDSBackend) -> None:
    backend.set_hv_voltage(100.0)
    backend.set_hv_compens_ct(0.1)
    backend.set_hv_compens_mode(1)
    assert backend._devices.hv_output.attrs["raw"].value == "5056"

    HVSupply(backend).safe_shutdown()

    # Formerly 0 V plus the temperature correction left code 56.
    assert backend._devices.hv_output.attrs["raw"].value == "0"
    assert not backend.get_hv_output_enabled()


class _FailingAttr:
    """An attribute whose reads and/or writes fail like a lost I2C device."""

    def __init__(self, value: str, *, read_error: bool = False, write_error: bool = False) -> None:
        self._value = value
        self._read_error = read_error
        self._write_error = write_error
        self.writes: list[str] = []

    @property
    def value(self) -> str:
        if self._read_error:
            raise OSError(errno.EIO, "read failed")
        return self._value

    @value.setter
    def value(self, value: str) -> None:
        if self._write_error:
            raise OSError(errno.EIO, "write failed")
        self.writes.append(value)
        self._value = value


def _backend_with_dac(monkeypatch: pytest.MonkeyPatch, raw: int) -> IIOIDSBackend:
    def context_factory(uri: str) -> _Context:
        context = _make_context()
        dac = context.find_device("ad5686r")
        assert dac is not None
        output = dac.find_channel("voltage0", True)
        assert output is not None
        output.attrs["raw"].value = str(raw)
        return context

    monkeypatch.setattr(iio, "Context", context_factory)
    return IIOIDSBackend(0, "ip:test")


@pytest.mark.parametrize("failure", [None, "zero", "view", "second-channel"])
def test_reconnect_keeps_off_on_the_surviving_handle(monkeypatch, failure):
    from unittest.mock import Mock

    from nlab.hardware.digitizer.digitizer import Digitizer
    from nlab.utils.settings_io import apply_psu_hardware
    from tests.test_main_window_controller import _bare_controller

    dac = _FailingAttr("2500")

    def context(_uri):
        ctx = _make_context()
        ctx.find_device("ad5686r").find_channel("voltage0", True).attrs["raw"] = dac
        return ctx

    def connect(_host, _port, channel):
        if channel:
            raise RuntimeError("replacement unavailable")
        return Digitizer(Mock(), IIOIDSBackend(0, "ip:test"))

    monkeypatch.setattr(iio, "Context", context)
    window = _bare_controller()
    window._offline = False
    window._devices = [connect(None, None, 0)]
    if failure == "second-channel":
        window._devices.append(Mock(hv=None))
    window._connect_endpoint_channel = connect
    window._teardown_connection_runtime = Mock()
    window._rebuild_connection_views = Mock()
    if failure == "zero":
        dac._write_error = True
        with pytest.raises(OSError):
            window._devices[0].hv.set_hv_output_enabled(False)
        dac._write_error = False
    if failure == "view":
        window._rebuild_connection_views.side_effect = [RuntimeError("view"), None]
    if failure in ("second-channel", "view"):
        with pytest.raises(RuntimeError):
            window.reconnect()
    else:
        window.reconnect()
    hv = window._devices[0].hv
    assert dac.value == "0" and not hv.get_hv_output_enabled()
    apply_psu_hardware(hv, {"psu": {"hv_voltage": 100}})
    hv.get_hv_compens_output()
    assert set(dac.writes) == {"0"}
    hv.set_hv_output_enabled(True)
    assert dac.value == "5000"


def test_connecting_preserves_an_off_supply_without_writing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend_with_dac(monkeypatch, 0)

    assert not backend.get_hv_output_enabled()
    assert backend.get_hv_voltage_setpoint() == 0.0
    # A setpoint is stored while OFF and drives nothing.
    backend.set_hv_voltage(800.0)
    assert backend._devices.hv_output.attrs["raw"].value == "0"
    assert backend.get_hv_compens_output() == 0.0
    assert backend._monitor_devices.hv_output.attrs["raw"].value == "0"

    backend.set_hv_output_enabled(True)
    assert backend._devices.hv_output.attrs["raw"].value == "40000"
    assert backend.get_hv_output_enabled()


def test_connecting_preserves_a_running_supply_as_the_setpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend_with_dac(monkeypatch, 2500)
    monitor_dac = backend._monitor_devices.hv_output.attrs["raw"]
    monitor_dac.value = "sentinel"

    assert backend.get_hv_output_enabled()
    assert backend.get_hv_voltage_setpoint() == pytest.approx(50.0)
    # The first poll does not rewrite the code it found.
    assert backend.get_hv_compens_output() == pytest.approx(50.0)
    assert monitor_dac.value == "sentinel"


def test_off_latch_blocks_polls_and_edits_until_explicit_on(backend: IIOIDSBackend) -> None:
    backend.set_hv_voltage(100.0)
    backend.set_hv_compens_ct(0.1)
    backend.set_hv_compens_mode(1)
    gui_probe = backend._devices.digital_temp_input
    monitor_probe = backend._monitor_devices.digital_temp_input
    assert gui_probe is not None and monitor_probe is not None
    # OFF reads no temperature: a broken probe cannot delay the shutdown.
    gui_probe.attrs["raw"] = cast(_Attr, _FailingAttr("4000", read_error=True))
    monitor_probe.attrs["raw"] = cast(_Attr, _FailingAttr("4000", read_error=True))

    backend.set_hv_output_enabled(False)
    assert backend._devices.hv_output.attrs["raw"].value == "0"

    monitor_dac = backend._monitor_devices.hv_output.attrs["raw"]
    monitor_dac.value = "sentinel"
    assert backend.get_hv_compens_output() == 0.0
    backend.set_hv_voltage(900.0)
    backend.set_hv_compens_ct(-0.05)
    backend.set_hv_compens_tref(25.0)
    assert monitor_dac.value == "sentinel"
    assert backend._devices.hv_output.attrs["raw"].value == "0"
    assert backend.get_hv_voltage_setpoint() == 900.0

    # ON with a failed probe read applies no correction and stays OFF.
    with pytest.raises(OSError, match="read failed"):
        backend.set_hv_output_enabled(True)
    assert not backend.get_hv_output_enabled()
    assert backend._devices.hv_output.attrs["raw"].value == "0"

    gui_probe.attrs["raw"] = _Attr(4000)
    backend.set_hv_output_enabled(True)
    # 900 V - 0.05 V/C * (31.25 - 25) C = 899.6875 V -> code 44984 (899.68 V).
    assert backend._devices.hv_output.attrs["raw"].value == "44984"


@pytest.mark.parametrize("initial", [0, 2500])
def test_saved_hv_settings_have_no_intermediate_dac_writes(monkeypatch, initial):
    from nlab.utils.settings_io import apply_psu_hardware

    backend = _backend_with_dac(monkeypatch, initial)
    dac = _FailingAttr(str(initial))
    backend._devices.hv_output.attrs["raw"] = dac
    settings = {"hv_voltage": 700, "hv_compens_ct": 0.05, "hv_compens_tref": 22,
                "hv_compens_mode": 1, "temp_digital_enable": 0}
    apply_psu_hardware(HVSupply(backend), {"psu": settings})
    assert dac.writes == (["35004"] if initial else [])
    assert backend.get_hv_voltage_setpoint() == 700


def test_failed_zero_write_keeps_the_output_latched_off(backend: IIOIDSBackend) -> None:
    backend.set_hv_voltage(100.0)
    failing = _FailingAttr("5000", write_error=True)
    backend._devices.hv_output.attrs["raw"] = cast(_Attr, failing)

    with pytest.raises(OSError, match="write failed"):
        backend.set_hv_output_enabled(False)

    assert not backend.get_hv_output_enabled()
    monitor_dac = backend._monitor_devices.hv_output.attrs["raw"]
    monitor_dac.value = "sentinel"
    backend.get_hv_compens_output()
    backend.set_hv_voltage(500.0)
    assert monitor_dac.value == "sentinel"
    assert failing.writes == []


def test_failed_probe_read_while_on_keeps_the_previous_correction(
    backend: IIOIDSBackend,
) -> None:
    backend.set_hv_voltage(100.0)
    backend.set_hv_compens_ct(0.1)
    backend.set_hv_compens_mode(1)
    monitor = backend._monitor_devices
    monitor.hv_output.attrs["raw"].value = "5056"
    assert monitor.digital_temp_input is not None
    monitor.digital_temp_input.attrs["raw"] = cast(
        _Attr, _FailingAttr("4000", read_error=True)
    )

    with pytest.raises(OSError, match="read failed"):
        backend.get_hv_compens_output()
    assert monitor.hv_output.attrs["raw"].value == "5056"

    # An edit that cannot be applied keeps the previous value.
    gui_probe = backend._devices.digital_temp_input
    assert gui_probe is not None
    gui_probe.attrs["raw"] = cast(_Attr, _FailingAttr("4000", read_error=True))
    with pytest.raises(OSError, match="read failed"):
        backend.set_hv_compens_ct(0.05)
    assert backend._hv_compens_ct == 0.1


def test_off_waits_for_a_running_poll_and_wins(backend: IIOIDSBackend) -> None:
    backend.set_hv_voltage(100.0)
    backend.set_hv_compens_ct(0.1)
    backend.set_hv_compens_mode(1)
    writes: list[tuple[str, str]] = []
    poll_writing = threading.Event()
    release_poll = threading.Event()

    class _SharedDac:
        """One physical DAC register seen through both IIO contexts."""

        def __init__(self, owner: str, *, block: bool) -> None:
            self._owner = owner
            self._block = block

        @property
        def value(self) -> str:
            return writes[-1][1] if writes else "5056"

        @value.setter
        def value(self, value: str) -> None:
            if self._block:
                poll_writing.set()
                assert release_poll.wait(2)
            writes.append((self._owner, value))

    backend._devices.hv_output.attrs["raw"] = cast(_Attr, _SharedDac("gui", block=False))
    backend._monitor_devices.hv_output.attrs["raw"] = cast(
        _Attr, _SharedDac("poll", block=True)
    )
    monitor_probe = backend._monitor_devices.digital_temp_input
    assert monitor_probe is not None
    monitor_probe.attrs["raw"].value = "5280"  # 41.25 C: the poll must rewrite

    poll = threading.Thread(target=backend.get_hv_compens_output)
    poll.start()
    assert poll_writing.wait(2)
    off = threading.Thread(target=backend.set_hv_output_enabled, args=(False,))
    off.start()
    release_poll.set()
    poll.join(2)
    off.join(2)

    assert writes == [("poll", "5106"), ("gui", "0")]
    backend.get_hv_compens_output()
    assert writes[-1] == ("gui", "0")


def test_factory_can_disable_iio_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    from nlab.hardware.digitizer import digitizer
    from nlab.hardware.digitizer.backends import iio_backend

    fake_backend = cast(
        DigitizerBackend,
        SimpleNamespace(mca_dma_hardware_present=lambda: False),
    )
    monkeypatch.setattr(
        iio_backend,
        "IIODigitizerBackend",
        lambda channel, uri, **_kwargs: fake_backend,
    )
    monkeypatch.setattr(
        iio_ids_backend,
        "IIOIDSBackend",
        lambda channel, uri: pytest.fail("IDS backend should not be constructed"),
    )

    result = digitizer.Digitizer.from_iio(0, "ip:test", with_ids=False)

    assert result.hv is None
    assert not result.capabilities.ids
    assert not result.capabilities.mca_dma


def test_factory_enables_iio_ids_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from nlab.hardware.digitizer import digitizer
    from nlab.hardware.digitizer.backends import iio_backend

    fake_backend = SimpleNamespace(mca_dma_hardware_present=lambda: False)
    fake_ids = cast(IDSBackend, SimpleNamespace())
    monkeypatch.setattr(
        iio_backend,
        "IIODigitizerBackend",
        lambda channel, uri, **_kwargs: fake_backend,
    )
    monkeypatch.setattr(
        iio_ids_backend,
        "IIOIDSBackend",
        lambda channel, uri: fake_ids,
    )

    result = digitizer.Digitizer.from_iio(1, "ip:test")

    assert result.hv is not None
    assert result.hv._b is fake_ids
    assert result.capabilities.ids


def _patch_factory_backends(monkeypatch: pytest.MonkeyPatch, dpp, ids) -> None:  # noqa: ANN001
    from nlab.hardware.digitizer.backends import iio_backend

    monkeypatch.setattr(iio_backend, "IIODigitizerBackend", dpp)
    monkeypatch.setattr(iio_ids_backend, "IIOIDSBackend", ids)


def test_factory_opens_dpp_and_ids_backends_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nlab.hardware.digitizer import digitizer

    both_opening = threading.Barrier(2, timeout=2)

    def dpp(channel: int, uri: str, **_kwargs: object) -> object:
        both_opening.wait()  # BrokenBarrierError if construction were serial
        return SimpleNamespace(mca_dma_hardware_present=lambda: False)

    def ids(channel: int, uri: str) -> object:
        both_opening.wait()
        return SimpleNamespace()

    _patch_factory_backends(monkeypatch, dpp, ids)

    result = digitizer.Digitizer.from_iio(0, "ip:test")

    assert result.capabilities.ids


@pytest.mark.parametrize("failure", ["hv", "dpp"])
def test_digitizer_close_attempts_both_transports_on_error(failure):
    from nlab.hardware.digitizer.digitizer import Digitizer

    backend, ids = Mock(), Mock()
    device = Digitizer(backend, ids)
    device.hv = Mock()
    operation = device.hv.safe_shutdown if failure == "hv" else backend.close
    operation.side_effect = OSError(failure)
    with pytest.raises(OSError, match=failure):
        device.close()
    backend.close.assert_called_once_with()
    ids.close.assert_called_once_with()


def test_factory_closes_ids_when_dpp_open_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from nlab.hardware.digitizer import digitizer

    opened_ids = SimpleNamespace(close=Mock())

    def dpp(channel: int, uri: str, **_kwargs: object) -> object:
        raise ConnectionRefusedError("dpp")

    _patch_factory_backends(monkeypatch, dpp, lambda channel, uri: opened_ids)

    with pytest.raises(ConnectionRefusedError, match="dpp"):
        digitizer.Digitizer.from_iio(0, "ip:test")
    opened_ids.close.assert_called_once_with()


def test_factory_closes_dpp_when_ids_transport_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from nlab.hardware.digitizer import digitizer

    opened_dpp = SimpleNamespace(mca_dma_hardware_present=lambda: False, close=Mock())

    def ids(channel: int, uri: str) -> object:
        raise ConnectionResetError("ids transport")

    _patch_factory_backends(monkeypatch, lambda channel, uri, **_kwargs: opened_dpp, ids)

    with pytest.raises(ConnectionResetError, match="ids transport"):
        digitizer.Digitizer.from_iio(0, "ip:test")
    opened_dpp.close.assert_called_once_with()


def test_factory_continues_when_channel_ids_devices_are_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nlab.hardware.digitizer import digitizer
    from nlab.hardware.digitizer.backends import iio_backend

    fake_backend = cast(
        DigitizerBackend,
        SimpleNamespace(mca_dma_hardware_present=lambda: False),
    )
    monkeypatch.setattr(
        iio_backend,
        "IIODigitizerBackend",
        lambda channel, uri, **_kwargs: fake_backend,
    )

    def unavailable(channel: int, uri: str) -> IDSBackend:
        raise IIOIDSUnavailableError(
            "IIO IDS backend: no mcp3564/mcp3564r device found"
        )

    monkeypatch.setattr(iio_ids_backend, "IIOIDSBackend", unavailable)

    result = digitizer.Digitizer.from_iio(0, "ip:test")

    assert result.hv is None
    assert result.scope._b is fake_backend


@pytest.mark.parametrize("channel", [0, 1])
@pytest.mark.parametrize("converter", ["mcp3564r", "ad5686r"])
# EINVAL until PetaLinux 1a63dfe; since then mcp3564_read_raw() returns the
# conversion's own errno: ETIMEDOUT (data-ready never set) or EBUSY.
@pytest.mark.parametrize(
    "error_number",
    [errno.EINVAL, errno.EIO, errno.ENODEV, errno.ENXIO, errno.ETIMEDOUT, errno.EBUSY],
)
def test_factory_disables_psu_when_required_hv_readback_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    channel: int,
    converter: str,
    error_number: int,
) -> None:
    from nlab.hardware.digitizer import digitizer
    from nlab.hardware.digitizer.backends import iio_backend

    context = _make_context()
    device = context.find_device(converter)
    assert device is not None
    input_channel = device.find_channel(f"voltage{channel}", converter == "ad5686r")
    assert input_channel is not None
    raw = _ReadErrorAttr(error_number)
    input_channel.attrs["raw"] = cast(_Attr, raw)
    context_factory = Mock(return_value=context)
    monkeypatch.setattr(iio, "Context", context_factory)
    write_dac = Mock(side_effect=AssertionError("unavailable PSU must not receive writes"))
    monkeypatch.setattr(IIOIDSBackend, "_write_dac_voltage", write_dac)
    fake_backend = SimpleNamespace(
        mca_dma_hardware_present=lambda: True,
        close=Mock(),
    )
    monkeypatch.setattr(
        iio_backend, "IIODigitizerBackend", lambda ch, uri, **_kwargs: fake_backend
    )

    result = digitizer.Digitizer.from_iio(channel, "ip:test")
    result.close()

    assert result.hv is None
    assert not result.capabilities.ids
    assert result.capabilities.mca
    assert result.scope._b is fake_backend
    assert result.mca._b is fake_backend
    assert result.scope_dma is not None
    assert result.mca_dma is not None
    assert raw.reads == 1
    context_factory.assert_called_once_with("ip:test")
    write_dac.assert_not_called()
    fake_backend.close.assert_called_once_with()
    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "IDS/PSU unavailable" in warnings[0].message
    assert f"[Errno {error_number}]" in warnings[0].message


@pytest.mark.parametrize("converter", ["mcp3564r", "ad5686r"])
@pytest.mark.parametrize("error_number", [errno.ECONNRESET, errno.ETIMEDOUT, errno.EACCES])
def test_hv_probe_does_not_hide_transport_or_permission_errors(
    monkeypatch: pytest.MonkeyPatch,
    converter: str,
    error_number: int,
) -> None:
    context = _make_context()
    device = context.find_device(converter)
    assert device is not None
    input_channel = device.find_channel("voltage0", converter == "ad5686r")
    assert input_channel is not None
    input_channel.attrs["raw"] = cast(_Attr, _ReadErrorAttr(error_number))
    # A transport timeout also fails the read that starts no conversion;
    # only a target that still answers it has a timed-out converter.
    adc = context.find_device("mcp3564r")
    assert adc is not None
    adc.attrs["scale"] = cast(_Attr, _ReadErrorAttr(error_number))
    monkeypatch.setattr(iio, "Context", lambda uri: context)

    with pytest.raises(OSError) as caught:
        IIOIDSBackend(0, "ip:test")

    assert caught.value.errno == error_number


def test_zero_hv_feedback_is_a_valid_available_supply(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _make_context()
    adc = context.find_device("mcp3564r")
    assert adc is not None
    feedback = adc.find_channel("voltage0")
    assert feedback is not None
    feedback.attrs["raw"].value = "0"
    monkeypatch.setattr(iio, "Context", lambda uri: context)

    backend = IIOIDSBackend(0, "ip:test")

    assert backend.get_hv_adc_voltage() == 0.0
