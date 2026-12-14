"""Exercise the examples' failure paths without opening a hardware connection."""

import sys
from unittest.mock import Mock

import pytest

from examples import current_monitor_dma_diagnostic as current
from examples import iir_average_dual_channel as average
from examples import mca_listmode_dma_diagnostic as listmode
from examples import verify_iio_update as verify
from nlab.hardware.digitizer.current_monitor import ScopeCurrentAccumulator, ScopeCurrentRuntime
from nlab.hardware.digitizer.dma import ScopeDmaGeometry


def test_scope_diagnostic_uses_complete_intervals_and_suppresses_off_grid_rate():
    geometry = ScopeDmaGeometry.legacy(8)
    accumulator = ScopeCurrentAccumulator()
    accumulator.start_session(geometry, ScopeCurrentRuntime(0, 125, 8, 10))
    for tick in (1, 21, 31):
        accumulator.append_frame(tick.to_bytes(8, "little") + bytes(8), geometry, tick * 8)
    nominal, measured = current._grid_rates(accumulator.snapshot())
    assert nominal == 200
    assert measured == pytest.approx(400 / 3)
    accumulator.append_frame((42).to_bytes(8, "little") + bytes(8), geometry, 336)
    assert current._grid_rates(accumulator.snapshot()) == (200, None)


def test_listmode_diagnostic_stops_only_its_own_session(monkeypatch):
    device = Mock()
    monkeypatch.setattr(listmode.Digitizer, "from_iio", Mock(return_value=device))
    device.mca.get_global_enable.return_value = True
    with pytest.raises(RuntimeError, match="already active"):
        listmode.run("ip:fake", 0, 10)
    device.mca.stop.assert_not_called()
    device.mca_dma.stream_events.assert_not_called()
    device.close.assert_called_once_with()

    device.mca.get_global_enable.return_value = False
    device.mca.get_measurement_in_progress.return_value = False
    device.mca.dma_active.return_value = False
    device.mca_dma.stream_events.side_effect = OSError("refill")
    with pytest.raises(OSError, match="refill"):
        listmode.run("ip:fake", 0, 10)
    device.mca.stop.assert_called_once_with()
    assert device.close.call_count == 2


def test_second_channel_open_failure_closes_first(monkeypatch):
    device = Mock()
    monkeypatch.setattr(sys, "argv", ["example"])
    monkeypatch.setattr(average.Digitizer, "from_iio", Mock(side_effect=[device, OSError()]))
    with pytest.raises(OSError):
        average.main()
    device.close.assert_called_once_with()


def test_verification_closes_device_when_identity_read_fails(monkeypatch, tmp_path):
    device = Mock()
    device.mca.parameter_contract.side_effect = OSError()
    monkeypatch.setattr(verify, "IIODigitizerBackend", Mock())
    monkeypatch.setattr(verify, "Digitizer", Mock(return_value=device))
    with pytest.raises(OSError):
        verify.verify_channel("ip:fake", 0, tmp_path, False)
    device.close.assert_called_once_with()
