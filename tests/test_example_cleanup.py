"""Exercise the examples' failure paths without opening a hardware connection."""

import sys
from unittest.mock import Mock

import pytest

from examples import iir_average_dual_channel as average
from examples import verify_iio_update as verify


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
