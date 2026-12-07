from __future__ import annotations

from unittest.mock import Mock, call

import pytest

from nlab.hardware.digitizer.mca import MCA_PARAMETER_SPECS, MCAParam
from nlab.workers.temperature_correction_worker import (
    LEGACY_DEFAULT_COEFFICIENT,
    T_MAX,
    TemperatureCorrectionReadback,
    TemperatureCorrectionWorker,
    migrate_legacy_coefficient,
)


def test_temperature_cycle_applies_values_relative_to_t_max() -> None:
    hv = Mock()
    hv.get_ads_temp_for_correction.return_value = 69.0
    mcas = [Mock(), Mock()]
    worker = TemperatureCorrectionWorker(
        hv,
        mcas,
        coefficient=-0.00016,
        offset=7,
    )
    readbacks: list[TemperatureCorrectionReadback] = []
    worker.readback.connect(readbacks.append)

    worker._tick()

    assert T_MAX == 67.0
    for mca in mcas:
        mca.set_temperature_correction.assert_called_once_with(-0.00032, 14)
    assert readbacks == [TemperatureCorrectionReadback(69.0, -0.00032, 14)]


def test_default_coefficient_compensates_the_measured_gain_drift() -> None:
    # nlab issue #6: relative gain 1 - 2k(code - T_MAX); measured drift
    # -293..-354 ppm per ADS5407 code on both channels, so k = drift / 2.
    default = float(MCA_PARAMETER_SPECS[MCAParam.TEMP_COEFF].default)
    assert default == -0.00016
    assert -354e-6 <= 2 * default <= -293e-6
    # The superseded default doubled to +535 ppm per code of correction.
    assert -2 * LEGACY_DEFAULT_COEFFICIENT == pytest.approx(534.7e-6)


@pytest.mark.parametrize("saved", [-0.00026735, -0.000267350, -0.0002673504])
def test_superseded_default_coefficient_is_migrated(saved: float) -> None:
    assert migrate_legacy_coefficient(saved) == -0.00016


@pytest.mark.parametrize("saved", [-0.000267349, -0.000267351, -0.00026, -1.84e-4, 0.0, -0.00016])
def test_user_chosen_coefficients_are_kept(saved: float) -> None:
    assert migrate_legacy_coefficient(saved) == saved


def test_parameter_change_recalculates_immediately() -> None:
    hv = Mock()
    hv.get_ads_temp_for_correction.return_value = 65.0
    mca = Mock()
    worker = TemperatureCorrectionWorker(hv, [mca], coefficient=1.0, offset=1)

    worker._set_parameters(0.25, 3)

    assert mca.set_temperature_correction.call_args_list == [call(-0.5, -6)]


def test_cycle_error_is_reported_without_readback() -> None:
    hv = Mock()
    hv.get_ads_temp_for_correction.side_effect = OSError("sensor unavailable")
    worker = TemperatureCorrectionWorker(hv, [Mock()], coefficient=1.0, offset=1)
    errors: list[str] = []
    readbacks: list[TemperatureCorrectionReadback] = []
    worker.error.connect(errors.append)
    worker.readback.connect(readbacks.append)

    worker._tick()

    assert errors == ["sensor unavailable"]
    assert readbacks == []


def test_connection_reset_reports_once_and_stops_correction() -> None:
    hv = Mock()
    hv.get_ads_temp_for_correction.side_effect = OSError(10054, "connection reset")
    worker = TemperatureCorrectionWorker(hv, [Mock()], coefficient=1.0, offset=1)
    errors: list[str] = []
    finished = Mock()
    worker.error.connect(errors.append)
    worker.finished.connect(finished)

    worker._tick()
    worker._tick()

    assert errors == ["[Errno 10054] connection reset"]
    finished.assert_called_once_with()
    hv.get_ads_temp_for_correction.assert_called_once_with()
