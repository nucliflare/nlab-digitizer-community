from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from nlab.hardware.digitizer.mca_parameters import DEFAULT_PARAMETERS, PileupLimits
from nlab.hardware.digitizer.scope import TriggerMode
from nlab.utils.settings_io import (
    FORMAT_VERSION,
    apply_channel_hardware,
    apply_mca_hardware,
    apply_psu_hardware,
    channel_application_entry,
    channel_entry,
    collect_channel_hardware,
    read_configuration,
    validate_configuration_version,
    write_configuration,
)


def test_configuration_round_trip_keeps_channels_and_application_separate(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.yaml"
    document = {
        "format_version": FORMAT_VERSION,
        "connection": {"ip": "192.0.2.5", "port": 30431},
        "hardware": {"channels": {"0": {"scope": {"trigger_level": -12}}}},
        "application": {
            "channels": {"0": {"scope": {"refresh_rate_hz": 20}}},
            "main_window": {"show_roi": True},
        },
    }

    write_configuration(path, document)
    loaded = read_configuration(path)

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == document
    assert channel_entry(loaded, 0) == {"scope": {"trigger_level": -12}}
    assert channel_application_entry(loaded, 0) == {"scope": {"refresh_rate_hz": 20}}
    assert channel_entry(loaded, 1) is None


@pytest.mark.parametrize("version", [3, 4, 5])
def test_numeric_yaml_channel_keys_are_normalized(tmp_path, version):
    from nlab.utils.settings_io import channel_application_entry, channel_entry

    path = tmp_path / "channels.yaml"
    doc = {"format_version": version, "hardware": {"channels": {0: {"scope": {}}}},
           "application": {"channels": {0: {"psd": {}}}}}
    path.write_text(yaml.safe_dump(doc))
    loaded = read_configuration(path)
    assert channel_entry(loaded, 0) == {"scope": {}}
    assert channel_application_entry(loaded, 0) == {"psd": {}}
    doc["hardware"]["channels"]["0"] = {}
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="duplicate"):
        read_configuration(path)


def test_read_configuration_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("- not\n- a\n- mapping\n", encoding="utf-8")

    try:
        read_configuration(path)
    except ValueError as exc:
        assert "top level" in str(exc)
    else:
        raise AssertionError("non-mapping YAML was accepted")


def test_full_configuration_rejects_incompatible_format_version() -> None:
    try:
        validate_configuration_version({"format_version": 2, "hardware": {}})
    except ValueError as exc:
        assert f"expected {FORMAT_VERSION}" in str(exc)
    else:
        raise AssertionError("incompatible settings format was accepted")


@pytest.mark.parametrize(
    "connection",
    [
        {"ip": "192.0.2.5", "port": 30431},
        {"backend": "iio", "ip": "192.0.2.5", "port": 30431},
    ],
)
def test_configuration_accepts_current_and_legacy_iio_connection_settings(
    connection: dict[str, object],
) -> None:
    validate_configuration_version({"connection": connection})


def test_configuration_rejects_removed_grpc_transport() -> None:
    with pytest.raises(ValueError, match="grpc-final"):
        validate_configuration_version({"connection": {"backend": "grpc"}})


def test_version_3_dma_choices_migrate_to_application_settings(tmp_path: Path) -> None:
    path = tmp_path / "version-3.yaml"
    path.write_text(
        """\
format_version: 3
hardware:
  channels:
    '0':
      scope:
        trigger_level: 12
        dma_enabled: true
      mca:
        acquisition:
          energy_bin: 2
          dma_enabled: false
application:
  channels:
    '0':
      scope:
        refresh_rate_hz: 20
""",
        encoding="utf-8",
    )

    loaded = read_configuration(path)

    assert loaded["format_version"] == FORMAT_VERSION
    assert loaded["hardware"]["channels"]["0"]["scope"] == {"trigger_level": 12}
    assert loaded["hardware"]["channels"]["0"]["mca"]["acquisition"] == {
        "energy_bin": 2
    }
    assert loaded["application"]["channels"]["0"]["scope"] == {
        "refresh_rate_hz": 20,
        "dma_enabled": True,
    }
    assert loaded["application"]["channels"]["0"]["mca"] == {
        "dma_enabled": False
    }


def test_scope_settings_reject_time_not_aligned_to_hardware_step() -> None:
    scope = Mock()

    with pytest.raises(ValueError, match="8 ns hardware step"):
        apply_channel_hardware(
            scope,
            None,
            None,
            {"scope": {"frame_gap_ns": 10}},
        )

    scope.set_frame_period_cycles.assert_not_called()


def test_nanosecond_settings_survive_yaml_save_and_load(tmp_path: Path) -> None:
    source_scope = Mock()
    source_scope.acquisition_profile.return_value = {}
    source_scope.get_trigger_level.return_value = -12
    source_scope.get_pretrigger_samples.return_value = 24
    source_scope.get_frame_samples.return_value = 1024
    source_scope.get_frame_period_cycles.return_value = 1234
    source_scope.get_trigger_mode.return_value = TriggerMode.RISING_EDGE
    source_scope.get_dac_value.return_value = 7

    source_mca = Mock()
    native = DEFAULT_PARAMETERS | {"pretrigger_samples": 32, "frame_samples": 4096,
        "crrc2_cdelay": 4, "trapezoid_beta_raw": 0xffffffff}
    source_mca.parameter_snapshot.return_value = native
    source_mca.dc_blocker_supported.return_value = False
    source_mca.filters = SimpleNamespace(
        lp=Mock(),
        crrc2=Mock(),
        cfd=Mock(),
        trapezoid=Mock(),
        charge_comparison=Mock(),
        psd_zc=Mock(),
    )
    source_mca.get_pulse_polarity.return_value = 1
    source_mca.get_trigger_level.return_value = 100
    source_mca.get_baseline_window.return_value = 64
    source_mca.get_pretrigger_samples.return_value = 32
    source_mca.get_frame_samples.return_value = 4096
    source_mca.get_trg_source.return_value = 0
    source_mca.get_ext_trig_enable.return_value = True
    source_mca.get_edge_det_coeff.return_value = 3
    source_mca.get_energy_bin.return_value = 2
    source_mca.get_pileup_window.return_value = 10
    source_mca.get_time_limit.return_value = 60
    source_mca.get_mem1_sig_select.return_value = 6
    source_mca.get_mem2_sig_select.return_value = 8
    source_mca.filters.crrc2.get_Cdelay.return_value = 128
    source_mca.filters.crrc2.supports_reciprocal_raw.return_value = True
    source_mca.filters.crrc2.get_reciprocal_raw.return_value = 4096
    source_mca.filters.crrc2.get_Fdelay.return_value = 16
    source_mca.filters.crrc2.get_pzc_coeff.return_value = 9
    source_mca.filters.cfd.get_enable.return_value = True
    source_mca.filters.cfd.get_factor.return_value = 0.5
    source_mca.filters.cfd.get_delay.return_value = 8
    source_mca.filters.cfd.get_time_window_low.return_value = 16
    source_mca.filters.cfd.get_time_window_high.return_value = 64
    source_mca.filters.trapezoid.get_enable.return_value = True
    source_mca.filters.trapezoid.get_R.return_value = 64
    source_mca.filters.trapezoid.get_M.return_value = 128
    source_mca.filters.trapezoid.get_T.return_value = 96
    source_mca.filters.trapezoid.get_E.return_value = 256
    source_mca.filters.trapezoid.get_FT.return_value = 2
    source_mca.filters.charge_comparison.get_enable.return_value = True
    source_mca.filters.charge_comparison.get_time.return_value = 80
    source_mca.filters.psd_zc.get_enable.return_value = True
    source_mca.filters.psd_zc.get_mode.return_value = 1
    source_mca.filters.psd_zc.get_time_window_low.return_value = 24
    source_mca.filters.psd_zc.get_time_window_high.return_value = 160

    channel = collect_channel_hardware(source_scope, source_mca, None)
    document = {
        "format_version": FORMAT_VERSION,
        "hardware": {"channels": {"0": channel}},
    }
    path = tmp_path / "settings.yaml"
    write_configuration(path, document)
    loaded = read_configuration(path)
    validate_configuration_version(loaded)
    loaded_channel = channel_entry(loaded, 0)
    assert loaded_channel is not None

    saved_scope = loaded_channel["scope"]
    assert saved_scope["pretrigger_ns"] == 48
    assert saved_scope["frame_ns"] == 2048
    assert saved_scope["frame_gap_ns"] == 9872

    saved_mca = loaded_channel["mca"]
    assert saved_mca["parameter_abi_version"] == 2
    assert saved_mca["parameter_units"] == "adc_samples"
    assert saved_mca["parameters"] == native
    assert saved_mca["optional_parameters"] == {"crrc2_1cdelay_raw": 4096}

    target_scope = Mock()
    target_mca = Mock()
    target_mca.pileup_limits.return_value = PileupLimits()
    target_mca.filters = SimpleNamespace(
        lp=Mock(),
        crrc2=Mock(),
        cfd=Mock(),
        trapezoid=Mock(),
        charge_comparison=Mock(),
        psd_zc=Mock(),
    )
    target_mca.reconfigure_while_running.side_effect = lambda write: write()
    apply_channel_hardware(target_scope, target_mca, None, loaded_channel)

    target_scope.set_pretrigger_samples.assert_called_once_with(24)
    target_scope.set_frame_samples.assert_called_once_with(1024)
    target_scope.set_frame_period_cycles.assert_called_once_with(1234)
    target_mca.configure_parameters.assert_called_once_with(native)
    target_mca.filters.crrc2.set_reciprocal_raw.assert_called_once_with(4096)

def test_apply_channel_hardware_includes_write_only_and_previously_missing_values() -> None:
    scope = Mock()
    mca = Mock()
    mca.pileup_limits.return_value = PileupLimits()
    mca.filters = SimpleNamespace(
        lp=Mock(),
        crrc2=Mock(),
        cfd=Mock(),
        trapezoid=Mock(),
        charge_comparison=Mock(),
        psd_zc=Mock(),
    )
    mca.reconfigure_while_running.side_effect = lambda write: write()
    hv = Mock()
    hv.sipm_available.return_value = True
    settings = {
        "scope": {
            "trigger_level": -42,
            "pretrigger_ns": 48,
            "frame_ns": 2048,
            "frame_gap_ns": 9872,
            "edge_mode": 1,
            "dac_value": 7,
            "dma_enabled": True,
        },
        "mca": {
            "parameter_abi_version": 2,
            "parameter_units": "adc_samples",
            "parameters": DEFAULT_PARAMETERS | {"external_trigger_enable": 1},
            "low_pass": {"preset": 2},
        },
        "psu": {
            "hv_voltage": 500.0,
            "hv_compens_tref": 21.5,
            "sipm_enable": 1,
            "sipm_compens_mode": 2,
        },
    }

    apply_channel_hardware(scope, mca, hv, settings)

    scope.set_trigger_level.assert_called_once_with(-42)
    scope.set_pretrigger_samples.assert_called_once_with(24)
    scope.set_frame_samples.assert_called_once_with(1024)
    scope.set_frame_period_cycles.assert_called_once_with(1234)
    scope.set_trigger_mode.assert_called_once_with(TriggerMode(1))
    scope.set_dma_enable.assert_not_called()
    mca.reconfigure_while_running.assert_called_once()
    mca.configure_parameters.assert_called_once_with(
        DEFAULT_PARAMETERS | {"external_trigger_enable": 1}
    )
    mca.set_dma_enable.assert_not_called()
    mca.filters.lp.set_preset.assert_called_once_with(1)
    hv.set_hv_voltage.assert_called_once_with(500.0)
    hv.set_hv_compens_tref.assert_called_once_with(21.5)
    hv.set_sipm_enable.assert_called_once_with(1)
    hv.set_sipm_compens_mode.assert_called_once_with(2)


@pytest.mark.parametrize("mode", [2, 3])
def test_removed_hv_compensation_modes_are_rejected_before_any_hardware_write(
    mode: int,
) -> None:
    scope = Mock()
    hv = Mock()
    settings = {
        "scope": {"trigger_level": -42},
        "psu": {"hv_voltage": 500.0, "hv_compens_mode": mode},
    }

    with pytest.raises(ValueError, match=f"HV compensation mode {mode} is no longer supported"):
        apply_channel_hardware(scope, None, hv, settings)

    scope.set_trigger_level.assert_not_called()
    hv.set_hv_voltage.assert_not_called()
    hv.set_hv_compens_mode.assert_not_called()


def test_probe_compensation_is_rejected_before_writes_on_a_board_without_the_probe() -> None:
    scope = Mock()
    hv = Mock()
    hv.probe_temperature_available.return_value = False
    settings = {
        "scope": {"trigger_level": -42},
        "psu": {"hv_voltage": 500.0, "hv_compens_mode": 1},
    }

    with pytest.raises(ValueError, match="needs this channel's probe TMP117"):
        apply_channel_hardware(scope, None, hv, settings)

    scope.set_trigger_level.assert_not_called()
    hv.set_hv_voltage.assert_not_called()


def test_psu_settings_apply_the_compensation_law_before_the_setpoint() -> None:
    calls: list[str] = []
    hv = Mock()
    hv.sipm_available.return_value = False
    for name in ("set_hv_voltage", "set_hv_compens_ct", "set_hv_compens_tref",
                 "set_hv_compens_mode", "set_temp_digital_enable"):
        getattr(hv, name).side_effect = lambda *_args, name=name: calls.append(name)

    apply_psu_hardware(hv, {"psu": {
        "hv_voltage": 700.0, "hv_compens_ct": 0.05, "hv_compens_tref": 22.0,
        "hv_compens_mode": 1, "temp_digital_enable": 0,
    }})

    assert calls[-1] == "set_hv_voltage"
    # Loading settings never switches the HV output on.
    hv.set_hv_output_enabled.assert_not_called()


@pytest.mark.parametrize(
    "low_pass", [None, {}, {"preset": 0}, {"preset": 1}, {"preset": 2}, {"preset": "old"}]
)
def test_mca_settings_keep_fixed_low_pass_inside_reconfiguration(
    low_pass: dict[str, object] | None,
) -> None:
    mca = Mock()
    mca.pileup_limits.return_value = PileupLimits()
    events: list[object] = []

    def reconfigure(write) -> None:
        events.append("stop")
        write()
        events.append("restart")

    mca.reconfigure_while_running.side_effect = reconfigure
    mca.filters.lp.set_preset.side_effect = lambda value: events.append(("low_pass", value))
    settings = {"mca": {"parameter_abi_version": 2, "parameter_units": "adc_samples",
                        "parameters": dict(DEFAULT_PARAMETERS), "low_pass": low_pass}}

    apply_mca_hardware(mca, settings)

    assert events == ["stop", ("low_pass", 1), "restart"]
    mca.filters.lp.set_preset.assert_called_once_with(1)
    mca.reconfigure_while_running.assert_called_once()
