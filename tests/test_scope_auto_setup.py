from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from nlab.analysis.pulse_guidance import PulseProfile, mca_guidance, pulse_profile
from nlab.controllers import scope_controller as scope_controller_module
from nlab.controllers.mca_controller import MCAController
from nlab.controllers.scope_controller import DisplayMode, ScopeController
from nlab.hardware.digitizer.scope import TriggerMode
from nlab.workers.scope_auto_setup_worker import (
    ScopeAutoSetupProcedure,
    _estimate_signal,
)
from tests._controller_harness import recording_digitizer, scope_model


class _FakePulseScope:
    def __init__(
        self,
        polarity: int = -1,
        amplitude: int = 12_000,
        *,
        pulse_calls: set[int] | None = None,
        pulse_width: int | None = None,
    ) -> None:
        self.enabled = False
        self.dma_enabled = False
        self.dac_value = 386
        self.trigger_level = 10_000
        self.trigger_mode = TriggerMode.FALLING_EDGE
        self.frame_samples = 1024
        self.pretrigger_samples = 32
        self.polarity = polarity
        self.amplitude = amplitude
        self.pulse_calls = pulse_calls
        self.pulse_width = pulse_width
        self.acquire_count = 0

    def close(self) -> None:
        self.stop()

    def get_enable(self) -> bool:
        return self.enabled

    def dma_active(self) -> bool:
        return self.dma_enabled

    def get_dac_value(self) -> int:
        return self.dac_value

    def get_trigger_level(self) -> int:
        return self.trigger_level

    def get_trigger_mode(self) -> TriggerMode:
        return self.trigger_mode

    def get_frame_samples(self) -> int:
        return self.frame_samples

    def get_pretrigger_samples(self) -> int:
        return self.pretrigger_samples

    def start(self) -> None:
        self.enabled = True

    def stop(self) -> None:
        self.enabled = False

    def set_dac_value(self, value: int) -> None:
        self.dac_value = value

    def set_trigger_level(self, value: int) -> None:
        self.trigger_level = value

    def set_trigger_mode(self, mode: TriggerMode) -> None:
        self.trigger_mode = mode

    def set_frame_samples(self, value: int) -> None:
        self.frame_samples = value

    def set_pretrigger_samples(self, value: int) -> None:
        self.pretrigger_samples = value

    def acquire_frame(self) -> np.ndarray:
        sample_count = self.frame_samples // 4
        baseline = (self.dac_value - 512) * 64
        noise_pattern = np.roll(
            np.array([-12, -5, 0, 7, 11], dtype=np.int32),
            self.acquire_count % 5,
        )
        noise = np.resize(noise_pattern, sample_count)
        frame = np.full(sample_count, baseline, dtype=np.int32) + noise
        if self.pulse_calls is None or self.acquire_count in self.pulse_calls:
            start = sample_count // 3
            width = self.pulse_width or max(12, sample_count // 10)
            frame[start : start + width] += self.polarity * self.amplitude
        self.acquire_count += 1
        result: np.ndarray = np.clip(frame, -32768, 32767).astype(np.int16)
        return result


@pytest.mark.parametrize(
    ("polarity", "expected_mode"),
    [
        (-1, TriggerMode.FALLING_EDGE),
        (1, TriggerMode.RISING_EDGE),
    ],
)
def test_auto_setup_centers_pulse_and_selects_edge(
    polarity: int, expected_mode: TriggerMode
) -> None:
    scope = _FakePulseScope(polarity)

    result = ScopeAutoSetupProcedure(scope, sleep=lambda _seconds: None).run()  # type: ignore[arg-type]

    assert result.trigger_mode == expected_mode
    assert result.dac_slope == pytest.approx(64.0, abs=1.0)
    assert scope.trigger_mode == expected_mode
    assert scope.dac_value == result.dac_value
    expected_baseline = 29_490 * -polarity
    assert abs(result.baseline - expected_baseline) < 100
    if polarity < 0:
        assert result.baseline - result.pulse_amplitude < result.trigger_level < result.baseline
    else:
        assert result.baseline < result.trigger_level < result.baseline + result.pulse_amplitude
    assert result.verified
    assert not scope.enabled
    assert scope.frame_samples == 1024
    assert scope.pretrigger_samples == 32


def test_drag_keeps_measured_sensitivity_when_auto_setup_finds_no_pulse(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A quiet input still provides a valid baseline response (+64 ADC/step).
    isolated = _FakePulseScope(amplitude=0)
    scope = scope_model()
    scope.get_viewer_frame_samples_limit.return_value = None
    scope.create_isolated_client.return_value = isolated
    controller = ScopeController(scope)
    qtbot.addWidget(controller)
    monkeypatch.setattr(ScopeAutoSetupProcedure, "_sleep_checked", lambda self, delay: None)
    controller._on_auto_setup()
    qtbot.waitUntil(lambda: controller._auto_setup_thread is None)
    assert "no clear unipolar pulse" in controller.status.text()
    assert isolated.dac_value == 386

    controller._set_display_mode(DisplayMode.RAW)
    controller._on_frame_received([np.arange(4) * 8, np.zeros(4, dtype=np.int16)])
    scope.set_dac_value.reset_mock()
    curve = controller._raw_curve
    curve.drag_started.emit()
    curve.drag_moved.emit(0.0, 128.0)
    assert "approximate" not in controller.status.text()
    curve.drag_finished.emit(False)
    scope.set_dac_value.assert_called_once_with(514)


def test_auto_setup_sends_read_only_advice_to_matching_mca(qtbot, monkeypatch):
    scope = scope_model()
    scope.get_viewer_frame_samples_limit.return_value = None
    scope.create_isolated_client.return_value = _FakePulseScope(amplitude=16_000)
    view = ScopeController(scope)
    device, backend, _ = recording_digitizer()
    mca = MCAController(device.mca)
    qtbot.addWidget(view)
    qtbot.addWidget(mca)
    view.auto_setup_profile.connect(mca.set_auto_setup_profile)
    mca.ui.cbCfdEnable.setChecked(True)
    backend.writes.clear()
    monkeypatch.setattr(ScopeAutoSetupProcedure, "_sleep_checked", lambda self, delay: None)
    view._on_auto_setup()
    qtbot.waitUntil(lambda: view._auto_setup_thread is None)
    assert "negative" in view.auto_setup_label.text()
    assert "unresolved at 8 ns/point" in view.auto_setup_label.text()
    assert "24 vs 32 ns" in mca.guidance_label.text()
    assert mca.ui.spinCfdTwLow.value() == 24
    assert not backend.writes
    view.ui.spinDacValue.setValue(510)
    assert mca.guidance_label.isHidden() and view.auto_setup_label.isHidden()


@pytest.mark.parametrize("polarity", [-1, 1])
def test_auto_setup_estimates_tail_and_recommends_pzc_only_for_shaped_triggers(polarity):
    tail = 16_000 * np.exp(-np.arange(80) * 8 / 49)
    frame = (polarity * np.r_[np.zeros(12), 8000, tail]).round().astype(np.int16)
    profile = pulse_profile(
        [frame] * 4, baseline=0, noise_sigma=12, polarity=polarity, verified=True,
    )
    assert profile.rise_ns == pytest.approx(12.8)
    assert profile.decay_ns == pytest.approx(49, abs=0.1)
    params = dict(
        positive=polarity > 0, f_delay_ns=40, pzc=32761, cfd_enabled=True,
        pretrigger_ns=64, low_ns=64, high_ns=96, frame_ns=248,
    )
    plain = mca_guidance(profile, trigger_source=0, **params)
    assert "64 vs 72 ns" in plain and "PZC" not in plain
    for source in (1, 2):
        shaped = mca_guidance(profile, trigger_source=source, **params)
        assert f"≈ {round(32768 * np.exp(-40 / profile.decay_ns))}" in shaped
    params["high_ns"] = 64
    assert "72 ns" not in mca_guidance(profile, trigger_source=0, **params)
    params["high_ns"] = 248
    assert "Check CFD timing" in mca_guidance(profile, trigger_source=0, **params)


def test_auto_setup_withholds_unsafe_or_unsubstantiated_suggestions():
    params = dict(
        positive=False, trigger_source=2, f_delay_ns=40, pzc=32761,
        cfd_enabled=True, pretrigger_ns=40, low_ns=40, high_ns=88, frame_ns=248,
    )
    assert "40 vs 48 ns" in mca_guidance(PulseProfile(-1, 18000, 24, 10), **params)
    assert "Small pulses" in mca_guidance(PulseProfile(-1, 2000, 24, 10), **params)
    assert "48 ns" not in mca_guidance(PulseProfile(-1, 18000, 24, 50), **params)
    assert "polarity" in mca_guidance(PulseProfile(1, 18000, 24, 10), **params)
    for verified, minimum in ((True, -32768), (False, -16000), (True, -80)):
        frame = np.array([0, 0, 0, minimum, minimum, 0])
        profile = pulse_profile(
            [frame] * 3, baseline=0, noise_sigma=24, verified=verified, polarity=-1,
        )
        assert profile.caution
        assert mca_guidance(profile, **params) == profile.caution


def test_auto_setup_restores_settings_when_no_signal_is_found() -> None:
    scope = _FakePulseScope(amplitude=0)
    original = (
        scope.dac_value,
        scope.trigger_level,
        scope.trigger_mode,
        scope.frame_samples,
        scope.pretrigger_samples,
    )

    with pytest.raises(RuntimeError, match="no clear unipolar pulse"):
        ScopeAutoSetupProcedure(scope, sleep=lambda _seconds: None).run()  # type: ignore[arg-type]

    assert (
        scope.dac_value,
        scope.trigger_level,
        scope.trigger_mode,
        scope.frame_samples,
        scope.pretrigger_samples,
    ) == original
    assert not scope.enabled


@pytest.mark.parametrize(
    ("pulse_call", "polarity", "expected_mode", "expected_baseline"),
    [
        (1, -1, TriggerMode.FALLING_EDGE, 29_490),
        (10, -1, TriggerMode.FALLING_EDGE, 29_490),
        (23, -1, TriggerMode.FALLING_EDGE, 29_490),
        (25, 1, TriggerMode.RISING_EDGE, -29_490),
    ],
)
def test_auto_setup_accepts_one_narrow_stochastic_pulse(
    pulse_call: int,
    polarity: int,
    expected_mode: TriggerMode,
    expected_baseline: int,
) -> None:
    scope = _FakePulseScope(
        polarity=polarity,
        amplitude=6_000,
        pulse_calls={pulse_call},
        pulse_width=4,
    )

    result = ScopeAutoSetupProcedure(scope, sleep=lambda _seconds: None).run()  # type: ignore[arg-type]

    assert result.trigger_mode == expected_mode
    assert result.pulse_amplitude == pytest.approx(6_000, abs=50)
    assert result.baseline == pytest.approx(expected_baseline, abs=100)
    assert not result.verified
    assert not scope.enabled
    assert scope.frame_samples == 1024
    assert scope.pretrigger_samples == 32


def test_signal_estimator_rejects_one_sample_glitch() -> None:
    frame = np.zeros(1024, dtype=np.int16)
    frame[300] = -6_000

    with pytest.raises(RuntimeError, match="no clear unipolar pulse"):
        _estimate_signal([frame])


class _ThreadProbe:
    def __init__(self, events: list[str], *, exits: bool) -> None:
        self._events = events
        self._exits = exits

    def wait(self, timeout_ms: int) -> bool:
        self._events.append(f"wait:{timeout_ms}")
        return self._exits

    def deleteLater(self) -> None:  # noqa: N802 - mirrors the Qt API
        self._events.append("delete")


class _StatusProbe:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:  # noqa: N802 - mirrors the Qt API
        self.text = text


def _auto_setup_finish_controller(
    thread: _ThreadProbe,
    events: list[str],
) -> SimpleNamespace:
    status = _StatusProbe()
    return SimpleNamespace(
        _auto_setup_thread=thread,
        _auto_setup_worker=object(),
        _auto_setup_result=None,
        _auto_setup_error="test failure",
        _channel=1,
        status=status,
        _set_auto_setup_busy=lambda busy: events.append(f"busy:{busy}"),
        reload_hardware_state=lambda: events.append("reload"),
        _on_auto_setup_finished=lambda: None,
    )


def test_auto_setup_finish_waits_for_thread_before_releasing_wrappers() -> None:
    events: list[str] = []
    thread = _ThreadProbe(events, exits=True)
    controller = _auto_setup_finish_controller(thread, events)

    ScopeController._on_auto_setup_finished(controller)  # type: ignore[arg-type]

    assert events == ["wait:2000", "busy:False", "reload", "delete"]
    assert controller._auto_setup_thread is None
    assert controller._auto_setup_worker is None
    assert controller.status.text == "Auto Setup failed: test failure"


def test_auto_setup_finish_retries_without_releasing_live_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    thread = _ThreadProbe(events, exits=False)
    controller = _auto_setup_finish_controller(thread, events)
    retries: list[tuple[int, object]] = []
    monkeypatch.setattr(
        scope_controller_module,
        "QTimer",
        SimpleNamespace(singleShot=lambda delay, callback: retries.append((delay, callback))),
    )

    ScopeController._on_auto_setup_finished(controller)  # type: ignore[arg-type]

    assert events == ["wait:2000"]
    assert controller._auto_setup_thread is thread
    assert controller._auto_setup_worker is not None
    assert retries == [(100, controller._on_auto_setup_finished)]
