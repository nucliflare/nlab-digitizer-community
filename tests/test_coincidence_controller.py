"""Offscreen lifecycle checks; these tests do not contact IIO hardware."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import uproot
import yaml
from PySide6.QtCore import QLocale, QObject, Qt, Signal
from PySide6.QtWidgets import QApplication, QCheckBox, QGroupBox, QSpinBox, QWidget

from nlab.analysis.coincidence import CoincidenceAnalyzer, CoincidencePeakFit, CoincidenceSettings
from nlab.controllers import coincidence_controller as coincidence_module
from nlab.controllers.coincidence_controller import CoincidenceController
from nlab.controllers.mca_controller import MCAController
from nlab.hardware.digitizer.dma import IIOMcaDmaStreamer
from nlab.hardware.digitizer.iio_listmode import (
    IIO_LM_EVENT_DTYPE,
    TIME_Q_PER_NS,
    VDPP_ZC_CALC_SCHEMA,
)
from nlab.hardware.digitizer.mca_capture import McaDmaOutputMode
from nlab.session.recorder import SessionRecorder
from nlab.session.replay import SessionReplay
from nlab.ui.ui_mca_view import Ui_MCAView
from nlab.ui.ui_scope_view import Ui_ScopeView
from nlab.utils import recording_paths
from nlab.views import theme
from nlab.views.plot_viewbox import ModifierZoomViewBox


class _Sync:
    def __init__(self) -> None:
        self.enabled = False
        self.level = 0
        self.source = 0
        self.history: list[tuple[str, int | bool]] = []

    def set_enable(self, value: bool) -> None:
        self.enabled = value
        self.history.append(("enable", value))

    def get_enable(self) -> bool:
        return self.enabled

    def set_sw_trig(self, value: int) -> None:
        self.level = value
        self.history.append(("software", value))

    def get_sw_trig(self) -> int:
        return self.level

    def set_trig_src(self, value: int) -> None:
        self.source = value
        self.history.append(("source", value))

    def get_trig_src(self) -> int:
        return self.source


class _Mca:
    def __init__(self, sync: _Sync) -> None:
        self.sync = sync
        self.ext = False
        self.armed = False
        self.stop = Mock()
        self.cfd_enabled = False
        self.filters = SimpleNamespace(cfd=SimpleNamespace(get_enable=lambda: self.cfd_enabled))

    def set_ext_trig_enable(self, value: bool) -> None:
        self.ext = value

    def get_ext_trig_enable(self) -> bool:
        return self.ext

    def get_global_enable(self) -> bool:
        return self.armed


class _McaView(QObject):
    roi_changed = Signal()
    roi_preview_changed = Signal()
    coincidence_ready = Signal(int)
    coincidence_finished = Signal(int)
    coincidence_error = Signal(int, str)
    coincidence_stop_requested = Signal()

    def __init__(
        self,
        channel: int,
        mca: _Mca,
        *,
        fail_start: bool = False,
        auto_ready: bool = True,
    ) -> None:
        super().__init__()
        self.channel = channel
        self._mca = mca
        self.fail_start = fail_start
        self.auto_ready = auto_ready
        self._coincidence_session = False
        self.coincidence_busy = False
        self.coincidence_energy_bin = 2
        self.roi_bounds: tuple[int, int] | None = (100, 200)
        self.coincidence_run_summary = SimpleNamespace(
            continuity="verified", records=0, diagnostics={}, error=None
        )
        self.ui = SimpleNamespace(
            cbDmaEnable=QCheckBox(),
            cbExtTrigger=QCheckBox(),
            cbCfdEnable=QCheckBox(),
            spinTimeLimit=QSpinBox(),
        )

    def timing_signature(self) -> tuple[float, ...]:
        return (self.ui.cbCfdEnable.isChecked(),)

    def coincidence_roi(self) -> tuple[int, int] | None:
        return self.roi_bounds

    @property
    def coincidence_active(self) -> bool:
        return self._coincidence_session

    def start_coincidence_capture(self, *_args: object) -> None:
        if self.fail_start:
            raise RuntimeError("simulated arm failure")
        self._coincidence_session = True
        self._mca.armed = True
        if self.auto_ready:
            self.coincidence_ready.emit(self.channel)

    def stop_coincidence_capture(self) -> None:
        self._coincidence_session = False
        self._mca.armed = False
        self.coincidence_finished.emit(self.channel)


def _make_controller(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_second: bool = False,
    delay_second: bool = False,
) -> tuple[CoincidenceController, _Sync, tuple[_McaView, _McaView]]:
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        MCAController, "_output_mode", staticmethod(lambda: McaDmaOutputMode.ONLINE)
    )
    sync = _Sync()
    mcas = (_Mca(sync), _Mca(sync))
    views = (
        _McaView(0, mcas[0]),
        _McaView(1, mcas[1], fail_start=fail_second, auto_ready=not delay_second),
    )
    devices = [
        SimpleNamespace(mca=mca, mca_dma=IIOMcaDmaStreamer(Mock(mca_producer_identity=lambda: {
            "qualified_record_schema": "vdpp-zc-calc-q2.14-v1"}), channel=channel))
        for channel, mca in enumerate(mcas)
    ]
    global_view = SimpleNamespace(set_coincidence_locked=Mock())
    controller = CoincidenceController(devices, list(views), global_view)
    return controller, sync, views


def test_both_dma_readers_ready_before_shared_start(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, sync, views = _make_controller(monkeypatch, delay_second=True)
    controller.start()
    assert controller._state == "arming"
    assert sync.level == 0
    views[1].coincidence_ready.emit(1)
    assert controller._state == "running"
    assert sync.history[:5] == [
        ("enable", False),
        ("software", 0),
        ("source", 0),
        ("enable", True),
        ("software", 1),
    ]
    assert all(view._coincidence_session for view in views)
    controller._begin_stop(None)
    controller.finish_shutdown_sync()
    assert controller._state == "idle"
    assert sync.enabled is False
    assert sync.level == 0


def test_dma_error_during_stop_marks_session_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    controller.start()
    controller._begin_stop(None)
    controller._on_channel_error(1, "continuity failed")
    controller.finish_shutdown_sync()
    assert "continuity failed" in controller.status.text()


def test_coincidence_application_settings_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    controller.operator.setCurrentText("XOR")
    controller.use_roi[0].setChecked(False)
    controller.low.setValue(-80)
    controller.high.setValue(96)
    controller.offset.setValue(16)
    controller.timing_mode.setCurrentIndex(controller.timing_mode.findData("coarse"))
    controller.duration.setValue(30)
    controller.delay_plot.set_count_log_y(True)
    controller.energy_plot1.set_count_log_y(True)
    saved = controller.configuration_settings()
    assert saved["histogram_log_y"] == [True, False, True]

    restored, _, _ = _make_controller(monkeypatch)
    restored.apply_configuration_settings(saved)
    assert restored.configuration_settings() == saved


def test_live_cfd_filter_changes_analysis_once_without_rearming(qtbot, monkeypatch):
    controller, sync, views = _make_controller(monkeypatch)
    qtbot.addWidget(controller)
    for view in views:
        view._mca.cfd_enabled = True
        view.ui.cbCfdEnable.setChecked(True)
    controller.timing_mode.setCurrentIndex(controller.timing_mode.findData("cfd"))
    controller.start()
    try:
        assert controller._state == "running"
        history = sync.history.copy()
        readers = controller._buffers
        controller.set_filter_zero_zc_offset(True)
        controller.set_filter_zero_zc_offset(True)
        assert sync.history == history
        assert controller._buffers is readers
        assert controller._run_settings.filter_zero_zc_offset
        assert all(view.coincidence_active for view in views)
    finally:
        controller._begin_stop(None)
        controller.finish_shutdown_sync()

    controller.set_filter_zero_zc_offset(False)
    manifest = controller._finished_manifest
    assert manifest["analysis"]["filter_zero_zc_offset"] is True
    assert [
        epoch["settings"]["filter_zero_zc_offset"] for epoch in manifest["analysis_epochs"]
    ] == [False, True]


@pytest.mark.parametrize("during_stop", [False, True])
def test_y0_refits_live_and_drained_counts_without_restarting(qtbot, monkeypatch, during_stop):
    controller, sync, views = _make_controller(monkeypatch)
    qtbot.addWidget(controller)
    for view in views:
        view._mca.cfd_enabled = True
        view.ui.cbCfdEnable.setChecked(True)
    controller.timing_mode.setCurrentIndex(controller.timing_mode.findData("cfd"))

    # One isolated pair per timestamp, with a Gaussian on four counts/bin.
    bins = np.arange(-15, 16)
    counts = np.rint(4 + 500 * np.exp(-0.5 * bins**2)).astype(int)
    delta_q = np.repeat((bins + 0.5) * TIME_Q_PER_NS / 16, counts)
    ch0 = np.zeros(len(delta_q), dtype=IIO_LM_EVENT_DTYPE)
    ch0["timestamp"] = 100 * np.arange(1, len(ch0) + 1)
    ch0["trapezoid_energy"] = 400
    ch0["marker"] = 2
    ch0["zc_offset"] = 5
    ch0["zc_estimation"] = -TIME_Q_PER_NS
    ch1 = ch0.copy()
    ch1["zc_estimation"] = delta_q - TIME_Q_PER_NS

    controller.start()
    try:
        history = sync.history.copy()
        controller._buffers[0].append(ch0)
        controller._buffers[1].append(ch1)
        qtbot.waitUntil(lambda: controller._timing_fit is not None)
        assert controller._timing_fit.background_per_bin > 3
        live = controller._last_rendered_snapshot
        controller.set_fit_y0(False)
        qtbot.waitUntil(lambda: controller._timing_fit is not None)
        assert controller._timing_fit.background_per_bin == 0
        assert "Y0 fixed at 0" in controller.timing_fit_label.text()
        assert controller._last_rendered_snapshot is live
        assert len(controller._analysis_epochs) == 1
        assert sync.history == history
    finally:
        controller._begin_stop(None)
        if during_stop:
            controller.set_fit_y0(True)
        controller.finish_shutdown_sync()

    controller._render()
    drained = controller._last_rendered_snapshot
    assert drained.pairs == len(ch0)
    if not during_stop:
        controller.set_fit_y0(True)
    qtbot.waitUntil(lambda: controller._timing_fit is not None)
    assert controller._timing_fit.background_per_bin > 3
    assert controller._last_rendered_snapshot is drained
    assert controller._finished_manifest["analysis"]["fit_y0"] is False
    assert controller._finished_manifest["timing_fit"]["background_per_bin"] == 0


def test_replay_uses_recorded_zc_filter_and_shows_per_channel_counts(qtbot, monkeypatch):
    controller, _, _ = _make_controller(monkeypatch)
    qtbot.addWidget(controller)
    events = np.zeros(2, dtype=IIO_LM_EVENT_DTYPE)
    events["timestamp"] = [100, 200]
    events["marker"] = 2
    events["zc_offset"] = [0, 5]
    controller.begin_session_replay(
        CoincidenceSettings(fine_timing=True, filter_zero_zc_offset=True)
    )
    try:
        controller.display_session_replay_events(0, events)
        controller.display_session_replay_events(1, events[1:])
        controller.finish_session_replay()
        assert controller._last_rendered_snapshot.pairs == 1
        assert "ZC offset 0 skipped (CH0/CH1): 1/0" in controller.counts_label.text()
        assert "CH0 100.0%  /  CH1 100.0%" in controller.quality_label.text()
        assert "Paired after cuts (CH0/CH1)  100.0% / 100.0%" in controller.quality_label.text()
    finally:
        controller.end_session_replay()
    assert not controller._filter_zero_zc_offset


def test_low_cfd_coverage_and_unique_participants_in_replay(qtbot, monkeypatch):
    controller, _, _ = _make_controller(monkeypatch)
    qtbot.addWidget(controller)
    events = np.zeros(100, dtype=IIO_LM_EVENT_DTYPE)
    events["timestamp"] = np.arange(100, 200)
    events["marker"][:2] = 2
    controller.begin_session_replay(CoincidenceSettings(fine_timing=True))
    try:
        controller.display_session_replay_events(0, events[:99])
        assert "low CFD" not in controller.quality_label.text()
        controller.display_session_replay_events(0, events[99:])
        controller.display_session_replay_events(1, events[:1])
        controller.finish_session_replay()
        assert controller._last_rendered_snapshot.pairs == 2
        text = controller.quality_label.text()
        assert "CH0 2.0%  /  CH1 100.0%" in text
        assert "CH0 low CFD" in text and "CH1 low CFD" not in text
        assert "100.0% / 100.0%" in text  # CH1 participates once in two pairs.
    finally:
        controller.end_session_replay()
    controller.begin_session_replay(CoincidenceSettings())
    assert controller.quality_label.isHidden()
    controller.end_session_replay()


def test_tick_warning_compares_only_matching_drained_live_runs(qtbot, monkeypatch):
    controller, _, views = _make_controller(monkeypatch)
    qtbot.addWidget(controller)
    for view in views:
        view._mca.cfd_enabled = True
        view.ui.cbCfdEnable.setChecked(True)
    controller.timing_mode.setCurrentIndex(controller.timing_mode.findData("cfd"))
    fit = CoincidencePeakFit(
        center_ns=0.1, sigma_ns=0.2, fwhm_ns=0.471, fwhm_uncertainty_ns=0.01,
        amplitude_per_bin=50.0, background_per_bin=1.0, signal_counts=500.0,
        reduced_chi_square=0.9, fit_low_ns=-4.0, fit_high_ns=4.0,
    )
    monkeypatch.setattr("nlab.workers.coincidence_worker.fit_coincidence_peak", lambda *_: fit)

    def run(center, *, fail=False):
        nonlocal fit
        fit = replace(fit, center_ns=center)
        controller.start()
        controller._begin_stop("test failure" if fail else None)
        controller.finish_shutdown_sync()
        return controller.quality_label.text()

    assert "Check sync" not in run(-20)
    assert "Check sync" not in run(-18)
    assert "moved +8.00 ns" in run(-10)
    controller.offset.setValue(8.0)
    assert "Check sync" not in run(-18)  # calibration changed
    assert "Run failed" in run(-10, fail=True)
    assert "Check sync" not in run(-18)


def test_fine_precision_requires_explicit_mode_and_both_mca_cfd_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, views = _make_controller(monkeypatch)
    assert not controller._settings().fine_timing
    assert controller._settings().bin_width_ns == 8

    views[0].ui.cbCfdEnable.setChecked(True)
    assert not controller._settings().fine_timing
    views[1].ui.cbCfdEnable.setChecked(True)
    assert not controller._settings().fine_timing
    controller.timing_mode.setCurrentIndex(controller.timing_mode.findData("cfd"))
    assert controller._settings().fine_timing
    assert controller._settings().bin_width_ns == 0.0625
    assert "2 ns/sample" in controller.timing_hint.text()
    assert "62.5 ps" in controller.timing_hint.text()
    views[1].ui.cbCfdEnable.setChecked(False)
    with pytest.raises(ValueError, match="Enable CFD on both"):
        controller._settings()


def test_coincidence_buttons_match_scope_and_mca_color_scheme(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)

    # Scope, MCA and Global tag the same roles in their .ui forms; the
    # application stylesheet colours every role-tagged button alike.
    for ui_class in (Ui_ScopeView, Ui_MCAView):
        view = QWidget()
        ui = ui_class()
        ui.setupUi(view)
        assert ui.btnStart.property(theme.BUTTON_ROLE_PROPERTY) == "start"
        assert ui.btnStop.property(theme.BUTTON_ROLE_PROPERTY) == "stop"
        view.deleteLater()
    assert controller.btnStart.property(theme.BUTTON_ROLE_PROPERTY) == "start"
    assert controller.btnStop.property(theme.BUTTON_ROLE_PROPERTY) == "stop"
    assert not controller.btnStart.styleSheet()
    assert not controller.btnStop.styleSheet()
    assert controller.btnStart.isCheckable()
    assert controller.btnStop.isCheckable()


def test_digitizer_selector_is_placed_in_synchronized_acquisition_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    selector_row = QWidget()
    groups = {group.title(): group for group in controller.findChildren(QGroupBox)}
    run_box = groups["Synchronized acquisition"]

    controller.set_digitizer_selector_widget(selector_row)

    assert run_box.layout().indexOf(selector_row) == 0
    assert selector_row.parent() is run_box

    controller.set_digitizer_selector_widget(None)

    assert run_box.layout().indexOf(selector_row) == -1
    assert selector_row.parent() is None


def test_coincidence_explanations_are_compact_tooltips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    groups = {group.title(): group for group in controller.findChildren(QGroupBox)}

    assert controller.random_sidebands.text() == "Random sidebands"
    assert controller.timing_hint.isHidden()
    assert "coarse 8 ns" in controller.timing_box.toolTip()
    assert "hidden MCA ROI" in groups["Energy gates"].toolTip()
    assert "both complete raw streams" in groups["Raw DMA recording"].toolTip()
    assert "32 raw MCA channels" in groups["Coincidence matrix"].toolTip()


def test_sideband_gap_uses_ungrouped_whole_nanoseconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    controller.random_gap.setLocale(QLocale("pl_PL"))
    controller.random_gap.setValue(10_000)

    assert controller.random_gap.decimals() == 0
    assert not controller.random_gap.isGroupSeparatorShown()
    assert controller.random_gap.text() == "10000 ns"


def test_matrix_tab_renders_log_corrected_counts_and_interactive_projections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    snapshot = CoincidenceAnalyzer(CoincidenceSettings()).snapshot()
    snapshot.prompt_matrix[20, 10] = 7
    snapshot.random_matrix[20, 10] = 2
    snapshot.prompt_matrix[30, 10] = 3
    snapshot.prompt_matrix[20, 40] = 2
    snapshot.prompt_matrix[5, 5] = 1
    controller._current_settings = CoincidenceSettings()
    controller.matrix_mode.setCurrentIndex(controller.matrix_mode.findData("corrected"))
    controller.matrix_scale.setCurrentIndex(controller.matrix_scale.findData("log"))
    controller.matrix_gate_ch0.setRegion((10 * 32, 11 * 32))
    controller.matrix_gate_ch1.setRegion((20 * 32, 21 * 32))

    controller._render_matrix(snapshot)

    assert np.asarray(controller.matrix_image.image)[20, 10] == pytest.approx(np.log10(7))
    assert np.isnan(np.asarray(controller.matrix_image.image)[0, 0])
    assert np.isnan(np.asarray(controller.matrix_image.image)[5, 5])
    assert controller.matrix_projection0_curve.yData[10] == 6
    assert controller.matrix_projection0_curve.yData[40] == 2
    assert controller.matrix_projection1_curve.yData[20] == 6
    assert controller.matrix_projection1_curve.yData[30] == 3
    assert len(controller.matrix_projection0_curve.xData) == 513
    assert controller.matrix_projection0_curve.xData[[0, -1]].tolist() == [0, 16_384]
    assert controller.btnExportMatrix.isEnabled()
    assert "random scale 0.5" in controller.matrix_status.text()


def test_session_replay_rebuilds_coincidence_products(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    ch0 = np.zeros(1, dtype=IIO_LM_EVENT_DTYPE)
    ch1 = np.zeros(1, dtype=IIO_LM_EVENT_DTYPE)
    ch0["timestamp"] = 10
    ch1["timestamp"] = 11
    ch0["trapezoid_energy"] = 400
    ch1["trapezoid_energy"] = 800

    controller.begin_session_replay(CoincidenceSettings())
    controller.display_session_replay_events(0, ch0)
    controller.display_session_replay_events(1, ch1)
    controller.finish_session_replay()

    assert not controller._display_timer.isActive()
    assert controller._last_rendered_snapshot is not None
    assert controller._last_rendered_snapshot.pairs == 1
    assert "Session replay" in controller.counts_label.text()

    controller.end_session_replay()

    assert controller._display_timer.isActive()


def test_worker_snapshot_waits_for_visibility_without_gui_refitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    settings = CoincidenceSettings()
    controller.begin_session_replay(settings)
    fit = Mock()
    monkeypatch.setattr(coincidence_module, "fit_coincidence_peak", fit)
    render = Mock(wraps=controller._render_session_snapshot)
    monkeypatch.setattr(controller, "_render_session_snapshot", render)
    snapshot = CoincidenceAnalyzer(settings).snapshot()

    controller.display_session_replay_snapshot(snapshot, None, True)

    render.assert_not_called()
    assert controller._last_rendered_snapshot is snapshot
    controller.show()
    render.assert_called_once_with(snapshot, settings, calculate_fit=False, timing_fit=None)
    fit.assert_not_called()
    controller.hide()
    controller.end_session_replay()


def test_all_coincidence_plots_use_independent_axis_modifier_zoom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)

    plots = (
        controller.delay_plot,
        controller.energy_plot0,
        controller.energy_plot1,
        controller.matrix_plot,
        controller.matrix_projection0_plot,
        controller.matrix_projection1_plot,
    )
    for plot in plots:
        assert isinstance(plot.getViewBox(), ModifierZoomViewBox)
    assert controller.matrix_plot.getViewBox().state["aspectLocked"] is False
    assert controller.matrix_plot.getViewBox().state["defaultPadding"] == 0.0


def test_l_toggles_only_the_hovered_coincidence_histogram(qtbot, monkeypatch):
    controller, _, _ = _make_controller(monkeypatch)
    qtbot.addWidget(controller)
    controller.show()
    plots = (controller.delay_plot, controller.energy_plot0, controller.energy_plot1)
    for plot in plots:
        monkeypatch.setattr(plot, "underMouse", lambda p=plot: p is hovered)
    hovered = plots[0]
    hovered.setXRange(-30, -10, padding=0)
    # The key goes to a different widget. No click on the plot is required.
    qtbot.keyClick(controller.duration, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    assert not hovered.getAxis("left").logMode
    qtbot.keyClick(controller.duration, Qt.Key.Key_L)
    assert [p.getAxis("left").logMode for p in plots] == [True, False, False]
    assert not hovered.getAxis("bottom").logMode
    assert hovered.viewRange()[0] == pytest.approx([-30, -10])
    assert -1 < hovered.viewRange()[1][0] < 0 < hovered.viewRange()[1][1] < 3

    hovered = plots[1]
    qtbot.keyClick(controller.duration, Qt.Key.Key_L, Qt.KeyboardModifier.ShiftModifier)
    assert [p.getAxis("left").logMode for p in plots] == [True, True, False]
    qtbot.keyClick(controller.duration, Qt.Key.Key_L)
    assert not hovered.getAxis("left").logMode
    controller.result_tabs.setCurrentIndex(controller._matrix_tab_index)
    qtbot.keyClick(controller.duration, Qt.Key.Key_L)
    assert not hovered.getAxis("left").logMode  # Its tab is hidden.


def test_log_delay_keeps_single_counts_and_trims_only_the_displayed_fit(qtbot, monkeypatch):
    controller, _, _ = _make_controller(monkeypatch)
    qtbot.addWidget(controller)
    controller.show()
    plot = controller.delay_plot
    monkeypatch.setattr(plot, "underMouse", lambda: True)
    fit = CoincidencePeakFit(
        center_ns=-21.0, sigma_ns=0.05, fwhm_ns=0.118, fwhm_uncertainty_ns=0.001,
        amplitude_per_bin=20_000.0, background_per_bin=0.0, signal_counts=42_000.0,
        reduced_chi_square=1.2, fit_low_ns=-22.0, fit_high_ns=-20.0,
    )
    settings = CoincidenceSettings(fine_timing=True)
    snapshot = CoincidenceAnalyzer(settings).snapshot()
    snapshot.delay_counts[2:5] = [1, 10, 20_000]
    controller._render_session_snapshot(snapshot, settings, calculate_fit=False, timing_fit=fit)
    original_fit = controller.delay_fit_curve.yData.copy()
    qtbot.keyClick(controller.duration, Qt.Key.Key_L)
    plot.getViewBox().updateAutoRange()
    assert -2 < plot.viewRange()[1][0] <= 0
    assert plot.viewRange()[1][1] > 4
    np.testing.assert_allclose(controller.delay_curve.getData()[1][2:4], [0, 1])
    assert controller._timing_fit is fit
    assert controller._last_rendered_snapshot is snapshot
    qtbot.keyClick(controller.duration, Qt.Key.Key_L)
    np.testing.assert_array_equal(controller.delay_fit_curve.yData, original_fit)
    np.testing.assert_array_equal(controller.delay_curve.yData, snapshot.delay_counts)


def test_timing_fit_is_rendered_and_preserved_in_session_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    fit = CoincidencePeakFit(
        center_ns=-0.032,
        sigma_ns=0.175,
        fwhm_ns=0.412,
        fwhm_uncertainty_ns=0.028,
        amplitude_per_bin=20.0,
        background_per_bin=1.0,
        signal_counts=140.0,
        reduced_chi_square=0.8,
        fit_low_ns=-4.0,
        fit_high_ns=4.0,
    )
    monkeypatch.setattr(coincidence_module, "fit_coincidence_peak", lambda *_args: fit)

    controller._render_timing_fit(
        SimpleNamespace(delay_counts=np.zeros(10, dtype=np.uint64)),
        CoincidenceSettings(fine_timing=True),
    )

    assert "FWHM 412 ± 28 ps" in controller.timing_fit_label.text()
    assert "Gaussian-core fit" in controller.timing_fit_label.text()
    x, y = controller.delay_fit_curve.xData, controller.delay_fit_curve.yData
    assert x[0] == -4.0 and x[-1] == 4.0 and np.all(np.diff(x) > 0)
    assert max(y) == pytest.approx(21.0, rel=1e-3)  # Background plus amplitude.
    assert controller._manifest(status="complete")["timing_fit"] == {
        "center_ns": -0.032,
        "sigma_ns": 0.175,
        "fwhm_ns": 0.412,
        "fwhm_uncertainty_ns": 0.028,
        "amplitude_per_bin": 20.0,
        "background_per_bin": 1.0,
        "signal_counts": 140.0,
        "reduced_chi_square": 0.8,
        "fit_low_ns": -4.0,
        "fit_high_ns": 4.0,
        "bin_width_ns": 0.0625,
        "width_resolved": True,
    }


def test_sub_bin_timing_fit_reports_an_fwhm_upper_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    fit = CoincidencePeakFit(
        center_ns=-21.883, sigma_ns=0.02, fwhm_ns=0.047, fwhm_uncertainty_ns=float("nan"),
        amplitude_per_bin=40_000.0, background_per_bin=2.0, signal_counts=45_000.0,
        reduced_chi_square=1.2, fit_low_ns=-22.5, fit_high_ns=-21.25, width_resolved=False,
    )
    monkeypatch.setattr(coincidence_module, "fit_coincidence_peak", lambda *_args: fit)

    controller._render_timing_fit(
        SimpleNamespace(delay_counts=np.zeros(10, dtype=np.uint64)),
        CoincidenceSettings(fine_timing=True),
    )

    text = controller.timing_fit_label.text()
    assert "center -21.883 ns" in text
    assert "FWHM < 74 ps (narrower than the 62.5 ps bins resolve)" in text
    assert "nan" not in text
    # A smooth envelope, finely sampled across the sub-bin core, whose height
    # is the expected count in a centred bin (never above the fitted signal).
    x, y = controller.delay_fit_curve.xData, controller.delay_fit_curve.yData
    assert max(y) == pytest.approx(40_002.0, rel=1e-3)
    assert np.count_nonzero(np.abs(x + 21.883) <= 3 * 0.02) >= 100


def test_older_coincidence_settings_without_precision_mode_load_as_coarse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    controller.timing_mode.setCurrentIndex(controller.timing_mode.findData("cfd"))

    controller.apply_configuration_settings({"window_ns": [-48, 48]})

    assert controller.timing_mode.currentData() == "coarse"
    assert controller.configuration_settings()["record_schema"] == VDPP_ZC_CALC_SCHEMA


def test_decimal_gate_and_channel_delay_use_exact_contract_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    controller.low.setValue(-0.1)
    controller.high.setValue(0.1)
    controller.offset.setValue(0.5)

    settings = controller._settings()

    assert settings.low_q == -819  # lower bound rounded inward with ceil
    assert settings.high_q == 819  # upper bound rounded inward with floor
    assert settings.channel_delay_q == TIME_Q_PER_NS // 2
    described = controller._describe(settings)
    assert described["channel_delay_operation"] == ("raw_delta_ch1_minus_ch0 - channel_delay")


def test_legacy_added_ch1_offset_migrates_to_subtracted_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)

    controller.apply_configuration_settings(
        {
            "record_schema": VDPP_ZC_CALC_SCHEMA,
            "offset_ch1_ns": 16,
        }
    )

    assert controller.offset.value() == -16


def test_mca_roi_overlay_tracks_selection_and_gate_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, views = _make_controller(monkeypatch)
    ch0, ch1 = controller._roi_regions
    assert ch0.isVisible() and ch1.isVisible()
    assert ch0.getRegion() == (100, 201)
    assert ch1.getRegion() == (100, 201)
    assert "active gate" in controller.roi_label[0].text()

    views[0].roi_bounds = (210, 260)
    views[0].roi_preview_changed.emit()
    assert ch0.getRegion() == (210, 261)
    assert ch1.getRegion() == (100, 201)

    controller.use_roi[0].setChecked(False)
    assert ch0.isVisible()
    assert "reference only; gate off" in controller.roi_label[0].text()
    assert ch0.lines[0].pen.color().alpha() < ch1.lines[0].pen.color().alpha()

    views[0].roi_bounds = None
    views[0].roi_changed.emit()
    assert not ch0.isVisible()
    assert ch1.isVisible()
    assert "MCA ROI hidden" in controller.roi_label[0].text()


def test_second_arm_failure_disarms_first_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    controller, sync, views = _make_controller(monkeypatch, fail_second=True)
    controller.start()
    controller.finish_shutdown_sync()
    assert controller._state == "idle"
    assert all(not view._coincidence_session for view in views)
    assert sync.level == 0
    assert sync.enabled is False
    assert "simulated arm failure" in controller.status.text()


@pytest.mark.parametrize(
    "mode", [McaDmaOutputMode.BINARY, McaDmaOutputMode.HDF5, McaDmaOutputMode.ROOT]
)
def test_recorded_run_paths_pair_channels_without_overwriting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: McaDmaOutputMode
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    monkeypatch.setattr(
        recording_paths,
        "QSettings",
        lambda: SimpleNamespace(value=lambda _key, _default=None: str(tmp_path)),
    )
    (first, second), manifest = controller._prepare_paths("unit_test", mode)
    assert first is not None and second is not None
    assert first.name == f"coincidence_unit_test_ch0{mode.extension}"
    assert second.name == f"coincidence_unit_test_ch1{mode.extension}"
    assert manifest == tmp_path / "coincidence_unit_test_session.yaml"
    # Choosing names claims nothing until the run actually starts.
    assert controller._session_manifest is None
    manifest.touch()
    with pytest.raises(FileExistsError):
        controller._prepare_paths("unit_test", mode)


def _recording_controller(
    monkeypatch: pytest.MonkeyPatch, folder: Path,
) -> tuple[CoincidenceController, _Sync, tuple[_McaView, _McaView]]:
    """A controller that records binary runs and a session YAML into *folder*."""
    controller, sync, views = _make_controller(monkeypatch)
    monkeypatch.setattr(
        MCAController, "_output_mode", staticmethod(lambda: McaDmaOutputMode.BINARY)
    )
    monkeypatch.setattr(
        recording_paths,
        "QSettings",
        lambda: SimpleNamespace(value=lambda _key, _default=None: str(folder)),
    )
    return controller, sync, views


def _pair(ch0_energy: int, ch1_energy: int) -> tuple[np.ndarray, np.ndarray]:
    """One CH0/CH1 pair 8 ns apart, inside the default timing gate."""
    ch0 = np.zeros(1, dtype=IIO_LM_EVENT_DTYPE)
    ch1 = np.zeros(1, dtype=IIO_LM_EVENT_DTYPE)
    ch0["timestamp"] = 10
    ch1["timestamp"] = 11
    ch0["trapezoid_energy"] = ch0_energy
    ch1["trapezoid_energy"] = ch1_energy
    return ch0, ch1


# Matrix cells [ch1, ch0] of the measured and the replayed pair below.
_MEASURED_CELL = (6, 3)  # MCA channels 200/100, inside the fake views' ROI
_REPLAYED_CELL = (62, 31)  # MCA channels 2000/1000


def _run_measurement(
    controller: CoincidenceController, *, error: str | None = None,
) -> Path:
    """Record one pair through a complete (or failed) run; return its YAML."""
    controller.start()
    assert controller._state == "running"
    assert controller._buffers is not None
    for buffer, events in zip(controller._buffers, _pair(400, 800), strict=True):
        buffer.append(events)
    if error is None:
        controller._begin_stop(None)
    else:
        controller._on_channel_error(1, error)
    controller.finish_shutdown_sync()
    assert controller._state == "idle"
    assert controller._session_manifest is not None
    return controller._session_manifest


def _export(
    monkeypatch: pytest.MonkeyPatch, controller: CoincidenceController, path: Path,
) -> tuple[dict[str, object], np.ndarray, str]:
    """Export through the dialog; return metadata, prompt counts and the suggested name."""
    suggested: list[str] = []
    root = path.suffix == ".root"

    def save_dialog(_parent: object, _title: str, name: str, _filters: str) -> tuple[str, str]:
        suggested.append(name)
        return str(path), "ROOT matrix (*.root)" if root else "HDF5 matrix (*.h5)"

    monkeypatch.setattr(
        coincidence_module, "QFileDialog", SimpleNamespace(getSaveFileName=save_dialog)
    )
    controller._export_matrix()
    deadline = time.monotonic() + 10
    while controller._export_task.busy and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert not controller._export_task.busy
    assert path.exists(), controller.status.text()
    if root:
        with uproot.open(path) as exported:
            metadata = json.loads(str(exported["metadata"]))
            prompt = np.asarray(exported["prompt"].values()).T  # ROOT is [x=ch0, y=ch1]
    else:
        with h5py.File(path, "r") as exported:
            metadata = json.loads(exported.attrs["metadata_json"])
            prompt = np.asarray(exported["prompt_counts"])
    return metadata, prompt, suggested[0]


def _yaml(path: Path) -> dict[str, object]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


@pytest.mark.parametrize("suffix", [".h5", ".root"])
def test_replay_export_never_takes_the_previous_measurement_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, suffix: str,
) -> None:
    controller, _, _ = _recording_controller(monkeypatch, tmp_path)
    measured_yaml = _run_measurement(controller)
    measured_id = str(controller._session_id)
    measured_files = [str(path.name) for path in controller._files if path is not None]
    measured_record = measured_yaml.read_bytes()

    controller.begin_session_replay(CoincidenceSettings())
    ch0, ch1 = _pair(4000, 8000)
    controller.display_session_replay_events(0, ch0)
    controller.display_session_replay_events(1, ch1)
    controller.finish_session_replay()
    metadata, prompt, suggested = _export(
        monkeypatch, controller, tmp_path / f"replay{suffix}"
    )

    # The counts come from the replay ...
    assert prompt[_REPLAYED_CELL] == 1
    assert int(prompt.sum()) == 1
    # ... and nothing names, describes or edits the earlier measurement.
    encoded = json.dumps(metadata)
    assert measured_id not in encoded
    assert not any(name in encoded for name in measured_files)
    assert measured_id not in suggested
    assert measured_yaml.read_bytes() == measured_record
    assert controller._matrix_exports == []


def _recorded_bundle(path: Path, *, finished: dict[str, object]) -> SessionReplay:
    """A real session bundle that recorded one coincidence run named ``B-run``."""
    recorder = SessionRecorder(path, {"format_version": 4}, application_version="test")
    recorder.record_timeline("coincidence_started", "coincidence", {"session_id": "B-run"})
    recorder.record_timeline(
        "coincidence_finished", "coincidence", {"session_id": "B-run", **finished}
    )
    recorder.stop()
    return SessionReplay(path)


def _replay_pair(controller: CoincidenceController, *, finish: bool = True) -> None:
    ch0, ch1 = _pair(4000, 8000)
    controller.display_session_replay_events(0, ch0)
    controller.display_session_replay_events(1, ch1)
    if finish:
        controller.finish_session_replay()


def test_replay_export_names_the_replayed_session_and_its_recorded_outcome(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    folder = tmp_path / "measurements"
    controller, _, _ = _recording_controller(monkeypatch, folder)
    measured_yaml = _run_measurement(controller)
    measured_record = measured_yaml.read_bytes()
    replay = _recorded_bundle(
        tmp_path / "session_B.nlab-session",
        finished={"status": "failed", "error": "CH1 continuity gap"},
    )

    controller.begin_session_replay(
        CoincidenceSettings(), source=replay.coincidence_source((0, 1))
    )
    _replay_pair(controller, finish=False)
    partial, _, suggested = _export(monkeypatch, controller, tmp_path / "partial.h5")
    controller.finish_session_replay()
    metadata, prompt, _ = _export(monkeypatch, controller, tmp_path / "replay.h5")

    assert suggested == str(folder / "coincidence_replay_session_B_matrix.h5")
    assert partial["status"] == "replay_provisional"
    assert prompt[_REPLAYED_CELL] == 1
    assert metadata["kind"] == "two_channel_coincidence_session_replay"
    assert metadata["session_id"] == replay.manifest["session_id"]
    # A replay of a failed run is exported as failed, with the recorded reason.
    assert metadata["status"] == "failed"
    assert metadata["error"] == "CH1 continuity gap"
    session_replay = metadata["session_replay"]
    assert isinstance(session_replay, dict)
    assert session_replay["path"] == str(tmp_path / "session_B.nlab-session")
    assert session_replay["channels"] == [0, 1]
    assert session_replay["coincidence_runs"] == [
        {
            "session_id": "B-run",
            "status": "failed",
            "error": "CH1 continuity gap",
            "coverage": "full",
        }
    ]
    assert measured_yaml.read_bytes() == measured_record


def test_exports_after_unloading_a_replay_follow_the_held_matrix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    controller, _, _ = _recording_controller(monkeypatch, tmp_path)
    measured_yaml = _run_measurement(controller)
    measured_id = controller._session_id
    measured_record = measured_yaml.read_bytes()
    replay = _recorded_bundle(
        tmp_path / "session_B.nlab-session", finished={"status": "complete", "error": None}
    )
    controller.begin_session_replay(
        CoincidenceSettings(), source=replay.coincidence_source((0, 1))
    )
    _replay_pair(controller)
    controller.end_session_replay()

    # Until the live renderer repaints, the replayed matrix is still the one shown.
    held, prompt, _ = _export(monkeypatch, controller, tmp_path / "held.h5")
    assert prompt[_REPLAYED_CELL] == 1
    assert held["session_id"] == replay.manifest["session_id"]
    assert held["status"] == "complete"
    assert measured_yaml.read_bytes() == measured_record

    controller._render()
    path = tmp_path / "measured.h5"
    metadata, prompt, _ = _export(monkeypatch, controller, path)
    assert prompt[_MEASURED_CELL] == 1
    assert metadata["session_id"] == measured_id
    record = _yaml(measured_yaml)
    assert record["status"] == "complete"
    assert record["matrix_exports"] == [str(path)]


@pytest.mark.parametrize("suffix", [".h5", ".root"])
def test_failed_measurement_export_keeps_the_recorded_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, suffix: str,
) -> None:
    controller, _, _ = _recording_controller(monkeypatch, tmp_path)
    measured_yaml = _run_measurement(controller, error="continuity failed")
    assert _yaml(measured_yaml)["status"] == "failed"
    assert "continuity failed" in controller.status.text()

    path = tmp_path / f"failed{suffix}"
    metadata, prompt, _ = _export(monkeypatch, controller, path)

    assert prompt[_MEASURED_CELL] == 1
    assert metadata["status"] == "failed"
    assert "continuity failed" in str(metadata["error"])
    record = _yaml(measured_yaml)
    assert record["status"] == "failed"
    assert "continuity failed" in str(record["error"])
    assert record["matrix_exports"] == [str(path)]


def test_export_while_draining_stays_provisional(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    controller, _, _ = _recording_controller(monkeypatch, tmp_path)
    controller.start()
    controller._begin_stop(None)
    assert controller._state == "stopping"
    measured_yaml = controller._session_manifest
    assert measured_yaml is not None

    path = tmp_path / "draining.h5"
    metadata, _, _ = _export(monkeypatch, controller, path)

    assert metadata["status"] == "live_provisional"
    assert _yaml(measured_yaml)["status"] == "stopping"
    controller.finish_shutdown_sync()
    record = _yaml(measured_yaml)
    assert record["status"] == "complete"
    assert record["matrix_exports"] == [str(path)]


def test_blocked_start_keeps_the_previous_measurement_export_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    controller, sync, _ = _recording_controller(monkeypatch, tmp_path)
    measured_yaml = _run_measurement(controller)
    measured_id = controller._session_id
    first = tmp_path / "first.h5"
    _export(monkeypatch, controller, first)
    epochs = _yaml(measured_yaml)["analysis_epochs"]

    # The last fallible step before arming fails after new names were chosen.
    monkeypatch.setattr(sync, "get_trig_src", Mock(side_effect=OSError("sync unavailable")))
    controller.start()
    assert controller._state == "idle"
    assert "Start blocked" in controller.status.text()

    second = tmp_path / "second.h5"
    metadata, prompt, _ = _export(monkeypatch, controller, second)

    assert prompt[_MEASURED_CELL] == 1
    assert metadata["session_id"] == measured_id
    record = _yaml(measured_yaml)
    assert record["session_id"] == measured_id
    assert record["matrix_exports"] == [str(first), str(second)]
    assert record["analysis_epochs"] == epochs
    assert list(tmp_path.glob("*_session.yaml")) == [measured_yaml]


def test_live_count_auto_range_holds_small_growth_and_respects_manual_zoom(qtbot, monkeypatch):
    controller, _, _ = _make_controller(monkeypatch)
    qtbot.addWidget(controller)
    plot, curve = controller.delay_plot, controller.delay_curve
    view = plot.getViewBox()
    plot.set_live_counts(True)

    def update(peak):
        curve.setData(np.arange(4), np.array([0, peak, 0]))
        view.updateAutoRange()
        return view.viewRange()[1]

    initial = update(100)
    assert update(104) == initial
    assert update(200)[1] > 200
    view.setYRange(2, 50, padding=0)
    assert update(400) == [2, 50]
    plot.set_count_log_y(True)
    assert 2.6 < update(400)[1] < 4
    plot.set_live_counts(False)
    plot.set_count_log_y(False)
    assert update(100)[1] < initial[1]


def test_held_spectra_keep_exact_step_edges_and_matrix_draws_on_demand(qtbot, monkeypatch):
    controller, _, _ = _make_controller(monkeypatch)
    qtbot.addWidget(controller)
    snapshot = CoincidenceAnalyzer(CoincidenceSettings()).snapshot()
    snapshot.energy_ch0[3:5] = 9
    snapshot.energy_ch0[-1] = 1
    render = Mock(wraps=controller._render_matrix)
    monkeypatch.setattr(controller, "_render_matrix", render)
    controller._render_session_snapshot(snapshot, CoincidenceSettings(), calculate_fit=False)
    curve = controller.energy_curve0
    assert len(curve.yData) == 4
    np.testing.assert_equal(np.repeat(curve.yData, np.diff(curve.xData)), snapshot.energy_ch0)
    render.assert_not_called()
    controller.result_tabs.setCurrentIndex(controller._matrix_tab_index)
    render.assert_called_once()
    assert controller.btnExportMatrix.isEnabled()


def test_live_render_shows_the_analysis_thread_fit_without_fitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller, _, _ = _make_controller(monkeypatch)
    gui_fit = Mock(side_effect=AssertionError("fit must not run on the GUI thread"))
    monkeypatch.setattr(coincidence_module, "fit_coincidence_peak", gui_fit)
    fit = CoincidencePeakFit(
        center_ns=0.1, sigma_ns=0.2, fwhm_ns=0.471, fwhm_uncertainty_ns=0.01,
        amplitude_per_bin=50.0, background_per_bin=1.0, signal_counts=500.0,
        reduced_chi_square=0.9, fit_low_ns=-4.0, fit_high_ns=4.0,
    )
    snapshot = CoincidenceAnalyzer(CoincidenceSettings()).snapshot()
    published: list[CoincidencePeakFit | None] = [None]
    controller._analysis = SimpleNamespace(  # type: ignore[assignment]
        result=lambda: (snapshot, None), timing_fit=lambda: published[0],
    )

    controller._render()
    assert controller._last_rendered_snapshot is snapshot
    published[0] = fit  # the thread finished a fit for the same snapshot
    controller._render()

    assert "FWHM 471" in controller.timing_fit_label.text()
    gui_fit.assert_not_called()
    controller._analysis = None
