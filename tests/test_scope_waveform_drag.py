from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from pytestqt.qtbot import QtBot

from nlab.controllers.scope_controller import DisplayMode, ScopeController
from nlab.hardware.digitizer.scope import TriggerMode
from nlab.views.plot_viewbox import DraggableScopeCurve
from tests._controller_harness import scope_model


def _scope_mock() -> MagicMock:
    scope = scope_model()
    scope.supported_trigger_modes.return_value = tuple(TriggerMode)
    scope.get_viewer_frame_samples_limit.return_value = None
    return scope


def _raw_controller(qtbot: QtBot) -> tuple[ScopeController, MagicMock]:
    scope = _scope_mock()
    controller = ScopeController(scope, scope_dma=None, channel=0)
    qtbot.addWidget(controller)
    controller._set_display_mode(DisplayMode.RAW)
    controller._on_frame_received(
        [
            np.array([0, 8, 16, 24], dtype=np.float64),
            np.array([100, 100, 200, 100], dtype=np.int16),
        ]
    )
    scope.set_dac_value.reset_mock()
    scope.set_pretrigger_samples.reset_mock()
    scope.set_trigger_level.reset_mock()
    return controller, scope


def test_waveform_drag_previews_both_axes_and_commits_once(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    curve = controller._raw_curve
    controller.ui.cbMoveThreshold.setChecked(False)
    assert curve.opts["stepMode"] == "right"
    original_x, original_y = curve.getData()
    original_x = original_x.copy()
    original_y = original_y.copy()

    curve.drag_started.emit()
    curve.drag_moved.emit(0.016, 128.0)

    assert controller.ui.spinPretrigger.value() == 80
    assert controller.ui.spinDacValue.value() == 511
    assert controller.ui.sliderDacValue.value() == 511
    preview_x, preview_y = curve.getData()
    np.testing.assert_allclose(preview_x, original_x + 0.016)
    assert np.all(preview_y > original_y)
    assert "preview approximate" in controller.status.text()
    scope.set_dac_value.assert_not_called()
    scope.set_pretrigger_samples.assert_not_called()

    # A viewer worker may finish while the user is still dragging.
    controller._on_frame_received(
        [np.array([0, 8, 16, 24]), np.array([400, 400, 400, 400])]
    )
    frozen_x, frozen_y = curve.getData()
    np.testing.assert_array_equal(frozen_x, preview_x)
    np.testing.assert_array_equal(frozen_y, preview_y)

    curve.drag_finished.emit(False)

    scope.set_pretrigger_samples.assert_called_once_with(40)
    scope.set_dac_value.assert_called_once_with(511)
    scope.set_trigger_level.assert_not_called()
    assert controller._waveform_drag is None
    assert not curve.clickable  # The preview is not a new measurement.
    restored_x, restored_y = curve.getData()
    np.testing.assert_array_equal(restored_x, original_x)
    np.testing.assert_array_equal(restored_y, original_y)


def test_uncalibrated_drag_matches_ch1_baseline_after_release(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    # CH1 measured on 2026-12-14: DAC 286 -> 479 took 25126 -> 684 ADC.
    # The old preview used only half this sensitivity and overshot by 12068.
    controller.ui.spinDacValue.setValue(286)
    controller._on_frame_received([np.arange(4) * 8, np.full(4, 25_126, dtype=np.int16)])
    curve = controller._raw_curve
    curve.drag_started.emit()
    curve.drag_moved.emit(0.0, -12_360.0)
    preview = float(curve.getData()[1][0])
    scope.set_dac_value.assert_not_called()
    curve.drag_finished.emit(False)

    scope.set_dac_value.assert_called_once()
    scope.set_pretrigger_samples.assert_not_called()
    dac = scope.set_dac_value.call_args.args[0]
    response = (684 - 25_126) / (479 - 286)
    actual = 25_126 + (dac - 286) * response
    assert abs(actual - (25_126 - 12_360)) <= abs(response) / 2
    assert abs(preview - actual) <= abs(response) / 2


def test_linked_threshold_tracks_quantized_drag_and_commits_once(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    controller._dac_adc_slope = -126.6
    ui = controller.ui
    ui.spinTriggerLevel.setValue(7240)
    ui.cbMoveThreshold.setChecked(True)
    scope.set_trigger_level.reset_mock()
    curve = controller._raw_curve
    curve.drag_started.emit()
    curve.drag_moved.emit(0.0, -2500.0)
    curve.drag_moved.emit(0.008, 12_360.0)
    # 98 DAC steps, measured from the start of the drag, not the last move.
    assert ui.spinDacValue.value() == 414
    assert ui.spinTriggerLevel.value() == ui.sliderTriggerLevel.value() == 19_647
    assert controller._threshold_line.value() == 19_647
    scope.set_trigger_level.assert_not_called()
    scope.set_dac_value.assert_not_called()
    curve.drag_finished.emit(False)
    scope.set_trigger_level.assert_called_once_with(19_647)
    scope.set_dac_value.assert_called_once_with(414)
    scope.set_pretrigger_samples.assert_called_once_with(36)


def test_linked_threshold_limits_cancel_and_periodic_mode(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    ui = controller.ui
    ui.cbMoveThreshold.setChecked(True)
    ui.spinTriggerLevel.setValue(-500)
    scope.set_trigger_level.reset_mock()
    curve = controller._raw_curve
    curve.drag_started.emit()
    for delta, limit in ((50_000, 32767), (-50_000, -32768)):
        curve.drag_moved.emit(0.0, delta)
        assert ui.spinTriggerLevel.value() == controller._threshold_line.value() == limit
        assert "limit" in controller.status.text().lower()
    curve.drag_finished.emit(True)
    assert ui.spinTriggerLevel.value() == controller._threshold_line.value() == -500
    assert not controller._adc_warning.isVisible()
    scope.set_dac_value.assert_not_called()

    # With a clipped baseline the two items overlap. The trace must still
    # accept a drag to take the signal back into the usable range.
    ui.spinTriggerLevel.setValue(32767)
    controller._on_frame_received([np.arange(4) * 8, np.full(4, 32_752, dtype=np.int16)])
    assert curve.zValue() > controller._threshold_line.zValue()
    ui.comboTriggerMode.setCurrentIndex(ui.comboTriggerMode.findData(int(TriggerMode.TIMED)))
    assert curve.zValue() < controller._threshold_line.zValue()
    assert not ui.cbMoveThreshold.isEnabled()
    curve.drag_started.emit()
    curve.drag_moved.emit(0.0, 1000)
    curve.drag_finished.emit(False)
    scope.set_trigger_level.assert_not_called()
    assert ui.spinTriggerLevel.value() == 32767


def test_linked_threshold_failure_reads_back_hardware(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    controller.ui.cbMoveThreshold.setChecked(True)
    scope.set_trigger_level.side_effect = RuntimeError("threshold write failed")
    curve = controller._raw_curve
    curve.drag_started.emit()
    curve.drag_moved.emit(0.0, 1000.0)
    curve.drag_finished.emit(False)
    assert "threshold write failed" in controller.status.text()
    assert controller._threshold_line.value() == controller.ui.spinTriggerLevel.value() == 0
    assert controller.ui.spinDacValue.value() == scope.get_dac_value.return_value
    assert controller._waveform_pending_status is None


def test_adc_warning_distinguishes_preview_and_measured_limits(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    warning = controller._adc_warning
    curve = controller._raw_curve
    assert not warning.isVisible()
    curve.drag_started.emit()
    curve.drag_moved.emit(0.0, 35_000.0)
    assert warning.isVisible() and "Preview" in warning.text
    low, high = controller._plot_item.getViewBox().viewRange()[1]
    assert low < -32_768 < 32_752 < high
    assert np.all(curve.getData()[1] == 32_752)
    curve.drag_finished.emit(True)
    assert not warning.isVisible()
    for value, side in ((32_752, "upper"), (-32_768, "lower")):
        controller._on_frame_received([np.arange(4) * 8, np.array([0, value, 20, 0])])
        assert warning.isVisible() and "ADC saturation" in warning.text and side in warning.text
        assert "Preview" not in warning.text
    scope.acquire_frame.return_value = np.array([32_751, -32_767, 0, 0], dtype=np.int16)
    controller._on_acquire_frame()
    assert not warning.isVisible()


def test_waveform_drag_snaps_clamps_and_cancels(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    curve = controller._raw_curve
    original_x, original_y = curve.getData()
    original_x = original_x.copy()
    original_y = original_y.copy()

    curve.drag_started.emit()
    curve.drag_moved.emit(0.003, 0.0)
    assert controller.ui.spinPretrigger.value() == 64
    curve.drag_moved.emit(0.005, 0.0)
    assert controller.ui.spinPretrigger.value() == 72
    curve.drag_moved.emit(100.0, 100_000.0)
    assert controller.ui.spinPretrigger.value() == 2040
    assert controller.ui.spinDacValue.value() == 0
    curve.drag_moved.emit(-100.0, -100_000.0)
    assert controller.ui.spinPretrigger.value() == 0
    assert controller.ui.spinDacValue.value() == 1023
    curve.drag_finished.emit(True)

    assert controller.ui.spinPretrigger.value() == 64
    assert controller.ui.spinDacValue.value() == 512
    x, y = curve.getData()
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)
    scope.set_dac_value.assert_not_called()
    scope.set_pretrigger_samples.assert_not_called()


def test_waveform_drag_uses_measured_dac_direction_and_live_frame(
    qtbot: QtBot,
) -> None:
    controller, scope = _raw_controller(qtbot)
    controller._dac_adc_slope = -32.0
    controller._refresh_timer.start(100_000)
    controller._request_frame = MagicMock()
    curve = controller._raw_curve

    curve.drag_started.emit()
    curve.drag_moved.emit(0.0, 64.0)
    assert controller.ui.spinDacValue.value() == 510
    assert "approximate" not in controller.status.text()
    curve.drag_finished.emit(False)

    scope.set_dac_value.assert_called_once_with(510)
    scope.set_pretrigger_samples.assert_not_called()
    controller._request_frame.assert_called_once_with()
    assert "preview until" in controller.status.text()
    assert not curve.clickable

    controller._on_frame_received(
        [np.array([0, 8, 16, 24]), np.array([200, 200, 300, 200])]
    )
    _, displayed = curve.getData()
    np.testing.assert_array_equal(displayed, [200, 200, 300, 200])
    assert controller._waveform_pending_status is None
    assert curve.clickable


def test_measured_positive_slope_overrides_negative_fallback(qtbot: QtBot) -> None:
    controller, _scope = _raw_controller(qtbot)
    controller._dac_adc_slope = 32.0
    curve = controller._raw_curve

    curve.drag_started.emit()
    curve.drag_moved.emit(0.0, 64.0)

    assert controller.ui.spinDacValue.value() == 514
    assert "approximate" not in controller.status.text()
    curve.drag_finished.emit(True)


def test_waveform_drag_failure_refreshes_controls_and_display(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    scope.set_dac_value.side_effect = RuntimeError("DAC disconnected")
    curve = controller._raw_curve
    original_x, original_y = curve.getData()
    original_x = original_x.copy()
    original_y = original_y.copy()

    curve.drag_started.emit()
    curve.drag_moved.emit(0.016, 128.0)
    curve.drag_finished.emit(False)

    assert controller._waveform_drag is None
    assert controller.ui.spinPretrigger.value() == 64
    assert controller.ui.spinDacValue.value() == 512
    assert "DAC disconnected" in controller.status.text()
    x, y = curve.getData()
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)


def test_waveform_drag_only_available_on_live_raw_trace(qtbot: QtBot) -> None:
    controller, _scope = _raw_controller(qtbot)
    curve = controller._raw_curve
    assert curve.clickable

    controller._set_display_mode(DisplayMode.PERSISTENCE)
    assert not curve.clickable
    controller._set_display_mode(DisplayMode.RAW)
    assert curve.clickable
    controller._set_controls_enabled(False)
    assert not curve.clickable
    controller._set_controls_enabled(True)
    assert curve.clickable


def test_pretrigger_marker_shifts_frozen_trace_and_commits_on_release(
    qtbot: QtBot,
) -> None:
    controller, scope = _raw_controller(qtbot)
    line = controller._pretrigger_line
    curve = controller._raw_curve
    original_x, original_y = curve.getData()
    original_x = original_x.copy()
    original_y = original_y.copy()

    assert line.value() == 0.064
    assert line.bounds() == (0.0, 2.04)
    assert line.pen.style() == Qt.PenStyle.DashLine
    assert line.pen.color().name() == controller._PRETRIGGER_MARKER_COLOR
    assert line.label.color.name() == controller._PRETRIGGER_MARKER_COLOR
    assert controller._threshold_line.pen.color().name() == controller._THRESHOLD_MARKER_COLOR
    assert controller._threshold_line.label.color.name() == controller._THRESHOLD_MARKER_COLOR
    assert controller._PRETRIGGER_MARKER_COLOR in controller.ui.labelPretrigger.styleSheet()
    assert controller._THRESHOLD_MARKER_COLOR in controller.ui.labelTriggerLevel.styleSheet()

    line.moving = True
    line.setValue(0.081)
    assert controller.ui.spinPretrigger.value() == 80
    assert line.value() == 0.08
    assert "80 ns" in line.label.format
    preview_x, preview_y = curve.getData()
    np.testing.assert_allclose(preview_x, original_x + 0.016)
    np.testing.assert_array_equal(preview_y, original_y)
    assert not curve.clickable
    scope.set_pretrigger_samples.assert_not_called()

    controller._on_frame_received(
        [np.array([0, 8, 16, 24]), np.array([400, 400, 400, 400])]
    )
    frozen_x, frozen_y = curve.getData()
    np.testing.assert_array_equal(frozen_x, preview_x)
    np.testing.assert_array_equal(frozen_y, preview_y)

    line.moving = False
    line.sigPositionChangeFinished.emit(line)
    scope.set_pretrigger_samples.assert_called_once_with(40)
    restored_x, restored_y = curve.getData()
    np.testing.assert_array_equal(restored_x, original_x)
    np.testing.assert_array_equal(restored_y, original_y)
    assert controller._waveform_pending_status is not None
    assert not line.movable

    controller._on_frame_received(
        [np.array([0, 8, 16, 24]), np.array([200, 200, 300, 200])]
    )
    assert controller._waveform_pending_status is None
    assert curve.clickable
    assert line.movable


def test_pretrigger_marker_cancel_and_time_axis_follow_widget(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    line = controller._pretrigger_line
    curve = controller._raw_curve
    original_x, original_y = curve.getData()
    original_x = original_x.copy()
    original_y = original_y.copy()

    line.moving = True
    line.setValue(0.072)
    assert controller.ui.spinPretrigger.value() == 72
    controller._set_controls_enabled(False)
    assert controller._pretrigger_line_drag is None
    assert not line.movable
    assert controller.ui.spinPretrigger.value() == 64
    np.testing.assert_array_equal(curve.getData()[0], original_x)
    np.testing.assert_array_equal(curve.getData()[1], original_y)
    scope.set_pretrigger_samples.assert_not_called()

    line.moving = False
    line.sigPositionChangeFinished.emit(line)
    scope.set_pretrigger_samples.assert_not_called()
    controller._set_controls_enabled(True)

    controller.ui.spinPretrigger.setValue(80)
    assert line.value() == 0.08
    controller.ui.spinFrameSamples.setValue(512)
    controller._on_frame_samples_changed()
    assert controller._time_scale.unit == "ns"
    assert line.value() == 80
    assert line.bounds() == (0.0, 2040.0)

def test_pretrigger_marker_write_failure_reads_back_hardware(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    line = controller._pretrigger_line
    scope.set_pretrigger_samples.side_effect = RuntimeError("pretrigger write failed")
    line.moving = True
    line.setValue(0.08)
    line.moving = False
    line.sigPositionChangeFinished.emit(line)

    scope.set_pretrigger_samples.assert_called_once_with(40)
    assert controller.ui.spinPretrigger.value() == 64
    assert line.value() == 0.064
    assert line.movable
    assert "pretrigger write failed" in controller.status.text()


class _DragEvent:
    def __init__(self, origin: QPointF, pos: QPointF, *, start=False, finish=False):
        self.origin = origin
        self.position = pos
        self.start = start
        self.finish = finish
        self.accepted = False

    def button(self) -> Qt.MouseButton:
        return Qt.MouseButton.LeftButton

    def buttonDownPos(self) -> QPointF:  # noqa: N802
        return self.origin

    def pos(self) -> QPointF:
        return self.position

    def isStart(self) -> bool:  # noqa: N802
        return self.start

    def isFinish(self) -> bool:  # noqa: N802
        return self.finish

    def accept(self) -> None:
        self.accepted = True


class _HoverEvent:
    def __init__(self, pos: QPointF, *, exit: bool = False):
        self.position = pos
        self.exit = exit

    def isExit(self) -> bool:  # noqa: N802
        return self.exit

    def pos(self) -> QPointF:
        return self.position

    def acceptDrags(self, button: Qt.MouseButton) -> bool:  # noqa: N802
        return button == Qt.MouseButton.LeftButton


def test_curve_accepts_drag_on_trace_and_changes_cursor(qtbot: QtBot) -> None:
    plot = pg.PlotWidget()
    qtbot.addWidget(plot)
    plot.show()
    curve = DraggableScopeCurve(pen="c")
    curve.setData([0, 1, 2], [0, 1, 0])
    plot.addItem(curve)
    qtbot.waitExposed(plot)
    origin = QPointF(1, 1)
    assert curve.mouseShape().contains(origin)
    curve.hoverEvent(_HoverEvent(origin))
    assert curve.cursor().shape() == Qt.CursorShape.OpenHandCursor
    events: list[tuple[str, float, float] | str] = []
    curve.drag_started.connect(lambda: events.append("start"))
    curve.drag_moved.connect(lambda x, y: events.append(("move", x, y)))
    curve.drag_finished.connect(lambda cancelled: events.append("cancel" if cancelled else "end"))

    start = _DragEvent(origin, origin, start=True)
    curve.mouseDragEvent(start)
    assert start.accepted
    assert curve.cursor().shape() == Qt.CursorShape.ClosedHandCursor
    curve.mouseDragEvent(_DragEvent(origin, QPointF(1.5, 1.25)))
    curve.mouseDragEvent(_DragEvent(origin, QPointF(1.5, 1.25), finish=True))

    assert events == [
        "start",
        ("move", 0.0, 0.0),
        ("move", 0.5, 0.25),
        ("move", 0.5, 0.25),
        "end",
    ]


def test_disabling_controls_cancels_an_active_mouse_drag(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    curve = controller._raw_curve
    origin = QPointF(0.008, 100)
    assert curve.mouseShape().contains(origin)

    curve.mouseDragEvent(_DragEvent(origin, origin, start=True))
    curve.mouseDragEvent(_DragEvent(origin, QPointF(0.024, 228)))
    assert controller._waveform_drag is not None
    assert controller.ui.spinDacValue.value() == 511

    controller._set_controls_enabled(False)

    assert controller._waveform_drag is None
    assert controller.ui.spinDacValue.value() == 512
    assert controller.ui.spinPretrigger.value() == 64
    scope.set_dac_value.assert_not_called()
    scope.set_pretrigger_samples.assert_not_called()


def test_replay_interlock_cancels_linked_drag_and_warning(qtbot: QtBot) -> None:
    controller, scope = _raw_controller(qtbot)
    controller.ui.cbMoveThreshold.setChecked(True)
    curve = controller._raw_curve
    origin = QPointF(0.008, 100)
    curve.mouseDragEvent(_DragEvent(origin, origin, start=True))
    curve.mouseDragEvent(_DragEvent(origin, QPointF(0.008, 36_000)))
    assert controller._adc_warning.isVisible()
    controller.set_replay_hardware_interlock(True)
    assert controller._waveform_drag is None
    assert not controller._adc_warning.isVisible()
    assert controller.ui.spinDacValue.value() == 512
    assert controller.ui.spinTriggerLevel.value() == 0
    scope.set_trigger_level.assert_not_called()
    scope.set_dac_value.assert_not_called()


def test_scope_session_replay_blocks_live_acquisition_and_holds_final_frame(
    qtbot: QtBot,
) -> None:
    controller, scope = _raw_controller(qtbot)

    controller.begin_session_replay(frame_count=2, duration_ns=1_000_000_000)

    assert controller.session_replay_active
    controller.set_scope_signal_bounds_enabled(False)
    controller.set_scope_signal_bounds_enabled(True)
    assert not controller._signal_bounds.isVisible()  # Still waiting for the recorded geometry.
    assert not controller.ui.btnStart.isEnabled()
    assert not controller.ui.btnAcquireFrame.isEnabled()
    controller.display_session_replay_frame(
        np.array([10, -20, 30], dtype=np.int16),
        sample_period_ns=8,
        frame_index=1,
        frame_count=2,
        elapsed_ns=500_000_000,
        duration_ns=1_000_000_000,
        source="viewer",
    )
    assert controller._signal_bounds.isVisible()
    assert controller._signal_bounds.rect().width() == 24  # 3 samples at 8 ns
    controller._plot_item.setXRange(5, 10, padding=0)
    controller.reset_zoom()
    assert controller._plot_item.getViewBox().viewRange()[0] == [0, 24]
    x, y = controller._raw_curve.getData()
    np.testing.assert_array_equal(x[:3], [0, 8, 16])
    np.testing.assert_array_equal(y, [10, -20, 30])

    controller._on_start()
    scope.start.assert_not_called()

    controller.finish_session_replay(
        frame_count=2,
        duration_ns=1_000_000_000,
    )
    assert "final recorded frame held" in controller.status.text()

    controller.set_scope_signal_bounds_enabled(False)
    assert not controller._signal_bounds.isVisible()
    controller.end_session_replay()

    assert not controller.session_replay_active
    assert not controller._signal_bounds.isVisible()
    assert controller._signal_bounds.rect().width() == 2.048  # live frame in microseconds
    assert controller.ui.btnStart.isEnabled()
    assert "remains stopped" in controller.status.text()
