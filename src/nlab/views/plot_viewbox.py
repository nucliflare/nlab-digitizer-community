from __future__ import annotations

from typing import Any, Literal, override

from pyqtgraph import PlotCurveItem, PlotDataItem, PlotWidget, ViewBox
from PySide6.QtCore import QEvent, QObject, QSettings, Qt, Signal, Slot
from PySide6.QtGui import QKeyEvent, QPalette
from PySide6.QtWidgets import QMenu, QWidget

from nlab import settings_keys
from nlab.views import theme

# pyqtgraph's "right" path holds y[i] from x[i] to x[i+1], then
# transitions vertically at the next timestamp. Keep x/y arrays unexpanded so
# cursor/drag calculations still use the original samples (covered by tests).
WAVEFORM_STEP_MODE = "right"

# How sampled waveforms (Scope trace, MCA debug traces, Waveform Analysis) are
# drawn: held steps between samples, or straight lines joining them. Both use
# the same unexpanded x/y arrays, so switching never changes the data.
WaveformDrawing = Literal["steps", "lines"]
WAVEFORM_DRAWINGS: tuple[WaveformDrawing, ...] = ("steps", "lines")
WAVEFORM_DRAWING_LABELS: dict[WaveformDrawing, str] = {
    "steps": "Steps (hold each sample)",
    "lines": "Lines (join samples directly)",
}
DEFAULT_WAVEFORM_DRAWING: WaveformDrawing = "steps"
_STEP_MODES: dict[WaveformDrawing, str | None] = {"steps": WAVEFORM_STEP_MODE, "lines": None}


def saved_waveform_drawing() -> WaveformDrawing:
    """The waveform drawing chosen in General Settings, or the step default."""
    value = str(
        QSettings().value(settings_keys.APPEARANCE_WAVEFORM_DRAWING, DEFAULT_WAVEFORM_DRAWING)
    )
    return value if value in WAVEFORM_DRAWINGS else DEFAULT_WAVEFORM_DRAWING


def waveform_step_mode(drawing: WaveformDrawing | None = None) -> str | None:
    """pyqtgraph ``stepMode`` for a waveform drawing (the saved one by default)."""
    return _STEP_MODES[drawing if drawing is not None else saved_waveform_drawing()]


class _WaveformDrawingNotifier(QObject):
    changed = Signal(str)


_notifier: _WaveformDrawingNotifier | None = None


def _waveform_drawing_notifier() -> _WaveformDrawingNotifier:
    global _notifier
    if _notifier is None:
        _notifier = _WaveformDrawingNotifier()
    return _notifier


def save_waveform_drawing(drawing: WaveformDrawing) -> None:
    """Persist a waveform drawing and redraw every followed waveform with it."""
    if drawing not in WAVEFORM_DRAWINGS:
        raise ValueError(f"unsupported waveform drawing {drawing!r}")
    changed = drawing != saved_waveform_drawing()
    QSettings().setValue(settings_keys.APPEARANCE_WAVEFORM_DRAWING, drawing)
    if changed:
        _waveform_drawing_notifier().changed.emit(drawing)


def apply_waveform_drawing(
    item: PlotDataItem | PlotCurveItem,
    drawing: WaveformDrawing | None = None,
) -> None:
    """Redraw one waveform curve as steps or lines, keeping its data."""
    mode = waveform_step_mode(drawing)
    if item.opts.get("stepMode") == mode:
        return
    x, y = item.xData, item.yData
    # pyqtgraph replaces the data when stepMode is set alone: resend it.
    if x is None or y is None or len(y) == 0:
        item.setData(stepMode=mode)
    else:
        item.setData(x, y, stepMode=mode)


class _WaveformDrawingFollower(QObject):
    """Child of a curve, so Qt drops the connection when the curve is deleted."""

    def __init__(self, item: PlotDataItem | PlotCurveItem) -> None:
        super().__init__(item)
        self._item = item

    @Slot(str)
    def apply(self, drawing: str) -> None:
        if drawing in WAVEFORM_DRAWINGS:
            apply_waveform_drawing(self._item, drawing)


def follow_waveform_drawing(item: PlotDataItem | PlotCurveItem) -> None:
    """Draw a waveform curve with the saved style now and after every change."""
    apply_waveform_drawing(item)
    follower = _WaveformDrawingFollower(item)
    _waveform_drawing_notifier().changed.connect(follower.apply)


# Fixed size of a frame-only axis: room for the neighbouring axis's end tick
# label (half its text height) without clipping. Being the same for every
# plot, it keeps linked projection plots' view-box edges identical.
FRAME_AXIS_SIZE = 10


def set_frame_only(axis: Any, frame_only: bool) -> None:
    """Hide (or restore) an axis's values and title, keeping its frame line."""
    axis.setStyle(showValues=not frame_only)
    size = FRAME_AXIS_SIZE if frame_only else None
    if axis.orientation in ("top", "bottom"):
        axis.setHeight(size)
    else:
        axis.setWidth(size)
    if frame_only:
        axis.showLabel(False)


def show_frame_axes(plot: Any, *sides: str) -> None:
    """Close the plot frame on ``sides`` (default top and right) without labels.

    These axes mirror the opposite axis, so repeating their tick values and
    title only adds noise. The axis stays shown for the frame line and tick
    marks, at ``FRAME_AXIS_SIZE`` on every plot.
    """
    for side in sides or ("top", "right"):
        plot.showAxis(side)
        set_frame_only(plot.getAxis(side), True)


def style_plot_widget(widget: PlotWidget) -> None:
    """Match the plot surround to Qt while retaining a light data canvas."""
    interface_background = widget.palette().color(QPalette.ColorRole.Window)
    widget.setBackground(interface_background)
    widget.getViewBox().setBackgroundColor(theme.colors().plot_background)


class ModifierZoomViewBox(ViewBox):  # type: ignore[misc]
    """ViewBox with modifier-key axis-locked scrolling.

    * Shift + wheel  → horizontal zoom only
    * Ctrl  + wheel  → vertical zoom only
    * Plain wheel    → default pyqtgraph behaviour (zoom both)
    """

    def wheelEvent(self, ev: Any, axis: int | None = None) -> None:  # noqa: N802
        mods = ev.modifiers()
        if mods & Qt.KeyboardModifier.ShiftModifier:
            axis = 0
        elif mods & Qt.KeyboardModifier.ControlModifier:
            axis = 1
        super().wheelEvent(ev, axis=axis)


class _CountViewBox(ModifierZoomViewBox):
    """Leave a little headroom on growing live histograms to avoid relabelling each tick."""

    live = False
    held_y: tuple[float, float] | None = None

    @override
    def childrenBounds(self, *args: Any, **kwargs: Any) -> Any:
        bounds = super().childrenBounds(*args, **kwargs)
        # Auto-ranging supplies the visible fractions. One-shot zoom-to-fit
        # and manual ranges must still work on the exact data bounds.
        if not self.live or kwargs.get("frac") is None or not self.autoRangeEnabled()[1]:
            return bounds
        y = bounds[1]
        if y is None or y[1] <= y[0]:
            self.held_y = None
            return bounds
        low, high = y
        span = high - low
        held = self.held_y
        if (
            held is None or low < held[0] or high > held[1]
            or span < 0.72 * (held[1] - held[0])
        ):
            self.held_y = held = (low - 0.02 * span, high + 0.12 * span)
        # pyqtgraph adds its own padding in-place.
        bounds[1] = list(held)
        return bounds


class HistogramViewBox(ModifierZoomViewBox):
    """Histogram canvas with its own menu rather than generic plot transforms."""

    def set_histogram_menu(self, menu: QMenu) -> None:
        self._histogram_menu = menu

    def raiseContextMenu(self, ev: Any) -> None:  # noqa: N802
        self._histogram_menu.popup(ev.screenPos().toPoint())


def is_histogram_log_shortcut(event: QEvent) -> bool:
    """Accept L with or without Shift, once per physical key press."""
    return (
        event.type() == QEvent.Type.KeyPress
        and isinstance(event, QKeyEvent)
        and event.key() == Qt.Key.Key_L
        and event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier)
        and not event.isAutoRepeat()
    )


class NLabPlotWidget(PlotWidget):  # type: ignore[misc]
    """PlotWidget that uses ModifierZoomViewBox by default.

    Promote QWidget to this class in Qt Designer with header
    ``nlab.views.plot_viewbox``.
    """

    def __init__(self, parent: QWidget | None = None, *, count_axis: bool = False) -> None:
        view = _CountViewBox() if count_axis else ModifierZoomViewBox()
        super().__init__(parent=parent, viewBox=view)

    def set_live_counts(self, live: bool) -> None:
        view = self.getViewBox()
        if isinstance(view, _CountViewBox):
            view.live = live
            view.held_y = None

    def configure_count_axis(self) -> None:
        """Keep small counts readable even when the histogram is nearly empty."""
        plot = self.getPlotItem()
        plot.getAxis("left").enableAutoSIPrefix(False)
        plot.ctrl.logYCheck.toggled.connect(self._sync_count_axis)

    def _sync_count_axis(self, enabled: bool) -> None:
        plot = self.getPlotItem()
        view = plot.getViewBox()
        if isinstance(view, _CountViewBox):
            view.held_y = None
        # On short plots the automatic ticks can label every log subdivision.
        plot.getAxis("left").setTickSpacing(levels=[(1, 0)] if enabled else None)
        if enabled:
            # Empty bins are gaps on a log axis. Without a starting range,
            # pyqtgraph can use the previous linear span as hundreds of decades.
            view.setYRange(-0.2, 1.3, padding=0)
            view.enableAutoRange(axis="y", enable=True)

    def set_count_log_y(self, enabled: bool) -> None:
        """Rescale counts without losing a manually selected horizontal range."""
        plot = self.getPlotItem()
        if plot.getAxis("left").logMode == enabled:
            return
        view = plot.getViewBox()
        auto_x = view.autoRangeEnabled()[0]
        x_range = view.viewRange()[0]
        plot.setLogMode(y=enabled)  # pyqtgraph enables auto-range on both axes.
        if not auto_x:
            view.setXRange(*x_range, padding=0)


class DraggableScopeCurve(PlotCurveItem):  # type: ignore[misc]
    """Raw Scope trace with a narrow grab area; ordinary plot drags still zoom/pan."""

    drag_started = Signal()
    drag_moved = Signal(float, float)
    drag_finished = Signal(bool)  # True when cancelled.

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("stepMode", waveform_step_mode())
        super().__init__(*args, **kwargs)
        follow_waveform_drawing(self)
        self.setClickable(True, width=14)
        self._drag_enabled = True
        self._drag_origin = None

    def setDragEnabled(self, enabled: bool) -> None:  # noqa: N802
        if not enabled:
            self.cancelDrag()
        self._drag_enabled = enabled
        self.setClickable(enabled, width=14)
        self.unsetCursor()

    def cancelDrag(self) -> None:  # noqa: N802
        if self._drag_origin is not None:
            self._drag_origin = None
            self.unsetCursor()
            self.drag_finished.emit(True)

    def hoverEvent(self, ev: Any) -> None:  # noqa: N802
        if self._drag_origin is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif (
            self._drag_enabled
            and not ev.isExit()
            and self.mouseShape().contains(ev.pos())
            and ev.acceptDrags(Qt.MouseButton.LeftButton)
        ):
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def mouseDragEvent(self, ev: Any) -> None:  # noqa: N802
        if not self._drag_enabled or ev.button() != Qt.MouseButton.LeftButton:
            return
        if ev.isStart():
            if not self.mouseShape().contains(ev.buttonDownPos()):
                return
            self._drag_origin = ev.buttonDownPos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.drag_started.emit()
        if self._drag_origin is None:
            return
        ev.accept()
        delta = ev.pos() - self._drag_origin
        self.drag_moved.emit(float(delta.x()), float(delta.y()))
        if ev.isFinish():
            self._drag_origin = None
            self.unsetCursor()
            self.drag_finished.emit(False)

    def mouseClickEvent(self, ev: Any) -> None:  # noqa: N802
        if self._drag_origin is not None and ev.button() == Qt.MouseButton.RightButton:
            ev.accept()
            self.cancelDrag()
            return
        super().mouseClickEvent(ev)
