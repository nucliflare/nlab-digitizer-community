"""Modeless multi-spectrum MCA energy-calibration workspace."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QIODevice, QSaveFile, QSettings, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nlab import settings_keys
from nlab.analysis.compton_edge import COMPTON_EDGE_POINT_SOURCE
from nlab.analysis.energy_calibration import (
    CalibrationModel,
    CalibrationPeakFit,
    CalibrationPoint,
    CalibrationPointTransfer,
    EnergyCalibration,
    EnergyUnit,
    FingerprintValue,
    SpectrumSnapshot,
    fit_calibration_peak,
    fit_energy_calibration,
)
from nlab.views import theme
from nlab.views.background_task import BackgroundTask, export_report
from nlab.views.plot_viewbox import ModifierZoomViewBox
from nlab.views.tooltips import wrap_widget_tooltips
from nlab.views.window_flags import make_tool_window
from nlab.views.workbench_menu import WorkbenchMenuBar

if TYPE_CHECKING:
    from nlab.controllers.mca_controller import MCAController

_COL_POINT = 0
_COL_LABEL = 1
_COL_SOURCE = 2
_COL_SEED = 3
_COL_CENTROID = 4
_COL_ENERGY = 5
_COL_RESIDUAL = 6
_COL_ENABLED = 7
_OVERLAY_COLORS = ("#1f77b4", "#d28b38", "#648b71", "#7353a6", "#a66f6f")
_FIT_COLORS = ("#2a9d8f", "#7c3aed", "#e76f51", "#0891b2", "#ca8a04")


@dataclass
class _DraftPoint:
    point_id: str
    seed_channel: float
    channel: float
    energy_kev: float | None
    label: str
    source: str
    fingerprint: dict[str, FingerprintValue]
    snapshot_id: str | None = None
    peak_fit: CalibrationPeakFit | None = None
    enabled: bool = True
    locked: bool = False
    line: pg.InfiniteLine | None = None
    centroid_line: pg.InfiniteLine | None = None
    fit_curve: pg.PlotDataItem | None = None
    residual_curve: pg.PlotDataItem | None = None


@dataclass
class _Workspace:
    snapshots: list[SpectrumSnapshot] = field(default_factory=list)
    points: list[_DraftPoint] = field(default_factory=list)
    model: CalibrationModel = "linear"
    fit: EnergyCalibration | None = None
    dirty: bool = False
    show_peak_fits: bool = False
    energy_unit: EnergyUnit = "keV"
    half_width: float = 300.0


def _write_draft(path: Path, payload: dict[str, object]) -> None:
    encoded = json.dumps(payload, allow_nan=False, default=_array_values).encode("utf-8")
    target = QSaveFile(str(path))
    if (not target.open(QIODevice.OpenModeFlag.WriteOnly)
            or target.write(encoded) != len(encoded) or not target.commit()):
        raise OSError(target.errorString())


def _array_values(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported draft data: {type(value).__name__}")


def _fingerprint(value: object) -> dict[str, FingerprintValue]:
    if not isinstance(value, dict) or not all(
        isinstance(v, (bool, int, float, str)) for v in value.values()
    ):
        raise ValueError("Invalid MCA settings fingerprint")
    return dict(value)


def _read_draft(path: Path, channel: int) -> _Workspace:
    """Restore only inputs. Recompute derived fits and leave applied calibration alone."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["format"] != "nlab-calibration-draft-v1" or data["channel"] != channel:
        raise ValueError(f"Expected an energy calibration draft for channel {channel}")
    model, unit, width = data["model"], data["unit"], float(data["half_width"])
    if (model not in ("linear", "quadratic") or unit not in ("keV", "keVee")
            or not 6 <= width <= 500):
        raise ValueError("Invalid calibration model, energy unit or centroid width")
    draft = _Workspace(model=model, energy_unit=unit, half_width=width, dirty=True)
    by_id: dict[str, SpectrumSnapshot] = {}
    for item in data["spectra"]:
        counts = np.asarray(item.pop("counts"))
        if (counts.ndim != 1 or not 0 < counts.size <= 16384 or counts.dtype.kind not in "iu"
                or counts.min() < 0 or counts.max() > np.iinfo(np.uint32).max):
            raise ValueError("Invalid draft spectrum counts")
        snapshot = SpectrumSnapshot(counts=counts.astype(np.uint32), **item)
        if (snapshot.channel != channel or not isinstance(snapshot.snapshot_id, str)
                or not snapshot.snapshot_id or snapshot.snapshot_id in by_id
                or not isinstance(snapshot.label, str)
                or not isinstance(snapshot.elapsed_s, (int, float))
                or not np.isfinite(snapshot.elapsed_s)):
            raise ValueError("Invalid spectrum channel, source or time")
        _fingerprint(snapshot.fingerprint)
        snapshot.counts.setflags(write=False)
        draft.snapshots.append(snapshot)
        by_id[snapshot.snapshot_id] = snapshot
    for point in data["points"]:
        seed = float(point["seed_channel"])
        energy = None if point["energy_kev"] is None else float(point["energy_kev"])
        sid = point["snapshot_id"]
        fingerprint = _fingerprint(point["fingerprint"])
        if (not 0 <= seed <= 16383 or (energy is not None and not np.isfinite(energy))
                or not isinstance(point["enabled"], bool) or not isinstance(point["locked"], bool)
                or (sid is not None and (
                    sid not in by_id or by_id[sid].fingerprint != fingerprint
                ))):
            raise ValueError("Invalid calibration point or source settings")
        draft.points.append(_DraftPoint(
            point_id=uuid4().hex, seed_channel=seed, channel=seed, energy_kev=energy,
            label=str(point["label"]), source=str(point["source"]), fingerprint=fingerprint,
            snapshot_id=sid, enabled=point["enabled"], locked=point["locked"],
        ))
    return draft


class EnergyCalibrationDialog(QDialog):
    """Fit one active channel-to-keV (or keVee) mapping from one or more spectra."""

    compton_fit_requested = Signal(object)
    """Emits a list of spectra to fit for Compton edges in the peak-analysis workbench."""

    def __init__(
        self,
        controllers: list[MCAController],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        make_tool_window(self)
        self._report_task = BackgroundTask(self)
        self._draft_task = BackgroundTask(self)
        self.setWindowTitle("MCA Energy Calibration")
        self.resize(1320, 680)
        self.setMinimumSize(1050, 600)
        self.setModal(False)
        self._controllers = {controller.channel: controller for controller in controllers}
        self._workspaces: dict[int, _Workspace] = {}
        self._building_table = False
        self._allow_close = False
        self._build_ui()
        for channel in sorted(self._controllers):
            controller = self._controllers[channel]
            label = getattr(controller, "channel_label", f"CH{channel}")
            self.channel_combo.addItem(f"MCA {label}", channel)
            self._workspaces[channel] = self._workspace_from_applied(
                self._controllers[channel].energy_calibration
            )
        self._connect_signals()
        self._show_channel()
        if self._controllers:
            self._load_current(replace=True, show_error=False)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self.menu_bar = WorkbenchMenuBar(self)
        root.setMenuBar(self.menu_bar)
        self.file_menu = self.menu_bar.menu("&File")
        self.analysis_menu = self.menu_bar.menu("&Analysis")
        self.view_menu = self.menu_bar.menu("&View")
        self.menu_bar.add_guide("energy-calibration")
        instructions = QLabel(
            "Copy one or more spectra measured with the same MCA energy settings. "
            "Double-click a peak to add a draggable reference line, then enter its "
            "known energy. Applying calibration changes presentation and metadata only; "
            "raw histogram channels remain unchanged.",
            self,
        )
        instructions.setWordWrap(True)
        root.addWidget(instructions)

        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Calibrate:", self))
        self.channel_combo = QComboBox(self)
        source_row.addWidget(self.channel_combo)
        self.replace_action = self.menu_bar.command(self.file_menu, "Replace with current spectrum")
        self.overlay_action = self.menu_bar.command(self.file_menu, "Add current as overlay")
        self.file_menu.addSeparator()
        self.open_draft_action = self.menu_bar.command(self.file_menu, "Open draft…")
        self.save_draft_action = self.menu_bar.command(self.file_menu, "Save draft…")
        self.file_menu.addSeparator()
        source_row.addStretch(1)
        root.addLayout(source_row)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.plot_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.plot = pg.PlotWidget(self.plot_splitter, viewBox=ModifierZoomViewBox())
        self.plot.setMinimumHeight(260)
        self.plot.setBackground(theme.colors().plot_background)
        self.plot.setLabel("bottom", "MCA channel")
        self.plot.setLabel("left", "Counts")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.legend = self.plot.addLegend()
        self.plot_splitter.addWidget(self.plot)

        self.residual_plot = pg.PlotWidget(
            self.plot_splitter,
            viewBox=ModifierZoomViewBox(),
        )
        self.residual_plot.setMinimumHeight(120)
        self.residual_plot.setMaximumHeight(220)
        self.residual_plot.setBackground(theme.colors().plot_background)
        self.residual_plot.setLabel("left", "Fit residual", units="counts")
        self.residual_plot.setLabel("bottom", "MCA channel")
        self.residual_plot.showGrid(x=True, y=True, alpha=0.2)
        self.residual_plot.getPlotItem().setXLink(self.plot.getPlotItem())
        self.residual_legend = self.residual_plot.addLegend()
        self._reset_residual_plot()
        self.plot_splitter.addWidget(self.residual_plot)
        self.plot_splitter.setStretchFactor(0, 4)
        self.plot_splitter.setStretchFactor(1, 1)
        self.plot_splitter.setSizes([480, 150])
        splitter.addWidget(self.plot_splitter)

        side = QWidget(self)
        side.setMinimumWidth(400)
        side.setMaximumWidth(600)
        side_layout = QVBoxLayout(side)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Fit model:", self))
        self.model_combo = QComboBox(self)
        self.model_combo.addItem("Linear", "linear")
        self.model_combo.addItem("Quadratic", "quadratic")
        model_row.addWidget(self.model_combo)
        model_row.addWidget(QLabel("Centroid half-width:", self))
        self.centroid_half_width = QDoubleSpinBox(self)
        self.centroid_half_width.setRange(6.0, 500.0)
        self.centroid_half_width.setDecimals(1)
        self.centroid_half_width.setValue(300.0)
        self.centroid_half_width.setSuffix(" ch")
        model_row.addWidget(self.centroid_half_width)
        model_row.addStretch(1)
        side_layout.addLayout(model_row)

        self.table = QTableWidget(0, 8, self)
        self.table.setHorizontalHeaderLabels(
            [
                "Point",
                "Label",
                "Spectrum",
                "Seed ch.",
                "Centroid ch.",
                "Energy [keV]",
                "Residual",
                "Use",
            ]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        header = self.table.horizontalHeader()
        header.setStretchLastSection(False)
        for column in range(self.table.columnCount()):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(_COL_SOURCE, QHeaderView.ResizeMode.Stretch)
        # Compact value columns, but never narrower than their own header:
        # the header's size hint follows the active font and theme padding.
        # The energy column is sized for its longest (keVee) caption.
        energy_header = self.table.horizontalHeaderItem(_COL_ENERGY)
        if energy_header is not None:
            energy_header.setText("Energy [keVee]")
        for column, width in (
            (_COL_POINT, 32),
            (_COL_LABEL, 36),
            (_COL_SEED, 50),
            (_COL_CENTROID, 60),
            (_COL_ENERGY, 60),
            (_COL_RESIDUAL, 48),
            (_COL_ENABLED, 28),
        ):
            self.table.setColumnWidth(column, max(width, header.sectionSizeHint(column)))
        if energy_header is not None:
            energy_header.setText("Energy [keV]")
        # Keep every column visible at the dialog's minimum size: the panel is
        # never narrower than the fixed columns plus a usable Spectrum column.
        margins = side_layout.contentsMargins()
        columns_width = sum(
            self.table.columnWidth(column)
            for column in range(self.table.columnCount())
            if column != _COL_SOURCE
        )
        needed = (
            columns_width
            + header.sectionSizeHint(_COL_SOURCE)
            + 2 * self.table.frameWidth()
            + margins.left()
            + margins.right()
        )
        side.setMinimumWidth(max(400, needed))
        side.setMaximumWidth(max(600, needed))
        side_layout.addWidget(self.table, 1)

        self.add_action = self.menu_bar.command(self.analysis_menu, "Add point")
        self.remove_action = self.menu_bar.command(self.analysis_menu, "Remove selected points")
        self.clear_points_action = self.menu_bar.command(self.analysis_menu, "Clear points")
        self.compton_action = self.menu_bar.command(
            self.analysis_menu, "Fit Compton edges in workbench...",
        )
        self.compton_action.setToolTip(
            "For organic scintillators: open the copied spectra in the MCA Peak Analysis "
            "Workbench and fit Klein–Nishina Compton edges. The edges return here as "
            "fixed points in keVee."
        )
        self.analysis_menu.addSeparator()

        self.fit_status = QLabel("Add at least two calibration points.", self)
        self.fit_status.setWordWrap(True)
        self.fit_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        side_layout.addWidget(self.fit_status)
        splitter.addWidget(side)
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([820, 470])
        root.addWidget(splitter, 1)

        self.snapshot_status = QLabel("No spectrum copied.", self)
        self.snapshot_status.setWordWrap(True)
        root.addWidget(self.snapshot_status)
        self.apply_action = self.menu_bar.command(
            self.analysis_menu, "Apply calibration", enabled=False,
        )
        self.clear_calibration_action = self.menu_bar.command(
            self.analysis_menu, "Clear applied calibration",
        )
        self.report_action = self.menu_bar.command(
            self.file_menu, "Download report...", enabled=False, shortcut="Ctrl+S",
        )
        self.file_menu.addSeparator()
        self.close_action = self.menu_bar.command(
            self.file_menu, "Close workspace", shortcut="Ctrl+W",
        )
        self.reset_zoom_action = self.menu_bar.command(self.view_menu, "Reset plot zoom")
        self.reset_zoom_action.triggered.connect(self._reset_plot_zoom)
        wrap_widget_tooltips(self)

    def _reset_plot_zoom(self) -> None:
        self.plot.autoRange()
        self.residual_plot.autoRange()

    def _connect_signals(self) -> None:
        self.channel_combo.currentIndexChanged.connect(self._show_channel)
        self.replace_action.triggered.connect(lambda: self._load_current(replace=True))
        self.overlay_action.triggered.connect(lambda: self._load_current(replace=False))
        self.model_combo.currentIndexChanged.connect(self._model_changed)
        self.centroid_half_width.valueChanged.connect(self._centroid_width_changed)
        self.add_action.triggered.connect(lambda: self._add_point())
        self.remove_action.triggered.connect(self._remove_selected)
        self.clear_points_action.triggered.connect(self._clear_points)
        self.table.cellChanged.connect(self._table_changed)
        self.apply_action.triggered.connect(self._apply)
        self.clear_calibration_action.triggered.connect(self._clear_applied)
        self.report_action.triggered.connect(self._download_report)
        self.save_draft_action.triggered.connect(self._save_draft)
        self.open_draft_action.triggered.connect(self._open_draft)
        self.close_action.triggered.connect(self.reject)
        self.compton_action.triggered.connect(self._request_compton_fit)
        self.plot.scene().sigMouseClicked.connect(self._plot_clicked)

    def _workspace_from_applied(self, calibration: EnergyCalibration | None) -> _Workspace:
        if calibration is None:
            return _Workspace()
        points = [
            _DraftPoint(
                point_id=uuid4().hex,
                seed_channel=point.channel,
                channel=point.channel,
                energy_kev=point.energy_kev,
                label=point.label,
                source=point.source or "Saved calibration",
                fingerprint=dict(calibration.fingerprint),
                enabled=point.enabled,
                locked=point.source.startswith(COMPTON_EDGE_POINT_SOURCE),
            )
            for point in calibration.points
        ]
        return _Workspace(
            points=points,
            model=calibration.model,
            fit=calibration,
            energy_unit=calibration.energy_unit,
        )

    def _channel(self) -> int | None:
        value = self.channel_combo.currentData()
        return int(value) if value is not None else None

    def _workspace(self) -> _Workspace | None:
        channel = self._channel()
        return self._workspaces.get(channel) if channel is not None else None

    def _controller(self) -> MCAController | None:
        channel = self._channel()
        return self._controllers.get(channel) if channel is not None else None

    def _show_channel(self, *_args: object) -> None:
        workspace = self._workspace()
        enabled = workspace is not None
        for action in (
            self.replace_action, self.overlay_action, self.add_action, self.compton_action,
            self.save_draft_action, self.open_draft_action,
        ):
            action.setEnabled(enabled)
        if workspace is None:
            self.plot.clear()
            self._reset_residual_plot()
            self.table.setRowCount(0)
            self.snapshot_status.setText("No MCA channel is available.")
            return
        with QSignalBlocker(self.centroid_half_width):
            self.centroid_half_width.setValue(workspace.half_width)
        model_index = self.model_combo.findData(workspace.model)
        self.model_combo.blockSignals(True)
        self.model_combo.setCurrentIndex(model_index)
        self.model_combo.blockSignals(False)
        self._render_workspace()
        self._refit()

    def _load_current(self, *, replace: bool, show_error: bool = True) -> None:
        controller = self._controller()
        workspace = self._workspace()
        if controller is None or workspace is None:
            return
        try:
            snapshot = controller.spectrum_snapshot()
        except RuntimeError as exc:
            self.snapshot_status.setText(str(exc))
            if show_error:
                QMessageBox.information(self, "Energy Calibration", str(exc))
            return
        if not replace and workspace.snapshots:
            reference = workspace.snapshots[0].fingerprint
            if snapshot.fingerprint != reference:
                QMessageBox.warning(
                    self,
                    "Incompatible Spectrum",
                    "The new spectrum used different MCA energy-processing settings and "
                    "cannot be overlaid with the current calibration spectra.",
                )
                return
        if replace:
            workspace.snapshots = [snapshot]
            for point in workspace.points:
                point.source = snapshot.label
                point.fingerprint = dict(snapshot.fingerprint)
                point.snapshot_id = snapshot.snapshot_id
                point.peak_fit = None
        else:
            workspace.snapshots.append(snapshot)
        workspace.show_peak_fits = False
        self._render_workspace()
        self._refit()
        state = "live, non-atomic snapshot" if snapshot.live else "stopped snapshot"
        self.snapshot_status.setText(
            f"{len(workspace.snapshots)} spectrum/spectra loaded; newest is a {state}, "
            f"elapsed {snapshot.elapsed_s:.1f} s. Existing reference points were preserved."
        )

    def _render_workspace(self) -> None:
        workspace = self._workspace()
        if workspace is None:
            return
        self.plot.clear()
        self.legend.clear()
        self._reset_residual_plot()
        for index, snapshot in enumerate(workspace.snapshots):
            color = _OVERLAY_COLORS[index % len(_OVERLAY_COLORS)]
            x = np.arange(len(snapshot.counts) + 1, dtype=np.float64)
            self.plot.plot(
                x,
                snapshot.counts,
                stepMode="center",
                pen=pg.mkPen(color, width=1.2),
                name=snapshot.label,
            )
        for index, point in enumerate(workspace.points):
            point.fit_curve = None
            point.residual_curve = None
            if workspace.show_peak_fits and point.peak_fit is not None:
                color = _FIT_COLORS[index % len(_FIT_COLORS)]
                point.fit_curve = self.plot.plot(
                    point.peak_fit.x,
                    point.peak_fit.best_fit,
                    pen=pg.mkPen(color, width=2.0),
                    name=f"P{index + 1} Gaussian fit",
                )
                point.residual_curve = self.residual_plot.plot(
                    point.peak_fit.x,
                    point.peak_fit.observed - point.peak_fit.best_fit,
                    pen=pg.mkPen(color, width=1.2),
                    name=f"P{index + 1}",
                )
            color = "#7353a6" if point.locked else "#a66f6f"
            line = pg.InfiniteLine(
                pos=point.seed_channel,
                angle=90,
                movable=not point.locked,
                pen=pg.mkPen(
                    color,
                    width=1.5,
                    style=Qt.PenStyle.DashDotLine if point.locked else Qt.PenStyle.DashLine,
                ),
                hoverPen=pg.mkPen("#c17c7c", width=2),
                label=f"P{index + 1}",
                labelOpts={"color": color, "position": 0.95},
            )
            if point.locked:
                line.setToolTip(
                    "Fixed point from a Compton-edge fit. Refit it in the MCA Peak Analysis "
                    "Workbench to change its position."
                )
            line.setBounds((0, 16_383))
            line.sigPositionChanged.connect(
                lambda moved, point_id=point.point_id: self._line_moved(
                    point_id, moved, refit=False
                )
            )
            line.sigPositionChangeFinished.connect(
                lambda moved, point_id=point.point_id: self._line_moved(
                    point_id, moved, refit=True
                )
            )
            self.plot.addItem(line)
            point.line = line
        self._rebuild_table()

    def _reset_residual_plot(self) -> None:
        self.residual_plot.clear()
        self.residual_legend.clear()
        self.residual_plot.addLine(y=0.0, pen=pg.mkPen("#64748b", width=1.0))

    def _plot_clicked(self, event: object) -> None:
        double = getattr(event, "double", None)
        if not callable(double) or not double():
            return
        scene_pos = event.scenePos()  # type: ignore[attr-defined]
        if not self.plot.plotItem.sceneBoundingRect().contains(scene_pos):
            return
        position = self.plot.plotItem.vb.mapSceneToView(scene_pos)
        self._add_point(float(position.x()))

    def _add_point(self, channel: float | None = None) -> None:
        workspace = self._workspace()
        if workspace is None:
            return
        snapshot = workspace.snapshots[-1] if workspace.snapshots else None
        if channel is None:
            if snapshot is not None and len(snapshot.counts):
                channel = float(np.argmax(snapshot.counts))
            else:
                channel = 0.0
        workspace.points.append(
            _DraftPoint(
                point_id=uuid4().hex,
                seed_channel=float(np.clip(channel, 0, 16_383)),
                channel=float(np.clip(channel, 0, 16_383)),
                energy_kev=None,
                label="",
                source=snapshot.label if snapshot is not None else "Manual",
                fingerprint=(
                    dict(snapshot.fingerprint)
                    if snapshot is not None
                    else self._controller().energy_calibration_fingerprint()  # type: ignore[union-attr]
                ),
                snapshot_id=snapshot.snapshot_id if snapshot is not None else None,
            )
        )
        workspace.dirty = True
        workspace.show_peak_fits = False
        self._render_workspace()
        self._refit()

    def _line_moved(
        self,
        point_id: str,
        line: pg.InfiniteLine,
        *,
        refit: bool,
    ) -> None:
        workspace = self._workspace()
        if workspace is None:
            return
        for row, point in enumerate(workspace.points):
            if point.point_id != point_id:
                continue
            point.seed_channel = float(np.clip(line.value(), 0, 16_383))
            point.channel = point.seed_channel
            point.peak_fit = None
            if point.centroid_line is not None:
                try:
                    self.plot.removeItem(point.centroid_line)
                except RuntimeError:
                    pass
                point.centroid_line = None
            if point.fit_curve is not None:
                try:
                    self.plot.removeItem(point.fit_curve)
                except RuntimeError:
                    pass
                point.fit_curve = None
            if point.residual_curve is not None:
                try:
                    self.residual_plot.removeItem(point.residual_curve)
                except RuntimeError:
                    pass
                point.residual_curve = None
            workspace.dirty = True
            workspace.show_peak_fits = False
            item = self.table.item(row, _COL_SEED)
            if item is not None:
                self._building_table = True
                item.setText(f"{point.seed_channel:.3f}")
                centroid_item = self.table.item(row, _COL_CENTROID)
                if centroid_item is not None:
                    centroid_item.setText("")
                self._building_table = False
            if refit:
                self._refit()
            return

    def _rebuild_table(self) -> None:
        workspace = self._workspace()
        if workspace is None:
            return
        self._building_table = True
        energy_header = self.table.horizontalHeaderItem(_COL_ENERGY)
        if energy_header is not None:
            energy_header.setText(f"Energy [{workspace.energy_unit}]")
            energy_header.setToolTip(
                "Electron-equivalent light output (keVee)"
                if workspace.energy_unit == "keVee"
                else "Reference photon energy in keV"
            )
        self.table.setRowCount(len(workspace.points))
        for row, point in enumerate(workspace.points):
            point_item = QTableWidgetItem(f"P{row + 1}")
            point_item.setFlags(point_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, _COL_POINT, point_item)
            self.table.setItem(row, _COL_LABEL, QTableWidgetItem(point.label))
            source_item = QTableWidgetItem(point.source)
            source_item.setFlags(source_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, _COL_SOURCE, source_item)
            seed_item = QTableWidgetItem(f"{point.seed_channel:.3f}")
            if point.locked:
                seed_item.setFlags(seed_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                seed_item.setToolTip("Fixed Compton-edge position")
            self.table.setItem(row, _COL_SEED, seed_item)
            centroid = QTableWidgetItem(
                "" if point.peak_fit is None else f"{point.channel:.4f}"
            )
            centroid.setFlags(centroid.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, _COL_CENTROID, centroid)
            self.table.setItem(
                row,
                _COL_ENERGY,
                QTableWidgetItem("" if point.energy_kev is None else f"{point.energy_kev:.6g}"),
            )
            residual = QTableWidgetItem("")
            residual.setFlags(residual.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, _COL_RESIDUAL, residual)
            enabled = QTableWidgetItem()
            enabled.setFlags(
                (enabled.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                & ~Qt.ItemFlag.ItemIsEditable
            )
            enabled.setCheckState(
                Qt.CheckState.Checked if point.enabled else Qt.CheckState.Unchecked
            )
            self.table.setItem(row, _COL_ENABLED, enabled)
        self._building_table = False

    def _table_changed(self, row: int, column: int) -> None:
        if self._building_table:
            return
        workspace = self._workspace()
        if workspace is None or not 0 <= row < len(workspace.points):
            return
        point = workspace.points[row]
        item = self.table.item(row, column)
        if item is None:
            return
        try:
            if column == _COL_LABEL:
                point.label = item.text().strip()
            elif column == _COL_SEED:
                point.seed_channel = float(item.text())
                if not 0 <= point.seed_channel <= 16_383:
                    raise ValueError("channel must be within 0-16383")
                point.channel = point.seed_channel
                point.peak_fit = None
                if point.line is not None:
                    point.line.blockSignals(True)
                    point.line.setValue(point.seed_channel)
                    point.line.blockSignals(False)
            elif column == _COL_ENERGY:
                text = item.text().strip()
                point.energy_kev = None if not text else float(text)
                if point.energy_kev is not None and point.energy_kev < 0:
                    raise ValueError("energy cannot be negative")
            elif column == _COL_ENABLED:
                point.enabled = item.checkState() == Qt.CheckState.Checked
        except (TypeError, ValueError) as exc:
            self.fit_status.setText(f"Invalid calibration point: {exc}")
            self._rebuild_table()
            return
        workspace.dirty = True
        workspace.show_peak_fits = False
        self._refit()

    def _model_changed(self) -> None:
        workspace = self._workspace()
        if workspace is None:
            return
        workspace.model = str(self.model_combo.currentData())  # type: ignore[assignment]
        workspace.dirty = True
        workspace.show_peak_fits = False
        self._refit()

    def _centroid_width_changed(self) -> None:
        workspace = self._workspace()
        if workspace is not None:
            workspace.half_width = self.centroid_half_width.value()
            workspace.dirty = True
            workspace.show_peak_fits = False
        self._refit()

    def _calibration_points(self, workspace: _Workspace) -> tuple[CalibrationPoint, ...]:
        return tuple(
            CalibrationPoint(
                channel=point.channel,
                energy_kev=point.energy_kev,
                label=point.label,
                source=point.source,
                enabled=point.enabled,
            )
            for point in workspace.points
            if point.energy_kev is not None
        )

    def _refit(self) -> None:
        workspace = self._workspace()
        controller = self._controller()
        if workspace is None or controller is None:
            self.apply_action.setEnabled(False)
            self.report_action.setEnabled(False)
            return
        centroid_errors = self._fit_centroids(workspace)
        self._update_centroid_display(workspace)
        if centroid_errors:
            workspace.fit = None
            self.fit_status.setText(" ".join(centroid_errors))
            self.apply_action.setEnabled(False)
            self.report_action.setEnabled(False)
            self._update_residuals()
            return
        complete_enabled = [
            point for point in workspace.points if point.enabled and point.energy_kev is not None
        ]
        if any(point.enabled and point.energy_kev is None for point in workspace.points):
            workspace.fit = None
            self.fit_status.setText("Enter an expected energy for every enabled reference point.")
            self.apply_action.setEnabled(False)
            self.report_action.setEnabled(False)
            self._update_residuals()
            return
        fingerprints = {tuple(sorted(point.fingerprint.items())) for point in complete_enabled}
        if len(fingerprints) > 1:
            workspace.fit = None
            self.fit_status.setText(
                "Enabled points came from incompatible MCA settings; remove or disable "
                "points from one configuration."
            )
            self.apply_action.setEnabled(False)
            self.report_action.setEnabled(False)
            self._update_residuals()
            return
        fingerprint = dict(complete_enabled[0].fingerprint) if complete_enabled else {}
        try:
            workspace.fit = fit_energy_calibration(
                self._calibration_points(workspace),
                model=workspace.model,
                fingerprint=fingerprint,
                energy_unit=workspace.energy_unit,
            )
        except ValueError as exc:
            workspace.fit = None
            self.fit_status.setText(str(exc))
            self.apply_action.setEnabled(False)
            self.report_action.setEnabled(False)
            self._update_residuals()
            return
        calibration = workspace.fit
        coefficient_text = ", ".join(f"{value:.8g}" for value in calibration.coefficients_kev)
        stale = not calibration.settings_compatible(
            controller.energy_calibration_fingerprint(),
            allow_binning_rescale=True,
        )
        warning = " Settings differ from the source spectra; Apply is disabled." if stale else ""
        unit = calibration.energy_unit
        span_note = self._compton_span_note(workspace)
        self.fit_status.setText(
            f"{calibration.model.capitalize()} fit coefficients [{unit}]: {coefficient_text}. "
            f"RMS residual {calibration.rms_residual_kev:.4g} {unit}; maximum "
            f"{calibration.max_residual_kev:.4g} {unit}.{warning}{span_note}"
        )
        self.apply_action.setEnabled(not stale)
        self.report_action.setEnabled(True)
        self._update_residuals()

    def _fit_centroids(self, workspace: _Workspace) -> list[str]:
        snapshots = {snapshot.snapshot_id: snapshot for snapshot in workspace.snapshots}
        errors: list[str] = []
        half_width = self.centroid_half_width.value()
        for index, point in enumerate(workspace.points, start=1):
            point.channel = point.seed_channel
            snapshot = snapshots.get(point.snapshot_id or "")
            if snapshot is None or not point.enabled:
                point.peak_fit = None
                continue
            if (
                point.peak_fit is not None
                and point.peak_fit.half_width == half_width
                and (
                    point.peak_fit.seed_channel == point.seed_channel
                    or (
                        workspace.show_peak_fits
                        and point.peak_fit.centroid_channel == point.seed_channel
                    )
                )
            ):
                point.channel = point.peak_fit.centroid_channel
                continue
            try:
                point.peak_fit = fit_calibration_peak(
                    snapshot,
                    point.seed_channel,
                    half_width=half_width,
                )
            except ValueError as exc:
                errors.append(f"P{index} Gaussian centroid fit failed: {exc}")
                continue
            point.channel = point.peak_fit.centroid_channel
        return errors

    def _update_centroid_display(self, workspace: _Workspace) -> None:
        self._building_table = True
        for row, point in enumerate(workspace.points):
            item = self.table.item(row, _COL_CENTROID)
            if item is not None:
                item.setText("" if point.peak_fit is None else f"{point.channel:.4f}")
            if point.centroid_line is not None:
                try:
                    self.plot.removeItem(point.centroid_line)
                except RuntimeError:
                    pass
                point.centroid_line = None
            if not workspace.show_peak_fits and point.fit_curve is not None:
                try:
                    self.plot.removeItem(point.fit_curve)
                except RuntimeError:
                    pass
                point.fit_curve = None
            if not workspace.show_peak_fits and point.residual_curve is not None:
                try:
                    self.residual_plot.removeItem(point.residual_curve)
                except RuntimeError:
                    pass
                point.residual_curve = None
            if point.peak_fit is not None and not workspace.show_peak_fits:
                centroid_line = pg.InfiniteLine(
                    pos=point.channel,
                    angle=90,
                    movable=False,
                    pen=pg.mkPen("#2a9d8f", width=1.5),
                    label=f"C{row + 1}",
                    labelOpts={"color": "#2a9d8f", "position": 0.85},
                )
                self.plot.addItem(centroid_line)
                point.centroid_line = centroid_line
        self._building_table = False

    def _update_residuals(self) -> None:
        workspace = self._workspace()
        if workspace is None:
            return
        calibration = workspace.fit
        self._building_table = True
        for row, point in enumerate(workspace.points):
            item = self.table.item(row, _COL_RESIDUAL)
            if item is None:
                continue
            if calibration is None or point.energy_kev is None or not point.enabled:
                item.setText("")
            else:
                residual = point.energy_kev - float(calibration.energy(point.channel))
                item.setText(f"{residual:+.4g}")
        self._building_table = False

    def _remove_selected(self) -> None:
        workspace = self._workspace()
        if workspace is None:
            return
        rows = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            del workspace.points[row]
        if not workspace.points:
            workspace.energy_unit = "keV"
        if rows:
            workspace.dirty = True
            workspace.show_peak_fits = False
            self._render_workspace()
            self._refit()

    def _clear_points(self) -> None:
        workspace = self._workspace()
        if workspace is None or not workspace.points:
            return
        workspace.points.clear()
        workspace.fit = None
        workspace.energy_unit = "keV"
        workspace.dirty = True
        workspace.show_peak_fits = False
        self._render_workspace()
        self._refit()

    def _apply(self) -> None:
        workspace = self._workspace()
        controller = self._controller()
        if workspace is None or controller is None or workspace.fit is None:
            return
        if not workspace.fit.settings_compatible(
            controller.energy_calibration_fingerprint(),
            allow_binning_rescale=True,
        ):
            QMessageBox.warning(
                self,
                "Stale Calibration",
                "The MCA energy-processing settings changed after the source spectra "
                "were copied. Restore those settings or acquire new spectra.",
            )
            return
        controller.apply_energy_calibration(workspace.fit)
        for point in workspace.points:
            if point.peak_fit is not None:
                point.seed_channel = point.channel
        workspace.show_peak_fits = True
        workspace.dirty = False
        self._render_workspace()
        self._update_centroid_display(workspace)
        self.snapshot_status.setText(
            f"Applied {workspace.fit.model} energy calibration ({workspace.fit.energy_unit}) "
            f"to MCA {getattr(controller, 'channel_label', f'CH{controller.channel}')}. "
            "Raw channels were not modified."
        )

    def _clear_applied(self) -> None:
        controller = self._controller()
        workspace = self._workspace()
        if controller is None or workspace is None:
            return
        controller.clear_energy_calibration()
        workspace.show_peak_fits = False
        self._render_workspace()
        self._refit()
        self.snapshot_status.setText(
            "Cleared the applied calibration from MCA "
            f"{getattr(controller, 'channel_label', f'CH{controller.channel}')}."
        )

    def _save_draft(self) -> None:
        workspace = self._workspace()
        if workspace is None or self._draft_task.busy:
            return
        name, _ = QFileDialog.getSaveFileName(
            self, "Save calibration draft", f"calibration_ch{self._channel()}.json",
            "Calibration draft (*.json)",
        )
        if not name:
            return
        path = Path(name)
        if not path.suffix:
            path = path.with_suffix(".json")
        # Capture editable fields now. The snapshot arrays are immutable.
        payload: dict[str, object] = {
            "format": "nlab-calibration-draft-v1", "channel": self._channel(),
            "unit": workspace.energy_unit, "model": workspace.model,
            "half_width": workspace.half_width,
            "spectra": [vars(snapshot).copy() for snapshot in workspace.snapshots],
            "points": [
                dict(seed_channel=p.seed_channel, energy_kev=p.energy_kev, label=p.label,
                     source=p.source, snapshot_id=p.snapshot_id, fingerprint=dict(p.fingerprint),
                     enabled=p.enabled, locked=p.locked)
                for p in workspace.points
            ],
        }
        self._draft_task.start(
            lambda _stop: _write_draft(path, payload),
            lambda _: self.snapshot_status.setText(f"Saved editable draft to {path}"),
            self._draft_error,
        )

    def _draft_error(self, message: str) -> None:
        self.snapshot_status.setText(f"Calibration draft failed: {message}")

    def _open_draft(self) -> None:
        channel = self._channel()
        if channel is None or self._draft_task.busy:
            return
        name, _ = QFileDialog.getOpenFileName(
            self, "Open calibration draft", "", "Calibration draft (*.json)",
        )
        if not name:
            return

        def loaded(draft: _Workspace) -> None:
            if channel != self._channel():
                self._draft_error("Selected channel changed during loading.")
                return
            if self._workspaces[channel].dirty and QMessageBox.question(
                self, "Replace Calibration Edits?", "Replace unapplied edits with this draft?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            ) != QMessageBox.StandardButton.Yes:
                return
            self._workspaces[channel] = draft
            self._show_channel()
            self.snapshot_status.setText(
                f"Opened {Path(name).name}. Review the fit before applying."
            )

        self._draft_task.start(
            lambda _stop: _read_draft(Path(name), channel), loaded, self._draft_error,
        )

    def _download_report(self) -> None:
        # Deferred: matplotlib + reportlab cost ~0.45 s at application start.
        from nlab.analysis.mca_report import (
            EnergyCalibrationReportPoint,
            EnergyCalibrationReportRequest,
            export_energy_calibration_report,
        )

        workspace = self._workspace()
        channel = self._channel()
        if workspace is None or workspace.fit is None or channel is None:
            QMessageBox.information(
                self,
                "Energy Calibration Report",
                "Complete a valid energy calibration before creating a report.",
            )
            return
        default_folder = str(
            QSettings().value(
                settings_keys.ANALYSIS_ENERGY_CALIBRATION_REPORT_FOLDER, "measurements"
            )
        )
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select Energy Calibration Report Destination",
            default_folder,
        )
        if not selected:
            return
        report_points = tuple(
            EnergyCalibrationReportPoint(
                point=CalibrationPoint(
                    channel=point.channel,
                    energy_kev=point.energy_kev,
                    label=point.label,
                    source=point.source,
                    enabled=point.enabled,
                ),
                seed_channel=(
                    point.peak_fit.seed_channel
                    if point.peak_fit is not None
                    else point.seed_channel
                ),
                peak_fit=point.peak_fit,
            )
            for point in workspace.points
            if point.energy_kev is not None
        )
        request = EnergyCalibrationReportRequest(
            channel=channel,
            snapshots=tuple(workspace.snapshots),
            calibration=workspace.fit,
            points=report_points,
            centroid_half_width=self.centroid_half_width.value(),
        )
        export_report(
            self._report_task, self.snapshot_status,
            settings_keys.ANALYSIS_ENERGY_CALIBRATION_REPORT_FOLDER, selected,
            lambda: export_energy_calibration_report(request, Path(selected)).directory,
        )

    def add_calibration_points(self, transfer: CalibrationPointTransfer) -> None:
        """Add externally fitted points, such as Compton edges in keVee, as fixed points.

        Points from an earlier transfer are replaced. Mixing units is refused unless
        the user agrees to replace the existing points.
        """
        if transfer.channel is not None:
            index = self.channel_combo.findData(transfer.channel)
            if index >= 0:
                self.channel_combo.setCurrentIndex(index)
        workspace = self._workspace()
        if workspace is None:
            QMessageBox.information(
                self,
                "Energy Calibration",
                "No MCA channel is available for these calibration points.",
            )
            return
        existing = [point for point in workspace.points if point.energy_kev is not None]
        if existing and workspace.energy_unit != transfer.energy_unit:
            answer = QMessageBox.question(
                self,
                "Replace Calibration Points?",
                f"This workspace holds {len(existing)} point(s) in "
                f"{workspace.energy_unit}. A calibration cannot mix {workspace.energy_unit} "
                f"and {transfer.energy_unit}. Replace them with {len(transfer.points)} "
                f"point(s) in {transfer.energy_unit}?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            workspace.points.clear()
        else:
            workspace.points = [point for point in workspace.points if not point.locked]
        fingerprint = dict(transfer.fingerprint)
        for point in transfer.points:
            workspace.points.append(
                _DraftPoint(
                    point_id=uuid4().hex,
                    seed_channel=point.channel,
                    channel=point.channel,
                    energy_kev=point.energy_kev,
                    label=point.label,
                    source=point.source or transfer.source_label,
                    fingerprint=fingerprint,
                    enabled=point.enabled,
                    locked=True,
                )
            )
        workspace.energy_unit = transfer.energy_unit
        workspace.dirty = True
        workspace.show_peak_fits = False
        self._render_workspace()
        self._refit()
        notes = [transfer.note] if transfer.note else []
        if not fingerprint:
            notes.append(
                "The source spectra carry no MCA settings fingerprint; confirm that they "
                "match this channel's settings before applying."
            )
        notes.append(
            "Not applied yet: review the fit, then choose Analysis → Apply calibration."
        )
        self.snapshot_status.setText(
            f"Added {len(transfer.points)} fixed point(s) in {transfer.energy_unit} from "
            f"{transfer.source_label}. " + " ".join(notes)
        )

    def _compton_span_note(self, workspace: _Workspace) -> str:
        edges = [
            point.energy_kev
            for point in workspace.points
            if point.enabled
            and point.energy_kev is not None
            and point.energy_kev > 0
            and point.source.startswith(COMPTON_EDGE_POINT_SOURCE)
        ]
        if workspace.energy_unit != "keVee" or not edges:
            return ""
        return (
            f" Compton edges span {min(edges):.4g}–{max(edges):.4g} keVee; light output "
            "outside that span is extrapolated."
        )

    def _request_compton_fit(self) -> None:
        workspace = self._workspace()
        if workspace is None or not workspace.snapshots:
            QMessageBox.information(
                self,
                "Compton-Edge Fit",
                "Copy at least one spectrum into this workspace first.",
            )
            return
        self.compton_fit_requested.emit(
            [snapshot.to_spectrum() for snapshot in workspace.snapshots]
        )

    def show_workspace(self) -> None:
        self._allow_close = False
        self.show()
        self.raise_()
        self.activateWindow()

    def close_without_prompt(self) -> None:
        self._allow_close = True
        self.close()

    def reject(self) -> None:
        dirty = any(workspace.dirty for workspace in self._workspaces.values())
        if not self._allow_close and dirty:
            answer = QMessageBox.question(
                self,
                "Discard Calibration Edits?",
                "Close the calibration tool and discard unapplied point edits?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Discard:
                return
        self._allow_close = True
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        dirty = any(workspace.dirty for workspace in self._workspaces.values())
        if not self._allow_close and dirty:
            event.ignore()
            self.reject()
            return
        super().closeEvent(event)
