"""Standalone workbench for PSD reconstruction from saved event files."""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QSettings, Qt, QThread, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QBoxLayout,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QMenu,
    QMenuBar,
    QMessageBox,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from nlab import settings_keys
from nlab.analysis.capture_metadata import capture_digitizer_info
from nlab.analysis.psd import PsdAccumulator
from nlab.analysis.psd_energy_fom import PsdEnergyFomRequest
from nlab.analysis.psd_file import PsdEventFileInfo, inspect_psd_event_file
from nlab.help.context import HelpContext
from nlab.views.background_task import BackgroundTask, export_report
from nlab.views.help_dialog import HelpDialog
from nlab.views.numeric_controls import keep_enter_in_fields
from nlab.views.offline_psd_plot import OfflinePsdPlot
from nlab.views.psd_energy_fom_dialog import PsdEnergyFomDialog
from nlab.views.tooltips import wrap_tooltip, wrap_widget_tooltips
from nlab.views.window_flags import make_tool_window
from nlab.workers.psd_file_worker import PsdFileWorker

log = logging.getLogger(__name__)
_WINDOW_TITLE = "PSD Event Readback"

# Energy bins, ratio bins, energy right shift, (ratio minimum, ratio maximum).
HistogramSettings = tuple[int, int, int, tuple[float, float]]


class PsdReadbackDialog(QDialog):
    """Analyze stored long/short-gate event records independently of live PSD."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        make_tool_window(self)
        self._report_task = BackgroundTask(self)
        self._set_current_file(None)
        self.setModal(False)
        self.resize(1180, 760)
        self._thread: QThread | None = None
        self._worker: PsdFileWorker | None = None
        self._pending_info: PsdEventFileInfo | None = None
        self._source_info: PsdEventFileInfo | None = None
        self._last_accumulator: PsdAccumulator | None = None
        self._processed_events = 0
        self._menu_control_actions: dict[QAbstractButton, QAction] = {}
        self._help_dialog: HelpDialog | None = None
        self._energy_fom_dialog: PsdEnergyFomDialog | None = None
        # Settings the user chose not to apply yet; asked again only after a change.
        self._declined_settings: HistogramSettings | None = None
        self._asking_recalculation = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self.setToolTip(
            "Read stored long/short-gate events without changing live acquisition. "
            "The PSD ratio is (Qlong - Qshort) / Qlong. Press F1 for parameter help."
        )

        self.plot_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.settings_panel = QWidget(self)
        self.settings_panel.setMinimumWidth(210)
        self.settings_panel.setMaximumWidth(300)
        sidebar = QVBoxLayout(self.settings_panel)
        sidebar.setContentsMargins(0, 0, 0, 0)
        self.histogram_settings = settings = QGroupBox("Histogram settings", self.settings_panel)
        settings.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )
        form = QFormLayout(settings)
        form.setContentsMargins(8, 8, 8, 8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.energy_bins = QSpinBox(self)
        self.energy_bins.setRange(16, 8192)
        self.energy_bins.setValue(1024)
        self.ratio_bins = QSpinBox(self)
        self.ratio_bins.setRange(16, 4096)
        self.ratio_bins.setValue(256)
        self.energy_shift = QSpinBox(self)
        self.energy_shift.setRange(0, 15)
        self.ratio_min = QDoubleSpinBox(self)
        self.ratio_min.setRange(-10.0, 10.0)
        self.ratio_min.setDecimals(4)
        self.ratio_min.setValue(-1.0)
        self.ratio_max = QDoubleSpinBox(self)
        self.ratio_max.setRange(-10.0, 10.0)
        self.ratio_max.setDecimals(4)
        self.ratio_max.setValue(1.0)
        for text, field in (
            ("Energy bins:", self.energy_bins),
            ("Ratio bins:", self.ratio_bins),
            ("Energy shift (bits):", self.energy_shift),
            ("Ratio minimum:", self.ratio_min),
            ("Ratio maximum:", self.ratio_max),
        ):
            label = QLabel(text, self)
            label.setBuddy(field)
            form.addRow(label, field)
        for control in self._histogram_controls():
            control.editingFinished.connect(partial(self._histogram_edit_finished, control))
        for spinbox in (self.energy_bins, self.ratio_bins, self.energy_shift):
            spinbox.valueChanged.connect(self._update_recalculate_action)
        for double_spinbox in (self.ratio_min, self.ratio_max):
            double_spinbox.valueChanged.connect(self._update_recalculate_action)
        sidebar.addWidget(settings)

        self.plot = OfflinePsdPlot(self)
        self.display_settings = QGroupBox("Display", self.settings_panel)
        self.display_settings.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        display = QVBoxLayout(self.display_settings)
        plot_layout = self.plot.layout()
        assert plot_layout is not None
        plot_layout.removeWidget(self.plot.controls_widget)
        self.plot.controls_layout.setDirection(QBoxLayout.Direction.TopToBottom)
        display.addWidget(self.plot.controls_widget)
        self.plot.controls_widget.show()
        sidebar.addWidget(self.display_settings)
        sidebar.addStretch(1)
        self.plot_splitter.addWidget(self.settings_panel)
        self.plot_splitter.addWidget(self.plot)
        self.plot_splitter.setCollapsible(0, False)
        self.plot_splitter.setCollapsible(1, False)
        self.plot_splitter.setStretchFactor(0, 0)
        self.plot_splitter.setStretchFactor(1, 1)
        self.plot_splitter.setSizes([240, 920])
        root.addWidget(self.plot_splitter, 1)
        self.status = QLabel("Select an event file to begin.", self)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self._build_menu_bar(root)
        self.plot.fom_widget.fit_changed.connect(self._fit_changed)
        wrap_widget_tooltips(self)
        keep_enter_in_fields(self)  # Enter commits a histogram field; it must not Fit

    def _build_menu_bar(self, root: QVBoxLayout) -> None:
        self.menu_bar = QMenuBar(self)
        self.menu_bar.setNativeMenuBar(False)
        root.setMenuBar(self.menu_bar)
        self.file_menu = self.menu_bar.addMenu("&File")
        self.load_action = self.file_menu.addAction("Load event file...")
        self.load_action.setShortcut(QKeySequence("Ctrl+O"))
        self.load_action.triggered.connect(self._choose_file)
        self.cancel_action = self.file_menu.addAction("Cancel loading")
        self.cancel_action.setEnabled(False)
        self.cancel_action.triggered.connect(self._cancel)
        self.file_menu.addSeparator()
        self.report_action = self.file_menu.addAction("Download report...")
        self.report_action.setShortcut(QKeySequence("Ctrl+S"))
        self.report_action.setEnabled(False)
        self.report_action.setToolTip(wrap_tooltip(
            "Save a PDF report and the plotted PSD/FOM data as CSV files."
        ))
        self.report_action.triggered.connect(self._download_report)
        self.file_menu.addSeparator()
        self.close_action = self.file_menu.addAction("Close workbench")
        self.close_action.setShortcut(QKeySequence("Ctrl+W"))
        self.close_action.triggered.connect(self.reject)
        for action in (self.load_action, self.report_action, self.close_action):
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)

        self.analysis_menu = self.menu_bar.addMenu("&Analysis")
        # A menu action, not a button: a dialog's push button is its default
        # button, so Enter in a histogram field would rebuild without asking.
        self.recalculate_action = self.analysis_menu.addAction("Recalculate PSD matrix")
        self.recalculate_action.setShortcut(QKeySequence("Ctrl+R"))
        self.recalculate_action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.recalculate_action.setToolTip(wrap_tooltip(
            "Rebuild the PSD matrix from the loaded event file with the current "
            "histogram settings. Available when they differ from the displayed matrix."
        ))
        self.recalculate_action.setEnabled(False)
        self.recalculate_action.triggered.connect(self._recalculate)
        self.analysis_menu.addSeparator()
        self.energy_fom_action = self.analysis_menu.addAction("FOM vs energy...")
        self.energy_fom_action.setShortcut(QKeySequence("Ctrl+E"))
        self.energy_fom_action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
        self.energy_fom_action.setToolTip(wrap_tooltip(
            "Fit the FOM in slices of the energy ROI with the current fit settings, "
            "to see how separation changes with energy."
        ))
        self.energy_fom_action.setEnabled(False)
        self.energy_fom_action.triggered.connect(self._open_energy_fom)
        self.fit_action = self._menu_control(
            self.analysis_menu, "Fit double Gaussian", self.plot.fom_widget.fit_button,
        )
        self.copy_action = self._menu_control(
            self.analysis_menu, "Copy fit table", self.plot.fom_widget.copy_button,
        )
        self.view_menu = self.menu_bar.addMenu("&View")
        self.roi_action = self._menu_control(self.view_menu, "Show PSD ROI", self.plot.roi_checkbox)
        self.guides_action = self._menu_control(
            self.view_menu, "FOM fit guides", self.plot.fom_widget.guides_checkbox,
        )
        self.help_menu = self.menu_bar.addMenu("&Help")
        self.guide_action = self.help_menu.addAction("PSD readback guide...")
        self.guide_action.triggered.connect(self._show_readback_help)
        # Retain header-action wrappers as well as menus for PySide ownership.
        self._menu_headers = self.menu_bar.actions()

    def _menu_control(self, menu: QMenu, text: str, control: QAbstractButton) -> QAction:
        action = menu.addAction(text)
        action.setEnabled(control.isEnabled())
        action.setCheckable(control.isCheckable())
        action.setChecked(control.isChecked())
        action.setToolTip(control.toolTip())
        action.triggered.connect(control.click)
        control.toggled.connect(action.setChecked)
        self._menu_control_actions[control] = action
        control.installEventFilter(self)
        return action

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API
        if isinstance(watched, QAbstractButton) and event.type() == QEvent.Type.EnabledChange:
            action = self._menu_control_actions.get(watched)
            if action is not None:
                action.setEnabled(watched.isEnabled())
        return super().eventFilter(watched, event)

    def _show_readback_help(self) -> None:
        try:
            if self._help_dialog is None:
                self._help_dialog = HelpDialog(self)
            self._help_dialog.show_topic(HelpContext("psd-readback"))
            self._help_dialog.show()
            self._help_dialog.raise_()
            self._help_dialog.activateWindow()
        except Exception:
            log.exception("Could not open PSD event readback help")
            QMessageBox.warning(self, "Help unavailable", "The bundled help could not be loaded. "
                                "See System Log for details.")

    def _choose_file(self) -> None:
        folder = str(QSettings().value(settings_keys.ANALYSIS_PSD_EVENT_FOLDER, "measurements"))
        path_text, _ = QFileDialog.getOpenFileName(
            self,
            "Open PSD Event File",
            folder,
            (
                "PSD event files (*.bin *.h5 *.hdf5 *.root);;"
                "Binary event files (*.bin);;HDF5 (*.h5 *.hdf5);;ROOT (*.root);;"
                "All files (*)"
            ),
        )
        if path_text:
            self.open_path(Path(path_text))

    def open_path(self, path: Path) -> None:
        if self._thread is not None:
            QMessageBox.warning(self, "PSD Readback", "Cancel the current load first.")
            return
        try:
            if self.ratio_min.value() >= self.ratio_max.value():
                raise ValueError("ratio minimum must be smaller than ratio maximum")
            info = inspect_psd_event_file(path)
            worker = PsdFileWorker(
                info,
                energy_bins=self.energy_bins.value(),
                ratio_bins=self.ratio_bins.value(),
                energy_right_shift=self.energy_shift.value(),
                ratio_range=(self.ratio_min.value(), self.ratio_max.value()),
            )
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "PSD File Load Failed", str(exc))
            return
        QSettings().setValue(settings_keys.ANALYSIS_PSD_EVENT_FOLDER, str(path.parent))
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._progress)
        worker.loaded.connect(self._loaded)
        worker.cancelled.connect(self._cancelled)
        worker.error.connect(self._failed)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        # Let the worker thread process its own deferred QObject deletion
        # before GUI-side cleanup releases the final Python reference.
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(
            self._thread_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        self._worker = worker
        self._thread = thread
        self._pending_info = info
        self._set_busy(True)
        self.status.setText(f"Loading {path.name} ({info.total_events:,} events)...")
        thread.start()

    def _progress(self, processed: int, total: int) -> None:
        self.status.setText(f"Loading events: {processed:,}/{total:,}...")

    def _loaded(self, accumulator: object, processed: int, source: str) -> None:
        if not isinstance(accumulator, PsdAccumulator):
            self._failed("PSD worker returned an invalid result")
            return
        self.plot.set_data(
            accumulator.matrix,
            energy_range=accumulator.energy_range,
            ratio_range=accumulator.ratio_range,
            energy_label="Long-gate energy",
        )
        self._source_info = self._pending_info
        self._pending_info = None
        if self._source_info is not None:
            self._set_current_file(self._source_info.path)
        self._last_accumulator = accumulator
        self._processed_events = processed
        self._declined_settings = None
        if self._energy_fom_dialog is not None:
            self._energy_fom_dialog.invalidate(
                "The PSD matrix was rebuilt. Press Fit slices to fit the new matrix."
            )
        stats = accumulator.statistics
        integrity = self._source_info.integrity if self._source_info else ""
        self.status.setText(
            f"Loaded {processed:,} events from {source}. Accepted {stats.accepted:,}; "
            f"zero energy {stats.zero_total:,}; outside view {stats.outside_range:,}. {integrity}"
        )

    def _failed(self, message: str) -> None:
        self._pending_info = None
        self.status.setText(f"File load failed: {message}")
        QMessageBox.critical(self, "PSD File Load Failed", message)

    def _cancelled(self) -> None:
        self._pending_info = None
        self.status.setText("File load cancelled.")

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self.status.setText("Cancelling file load...")

    def _thread_finished(self) -> None:
        thread = self._thread
        self._worker = None
        self._thread = None
        self._set_busy(False)
        if thread is not None:
            thread.deleteLater()

    def _set_busy(self, busy: bool) -> None:
        self.load_action.setEnabled(not busy)
        self.cancel_action.setEnabled(busy)
        for control in (
            self.energy_bins,
            self.ratio_bins,
            self.energy_shift,
            self.ratio_min,
            self.ratio_max,
        ):
            control.setEnabled(not busy)
        self._update_report_action()
        self._update_recalculate_action()
        self.energy_fom_action.setEnabled(not busy and self._last_accumulator is not None)

    def _histogram_controls(self) -> tuple[QAbstractSpinBox, ...]:
        return (
            self.energy_bins,
            self.ratio_bins,
            self.energy_shift,
            self.ratio_min,
            self.ratio_max,
        )

    def _requested_settings(self) -> HistogramSettings:
        return (
            self.energy_bins.value(),
            self.ratio_bins.value(),
            self.energy_shift.value(),
            (self.ratio_min.value(), self.ratio_max.value()),
        )

    def _displayed_settings(self) -> HistogramSettings | None:
        accumulator = self._last_accumulator
        if accumulator is None:
            return None
        return (
            accumulator.energy_bins,
            accumulator.ratio_bins,
            accumulator.energy_right_shift,
            accumulator.ratio_range,
        )

    def _settings_pending(self) -> bool:
        """The histogram settings differ from those of the displayed matrix."""
        displayed = self._displayed_settings()
        return displayed is not None and displayed != self._requested_settings()

    def _update_recalculate_action(self) -> None:
        self.recalculate_action.setEnabled(
            self._thread is None and self._source_info is not None and self._settings_pending()
        )

    def _histogram_edit_finished(self, control: QAbstractSpinBox) -> None:
        # Leaving a field moves the focus first; wait until it has moved so a
        # step to the next histogram field does not interrupt a multi-field edit.
        QTimer.singleShot(0, partial(self._offer_recalculation, control))

    def _offer_recalculation(self, control: QAbstractSpinBox) -> None:
        """Ask once per change whether to rebuild the matrix with the new settings."""
        if (
            self._asking_recalculation
            or not self.isVisible()
            or not self.isActiveWindow()
            or QApplication.activePopupWidget() is not None
            or not self.recalculate_action.isEnabled()
        ):
            return
        focus = QApplication.focusWidget()
        moving_on = (
            focus is not None
            and focus is not control
            and not control.isAncestorOf(focus)
            and self.histogram_settings.isAncestorOf(focus)
        )
        requested = self._requested_settings()
        if moving_on or requested == self._declined_settings:
            return
        if self.ratio_min.value() >= self.ratio_max.value():
            self.status.setText(
                "Ratio minimum must be below ratio maximum before the PSD matrix "
                "can be recalculated."
            )
            return
        info = self._source_info
        assert info is not None
        self._asking_recalculation = True
        try:
            answer = QMessageBox.question(
                self,
                "Recalculate PSD Matrix?",
                "The histogram settings no longer match the displayed PSD matrix.\n\n"
                f"Recalculate it from {info.path.name} now? All {info.total_events:,} "
                "events are read again and the current FOM fit is cleared.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
        finally:
            self._asking_recalculation = False
        if answer == QMessageBox.StandardButton.Yes:
            self._recalculate()
            return
        self._declined_settings = requested
        self.status.setText(
            "Histogram settings changed; the plot still shows the previous settings. "
            "Choose Analysis > Recalculate PSD matrix (Ctrl+R) to apply them."
        )

    def _recalculate(self) -> None:
        """Rebuild the matrix from the loaded file with the current settings."""
        info = self._source_info
        if info is None or self._thread is not None:
            return
        self.open_path(info.path)

    def _set_current_file(self, path: Path | None) -> None:
        self.setWindowFilePath(str(path) if path is not None else "")
        filename = path.name if path is not None else "No file loaded"
        self.setWindowTitle(f"{_WINDOW_TITLE} — {filename}")

    def _fit_changed(self, _fit: object) -> None:
        self._update_report_action()

    def _update_report_action(self) -> None:
        self.report_action.setEnabled(
            self._thread is None
            and self._source_info is not None
            and self._last_accumulator is not None
            and self.plot.fom_widget.last_fit is not None
        )

    def _download_report(self) -> None:
        # Deferred: matplotlib + reportlab cost ~0.45 s at application start.
        from nlab.analysis.psd_report import PsdReportRequest, export_psd_report

        info = self._source_info
        accumulator = self._last_accumulator
        fit = self.plot.fom_widget.last_fit
        if info is None or accumulator is None or fit is None:
            QMessageBox.warning(
                self,
                "PSD Report",
                "Load a PSD file and complete the FOM fit before creating a report.",
            )
            return
        default_folder = str(
            QSettings().value(settings_keys.ANALYSIS_PSD_REPORT_FOLDER, str(info.path.parent))
        )
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select PSD Report Destination",
            default_folder,
        )
        if not selected:
            return
        state = self.plot.report_state()
        request = PsdReportRequest(
            source_path=info.path,
            title="PSD Event Readback Report",
            matrix=state.matrix,
            energy_range=state.energy_range,
            ratio_range=state.ratio_range,
            energy_label=state.energy_label,
            cut=state.cut,
            energy_roi=state.energy_roi,
            matrix_scale=state.matrix_scale,
            energy_log_y=state.energy_log_y,
            fit=fit,
            energy_fom=(
                self._energy_fom_dialog.last_result
                if self._energy_fom_dialog is not None
                else None
            ),
            settings={
                "energy right shift": accumulator.energy_right_shift,
                "PSD ratio definition": "(Qlong - Qshort) / Qlong",
            },
            digitizer_info={
                **capture_digitizer_info(info.path),
                "source format": info.format_name,
                "source board": (
                    info.board if info.board is not None else "Not embedded in source file"
                ),
                "source channel": (
                    info.channel if info.channel is not None else "Not embedded in source file"
                ),
                "declared source events": info.total_events,
                "source integrity": info.integrity,
                "ignored trailing bytes": info.trailing_bytes,
            },
            statistics={
                "processed events": self._processed_events,
                "accepted events": accumulator.statistics.accepted,
                "zero-energy events": accumulator.statistics.zero_total,
                "outside-view events": accumulator.statistics.outside_range,
            },
        )
        export_report(
            self._report_task, self.status,
            settings_keys.ANALYSIS_PSD_REPORT_FOLDER, selected,
            lambda: export_psd_report(request, Path(selected)).directory,
        )

    def _energy_fom_request(self) -> PsdEnergyFomRequest:
        state = self.plot.report_state()
        return PsdEnergyFomRequest(
            matrix=state.matrix,
            energy_range=state.energy_range,
            ratio_range=state.ratio_range,
            energy_roi=state.energy_roi,
            settings=self.plot.fom_widget.fit_settings(),
            energy_label=state.energy_label,
        )

    def _open_energy_fom(self) -> None:
        if self._energy_fom_dialog is None:
            self._energy_fom_dialog = PsdEnergyFomDialog(self._energy_fom_request, self)
            self._energy_fom_dialog.energy_roi_requested.connect(self._use_energy_slice)
            self.plot.energy_region.sigRegionChanged.connect(self._cancel_pending_slices)
        dialog = self._energy_fom_dialog
        info = self._source_info
        if info is not None:
            dialog.default_csv_path = info.path.with_name(f"{info.path.stem}_fom_vs_energy.csv")
        dialog.show()
        dialog.refit()
        dialog.raise_()
        dialog.activateWindow()

    def _cancel_pending_slices(self) -> None:
        dialog = self._energy_fom_dialog
        if dialog is not None and dialog.fitting:
            dialog.invalidate("Energy ROI changed. Press Fit slices to update.")

    def _use_energy_slice(self, low: float, high: float) -> None:
        """Make a FOM-vs-energy slice the FOM energy ROI and refit the FOM panel there."""
        if self._thread is not None or self._last_accumulator is None:
            return
        self.plot.set_energy_roi(low, high)
        fit = self.plot.fom_widget.fit_current_projection()
        outcome = (
            f"FOM {fit.fom:.4g}" if fit is not None else "the FOM fit is unavailable there"
        )
        self.status.setText(
            f"FOM energy ROI set to the best slice, {low:.6g}-{high:.6g}: {outcome}."
        )

    def show_workspace(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()

    def close_without_prompt(self) -> None:
        self._stop_sync()
        self.close()

    def _stop_sync(self) -> None:
        if self._energy_fom_dialog is not None:
            self._energy_fom_dialog.close()
        if self._worker is not None:
            self._worker.stop()
        if self._thread is not None and self._thread.isRunning() and not self._thread.wait(5_000):
            log.warning("PSD file worker did not stop within 5 seconds")

    def reject(self) -> None:
        self._stop_sync()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        self._stop_sync()
        super().closeEvent(event)
