"""Application-wide settings that do not belong to one hardware channel."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, QStandardPaths, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from nlab import settings_keys
from nlab.hardware.digitizer.mca_capture import McaDmaOutputMode
from nlab.views import theme
from nlab.views.plot_viewbox import (
    WAVEFORM_DRAWING_LABELS,
    WAVEFORM_DRAWINGS,
    WaveformDrawing,
    save_waveform_drawing,
    saved_waveform_drawing,
)

AUTO_CONFIGURATION_ENABLED_KEY = settings_keys.CONFIGURATION_AUTO_SAVE_ENABLED
AUTO_CONFIGURATION_DIRECTORY = "device-configurations"

# Extra category-row height and the horizontal room beside the longest name.
_CATEGORY_ROW_PADDING = 8
_CATEGORY_TEXT_MARGIN = 24


def _integer_setting(
    values: Mapping[str, object],
    name: str,
    default: int,
) -> int:
    value = values.get(name, default)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, str)):
        try:
            return int(value)
        except ValueError:
            pass
    return default


def auto_configuration_enabled() -> bool:
    """Return whether the last complete configuration should be remembered."""
    return bool(QSettings().value(AUTO_CONFIGURATION_ENABLED_KEY, False, type=bool))


def set_auto_configuration_enabled(enabled: bool) -> None:
    """Persist the user's local auto-save preference."""
    QSettings().setValue(AUTO_CONFIGURATION_ENABLED_KEY, enabled)


def _configuration_root() -> Path:
    location = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppConfigLocation
    )
    if not location:
        location = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation
        )
    return Path(location)


def auto_configuration_path(device_address: str) -> Path:
    """Return a stable, filesystem-safe snapshot path for one device address."""
    normalized = device_address.strip().casefold()
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    normalized = normalized or "local-device"
    readable = re.sub(r"[^a-z0-9._-]+", "-", normalized).strip(".-_")
    readable = (readable or "device")[:48]
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    filename = f"{readable}-{digest}.yaml"
    return _configuration_root() / AUTO_CONFIGURATION_DIRECTORY / filename


class GeneralSettingsDialog(QDialog):
    """Edit settings whose scope is the whole application.

    A category list on the left selects one settings group at a time.
    """

    def __init__(
        self,
        device_address: str,
        values: Mapping[str, object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("General Settings")
        self.setMinimumWidth(640)

        appearance_group = QGroupBox("Appearance")
        appearance_form = QFormLayout(appearance_group)
        self.theme_combo = QComboBox()
        for mode in (theme.ThemeMode.LIGHT, theme.ThemeMode.DARK, theme.ThemeMode.CLASSIC):
            self.theme_combo.addItem(theme.THEME_LABELS[mode], mode.value)
        theme_index = self.theme_combo.findData(theme.saved_theme_mode().value)
        self.theme_combo.setCurrentIndex(theme_index if theme_index >= 0 else 0)
        self.theme_combo.setToolTip(
            "EWT light and dark follow the Eastern Wall Technologies design system. "
            "Classic restores the platform's native style and the original colours."
        )
        theme_note = QLabel("Applies the next time the application starts.")
        theme_note.setEnabled(False)
        appearance_form.addRow("Theme:", self.theme_combo)
        appearance_form.addRow("", theme_note)
        self.waveform_drawing_combo = QComboBox()
        for drawing in WAVEFORM_DRAWINGS:
            self.waveform_drawing_combo.addItem(WAVEFORM_DRAWING_LABELS[drawing], drawing)
        self.waveform_drawing_combo.setCurrentIndex(
            max(0, self.waveform_drawing_combo.findData(saved_waveform_drawing()))
        )
        self.waveform_drawing_combo.setToolTip(
            "How sampled waveforms are drawn in the Scope, MCA debug, Current and "
            "Waveform Analysis plots. Steps hold each sample until the next one; "
            "lines join consecutive samples directly. The samples themselves are "
            "unchanged. Applies immediately."
        )
        appearance_form.addRow("Waveforms:", self.waveform_drawing_combo)

        scope_group = QGroupBox("Scope display")
        scope_form = QFormLayout(scope_group)
        self.scope_display_mode = QComboBox()
        self.scope_display_mode.addItem("Persistence", 0)
        self.scope_display_mode.addItem("Raw", 1)
        display_index = self.scope_display_mode.findData(
            _integer_setting(values, "scope_display_mode", 1)  # Raw is the default.
        )
        self.scope_display_mode.setCurrentIndex(display_index if display_index >= 0 else 0)
        self.scope_display_mode.setToolTip(
            "Applies the selected waveform display mode to every Scope channel."
        )
        self.scope_persistence = QDoubleSpinBox()
        self.scope_persistence.setRange(0.0, 0.999)
        self.scope_persistence.setDecimals(3)
        self.scope_persistence.setSingleStep(0.01)
        self.scope_persistence.setValue(
            _integer_setting(values, "scope_persistence", 900) / 1000.0
        )
        self.scope_persistence.setToolTip(
            "Controls waveform decay in Persistence mode for every Scope channel."
        )
        self.scope_refresh = QSpinBox()
        self.scope_refresh.setRange(1, 60)
        self.scope_refresh.setSuffix(" Hz")
        self.scope_refresh.setValue(
            _integer_setting(values, "scope_refresh_rate_hz", 10)
        )
        self.scope_refresh.setToolTip(
            "Sets the live waveform request and redraw rate for every Scope channel."
        )
        scope_form.addRow("Mode:", self.scope_display_mode)
        scope_form.addRow("Persistence:", self.scope_persistence)
        scope_form.addRow("Refresh:", self.scope_refresh)

        acquisition_group = QGroupBox("Acquisition and monitoring")
        acquisition_form = QFormLayout(acquisition_group)
        self.mca_refresh = QSpinBox()
        self.mca_refresh.setRange(1, 60)
        self.mca_refresh.setSuffix(" Hz")
        self.mca_refresh.setValue(_integer_setting(values, "mca_refresh_rate_hz", 5))
        self.mca_refresh.setToolTip(
            "Sets waveform, spectrum, and statistics updates for every MCA channel."
        )
        self.psu_refresh = QSpinBox()
        self.psu_refresh.setRange(100, 10_000)
        self.psu_refresh.setSingleStep(100)
        self.psu_refresh.setSuffix(" ms")
        self.psu_refresh.setValue(
            _integer_setting(values, "psu_refresh_interval_ms", 1000)
        )
        self.psu_refresh.setToolTip(
            "Sets the voltage and temperature polling interval for every Power Supply channel."
        )
        self.psu_history = QSpinBox()
        self.psu_history.setRange(10, 3600)
        self.psu_history.setSuffix(" s")
        self.psu_history.setValue(
            _integer_setting(values, "psu_plot_time_range_s", 60)
        )
        self.psu_history.setToolTip(
            "Sets the visible voltage-history duration for every Power Supply channel."
        )
        acquisition_form.addRow("MCA refresh:", self.mca_refresh)
        acquisition_form.addRow("PSU refresh:", self.psu_refresh)
        acquisition_form.addRow("PSU history:", self.psu_history)

        files_group = QGroupBox("Acquisition files")
        files_form = QFormLayout(files_group)
        self.dma_folder = QLineEdit(str(values.get("dma_save_folder", "measurements")))
        self.dma_folder.setReadOnly(True)
        self.dma_folder.setToolTip(
            "Default destination for Scope, MCA, Current, PSD, and coincidence recordings."
        )
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse_dma_folder)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.dma_folder, 1)
        folder_row.addWidget(browse)
        self.mca_output = QComboBox()
        self.mca_output.addItem("Binary NDMA + YAML", McaDmaOutputMode.BINARY.value)
        self.mca_output.addItem("ROOT TTree", McaDmaOutputMode.ROOT.value)
        self.mca_output.addItem("HDF5 (SWMR)", McaDmaOutputMode.HDF5.value)
        self.mca_output.addItem("Online only", McaDmaOutputMode.ONLINE.value)
        output_mode = str(
            values.get("mca_dma_output_mode", McaDmaOutputMode.BINARY.value)
        )
        output_index = self.mca_output.findData(output_mode)
        self.mca_output.setCurrentIndex(output_index if output_index >= 0 else 0)
        self.mca_output.setToolTip(
            "Selects the application-wide MCA list-mode and coincidence output format."
        )
        self.timestamp_chosen_names = QCheckBox("Add the start time to chosen file names")
        self.timestamp_chosen_names.setChecked(
            bool(values.get("timestamp_chosen_names", False))
        )
        self.timestamp_chosen_names.setToolTip(
            "Blank Scope DMA, MCA list-mode and Current sum file names always get a "
            "generated name with the start time. When checked, a name you choose also "
            "gets _YYYYmmdd_HHMMSS (the start time) before its extension, and an "
            "existing file is never replaced. In a series the run number follows "
            "the time."
        )
        files_form.addRow("Destination:", folder_row)
        files_form.addRow("MCA output:", self.mca_output)
        files_form.addRow("File names:", self.timestamp_chosen_names)

        coincidence_group = QGroupBox("Coincidence")
        coincidence_form = QFormLayout(coincidence_group)
        self.filter_zero_zc_offset = QCheckBox("Filter out events without ZC correction")
        self.filter_zero_zc_offset.setChecked(
            bool(values.get("coincidence_filter_zero_zc_offset", False))
        )
        self.filter_zero_zc_offset.setToolTip(
            "Skip CFD events with zc_offset = 0 on either channel before pairing. "
            "A zero interpolation fraction alone is accepted."
        )
        coincidence_form.addRow(self.filter_zero_zc_offset)
        filter_note = QLabel(
            "In CFD fine mode, skip events with zc_offset = 0 on either channel. "
            "Changing this setting resets the live CFD analysis. Coarse timing "
            "and raw list-mode recordings stay unchanged."
        )
        filter_note.setWordWrap(True)
        coincidence_form.addRow(filter_note)

        self.fit_y0 = QCheckBox("Fit Gaussian Y0 offset")
        self.fit_y0.setChecked(bool(values.get("coincidence_fit_y0", True)))
        self.fit_y0.setToolTip(
            "Estimate a constant background in counts per bin for the CFD timing peak. "
            "Uncheck to fix the background at zero."
        )
        coincidence_form.addRow(self.fit_y0)
        coincidence_form.setAlignment(self.fit_y0, Qt.AlignmentFlag.AlignLeft)
        fit_note = QLabel(
            "Uncheck to fix the Gaussian background at zero. Changing this setting "
            "refits the timing peak without clearing the histogram."
        )
        fit_note.setWordWrap(True)
        coincidence_form.addRow(fit_note)

        configuration_group = QGroupBox("Configuration persistence")
        configuration_form = QFormLayout(configuration_group)

        self.auto_configuration = QCheckBox(
            "Remember device configuration"
        )
        self.auto_configuration.setChecked(auto_configuration_enabled())
        self.auto_configuration.setToolTip(
            "Save the current complete Scope, MCA, and Power Supply configuration "
            "immediately and whenever the application closes cleanly. Restore only "
            "the snapshot belonging to this device address at startup. An explicit "
            "--config file takes precedence, and restore failures do not prevent the "
            "application from opening."
        )
        snapshot_path = auto_configuration_path(device_address)
        self.snapshot_path = QLineEdit(str(snapshot_path))
        self.snapshot_path.setReadOnly(True)
        self.snapshot_path.setToolTip(str(snapshot_path))
        configuration_form.addRow(self.auto_configuration)
        configuration_form.addRow("Snapshot:", self.snapshot_path)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        # One category per settings group: the list on the left selects which
        # group the right side shows. Every page stays alive, so OK applies and
        # Cancel discards the edits made on all of them, not just the visible one.
        self.category_list = QListWidget()
        self.category_list.setObjectName("settingsCategories")
        self.category_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.category_list.setToolTip("Choose which group of settings to show.")
        self.pages = QStackedWidget()
        self.pages.setObjectName("settingsPages")
        for group in (
            appearance_group,
            scope_group,
            acquisition_group,
            files_group,
            coincidence_group,
            configuration_group,
        ):
            self._add_page(group)
        self.category_list.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.category_list.setCurrentRow(0)
        self._fit_category_list()

        body = QHBoxLayout()
        body.addWidget(self.category_list)
        body.addWidget(self.pages, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(body, 1)
        layout.addWidget(buttons)
        self.category_list.setFocus()

    @property
    def categories(self) -> list[str]:
        """The category names in list order."""
        return [
            self.category_list.item(row).text()
            for row in range(self.category_list.count())
        ]

    def show_category(self, name: str) -> None:
        """Select the category called ``name`` and show its page."""
        try:
            row = self.categories.index(name)
        except ValueError:
            raise ValueError(f"no settings category named {name!r}") from None
        self.category_list.setCurrentRow(row)

    def _add_page(self, group: QGroupBox) -> None:
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.addWidget(group)
        page_layout.addStretch(1)
        self.pages.addWidget(page)
        item = QListWidgetItem(group.title(), self.category_list)
        item.setSizeHint(
            QSize(0, self.category_list.fontMetrics().height() + _CATEGORY_ROW_PADDING)
        )

    def _fit_category_list(self) -> None:
        """Make the list exactly as wide as its longest category name."""
        categories = self.category_list
        categories.ensurePolished()
        metrics = categories.fontMetrics()
        text_width = max(
            metrics.horizontalAdvance(categories.item(row).text())
            for row in range(categories.count())
        )
        categories.setFixedWidth(
            text_width + 2 * categories.frameWidth() + _CATEGORY_TEXT_MARGIN
        )

    @property
    def theme_mode(self) -> theme.ThemeMode:
        return theme.ThemeMode(str(self.theme_combo.currentData()))

    @property
    def waveform_drawing(self) -> WaveformDrawing:
        value = str(self.waveform_drawing_combo.currentData())
        return value if value in WAVEFORM_DRAWINGS else saved_waveform_drawing()

    def accept(self) -> None:
        theme.save_theme_mode(self.theme_mode)
        save_waveform_drawing(self.waveform_drawing)
        super().accept()

    @property
    def auto_configuration_is_enabled(self) -> bool:
        return self.auto_configuration.isChecked()

    @property
    def settings(self) -> dict[str, object]:
        return {
            "scope_display_mode": int(self.scope_display_mode.currentData()),
            "scope_persistence": round(self.scope_persistence.value() * 1000),
            "scope_refresh_rate_hz": self.scope_refresh.value(),
            "mca_refresh_rate_hz": self.mca_refresh.value(),
            "psu_refresh_interval_ms": self.psu_refresh.value(),
            "psu_plot_time_range_s": self.psu_history.value(),
            "dma_save_folder": self.dma_folder.text().strip() or "measurements",
            "mca_dma_output_mode": str(self.mca_output.currentData()),
            "timestamp_chosen_names": self.timestamp_chosen_names.isChecked(),
            "coincidence_filter_zero_zc_offset": self.filter_zero_zc_offset.isChecked(),
            "coincidence_fit_y0": self.fit_y0.isChecked(),
        }

    def _browse_dma_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Measurement Location",
            self.dma_folder.text(),
        )
        if selected:
            self.dma_folder.setText(str(Path(selected)))
