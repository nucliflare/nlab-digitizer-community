from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeyEvent
from PySide6.QtWidgets import QGroupBox, QMainWindow, QWidget
from pytestqt.qtbot import QtBot

from nlab import app as app_module
from nlab.app import MainAppWindow
from nlab.help.context import resolve_context
from nlab.ui.ui_main_window import Ui_MainWindow
from nlab.ui.ui_mca_view import Ui_MCAView
from nlab.ui.ui_psu_view import Ui_PSUView
from nlab.ui.ui_scope_view import Ui_ScopeView
from nlab.views import general_settings_dialog as dialog_module
from nlab.views.general_settings_dialog import (
    GeneralSettingsDialog,
    auto_configuration_path,
)


def test_auto_configuration_paths_are_isolated_by_device_address(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(dialog_module, "_configuration_root", lambda: tmp_path)

    first = auto_configuration_path("192.0.2.10")
    second = auto_configuration_path("192.0.2.11")
    ipv6 = auto_configuration_path("[2001:db8::10]")

    assert first != second
    assert "192.0.2.10" in first.name
    assert first.parent == tmp_path / "device-configurations"
    assert ":" not in ipv6.name


def test_equivalent_hostname_addresses_share_one_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(dialog_module, "_configuration_root", lambda: tmp_path)

    assert auto_configuration_path(" DIGITIZER.local ") == auto_configuration_path(
        "digitizer.LOCAL"
    )


def test_general_settings_describes_complete_configuration_snapshot(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "last-configuration.yaml"
    monkeypatch.setattr(dialog_module, "auto_configuration_enabled", lambda: True)
    monkeypatch.setattr(
        dialog_module,
        "auto_configuration_path",
        lambda _device_address: snapshot,
    )

    dialog = GeneralSettingsDialog(
        "192.0.2.10",
        {
            "scope_display_mode": 1,
            "scope_persistence": 750,
            "scope_refresh_rate_hz": 20,
            "mca_refresh_rate_hz": 8,
            "psu_refresh_interval_ms": 500,
            "psu_plot_time_range_s": 120,
            "dma_save_folder": "captures",
            "mca_dma_output_mode": "hdf5",
        },
    )
    qtbot.addWidget(dialog)

    assert dialog.auto_configuration_is_enabled is True
    assert "Scope, MCA, and Power Supply" in dialog.auto_configuration.toolTip()
    assert dialog.snapshot_path.text() == str(snapshot)
    assert dialog.settings == {
        "scope_display_mode": 1,
        "scope_persistence": 750,
        "scope_refresh_rate_hz": 20,
        "mca_refresh_rate_hz": 8,
        "psu_refresh_interval_ms": 500,
        "psu_plot_time_range_s": 120,
        "dma_save_folder": "captures",
        "mca_dma_output_mode": "hdf5",
        "timestamp_chosen_names": False,
        "coincidence_filter_zero_zc_offset": False,
        "coincidence_fit_y0": True,
    }


def test_general_settings_lists_each_group_as_a_category(qtbot: QtBot) -> None:
    dialog = GeneralSettingsDialog("192.0.2.10", {})
    qtbot.addWidget(dialog)

    assert dialog.categories == [
        "Appearance",
        "Scope display",
        "Acquisition and monitoring",
        "Acquisition files",
        "Coincidence",
        "Configuration persistence",
    ]
    assert dialog.pages.count() == len(dialog.categories)
    # Each page holds exactly the group its category names, with its controls.
    owners = {
        "Appearance": dialog.theme_combo,
        "Scope display": dialog.scope_refresh,
        "Acquisition and monitoring": dialog.psu_history,
        "Acquisition files": dialog.mca_output,
        "Coincidence": dialog.filter_zero_zc_offset,
        "Configuration persistence": dialog.auto_configuration,
    }
    for row, name in enumerate(dialog.categories):
        groups = dialog.pages.widget(row).findChildren(QGroupBox)
        assert [group.title() for group in groups] == [name]
        assert groups[0].isAncestorOf(owners[name])
    assert dialog.category_list.currentRow() == 0
    assert dialog.pages.currentIndex() == 0


def test_coincidence_filter_is_editable_in_its_own_category(qtbot: QtBot) -> None:
    dialog = GeneralSettingsDialog("192.0.2.10", {"coincidence_filter_zero_zc_offset": True})
    qtbot.addWidget(dialog)
    dialog.show_category("Coincidence")
    checkbox = dialog.filter_zero_zc_offset
    assert checkbox.text() == "Filter out events without ZC correction"
    assert checkbox.isChecked()
    assert resolve_context(checkbox).topic == "coincidence-timing"
    checkbox.click()
    assert dialog.settings["coincidence_filter_zero_zc_offset"] is False

    assert dialog.pages.currentWidget().isAncestorOf(dialog.fit_y0)
    assert dialog.fit_y0.isChecked()
    assert resolve_context(dialog.fit_y0).topic == "coincidence-timing"
    dialog.show()
    qtbot.waitExposed(dialog)
    qtbot.mouseClick(dialog.fit_y0, Qt.MouseButton.LeftButton)
    assert dialog.settings["coincidence_fit_y0"] is False


def test_choosing_a_category_shows_its_page(qtbot: QtBot) -> None:
    dialog = GeneralSettingsDialog("192.0.2.10", {})
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitExposed(dialog)

    dialog.category_list.setCurrentRow(3)
    assert dialog.pages.currentIndex() == 3
    assert dialog.mca_output.isVisible()
    assert not dialog.theme_combo.isVisible()

    dialog.show_category("Scope display")
    assert dialog.category_list.currentRow() == 1
    assert dialog.scope_refresh.isVisible()
    with pytest.raises(ValueError, match="no settings category"):
        dialog.show_category("Missing")
    assert dialog.category_list.currentRow() == 1


def test_general_settings_returns_edits_from_every_page(qtbot: QtBot) -> None:
    dialog = GeneralSettingsDialog("192.0.2.10", {})
    qtbot.addWidget(dialog)

    dialog.show_category("Scope display")
    dialog.scope_refresh.setValue(25)
    dialog.show_category("Acquisition files")
    dialog.mca_output.setCurrentIndex(dialog.mca_output.findData("root"))
    dialog.show_category("Appearance")

    # OK applies the pages that are no longer shown, not only the current one.
    assert dialog.settings["scope_refresh_rate_hz"] == 25
    assert dialog.settings["mca_dma_output_mode"] == "root"


def test_category_list_fits_its_longest_name(qtbot: QtBot) -> None:
    dialog = GeneralSettingsDialog("192.0.2.10", {})
    qtbot.addWidget(dialog)
    categories = dialog.category_list
    longest = max(
        categories.fontMetrics().horizontalAdvance(name) for name in dialog.categories
    )

    assert categories.minimumWidth() == categories.maximumWidth()
    assert longest < categories.width() < longest + 64
    assert resolve_context(categories).topic == "settings"


@pytest.mark.parametrize("enabled", [False, True])
def test_timestamp_option_is_on_the_acquisition_files_page(
    qtbot: QtBot, enabled: bool,
) -> None:
    dialog = GeneralSettingsDialog("192.0.2.10", {"timestamp_chosen_names": enabled})
    qtbot.addWidget(dialog)

    files_page = dialog.pages.widget(dialog.categories.index("Acquisition files"))
    assert files_page.isAncestorOf(dialog.timestamp_chosen_names)
    assert dialog.timestamp_chosen_names.isChecked() is enabled
    dialog.timestamp_chosen_names.setChecked(not enabled)
    assert dialog.settings["timestamp_chosen_names"] is (not enabled)
    assert resolve_context(dialog.timestamp_chosen_names).topic == "export"


def test_saved_configuration_carries_the_timestamp_option(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    timestamp_chosen_names: dict[str, bool],
) -> None:
    stored: dict[str, object] = {}

    class FakeSettings:
        def value(self, key: str, default: object = None, **_options: object) -> object:
            return stored.get(key, default)

        def setValue(self, key: str, value: object) -> None:  # noqa: N802
            stored[key] = value

    owner = QMainWindow()
    qtbot.addWidget(owner)
    ui = Ui_MainWindow()
    ui.setupUi(owner)
    window = SimpleNamespace(
        ui=ui,
        _controller=SimpleNamespace(refresh_dma_output_settings=Mock()),
        _save_developer_settings=Mock(),
        _apply_view_state=Mock(),
    )
    monkeypatch.setattr(app_module, "QSettings", FakeSettings)

    timestamp_chosen_names["enabled"] = True
    assert MainAppWindow.configuration_settings(window)["timestamp_chosen_names"] is True
    MainAppWindow.apply_configuration_settings(window, {"timestamp_chosen_names": True})
    assert stored["dma/timestamp_chosen_names"] is True
    # Older files without the key leave the current choice alone.
    MainAppWindow.apply_configuration_settings(window, {"log_y": True})
    assert stored["dma/timestamp_chosen_names"] is True


def test_mca_histogram_controls_are_in_view_menu(qtbot: QtBot) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    ui = Ui_MainWindow()
    ui.setupUi(window)

    view_actions = ui.menuView.actions()
    assert ui.actionShowRoi in view_actions
    assert ui.actionDifferentialHistogram in view_actions
    assert ui.actionLogY in view_actions
    assert ui.actionShowRoi.isCheckable()
    assert ui.actionDifferentialHistogram.isCheckable()
    assert ui.actionLogY.isCheckable()


def test_channel_panels_hide_controls_moved_to_general_settings(qtbot: QtBot) -> None:
    scope_widget = QWidget()
    mca_widget = QWidget()
    psu_widget = QWidget()
    qtbot.addWidget(scope_widget)
    qtbot.addWidget(mca_widget)
    qtbot.addWidget(psu_widget)
    scope = Ui_ScopeView()
    mca = Ui_MCAView()
    psu = Ui_PSUView()
    scope.setupUi(scope_widget)
    mca.setupUi(mca_widget)
    psu.setupUi(psu_widget)

    assert scope.groupDisplay.isHidden()
    assert mca.labelRefreshRate.isHidden()
    assert mca.spinRefreshRate.isHidden()
    assert psu.labelRefreshRate.isHidden()
    assert psu.spinRefreshRate.isHidden()
    assert psu.labelTimeRange.isHidden()
    assert psu.spinTimeRange.isHidden()


def test_app_applies_general_settings_to_controllers_and_global_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored: dict[str, object] = {}

    class FakeSettings:
        def setValue(self, key: str, value: object) -> None:  # noqa: N802
            stored[key] = value

    controller = SimpleNamespace(
        apply_general_configuration_settings=Mock(),
        refresh_dma_output_settings=Mock(),
    )
    save_preferences = Mock()
    window = SimpleNamespace(
        _controller=controller,
        _save_developer_settings=save_preferences,
    )
    monkeypatch.setattr(app_module, "QSettings", FakeSettings)
    values = {
        "scope_display_mode": 1,
        "scope_persistence": 800,
        "scope_refresh_rate_hz": 15,
        "mca_refresh_rate_hz": 6,
        "psu_refresh_interval_ms": 700,
        "psu_plot_time_range_s": 180,
        "dma_save_folder": "captures",
        "mca_dma_output_mode": "root",
        "timestamp_chosen_names": True,
        "coincidence_filter_zero_zc_offset": True,
        "coincidence_fit_y0": False,
    }

    MainAppWindow._apply_general_settings(window, values)

    controller.apply_general_configuration_settings.assert_called_once_with(values)
    assert stored["general/coincidence_filter_zero_zc_offset"] == 1
    assert stored["general/coincidence_fit_y0"] == 0
    controller.refresh_dma_output_settings.assert_called_once_with()
    assert stored["dma/save_folder"] == "captures"
    assert stored["dma/mca_output_mode"] == "root"
    assert stored["dma/timestamp_chosen_names"] is True
    save_preferences.assert_called_once_with()


@pytest.mark.parametrize(
    ("saved_tab", "availability", "current_tab", "expected_tab"),
    [
        (tab, "disabled", "tabScope", "tabScope")
        for tab in (
            "tabCurrent", "tabMCA", "tabPSD", "tabCoincidence", "tabPSU", "tabExternal"
        )
    ]
    + [
        ("tabPSU", "enabled", "tabScope", "tabPSU"),
        ("tabSystemLog", "hidden", "tabMCA", "tabMCA"),
        ("tabPSU", "disabled", "tabPSU", "tabScope"),
        (-1, "enabled", "tabMCA", "tabMCA"),
        (999, "enabled", "tabMCA", "tabMCA"),
    ],
)
def test_restoring_active_tab_selects_only_available_workspaces(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    saved_tab: str | int,
    availability: str,
    current_tab: str,
    expected_tab: str,
) -> None:
    owner = QMainWindow()
    qtbot.addWidget(owner)
    ui = Ui_MainWindow()
    ui.setupUi(owner)
    tabs = ui.mainTabs
    saved_index = tabs.indexOf(getattr(ui, saved_tab)) if isinstance(saved_tab, str) else saved_tab
    if availability == "disabled":
        tabs.setTabEnabled(saved_index, False)
    elif availability == "hidden":
        tabs.setTabVisible(saved_index, False)
    # Programmatic Qt selection can even leave a disabled tab current.
    tabs.setCurrentWidget(getattr(ui, current_tab))
    window = SimpleNamespace(
        ui=ui,
        _controller=SimpleNamespace(refresh_dma_output_settings=Mock()),
        _save_developer_settings=Mock(),
        _apply_view_state=Mock(),
    )
    monkeypatch.setattr(app_module, "QSettings", Mock())

    MainAppWindow.apply_configuration_settings(window, {"active_tab": saved_index})

    assert tabs.currentWidget() is getattr(ui, expected_tab)
    assert tabs.isTabEnabled(tabs.currentIndex())
    assert tabs.isTabVisible(tabs.currentIndex())


def test_l_toggles_mca_log_action_only_while_histogram_is_hovered(
    qtbot: QtBot,
) -> None:
    owner = QWidget()
    qtbot.addWidget(owner)
    action = QAction(owner)
    action.setCheckable(True)
    controller = SimpleNamespace(mca_histogram_under_mouse=Mock(return_value=True))
    window = SimpleNamespace(
        isVisible=lambda: True,
        _controller=controller,
        ui=SimpleNamespace(actionLogY=action),
    )
    event = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_L,
        Qt.KeyboardModifier.NoModifier,
    )

    assert MainAppWindow._try_mca_log_shortcut(window, event)
    assert action.isChecked()

    controller.mca_histogram_under_mouse.return_value = False
    assert not MainAppWindow._try_mca_log_shortcut(window, event)
    assert action.isChecked()


def test_enabling_auto_configuration_saves_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = SimpleNamespace(
        exec=lambda: True,
        auto_configuration_is_enabled=True,
        settings={"scope_refresh_rate_hz": 12},
    )
    save = Mock(return_value=True)
    apply = Mock()
    persist = Mock()
    status = SimpleNamespace(showMessage=Mock())
    window = SimpleNamespace(
        _host="192.0.2.10",
        _general_settings_values=lambda: {},
        _apply_general_settings=apply,
        _save_auto_configuration=save,
        statusBar=lambda: status,
    )
    monkeypatch.setattr(
        app_module,
        "GeneralSettingsDialog",
        lambda _device_address, _values, _parent: dialog,
    )
    monkeypatch.setattr(app_module, "set_auto_configuration_enabled", persist)
    monkeypatch.setattr(
        app_module,
        "auto_configuration_path",
        lambda _device_address: Path("last-configuration.yaml"),
    )

    MainAppWindow._on_general_settings(window)

    apply.assert_called_once_with(dialog.settings)
    save.assert_called_once_with(show_error=True)
    persist.assert_called_once_with(True)
    assert "Automatic configuration saved" in status.showMessage.call_args.args[0]


def test_failed_initial_auto_save_leaves_feature_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialog = SimpleNamespace(
        exec=lambda: True,
        auto_configuration_is_enabled=True,
        settings={},
    )
    persist = Mock()
    window = SimpleNamespace(
        _host="192.0.2.10",
        _general_settings_values=lambda: {},
        _apply_general_settings=Mock(),
        _save_auto_configuration=Mock(return_value=False),
    )
    monkeypatch.setattr(
        app_module,
        "GeneralSettingsDialog",
        lambda _device_address, _values, _parent: dialog,
    )
    monkeypatch.setattr(app_module, "set_auto_configuration_enabled", persist)

    MainAppWindow._on_general_settings(window)

    persist.assert_called_once_with(False)


def test_auto_configuration_save_creates_platform_config_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "nested" / "last-configuration.yaml"
    controller = SimpleNamespace(save_all_settings=Mock())
    window = SimpleNamespace(_controller=controller, _host="192.0.2.10")
    monkeypatch.setattr(
        app_module,
        "auto_configuration_path",
        lambda _device_address: snapshot,
    )

    saved = MainAppWindow._save_auto_configuration(window, show_error=False)

    assert saved is True
    assert snapshot.parent.is_dir()
    controller.save_all_settings.assert_called_once_with(snapshot)


def test_startup_restores_auto_configuration_without_explicit_config(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "last-configuration.yaml"
    snapshot.write_text("format_version: 3\n", encoding="utf-8")
    stages: list[str] = []
    controller = SimpleNamespace(
        load_all_settings=Mock(),
        save_all_settings=Mock(),
        shutdown=Mock(),
    )

    monkeypatch.setattr(MainAppWindow, "_setup_ui", lambda _self: None)
    monkeypatch.setattr(MainAppWindow, "_apply_view_state", lambda _self: None)
    monkeypatch.setattr(MainAppWindow, "_save_developer_settings", lambda _self: None)
    monkeypatch.setattr(app_module, "MainWindowController", Mock(return_value=controller))
    monkeypatch.setattr(app_module, "auto_configuration_enabled", lambda: True)
    monkeypatch.setattr(
        app_module,
        "auto_configuration_path",
        lambda device_address: (
            snapshot if device_address == "192.0.2.10" else Path("wrong")
        ),
    )

    window = MainAppWindow(
        host="192.0.2.10",
        config_path=None,
        on_progress=stages.append,
    )
    qtbot.addWidget(window)

    controller.load_all_settings.assert_called_once_with(snapshot)
    assert "Restoring the last configuration..." in stages


def test_explicit_config_takes_precedence_over_auto_configuration(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit = Path("explicit.yaml")
    controller = SimpleNamespace(
        load_all_settings=Mock(),
        save_all_settings=Mock(),
        shutdown=Mock(),
    )

    monkeypatch.setattr(MainAppWindow, "_setup_ui", lambda _self: None)
    monkeypatch.setattr(MainAppWindow, "_apply_view_state", lambda _self: None)
    monkeypatch.setattr(MainAppWindow, "_save_developer_settings", lambda _self: None)
    monkeypatch.setattr(app_module, "MainWindowController", Mock(return_value=controller))
    monkeypatch.setattr(app_module, "auto_configuration_enabled", lambda: True)

    window = MainAppWindow(config_path=explicit)
    qtbot.addWidget(window)

    controller.load_all_settings.assert_called_once_with(explicit)


def test_close_saves_auto_configuration_before_hardware_shutdown(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class CloseTrackingWindow(MainAppWindow):
        def __init__(self) -> None:
            QMainWindow.__init__(self)
            self._controller = SimpleNamespace(shutdown=lambda: events.append("shutdown"))

        def _save_auto_configuration(self, *, show_error: bool) -> bool:
            assert show_error is False
            events.append("save")
            return True

        def _save_developer_settings(self) -> None:
            events.append("preferences")

    window = CloseTrackingWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(app_module, "auto_configuration_enabled", lambda: True)

    MainAppWindow.closeEvent(window, QCloseEvent())

    assert events == ["save", "preferences", "shutdown"]
