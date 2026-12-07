"""Kivy dashboard: complete frame results, state-driven controls and reusable views."""

from dataclasses import replace
from time import monotonic
from pathlib import Path
from threading import Thread
import os
import subprocess
import sys
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.anchorlayout import AnchorLayout
from kivy.uix.button import Button
from kivy.uix.checkbox import CheckBox
from kivy.uix.gridlayout import GridLayout
from kivy.uix.dropdown import DropDown
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.progressbar import ProgressBar
from kivy.uix.scrollview import ScrollView
from kivy.uix.spinner import Spinner
from kivy.uix.splitter import Splitter
from kivy.uix.tabbedpanel import TabbedPanel, TabbedPanelItem
from kivy.uix.textinput import TextInput
from kivy.graphics import Color, Rectangle
from App.ui.theme import Card, SourceInput, Menu, Dialog, TEXT, MUTED, SURFACE, rounded
from App.core.controller import AppController
from App.services.diagnostics import safe_message, display_source
from App.services.session_actions import ExportJob
from App.services.file_picker import choose_macos_file
from App.ui.rendering import FramePreparer
from App.ui.state import SessionCoordinator, ObjectRegistry, control_availability
from App.ui.widgets import (
    VideoView,
    SceneOverlay,
    ObjectPanel,
    SeekSlider,
    FocusButton,
    FocusCheckBox,
    BACKGROUND,
    ACCENT,
    InspectorTabs,
    IconButton,
)


MODE_LABELS = {"analysis": "аналіз", "realtime": "реальний час"}
MODE_VALUES = {label: key for key, label in MODE_LABELS.items()}
STATE_LABELS = {
    "idle": "Очікування",
    "opening": "Відкриття",
    "running": "Виконується",
    "paused": "Пауза",
    "seeking": "Пошук",
    "completed": "Завершено",
    "error": "Помилка",
}
MODEL_STATE_LABELS = {
    "Not loaded": "Не завантажено",
    "Ready": "Готово",
    "Waiting for history": "Очікування історії",
    "IMM only": "Лише IMM",
    "IMM ready": "IMM готовий",
    "Opening source": "Відкриття джерела",
    "Loading processing components": "Завантаження модулів",
    "Loading detector": "Завантаження детектора",
    "Loading Transformer": "Завантаження Transformer",
    "Transformer error; select IMM": "Помилка Transformer; оберіть IMM",
}


def format_objects_count(count):
    if count % 10 == 1 and count % 100 != 11:
        return f"{count} об’єкт"
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return f"{count} об’єкти"
    return f"{count} об’єктів"


class DashboardApp(App):
    title = "Моніторинг траєкторій"

    def __init__(self, config, controller_factory=AppController, **kwargs):
        super().__init__(**kwargs)
        self.settings = config
        self.sessions = SessionCoordinator(controller_factory)
        self.registry = ObjectRegistry(retention=2)
        self.export_job = ExportJob()
        self.preparer = None
        self.last_result = self.prepared = None
        self.last_location = None
        self.thumbnails = {}
        self.last_snapshot = None
        self.dragging = False
        self.sidebar_visible = True
        self.last_status = self.last_objects = 0.0
        self.seen_state = None
        self.seen_model_error = None
        self.notice_kind = "status"
        self.message = "Оберіть джерело для початку. Налаштування застосовуються під час відкриття."
        self.details_text = ""
        self.seen_error = None
        self.dirty = False
        self.redraw_ms = self.conversion_ms = 0.0

    @property
    def controller(self):
        return self.sessions.controller

    def build(self):
        Window.clearcolor = BACKGROUND
        self.preparer = FramePreparer()
        root = Card(elevation=0, orientation="vertical", padding=dp(16), spacing=dp(8))
        with root.canvas.before:
            Color(*BACKGROUND)
            backdrop = Rectangle(pos=root.pos, size=root.size)
        root.bind(
            pos=lambda _, value: setattr(backdrop, "pos", value),
            size=lambda _, value: setattr(backdrop, "size", value),
        )
        self.source_label = Label(
            text="Немає джерела",
            size_hint_y=None,
            height=dp(28),
            color=MUTED,
            halign="center",
            valign="middle",
            font_size="13sp",
            shorten=True,
        )
        self.source_label.bind(
            size=lambda widget, size: setattr(widget, "text_size", size)
        )
        self.status_grid = GridLayout(
            cols=4, size_hint_y=None, height=dp(26), spacing=dp(6)
        )
        self.status_labels = {}
        for key in ("state", "source", "fps", "device", "objects", "time", "model"):
            label = Label(text="—", color=MUTED, font_size="12sp")
            self.status_labels[key] = label
            if key in ("state", "fps", "objects", "time"):
                self.status_grid.add_widget(label)
        root.add_widget(self.status_grid)
        source_bar = Card(
            size_hint_y=None, height=dp(66), spacing=dp(8), padding=dp(10)
        )
        self.location = SourceInput(
            hint_text="Шлях до відео, веб-URL або RTSP-потік", multiline=False
        )
        self.location.bind(on_text_validate=self.open_video)
        self.mode = Menu(
            text=MODE_LABELS.get(self.settings.mode, self.settings.mode),
            values=tuple(MODE_LABELS.values()),
            size_hint_x=0.2,
        )
        self.speed = Menu(
            text=f"{self.settings.playback_speed:g}x",
            values=("0.5x", "1x", "2x"),
            size_hint_x=0.12,
        )
        self.browse_button = self.icon_button("folder", "Обрати відео", self.browse)
        self.stream_button = self.icon_button(
            "stream", "Відкрити URL / потік RTSP", self.show_stream_input
        )
        self.open_button = self.icon_button("open", "Відкрити джерело", self.open_video)
        self.open_button.fill_color = ACCENT
        self.open_button.color = (1, 1, 1, 1)
        self.sidebar_button = self.button("Сховати панель", self.toggle_sidebar, 0.18)
        for widget in (
            self.location,
            self.browse_button,
            self.stream_button,
            self.open_button,
        ):
            source_bar.add_widget(widget)
        root.add_widget(source_bar)
        self.feedback = Label(
            text=self.message,
            size_hint_y=None,
            height=dp(28),
            color=MUTED,
            font_size="12sp",
            halign="left",
            valign="middle",
        )
        self.feedback.bind(size=lambda widget, size: setattr(widget, "text_size", size))
        root.add_widget(self.feedback)
        self.progress = ProgressBar(max=100, value=0, size_hint_y=None, height=dp(4))
        self.progress.opacity = 0
        root.add_widget(self.progress)
        self.content = BoxLayout(spacing=dp(10))
        self.video_column = BoxLayout(
            orientation="vertical", spacing=dp(12), size_hint_x=1
        )
        self.video_column.add_widget(self.source_label)
        self.video = VideoView()
        self.video_column.add_widget(self.video)
        self.content.add_widget(self.video_column)
        self.sidebar = BoxLayout(size_hint_x=None, width=dp(320))
        panel = Card(orientation="vertical", spacing=dp(10), padding=dp(12))
        self.tabs = InspectorTabs()
        self.objects = ObjectPanel(self.select_object)
        self.trajectory = BoxLayout(orientation="vertical", spacing=dp(6))
        self.map = SceneOverlay()
        self.map_empty = Label(
            color=MUTED,
            text="Траєкторії з’являться після виявлення об’єкта.",
            font_size="13sp",
            size_hint_y=None,
            height=dp(40),
        )
        self.trajectory.add_widget(self.map_empty)
        self.trajectory.add_widget(self.map)
        map_controls = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(6))
        map_controls.add_widget(self.button("Умістити шлях", self.fit_map))
        map_controls.add_widget(self.button("Скинути вид", self.reset_map))
        self.trajectory.add_widget(map_controls)
        self.session_label = Label(
            color=TEXT,
            text="Сеанс ще не розпочато. Результати зберігаються автоматично.",
            font_size="13sp",
            halign="left",
            valign="top",
            size_hint_y=None,
        )
        self.session_label.bind(
            width=lambda widget, width: setattr(widget, "text_size", (width, None)),
            texture_size=lambda widget, size: setattr(
                widget, "height", size[1] + dp(20)
            ),
        )
        session_scroll = ScrollView()
        session_scroll.add_widget(self.session_label)
        self.tab_items = {}
        for key, title, widget in (
            ("Objects", "Об’єкти", self.objects),
            ("Trajectory", "Траєкторія", self.trajectory),
            ("Session", "Сеанс", session_scroll),
        ):
            item = self.tabs.add_tab(title, widget)
            self.tab_items[key] = item
        Clock.schedule_once(lambda _: self.tabs.switch_to(self.tab_items["Objects"]), 0)
        self.tabs.bind(current_tab=lambda *_: self.mark_dirty())
        panel.add_widget(self.tabs)
        self.selection_label = Label(
            text="Оберіть об’єкт для перегляду деталей.",
            color=MUTED,
            font_size="12sp",
            size_hint_y=None,
            height=dp(38),
            halign="left",
            valign="middle",
        )
        self.selection_label.bind(
            size=lambda widget, size: setattr(widget, "text_size", size)
        )
        panel.add_widget(self.selection_label)
        self.sidebar.add_widget(panel)
        self.content.add_widget(self.sidebar)
        root.add_widget(self.content)
        self.timeline = SeekSlider(
            self.begin_seek,
            self.end_seek,
            min=0,
            max=1,
            step=1,
            disabled=True,
            size_hint_y=None,
            height=dp(28),
        )
        playback = Card(
            orientation="vertical",
            size_hint_y=None,
            height=dp(94),
            padding=(dp(12), dp(8)),
            spacing=dp(4),
        )
        self.playback_card = playback
        playback.add_widget(self.timeline)
        self.controls = BoxLayout(
            size_hint=(None, None), width=dp(148), height=dp(44), spacing=dp(8)
        )
        self.buttons = {}
        actions = [
            ("pause", "Пауза / відтворення", self.pause),
            ("back", "Попередній кадр", lambda *_: self.step(-1)),
            ("next", "Наступний кадр", lambda *_: self.step(1)),
            ("restart", "Спочатку", self.restart),
            ("stop", "Зупинити", self.stop_video),
            ("screenshot", "Знімок екрана", self.screenshot),
            ("export", "Зупинити й експортувати", self.export),
        ]
        for key, title, callback in actions:
            button = (
                self.icon_button("pause" if key == "pause" else "stop", title, callback)
                if key in ("pause", "stop")
                else self.button(title, callback)
            )
            if key == "pause":
                button.fill_color = (0.82, 0.92, 0.93, 1)
            self.buttons[key] = button
            if key in ("pause", "stop"):
                self.controls.add_widget(button)
        self.more_button = self.icon_button("more", "Інші дії", self.open_more)
        self.controls.add_widget(self.more_button)
        control_anchor = AnchorLayout(anchor_x="center", anchor_y="center")
        control_anchor.add_widget(self.controls)
        playback.add_widget(control_anchor)
        self.video_column.add_widget(playback)
        self.overlays = GridLayout(
            cols=3, size_hint_y=None, height=dp(36), spacing=dp(6)
        )
        self.overlays.add_widget(Label(color=TEXT, text="Накладання", font_size="12sp"))
        self.trail_toggle = self.toggle(self.overlays, "Слід", True)
        self.transformer_toggle = FocusCheckBox(active=False)
        self.imm_toggle = FocusCheckBox(active=False)
        self.predictor = (
            "Transformer"
            if self.settings.transformer_enabled
            else "IMM" if self.settings.imm_enabled else None
        )
        predictor_bar = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(8))
        predictor_bar.add_widget(
            Label(
                text="Прогноз",
                color=MUTED,
                font_size="12sp",
                size_hint_x=None,
                width=dp(64),
            )
        )
        self.predictor_buttons = {}
        for name, enabled in (
            ("IMM", self.settings.imm_enabled),
            ("Transformer", self.settings.transformer_enabled),
        ):
            button = self.button(name, lambda _, name=name: self.select_predictor(name))
            button.disabled = not enabled
            self.predictor_buttons[name] = button
            predictor_bar.add_widget(button)
        panel.add_widget(predictor_bar, index=len(panel.children))
        self.select_predictor(self.predictor)
        display_card = Card(
            elevation=0,
            orientation="vertical",
            size_hint_y=None,
            height=dp(76),
            padding=(dp(12), dp(4)),
        )
        display_card.add_widget(self.overlays)
        self.legend = Label(
            text="Спостереження: жовта суцільна  ·  "
            + (
                "Transformer: синя пунктирна"
                if self.predictor == "Transformer"
                else (
                    "IMM: зелена пунктирна"
                    if self.predictor == "IMM"
                    else "Без прогнозу"
                )
            ),
            font_size="12sp",
            size_hint_y=None,
            height=dp(26),
        )
        self.legend.color = MUTED
        display_card.add_widget(self.legend)
        self.display_card = display_card
        footer = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(8))
        self.retry_button = self.button("Повторити джерело", self.retry)
        self.details_button = self.button("Деталі", self.show_details)
        self.folder_button = self.button("Папка сеансу", self.open_folder)
        for widget in (self.retry_button, self.details_button, self.folder_button):
            footer.add_widget(widget)
        self._build_more_menu()
        self.tick = Clock.schedule_interval(self.poll, 1 / 30)
        self.layout_trigger = Clock.create_trigger(self.apply_layout, 0)
        Window.bind(size=self.adapt_layout, on_key_down=self.key_down)
        Clock.schedule_once(lambda _: self.adapt_layout(), 0)
        self.update_controls(None)
        return root

    def open_more(self, *_):
        self.more_menu.open(self.more_button)

    def show_source_settings(self, *_):
        self.more_menu.dismiss()
        content = Card(
            elevation=0, orientation="vertical", padding=dp(16), spacing=dp(12)
        )
        content.add_widget(
            Label(
                text="Налаштування застосовуються під час відкриття джерела.",
                color=MUTED,
                size_hint_y=None,
                height=dp(32),
            )
        )
        for title, control in (
            ("Режим оброблення", self.mode),
            ("Швидкість відтворення", self.speed),
        ):
            if control.parent:
                control.parent.remove_widget(control)
            row = BoxLayout(spacing=dp(12), size_hint_y=None, height=dp(44))
            row.add_widget(Label(text=title, color=TEXT))
            control.size_hint_x = 1
            row.add_widget(control)
            content.add_widget(row)
        self.settings_popup = Dialog(
            title="Налаштування джерела",
            title_color=TEXT,
            separator_color=(0.82, 0.87, 0.9, 1),
            background="",
            background_color=SURFACE,
            content=content,
            size_hint=(None, None),
            size=(dp(460), dp(295)),
        )
        content.add_widget(
            self.button("Готово", lambda *_: self.settings_popup.dismiss())
        )
        self.settings_popup.open()

    def show_display_settings(self, *_):
        self.more_menu.dismiss()
        if self.display_card.parent:
            self.display_card.parent.remove_widget(self.display_card)
        content = Card(
            elevation=0, orientation="vertical", padding=dp(16), spacing=dp(12)
        )
        self.display_card.size_hint_y = 1
        self.overlays.cols = 3
        content.add_widget(self.display_card)
        popup = Dialog(
            title="Параметри відображення",
            title_color=TEXT,
            separator_color=(0.82, 0.87, 0.9, 1),
            background="",
            background_color=SURFACE,
            content=content,
            size_hint=(None, None),
            size=(min(Window.width - dp(40), dp(720)), dp(220)),
        )
        done = self.button("Готово", lambda *_: popup.dismiss())
        done.size_hint_y, done.height = None, dp(42)
        content.add_widget(done)
        self.display_popup = popup
        popup.open()

    @staticmethod
    def icon_button(icon, label, callback):
        button = IconButton(icon, label, size_hint=(None, 1), width=dp(44))
        button.bind(on_release=callback)
        return button

    @staticmethod
    def button(text, callback, width=1):
        button = FocusButton(
            text=text,
            size_hint_x=width,
            background_normal="",
            background_color=SURFACE,
            font_size="12sp",
        )
        button.bind(on_release=callback)
        return button

    def toggle(self, container, text, active):
        container.add_widget(Label(text=text, color=MUTED, font_size="12sp"))
        check = FocusCheckBox(active=active)
        check.bind(active=lambda *_: self.mark_dirty())
        container.add_widget(check)
        return check

    def select_predictor(self, name):
        if name == "IMM" and not self.settings.imm_enabled:
            return
        if name == "Transformer" and not self.settings.transformer_enabled:
            return
        self.predictor = name
        if self.controller and hasattr(self.controller, "set_predictor") and name:
            self.controller.set_predictor(name.lower())
        self.transformer_toggle.active = name == "Transformer"
        self.imm_toggle.active = name == "IMM"
        for title, button in self.predictor_buttons.items():
            selected = title == name
            button.fill_color = (0.82, 0.92, 0.93, 1) if selected else SURFACE
            button.color = ACCENT if selected else MUTED
            button.bold = selected
        if hasattr(self, "legend"):
            self.legend.text = "Спостереження: жовта суцільна  ·  " + (
                "Transformer: синя пунктирна"
                if name == "Transformer"
                else "IMM: зелена пунктирна" if name == "IMM" else "Без прогнозу"
            )
        self.dirty = True

    @property
    def overlay_options(self):
        return (
            self.trail_toggle.active,
            self.predictor == "Transformer",
            self.predictor == "IMM",
        )

    def mark_dirty(self):
        self.dirty = True

    def adapt_layout(self, *_):
        self.layout_trigger()

    def apply_layout(self, *_):
        narrow = Window.width < dp(950)
        self.content.orientation = "horizontal"
        self.video.size_hint = (1, 1)
        self.sidebar.size_hint = (None, 1)
        self.sidebar.width = max(dp(320), min(Window.width * 0.3, dp(650)))
        self.controls.height = dp(42)
        self.playback_card.height = dp(94)
        self.status_grid.cols = 4
        self.status_grid.height = dp(26)
        self.legend.font_size = "10sp" if narrow else "12sp"
        self.dirty = True

    def toggle_sidebar(self, *_):
        self.sidebar_visible = not self.sidebar_visible
        if self.sidebar_visible:
            self.content.add_widget(self.sidebar)
        else:
            self.content.remove_widget(self.sidebar)
        self.sidebar_button.text = (
            "Сховати панель" if self.sidebar_visible else "Показати панель"
        )
        self.adapt_layout()

    def show_stream_input(self, *_):
        content = Card(
            elevation=0, orientation="vertical", padding=dp(16), spacing=dp(12)
        )
        field = SourceInput(
            hint_text="https://… або rtsp://…",
            multiline=False,
            size_hint_y=None,
            height=dp(44),
        )
        if "://" in self.location.text:
            field.text = self.location.text
        content.add_widget(field)
        actions = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(8))
        popup = Dialog(
            title="Відкрити потік",
            content=content,
            size_hint=(None, None),
            size=(min(Window.width - dp(32), dp(600)), dp(200)),
        )

        def connect(*_):
            location = field.text.strip()
            if not location:
                field.focus = True
                return
            popup.dismiss()
            self.location.text = location
            self.open_video()

        actions.add_widget(self.button("Скасувати", lambda *_: popup.dismiss()))
        actions.add_widget(self.button("Відкрити", connect))
        content.add_widget(actions)
        field.bind(on_text_validate=connect)
        self.stream_popup, self.stream_input = popup, field
        popup.open()
        Clock.schedule_once(
            lambda _: setattr(field, "focus", True) if popup.parent else None, 0.1
        )

    def browse(self, *_):
        if sys.platform != "darwin":
            self.browse_in_app()
            return
        if getattr(self, "picker_active", False):
            return
        self.picker_active = True
        self.browse_button.disabled = True

        def pick():
            try:
                path = choose_macos_file()
                Clock.schedule_once(lambda _: complete(path))
            except Exception as error:
                message = safe_message(error)
                Clock.schedule_once(lambda _, message=message: failed(message))

        def complete(path):
            self.picker_active = False
            self.browse_button.disabled = False
            if path:
                self.set_location(path)

        def failed(message):
            complete(None)
            self.notify(message, error=True)

        Thread(target=pick, name="native-file-picker", daemon=True).start()

    def browse_in_app(self, *_):
        # Keep file selection available without optional platform bridges.
        path = Path(self.location.text).expanduser()
        directory = (
            path.parent if path.is_file() else path if path.is_dir() else Path.home()
        )
        chooser = FileChooserListView(
            path=str(directory), multiselect=False, dirselect=False
        )
        tree = chooser.layout.ids.treeview
        tree.odd_color, tree.even_color = (0.945, 0.96, 0.975, 1), SURFACE

        def style_entry(_, entry, *args):
            entry.color_selected = (0.82, 0.92, 0.93, 1)
            for widget in entry.walk():
                if isinstance(widget, Label):
                    widget.color = TEXT

        chooser.bind(on_entry_added=style_entry, on_subentry_to_entry=style_entry)
        content = Card(
            elevation=0, orientation="vertical", padding=dp(12), spacing=dp(12)
        )
        content.add_widget(chooser)
        actions = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(8))
        popup = Dialog(title="Відкрити відео", content=content, size_hint=(0.85, 0.8))

        def selected(*_):
            if chooser.selection and Path(chooser.selection[0]).is_file():
                popup.dismiss()
                self.set_location(chooser.selection[0])

        open_button = self.button("Відкрити", selected)
        open_button.disabled = True
        chooser.bind(
            selection=lambda _, paths: setattr(
                open_button, "disabled", not paths or not Path(paths[0]).is_file()
            ),
            on_submit=selected,
        )
        actions.add_widget(self.button("Скасувати", lambda *_: popup.dismiss()))
        actions.add_widget(open_button)
        content.add_widget(actions)
        self.file_popup, self.file_chooser = popup, chooser
        popup.open()

    def set_location(self, path):
        self.location.text = path
        self.open_video()

    def open_video(self, *_):
        location = self.location.text.strip()
        if not location:
            self.notify("Вкажіть шлях до відео або URL джерела.", error=True)
            self.location.focus = True
            return
        if self.last_location and location == display_source(self.last_location):
            location = self.last_location
        self.start_source(location)

    def start_source(self, location):
        if self.export_job.busy:
            self.notify(
                "Дочекайтеся завершення поточного експорту перед відкриттям нового джерела."
            )
            return
        self.last_location = location
        config = replace(
            self.settings,
            mode=MODE_VALUES.get(self.mode.text, self.mode.text),
            playback_speed=float(self.speed.text[:-1]),
            camera_mode="static",
            realtime_predictor=(
                self.predictor.lower() if self.predictor else "transformer"
            ),
        )
        self.last_result = self.prepared = None
        self.registry.clear()
        self.objects.clear()
        self.thumbnails.clear()
        self.map.clear()
        self.video.clear()
        self.seen_error = None
        self.seen_model_error = None
        self.predictor_buttons["Transformer"].disabled = (
            not self.settings.transformer_enabled
        )
        self.sessions.open(config, location)
        self.location.text = display_source(location) if "://" in location else location
        self.notify(
            (
                "Відкриття джерела…"
                if not self.sessions.pending
                else "Завершення попереднього сеансу…"
            ),
            kind="status",
        )
        self.dirty = True

    def retry(self, *_):
        if self.last_location:
            self.start_source(self.last_location)

    def pause(self, *_):
        if self.controller and self.controller.toggle_pause():
            self.notify(
                "Пауза — поточний кадр зафіксовано."
                if self.controller.paused.is_set()
                else "Відтворення продовжено."
            )

    def restart(self, *_):
        if self.controller:
            snapshot = self.controller.snapshot()
            if snapshot.finished and snapshot.seekable:
                self.retry()
            elif snapshot.can_seek:
                self.controller.seek(0)

    def step(self, offset):
        if self.controller and self.last_result:
            self.controller.step(self.last_result.packet.frame_index + offset)

    def stop_video(self, *_):
        self.sessions.stop()
        self.notify("Зупинення та збереження сеансу…")
        self.timeline.disabled = True
        self.update_controls(self.controller.snapshot() if self.controller else None)

    def begin_seek(self):
        self.dragging = True

    def end_seek(self, value):
        self.dragging = False
        if self.controller and self.controller.seek(value):
            self.notify("Пошук — очікування потрібного кадру…")

    def key_down(self, window, key, scancode, codepoint, modifiers):
        focused_input = self.location.focus or any(
            getattr(widget, "focus", False)
            for widget in self.root.walk()
            if isinstance(widget, TextInput)
        )
        focused_button = any(
            widget.focus
            for widget in self.root.walk()
            if isinstance(widget, (FocusButton, FocusCheckBox))
        )
        if focused_input or focused_button or modifiers:
            return False
        if key == 32:
            self.pause()
        elif key == 276:
            self.step(-1)
        elif key == 275:
            self.step(1)
        else:
            return False
        return True

    def select_object(self, tid):
        self.registry.select(tid)
        self.dirty = True
        self.last_objects = 0

    def fit_map(self, *_):
        self.map.fitted = True
        self.dirty = True

    def reset_map(self, *_):
        self.map.fitted = False
        self.dirty = True

    def notify(self, message, error=False, kind="action"):
        self.notice_kind = kind
        self.message = message
        self.feedback.text = (
            message if len(message) <= 170 else message[:145] + "… Див. деталі."
        )
        self.feedback.color = (0.7, 0.22, 0.18, 1) if error else (0.25, 0.4, 0.46, 1)
        if error or len(message) > 170:
            self.details_text = message

    def update_controls(self, snapshot):
        allowed = control_availability(
            snapshot, self.last_result is not None, self.export_job.busy
        )
        for key, button in self.buttons.items():
            permission = "step" if key in {"back", "next"} else key
            button.disabled = not allowed[permission]
        self.buttons["pause"].icon = "play" if snapshot and snapshot.paused else "pause"
        self.buttons["pause"].action_label = (
            "Продовжити" if snapshot and snapshot.paused else "Пауза"
        )
        self.buttons["export"].text = (
            "Експортувати сеанс"
            if snapshot and snapshot.finished
            else "Зупинити й експортувати"
        )
        self.mode.disabled = self.speed.disabled = not allowed["settings"]
        self.retry_button.disabled = (
            self.last_location is None
            or bool(self.sessions.pending)
            or self.export_job.busy
        )
        self.details_button.disabled = not self.details_text
        self.folder_button.disabled = self.sessions.session_path is None
        self.open_button.disabled = self.export_job.busy
        self.timeline.disabled = snapshot is None or not snapshot.can_seek

    def poll(self, _):
        if self.sessions.pump():
            self.notify("Відкриття джерела…", kind="status")
        controller = self.controller
        snapshot = controller.snapshot() if controller else None
        if controller:
            result = controller.poll()
            if result is not None:
                self.preparer.submit(
                    (
                        result,
                        self.sidebar_visible
                        and self.tabs.current_tab is self.tab_items["Objects"],
                    )
                )
        prepared = self.preparer.poll()
        if (
            prepared is not None
            and snapshot
            and prepared.result.packet.segment == snapshot.generation
        ):
            # The previous session may still have a frame in the preparation queue.
            if prepared.result.packet.captured_at >= self.sessions.started_at:
                self.prepared, self.last_result = prepared, prepared.result
                if self.registry.segment != self.last_result.packet.segment:
                    self.thumbnails.clear()
                self.registry.update(self.last_result)
                self.thumbnails.update(prepared.thumbnails)
                self.thumbnails = {
                    tid: rgb
                    for tid, rgb in self.thumbnails.items()
                    if tid in self.registry.objects
                }
                self.conversion_ms = prepared.conversion_ms
                self.dirty = True
                if not self.dragging:
                    self.timeline.value = self.last_result.packet.frame_index
        now = monotonic()
        if self.prepared and self.dirty:
            self.video.show(self.prepared, self.registry.selected, self.overlay_options)
            if (
                self.sidebar_visible
                and self.tabs.current_tab is self.tab_items["Trajectory"]
            ):
                self.map.update(
                    self.last_result, self.registry.selected, self.overlay_options
                )
            self.map_empty.opacity = 0 if self.last_result.trails else 1
            self.map_empty.height = 0 if self.last_result.trails else dp(40)
            self.dirty = False
        if (
            self.sidebar_visible
            and self.tabs.current_tab is self.tab_items["Objects"]
            and now - self.last_objects >= 0.2
        ):
            self.objects.update(
                self.registry, self.settings.history_points, self.thumbnails
            )
            self.last_objects = now
        self._poll_export()
        if snapshot and snapshot.error and snapshot.error != self.seen_error:
            self.seen_error = snapshot.error
            self.notify(
                snapshot.error + " Повторіть або оберіть інше джерело.", error=True
            )
        if now - self.last_status >= 0.2:
            self.update_status(snapshot)
            self.update_controls(snapshot)
            self.last_status = now
        loading = snapshot and (
            snapshot.state == "opening" or snapshot.model_state.startswith("Loading")
        )
        self.progress.opacity = 1 if loading or self.export_job.busy else 0
        if loading and not self.export_job.busy:
            self.progress.value = (now * 30) % 100
        elif not self.export_job.busy:
            self.progress.value = 0
        if snapshot:
            self.timeline.max = max(1, snapshot.total_frames - 1)
        self.last_snapshot = snapshot

    def update_status(self, s):
        if s is None:
            values = (
                "Очікування",
                "Немає джерела",
                "Оброблення —",
                "Пристрій —",
                "0 об’єктів",
                "0.00 с",
                "Не завантажено",
            )
        else:
            pending = (
                "Завершення сеансу"
                if self.sessions.pending
                else STATE_LABELS.get(s.state, s.state.capitalize())
            )
            model_text = (
                "Резерв Transformer"
                if s.model_error
                else MODEL_STATE_LABELS.get(s.model_state, s.model_state)
            )
            obj_count = len(self.last_result.tracks) if self.last_result else 0
            values = (
                pending,
                f'{"ПОТІК" if s.live else "ФАЙЛ"} · {s.source_fps:.1f} к/с',
                f"Оброблення {s.rolling_fps:.1f} FPS",
                s.device.upper(),
                format_objects_count(obj_count),
                f"{self.last_result.packet.timestamp if self.last_result else 0:.2f} с",
                model_text,
            )
            self.source_label.text = s.source
            if (
                s.state == "completed"
                and self.seen_state != "completed"
                and not self.export_job.busy
            ):
                self.notify(f"Сеанс збережено до {s.session_path}. Доступний експорт.")
            self.seen_state = s.state
            if s.model_error and s.model_error != self.seen_model_error:
                self.seen_model_error = s.model_error
                self.predictor_buttons["Transformer"].disabled = True
                self.notify(
                    "Transformer недоступний. Оберіть IMM для прогнозування.",
                    error=True,
                )
                self.details_text = s.model_error
            elif self.notice_kind == "status" and s.state in {"running", "paused"}:
                self.notify(
                    f"{STATE_LABELS.get(s.state, s.state)} · {model_text}",
                    kind="status",
                )
            config = s.config
            if (
                self.sidebar_visible
                and self.tabs.current_tab is self.tab_items["Session"]
            ):
                timing_names = {
                    "detector_ms": "детектор",
                    "tracking_ms": "супровід",
                    "transformer_ms": "Transformer",
                    "imm_ms": "IMM",
                    "forecast_tracks": "прогнозованих треків",
                    "forecast_reused": "повторних прогнозів",
                    "processing_ms": "оброблення кадру",
                    "end_to_end_ms": "повна затримка",
                }

                def format_timing(k, v):
                    name = timing_names.get(k, k.replace("_", " "))
                    unit = "" if "tracks" in k or "reused" in k else " мс"
                    fmt = f"{v:.0f}" if "tracks" in k or "reused" in k else f"{v:.1f}"
                    return f"{name}: {fmt}{unit}"

                timings = "\n".join(
                    format_timing(key, value)
                    for key, value in (
                        self.last_result.timings.items() if self.last_result else []
                    )
                    if key != "camera_ms"
                )
                self.session_label.text = (
                    f"Стан: {STATE_LABELS.get(s.state, s.state)}\n"
                    f"Режим: {MODE_LABELS.get(config.mode, config.mode)}\n"
                    f"Швидкість відтворення: {config.playback_speed:g}x\n"
                    f"Модель: {model_text}\n"
                    f"Оброблено кадрів: {s.processed}\n"
                    f"Пропущено кадрів: {s.dropped}\n"
                    f"Поточна швидкість: {s.rolling_fps:.1f} FPS\n"
                    f"Середня за сеанс: {s.processing_fps:.1f} FPS\n"
                    f"Історія: {config.history_points} точок при {config.model_hz:g} Гц\n"
                    f"Горизонт прогнозу: {config.forecast_points / config.model_hz:g} с\n\n{timings}\n\n"
                    f"Конвертація кадру: {self.conversion_ms:.2f} мс\n"
                    f"Завантаження текстури: {self.video.buffer.upload_ms:.2f} мс\n"
                    f"Оновлення накладань: {self.video.overlay.render_ms:.2f} мс\n"
                    f"Виділень текстур: {self.video.buffer.allocations}\n\n"
                    f'Каталог сеансу:\n{s.session_path or "Відкриття…"}\n\n'
                    "У будь-якому режимі обчислюється лише вибраний прогнозувальник.\n"
                    "Середня FPS враховує завантаження та паузи, поточна — останні оброблені кадри."
                )
        for label, text in zip(self.status_labels.values(), values):
            label.text = text
        selected = self.registry.objects.get(self.registry.selected)
        if selected:
            self.selection_label.text = (
                f'ID {self.registry.selected} · {"Втрачено" if selected.lost else "Активний"}\n'
                f"Історія {selected.history}/{self.settings.history_points} · "
                f'{"Прогноз недоступний" if selected.lost or not selected.predicting else "Прогноз доступний"}'
            )
        else:
            self.selection_label.text = (
                "Оберіть об’єкт для підсвічування рамки та траєкторій."
            )

    def export(self, *_):
        path = self.sessions.session_path
        if self.export_job.start(self.controller, path):
            self.notify("Зупинення та завершення сеансу перед експортом…")
            self.update_controls(
                self.controller.snapshot() if self.controller else None
            )

    def screenshot(self, *_):
        path = self.sessions.session_path
        if path is None or self.last_result is None:
            return
        target = (
            Path(path)
            / "screenshots"
            / f"frame_{self.last_result.packet.segment}_{self.last_result.packet.frame_index}.png"
        )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            self.video.export_to_png(str(target))
            self.notify(f"Знімок збережено до {target}")
        except Exception as error:
            self.notify(safe_message(error), error=True)

    def show_details(self, *_):
        content = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(8))
        content.add_widget(
            TextInput(text=self.details_text, readonly=True, multiline=True)
        )
        popup = Dialog(title="Деталі сеансу", content=content, size_hint=(0.8, 0.6))
        close = self.button("Закрити", lambda *_: popup.dismiss())
        close.size_hint_y, close.height = None, dp(40)
        content.add_widget(close)
        popup.open()

    def open_folder(self, *_):
        path = self.sessions.session_path
        if path is None:
            return
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            elif sys.platform == "win32":
                os.startfile(str(path))
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as error:
            self.notify(safe_message(error), error=True)

    def on_stop(self):
        self.tick.cancel()
        Window.unbind(size=self.adapt_layout, on_key_down=self.key_down)
        self.sessions.stop()
        if self.preparer:
            self.preparer.close()
        if self.controller:
            self.controller.join(timeout=2)

    def _build_more_menu(self):
        self.more_menu = DropDown(auto_width=False, width=dp(280))
        self.more_menu.container.spacing = dp(3)
        self.more_menu.container.padding = dp(8)
        rounded(self.more_menu.container, SURFACE, 16, elevation=2)
        for button in (
            self.buttons["back"],
            self.buttons["next"],
            self.buttons["restart"],
            self.buttons["screenshot"],
            self.buttons["export"],
            self.retry_button,
            self.details_button,
            self.folder_button,
            self.sidebar_button,
        ):
            if button.parent:
                button.parent.remove_widget(button)
            button.size_hint = (1, None)
            button.height = dp(42)
            button.width = dp(280)
            button.bind(on_release=lambda *_: self.more_menu.dismiss())
            self.more_menu.add_widget(button)
        for title, callback in (
            ("Налаштування джерела…", self.show_source_settings),
            ("Відображення та легенда…", self.show_display_settings),
        ):
            button = self.button(title, callback)
            button.size_hint_y, button.height = None, dp(42)
            self.more_menu.add_widget(button)

    def _poll_export(self):
        for kind, message, value in self.export_job.poll():
            if kind == "progress":
                self.notify(message)
                self.progress.value = value
            elif kind in {"success", "error"}:
                self.notify(message, kind == "error")
                self.progress.value = 100 if kind == "success" else 0
