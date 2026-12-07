"""Reusable dashboard views with persistent textures and graphics instructions."""

import colorsys
from time import perf_counter
import numpy as np
from kivy.properties import ListProperty, ObjectProperty, StringProperty
from kivy.core.window import Window
from kivy.graphics import (
    Color,
    Line,
    InstructionGroup,
    RoundedRectangle,
    Ellipse,
    StencilPush,
    StencilUse,
    StencilUnUse,
    StencilPop,
)
from kivy.graphics.texture import Texture
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.button import Button
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.checkbox import CheckBox
from kivy.uix.scrollview import ScrollView
from kivy.uix.slider import Slider
from kivy.uix.widget import Widget
from kivy.uix.behaviors import FocusBehavior
from App.ui.rendering import map_points, dashed_segments

from App.ui.theme import (
    BACKGROUND,
    ACCENT,
    SURFACE,
    TEXT,
    MUTED,
    rounded,
    CONTROL_RADIUS,
    ITEM_RADIUS,
    CARD_RADIUS,
)

STYLES = {
    "actual": ((0.95, 0.8, 0.3), 0, 0),
    "transformer": ((0.2, 0.65, 1), dp(8), dp(4)),
    "imm": ((0.4, 0.85, 0.65), dp(2), dp(5)),
}


def color_for(tid):
    return colorsys.hsv_to_rgb((tid * 0.61803398875) % 1, 0.55, 1)


class FocusButton(FocusBehavior, Button):
    fill_color = ListProperty(SURFACE)

    def __init__(self, **kwargs):
        kwargs.setdefault("background_normal", "")
        kwargs.setdefault("background_down", "")
        fill = kwargs.pop("background_color", SURFACE)
        radius = kwargs.pop("corner_radius", CONTROL_RADIUS)
        kwargs["background_color"] = (0, 0, 0, 0)
        kwargs.setdefault("color", TEXT)
        kwargs.setdefault("disabled_color", MUTED)
        super().__init__(**kwargs)
        self.fill_color = fill
        # Stock button rectangles are transparent; our surface tracks its color.
        self.canvas.before.clear()
        rounded(self, radius=radius, interactive=True)

    def keyboard_on_key_down(self, window, keycode, text, modifiers):
        if super().keyboard_on_key_down(window, keycode, text, modifiers):
            return True
        if keycode[0] in (13, 32) and not self.disabled:
            self.trigger_action(duration=0)
            return True
        return False


class IconButton(FocusButton):
    icon = StringProperty("more")
    action_label = StringProperty("")

    def __init__(self, icon, action_label, **kwargs):
        super().__init__(text="", **kwargs)
        self.icon, self.action_label = icon, action_label
        self.glyphs = InstructionGroup()
        self.canvas.after.add(self.glyphs)
        self.tip = Label(
            text=action_label,
            color=TEXT,
            font_size="11sp",
            size_hint=(None, None),
            size=(dp(170), dp(28)),
            opacity=0,
        )
        rounded(self.tip, SURFACE, CONTROL_RADIUS)
        self.add_widget(self.tip)
        self.bind(
            pos=self.draw_icon,
            size=self.draw_icon,
            icon=self.draw_icon,
            disabled=self.draw_icon,
            color=self.draw_icon,
            focus=self.update_tip,
            action_label=self.update_tip,
        )
        Window.bind(mouse_pos=self.update_tip)
        self.draw_icon()

    def update_tip(self, *_):
        self.tip.text = self.action_label
        self.tip.pos = self.center_x - dp(85), self.top + dp(4)
        self.tip.opacity = int(
            not self.disabled and (self.focus or self.collide_point(*Window.mouse_pos))
        )

    def draw_icon(self, *_):
        self.glyphs.clear()
        self.glyphs.add(Color(*(MUTED if self.disabled else self.color)))
        x, y = self.center
        unit = dp(9)

        def line(points, close=False):
            self.glyphs.add(
                Line(
                    points=[
                        coordinate
                        for a, b in points
                        for coordinate in (x + a * unit, y + b * unit)
                    ],
                    close=close,
                    width=dp(1.5),
                )
            )

        if self.icon == "pause":
            line([(-0.45, -1), (-0.45, 1)])
            line([(0.45, -1), (0.45, 1)])
        elif self.icon == "play":
            line([(-0.7, -1), (-0.7, 1), (1, 0)], True)
        elif self.icon == "stop":
            line([(-0.8, -0.8), (-0.8, 0.8), (0.8, 0.8), (0.8, -0.8)], True)
        elif self.icon == "folder":
            line(
                [(-1, -0.7), (-1, 0.7), (-0.2, 0.7), (0, 0.4), (1, 0.4), (1, -0.7)],
                True,
            )
        elif self.icon == "stream":
            self.glyphs.add(Ellipse(pos=(x - dp(2), y - dp(2)), size=(dp(4), dp(4))))
            for radius in (dp(6), dp(11)):
                self.glyphs.add(Line(circle=(x, y, radius, -55, 55), width=dp(1.3)))
                self.glyphs.add(Line(circle=(x, y, radius, 125, 235), width=dp(1.3)))
        elif self.icon == "open":
            line([(0.2, 1), (1, 1), (1, -1), (0.2, -1)])
            line([(-1, 0), (0.5, 0)])
            line([(0, 0.5), (0.5, 0), (0, -0.5)])
        else:
            for offset in (-0.8, 0, 0.8):
                self.glyphs.add(
                    Ellipse(
                        pos=(x + offset * unit - dp(2), y - dp(2)), size=(dp(4), dp(4))
                    )
                )
        self.update_tip()


class FocusCheckBox(FocusBehavior, CheckBox):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for name in (
            "checkbox_image_normal",
            "checkbox_image_down",
            "checkbox_image_normal_disabled",
            "checkbox_image_down_disabled",
        ):
            setattr(self, name, "")
        with self.canvas.after:
            self.track_color = Color(*SURFACE)
            self.track = RoundedRectangle(radius=[dp(9)])
            self.knob_color = Color(*TEXT)
            self.knob = Ellipse()
        self.bind(
            pos=self.draw_switch,
            size=self.draw_switch,
            active=self.draw_switch,
            focus=self.draw_switch,
        )
        self.draw_switch()

    def draw_switch(self, *_):
        x, y = self.center_x - dp(18), self.center_y - dp(9)
        self.track.pos, self.track.size = (x, y), (dp(36), dp(18))
        self.track_color.rgba = ACCENT if self.active else (0.72, 0.78, 0.82, 1)
        self.knob.pos = (x + dp(20 if self.active else 3), y + dp(3))
        self.knob.size = (dp(12), dp(12))
        self.knob_color.rgba = (0.86, 0.97, 1, 1) if self.focus else (1, 1, 1, 1)

    def keyboard_on_key_down(self, window, keycode, text, modifiers):
        if super().keyboard_on_key_down(window, keycode, text, modifiers):
            return True
        if keycode[0] in (13, 32) and not self.disabled:
            self.active = not self.active
            return True
        return False


class RoundedImage(Image):
    """Round the contained texture itself, including letterboxed video."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.canvas.clear()
        with self.canvas:
            Color(1, 1, 1, 1)
            self.media = RoundedRectangle(radius=[(dp(ITEM_RADIUS), dp(ITEM_RADIUS))])
        self.bind(texture=self.draw_media, pos=self.draw_media, size=self.draw_media)
        self.draw_media()

    def draw_media(self, *_):
        self.media.texture = self.texture
        if not self.texture:
            self.media.size = (0, 0)
            return
        scale = min(self.width / self.texture.width, self.height / self.texture.height)
        width, height = self.texture.width * scale, self.texture.height * scale
        self.media.size = width, height
        self.media.pos = self.center_x - width / 2, self.center_y - height / 2
        radius = min(dp(ITEM_RADIUS), width / 2, height / 2)
        self.media.radius = [(radius, radius)]


class InspectorTabs(BoxLayout):
    """A segmented navigation bar with a single explicit selected state."""

    current_tab = ObjectProperty(None, allownone=True)

    def __init__(self, **kwargs):
        super().__init__(orientation="vertical", spacing=dp(12), **kwargs)
        self.navigation = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(4))
        self.body = BoxLayout()
        super().add_widget(self.navigation)
        super().add_widget(self.body)
        self.entries = []

    def add_tab(self, title, content):
        button = FocusButton(text=title, font_size="12sp")
        button.content = content
        button.bind(on_release=lambda *_: self.switch_to(button))
        self.entries.append(button)
        self.navigation.add_widget(button)
        return button

    def switch_to(self, entry):
        self.body.clear_widgets()
        self.body.add_widget(entry.content)
        for button in self.entries:
            button.fill_color = (0.82, 0.92, 0.93, 1) if button is entry else SURFACE
            button.bold = button is entry
            button.color = ACCENT if button is entry else MUTED
        self.current_tab = entry


class TextureBuffer:
    def __init__(self):
        self.texture = None
        self.allocations = 0
        self.upload_ms = 0

    def upload(self, rgb):
        start = perf_counter()
        size = (rgb.shape[1], rgb.shape[0])
        if self.texture is None or self.texture.size != size:
            self.texture = Texture.create(size=size, colorfmt="rgb")
            self.texture.flip_vertical()
            self.allocations += 1
        self.texture.blit_buffer(rgb.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
        self.upload_ms = (perf_counter() - start) * 1000
        return self.texture


class Stroke:
    def __init__(self, group, dash, gap):
        self.group, self.dash, self.gap = group, dash, gap
        self.lines = []
        self._width = dp(1.3)

    @property
    def width(self):
        return self._width

    @width.setter
    def width(self, value):
        self._width = value
        for line in self.lines:
            line.width = value

    @property
    def points(self):
        return [line.points for line in self.lines]

    @points.setter
    def points(self, values):
        segments = dashed_segments(values, self.dash, self.gap)
        while len(self.lines) < len(segments):
            line = Line(width=self._width)
            self.lines.append(line)
            self.group.add(line)
        while len(self.lines) > len(segments):
            self.group.remove(self.lines.pop())
        for line, points in zip(self.lines, segments):
            line.points = points


class SceneOverlay(Widget):
    def __init__(self, boxes=False, **kwargs):
        super().__init__(**kwargs)
        self.boxes = boxes
        self.result = None
        self.selected = None
        self.instructions, self.labels = {}, {}
        self.options = (True, True, True)
        self.fitted = False
        self.render_ms = 0
        self.bind(pos=self.refresh, size=self.refresh)

    def update(self, result, selected, options):
        self.result, self.selected, self.options = result, selected, options
        self.refresh()

    def refresh(self, *_):
        if self.result is None or not self.width or not self.height:
            return
        start = perf_counter()
        height, width = self.result.packet.frame.shape[:2]
        series = [
            (name, getattr(self.result, field))
            for enabled, name, field in zip(
                self.options,
                ("actual", "transformer", "imm"),
                ("trails", "transformer", "imm"),
            )
            if enabled
        ]
        visible = {tid for _, tracks in series for tid in tracks}
        x0, y0, fw, fh = 0, 0, width, height
        if self.fitted and not self.boxes:
            points = [
                point
                for _, tracks in series
                for tid, points in tracks.items()
                if self.selected is None or tid == self.selected
                for point in points
            ]
            if points:
                values = np.asarray(points)
                low, high = values.min(axis=0), values.max(axis=0)
                margin = np.maximum((high - low) * 0.1, 20)
                x0, y0 = low - margin
                fw, fh = high - low + margin * 2

        def mapped(points):
            clipped = [
                (min(max(x - x0, 0), fw), min(max(y - y0, 0), fh)) for x, y in points
            ]
            return map_points(
                clipped, (self.x, self.y, self.width, self.height), (fw, fh)
            )

        active = set()
        for name, tracks in series:
            rgb, dash, gap = STYLES[name]
            for tid, points in tracks.items():
                if (
                    self.fitted
                    and not self.boxes
                    and self.selected is not None
                    and tid != self.selected
                ):
                    continue
                if len(points) < 2:
                    continue
                key = name, tid
                active.add(key)
                tint, line, _ = self._line(key, rgb, dash, gap)
                tint.a = 1 if self.selected is None or tid == self.selected else 0.2
                line.width = dp(2.5) if self.selected == tid else dp(1.3)
                display_points = points
                if name in ("transformer", "imm") and self.result.trails.get(tid):
                    display_points = [self.result.trails[tid][-1], *points]
                line.points = mapped(display_points)
        if self.boxes:
            ids = set()
            for track in self.result.tracks:
                tid = track.track_id
                ids.add(tid)
                key = "box", tid
                active.add(key)
                tint, line, _ = self._line(key, color_for(tid), 0, 0)
                tint.a = 1 if self.selected is None or self.selected == tid else 0.3
                line.width = dp(3) if self.selected == tid else dp(1.5)
                x1, y1, x2, y2 = track.bbox
                line.points = mapped([(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)])
                if tid not in self.labels:
                    label = Label(
                        size_hint=(None, None),
                        size=(dp(160), dp(24)),
                        font_size="12sp",
                        halign="left",
                        color=(*color_for(tid), 1),
                    )
                    label.text_size = label.size
                    self.labels[tid] = label
                    self.add_widget(label)
                label = self.labels[tid]
                label.text = f"ID {tid}  {track.confidence:.2f}"
                px, py = mapped([(x1, y1)])
                label.pos = (
                    min(px, self.right - label.width),
                    min(py, self.top - label.height),
                )
                label.opacity = tint.a
            for tid in list(self.labels):
                if tid not in ids:
                    self.remove_widget(self.labels.pop(tid))
        for key in list(self.instructions):
            if key not in active:
                self.canvas.remove(self.instructions.pop(key)[2])
        self.render_ms = (perf_counter() - start) * 1000

    def _line(self, key, rgb, dash, gap):
        if key not in self.instructions:
            group = InstructionGroup()
            tint = Color(*rgb, 1)
            group.add(tint)
            line = Stroke(group, dash, gap)
            self.canvas.add(group)
            self.instructions[key] = tint, line, group
        return self.instructions[key]

    def clear(self):
        for _, _, group in self.instructions.values():
            self.canvas.remove(group)
        self.instructions.clear()
        for label in self.labels.values():
            self.remove_widget(label)
        self.labels.clear()
        self.result = None


class VideoView(FloatLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.buffer = TextureBuffer()
        self.displayed = None
        self.image = RoundedImage(fit_mode="contain", pos_hint={"x": 0, "y": 0})
        self.overlay = SceneOverlay(boxes=True, pos_hint={"x": 0, "y": 0})
        self.empty = Label(
            color=MUTED,
            text="Робочу область підготовлено\n\nВідкрийте відео або прямий потік для початку.",
            font_size="16sp",
            pos_hint={"x": 0, "y": 0},
            halign="center",
        )
        self.add_widget(self.image)
        self.add_widget(self.overlay)
        self.add_widget(self.empty)

    def show(self, prepared, selected, options):
        self.empty.opacity = 0
        if self.displayed is not prepared.result:
            self.image.texture = self.buffer.upload(prepared.rgb)
            self.displayed = prepared.result
        self.overlay.update(prepared.result, selected, options)

    def clear(self):
        self.image.texture = None
        self.displayed = None
        self.empty.opacity = 1
        self.overlay.clear()


class SeekSlider(Slider):
    def __init__(self, begin, release, **kwargs):
        super().__init__(**kwargs)
        self.background_width = dp(3)
        self.cursor_size = (dp(18), dp(18))
        self.value_track = True
        self.value_track_color = (0.35, 0.65, 0.72, 1)
        self.value_track_width = dp(2)
        self.begin, self.release = begin, release
        self.active_touch = None

    def on_touch_down(self, touch):
        if not self.disabled and self.collide_point(*touch.pos):
            self.active_touch = touch.uid
            self.begin()
        return super().on_touch_down(touch)

    def on_touch_up(self, touch):
        accepted = super().on_touch_up(touch)
        if touch.uid == self.active_touch:
            self.active_touch = None
            self.release(self.value)
        return accepted


class ObjectPanel(ScrollView):
    def __init__(self, select, **kwargs):
        super().__init__(**kwargs)
        self.select, self.rows = select, {}
        self.content = BoxLayout(
            orientation="vertical", size_hint_y=None, spacing=dp(8), padding=dp(8)
        )
        self.content.bind(minimum_height=self.content.setter("height"))
        self.empty = Label(
            color=MUTED,
            text="Відстежувані об’єкти з’являться тут.",
            size_hint_y=None,
            height=dp(90),
            font_size="14sp",
        )
        self.content.add_widget(self.empty)
        self.add_widget(self.content)

    def update(self, registry, history_points, thumbnails):
        for tid in list(self.rows):
            if tid not in registry.objects:
                row, _, _, _ = self.rows.pop(tid)
                self.content.remove_widget(row)
        self.empty.height = 0 if registry.objects else dp(90)
        self.empty.opacity = 0 if registry.objects else 1
        for tid, item in registry.objects.items():
            if tid not in self.rows:
                row = FocusButton(
                    corner_radius=ITEM_RADIUS,
                    size_hint_y=None,
                    height=dp(104),
                    background_color=SURFACE,
                )
                layout = BoxLayout(spacing=dp(8), padding=dp(6))
                image = RoundedImage(size_hint_x=0.22, fit_mode="contain")
                label = Label(
                    color=TEXT, halign="left", valign="middle", font_size="13sp"
                )
                label.bind(
                    size=lambda widget, value: setattr(widget, "text_size", value)
                )
                layout.add_widget(image)
                layout.add_widget(label)
                row.add_widget(layout)
                row.bind(
                    pos=lambda widget, value, layout=layout: setattr(
                        layout, "pos", value
                    ),
                    size=lambda widget, value, layout=layout: setattr(
                        layout, "size", value
                    ),
                )
                row.bind(on_release=lambda _, tid=tid: self.select(tid))
                self.rows[tid] = row, image, label, TextureBuffer()
                self.content.add_widget(row)
            row, image, label, buffer = self.rows[tid]
            if tid in thumbnails and not item.lost:
                image.texture = buffer.upload(thumbnails[tid])
            row.fill_color = (
                (0.82, 0.92, 0.93, 1)
                if tid == registry.selected
                else (0.945, 0.96, 0.975, 1)
            )
            image.opacity = 0.35 if item.lost else 1
            status = (
                "Втрачено — прогноз очищено"
                if item.lost
                else ("Прогнозування" if item.predicting else "Накопичення історії")
            )
            label.text = (
                f"ID {tid}  |  упевненість {item.observation.confidence:.2f}\n"
                f"Супровід {item.duration:.1f} с  |  Історія {item.history}/{history_points}\n{status}"
            )

    def clear(self):
        for row, _, _, _ in self.rows.values():
            self.content.remove_widget(row)
        self.rows.clear()
        self.empty.height, self.empty.opacity = dp(90), 1
