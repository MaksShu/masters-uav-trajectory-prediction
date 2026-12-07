"""Soft light surfaces and rounded controls for the desktop dashboard."""

from kivy.properties import ListProperty
from kivy.graphics import Color, RoundedRectangle, Line, Canvas
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.spinner import Spinner, SpinnerOption
from kivy.uix.textinput import TextInput
from kivy.uix.popup import Popup

BACKGROUND = (0.935, 0.95, 0.965, 1)
SURFACE = (0.99, 0.995, 1, 1)
FIELD = (0.945, 0.96, 0.975, 1)
TEXT = (0.16, 0.22, 0.29, 1)
MUTED = (0.36, 0.43, 0.51, 1)
ACCENT = (0.18, 0.43, 0.49, 1)
CONTROL_RADIUS = 8
ITEM_RADIUS = 12
CARD_RADIUS = 16


def rounded(
    widget,
    color=SURFACE,
    radius=CARD_RADIUS,
    interactive=False,
    above_backdrop=False,
    elevation=0,
):
    graphics = Canvas()
    if above_backdrop:
        child_layers = [
            widget.canvas.children.index(child.canvas)
            for child in widget.children
            if child.canvas in widget.canvas.children
        ]
        widget.canvas.insert(
            min(child_layers) if child_layers else len(widget.canvas.children), graphics
        )
    else:
        widget.canvas.before.add(graphics)
    shadows = []
    with graphics:
        if elevation:
            for spread in range(7, 0, -1):
                Color(0.16, 0.23, 0.3, 0.012 * elevation)
                shadows.append(
                    (spread, RoundedRectangle(radius=[(dp(radius), dp(radius))]))
                )
        tint = Color(*color)
        shape = RoundedRectangle(
            pos=widget.pos, size=widget.size, radius=[(dp(radius), dp(radius))]
        )
        border_color = Color(0.3, 0.4, 0.5, 0.25)
        border = Line(
            rounded_rectangle=(*widget.pos, *widget.size, dp(radius)), width=1
        )
        Color(1, 1, 1, 1)

    def draw(*_):
        r = min(dp(radius), widget.width / 2, widget.height / 2)
        for spread, shadow in shadows:
            inset = dp(spread * 0.7 * elevation)
            shadow.pos = (widget.x - inset, widget.y - inset - dp(2 * elevation))
            shadow.size = (widget.width + 2 * inset, widget.height + 2 * inset)
            shadow.radius = [(r + inset, r + inset)]
        shape.pos, shape.size = widget.pos, widget.size
        shape.radius = [(r, r)]
        border.rounded_rectangle = (*widget.pos, *widget.size, r)
        base = widget.fill_color if interactive else color
        tint.rgba = tuple(base[:3]) + ((0.45 if widget.disabled else 1),)
        if interactive and widget.state == "down":
            tint.rgba = tuple(max(0, channel * 0.88) for channel in base[:3]) + (1,)
        border_color.rgba = (
            (0.48, 0.72, 0.8, 0.8)
            if getattr(widget, "focus", False)
            else (0.3, 0.4, 0.5, 0.25)
        )

    widget.bind(pos=draw, size=draw)
    if hasattr(widget, "focus"):
        widget.bind(focus=draw)
    if interactive:
        widget.bind(state=draw, disabled=draw, fill_color=draw)
        if hasattr(widget, "focus"):
            widget.bind(focus=draw)
    draw()


class Card(BoxLayout):
    def __init__(self, elevation=1, **kwargs):
        super().__init__(**kwargs)
        rounded(self, elevation=elevation)


class SourceInput(TextInput):
    def __init__(self, **kwargs):
        super().__init__(
            background_normal="",
            background_active="",
            background_color=(0, 0, 0, 0),
            foreground_color=TEXT,
            disabled_foreground_color=MUTED,
            hint_text_color=MUTED,
            cursor_color=TEXT,
            padding=(dp(12), dp(12)),
            font_size="13sp",
            **kwargs,
        )
        rounded(self, FIELD, CONTROL_RADIUS)

        def center_line(*_):
            self.padding = [
                dp(12),
                max(dp(4), (self.height - self.line_height) / 2),
                dp(12),
                max(dp(4), (self.height - self.line_height) / 2),
            ]

        self.bind(height=center_line, line_height=center_line)
        center_line()
        # TextInput draws its glyphs after canvas.before; restore the field ink
        # after the surface instructions so the placeholder remains readable.
        with self.canvas.before:
            ink = Color(*MUTED)

        def update_ink(*_):
            ink.rgba = MUTED if self.disabled or not self.text else TEXT

        self.bind(text=update_ink, disabled=update_ink)
        update_ink()


class MenuOption(SpinnerOption):
    def __init__(self, **kwargs):
        super().__init__(
            background_normal="",
            background_color=SURFACE,
            color=TEXT,
            font_size="13sp",
            height=dp(42),
            **kwargs,
        )


class Menu(Spinner):
    fill_color = ListProperty(FIELD)

    def __init__(self, **kwargs):
        super().__init__(
            background_normal="",
            background_down="",
            background_color=(0, 0, 0, 0),
            color=TEXT,
            disabled_color=MUTED,
            font_size="13sp",
            option_cls=MenuOption,
            **kwargs,
        )
        # Clear the stock rectangular canvas; retain the text and rounded surface.
        self.canvas.before.clear()
        rounded(self, FIELD, CONTROL_RADIUS, interactive=True)


class Dialog(Popup):
    def __init__(self, **kwargs):
        kwargs.update(
            background="",
            background_color=(0, 0, 0, 0),
            title_color=TEXT,
            separator_color=(0.82, 0.87, 0.9, 1),
        )
        super().__init__(**kwargs)
        rounded(self, SURFACE, CARD_RADIUS, above_backdrop=True, elevation=2)
