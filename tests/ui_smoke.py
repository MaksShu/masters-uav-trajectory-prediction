"""Run with PYTHONPATH=. python tests/ui_smoke.py in a desktop session."""

import json
import os
import tempfile
from pathlib import Path
from dataclasses import replace
from threading import Event
from time import monotonic
import numpy as np
from kivy.clock import Clock
from kivy.core.window import Window
from App.config.settings import AppConfig
from App.core.controller import ControllerSnapshot
from App.core.frame_packet import FramePacket, FrameResult, TrackObservation
from App.ui.dashboard import DashboardApp
from App.ui.rendering import PreparedFrame

out = Path(
    os.environ.get("TRAJECTORY_UI_QA_DIR", tempfile.mkdtemp(prefix="trajectory-ui-qa-"))
)
out.mkdir(parents=True, exist_ok=True)
config = AppConfig()


class Controller:
    def __init__(self):
        self.finished = Event()
        self.paused = Event()
        self.data = ControllerSnapshot(
            "running",
            config,
            "synthetic-check.avi",
            30,
            900,
            False,
            True,
            30,
            0,
            24,
            25,
            "cpu",
            "Ready",
            out,
            None,
            0,
            False,
            False,
        )

    def snapshot(self):
        return self.data

    def poll(self):
        return None

    def stop(self):
        self.finished.set()
        self.data = replace(self.data, state="completed", finished=True)

    def join(self, timeout=None):
        pass

    def toggle_pause(self):
        return False


app = DashboardApp(config)
errors = []
report = {}


def check(_):
    try:
        app.sessions.controller = Controller()
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[:, :, 0] = 25
        frame[:, :, 1] = 30
        frame[:, :, 2] = 38
        p = FramePacket(frame, 29, 29 / 30, 30, monotonic())
        tracks = (
            TrackObservation(1, (200, 150, 240, 185), 0.95, 0, p.timestamp),
            TrackObservation(2, (340, 250, 385, 280), 0.83, 0, p.timestamp),
        )
        r = FrameResult(
            p,
            tracks,
            {
                1: [(100 + i * 4, 130 + i) for i in range(30)],
                2: [(440 - i * 3, 230 + i) for i in range(30)],
            },
            {
                1: [(220 + i * 2, 160 + i) for i in range(60)],
                2: [(360 - i, 270 + i) for i in range(60)],
            },
            {
                1: [(220 + i, 160 + i * 0.5) for i in range(60)],
                2: [(360 - i * 1.5, 270 + i * 0.3) for i in range(60)],
            },
            {1: 30, 2: 30},
            track_durations={1: 2.1, 2: 1.4},
        )
        rgb = frame[:, :, ::-1].copy()
        app.prepared = PreparedFrame(r, rgb, 0.6, {1: rgb[:80, :80], 2: rgb[:80, :80]})
        app.last_result = r
        app.registry.update(r)
        app.thumbnails = app.prepared.thumbnails
        app.objects.update(app.registry, 30, app.thumbnails)
        app.video.show(app.prepared, None, app.overlay_options)
        first = app.video.buffer.texture
        for _ in range(30):
            app.video.show(
                replace(app.prepared, result=replace(r)), 1, app.overlay_options
            )
        assert app.video.buffer.texture is first and app.video.buffer.allocations == 1
        report["video_texture_allocations_for_31_frames"] = app.video.buffer.allocations
        report["texture_upload_ms"] = app.video.buffer.upload_ms
        report["overlay_update_ms"] = app.video.overlay.render_ms
        app.video.buffer.upload(np.zeros((240, 320, 3), np.uint8))
        assert app.video.buffer.allocations == 2
        app.video.buffer.upload(rgb)
        assert app.video.buffer.allocations == 3
        media = app.video.image.media
        assert (
            abs(
                media.size[0] / media.size[1]
                - app.video.image.texture.width / app.video.image.texture.height
            )
            < 0.0001
        )
        assert media.size[0] <= app.video.width and media.size[1] <= app.video.height
        assert app.overlay_options == (True, True, False)
        app.select_predictor("Transformer")
        assert app.overlay_options == (True, True, False)
        app.select_predictor("IMM")
        assert app.overlay_options == (True, False, True)
        report["exclusive_predictor_selection"] = "passed"
        report["resolution_change_check"] = "passed"
        original_active = app.trail_toggle.active
        app.trail_toggle.keyboard_on_key_down(None, (32, "space"), "", [])
        assert app.trail_toggle.active is not original_active
        app.trail_toggle.active = original_active
        app.screenshot()
        assert (out / "screenshots/frame_0_29.png").is_file()
        original_save = app.video.export_to_png

        def fail_save(*_):
            raise PermissionError("Cannot write screenshot")

        app.video.export_to_png = fail_save
        app.screenshot()
        assert "PermissionError" in app.details_text
        app.video.export_to_png = original_save
        report["screenshot_success_and_failure"] = "passed"
        app.select_object(1)
        app.update_status(app.controller.snapshot())
        app.update_controls(app.controller.snapshot())
        assert app.mode.disabled and app.speed.disabled
        assert "FPS" in app.status_labels["fps"].text
        assert app.status_labels["fps"].parent is app.status_grid
        app.update_controls(replace(app.controller.snapshot(), paused=True))
        assert app.buttons["pause"].icon == "play"
        assert app.buttons["pause"].action_label == "Продовжити"
        app.update_controls(app.controller.snapshot())
        assert app.buttons["pause"].icon == "pause"
        assert app.buttons["pause"].disabled is False
        app.location.focus = True
        assert app.key_down(Window, 32, 0, " ", []) is False
        app.location.focus = False
        app.tabs.switch_to(app.tab_items["Trajectory"])
        app.fit_map()
        app.map.update(r, 1, app.overlay_options)
        app.notify("Running · selected object 1 · forecast 2 seconds")
        Window.size = (1440, 900)
        Clock.schedule_once(lambda _: capture("large"), 0.5)
    except Exception as error:
        errors.append(str(error))
        app.stop()


def capture(name):
    try:
        app.root.export_to_png(str(out / f"{name}.png"))
        report[name] = {
            "window": list(Window.size),
            "orientation": app.content.orientation,
        }
        assert app.video.y >= app.timeline.top
        assert abs(app.controls.center_x - app.video.center_x) < 1
        assert abs(app.buttons["pause"].center_y - app.buttons["stop"].center_y) < 1
        assert abs(app.buttons["stop"].center_y - app.more_button.center_y) < 1
        assert app.video.image.pos == app.video.pos
        assert app.video.overlay.pos == app.video.pos
        assert app.feedback.texture_size[1] <= app.feedback.height
        assert all(
            button.width >= button.texture_size[0] for button in app.buttons.values()
        )
        if name == "large":
            app.tabs.switch_to(app.tab_items["Objects"])
            Window.size = (1100, 800)
            Clock.schedule_once(lambda _: capture("medium"), 0.4)
        elif name == "medium":
            Window.size = (800, 900)
            Clock.schedule_once(lambda _: capture("small"), 0.4)
        elif name == "small":
            app.toggle_sidebar()
            app.tabs.switch_to(app.tab_items["Session"])
            Window.size = (1440, 900)
            app.notify(
                "PermissionError: Cannot write screenshot. Choose a writable session directory.",
                True,
            )
            assert app.details_text
            Clock.schedule_once(lambda _: capture("collapsed_error"), 0.4)
        else:
            original_start = app.start_source
            opened = []
            app.start_source = opened.append
            app.show_stream_input()
            app.stream_input.text = ""
            app.stream_input.text = "rtsp://camera.test/live"
            app.stream_input.dispatch("on_text_validate")
            assert opened == ["rtsp://camera.test/live"]
            app.start_source = original_start
            report["stream_input"] = "passed"
            app.browse_in_app()
            assert app.file_chooser.path
            assert app.file_chooser.multiselect is False
            app.file_popup.dismiss()
            report["file_picker"] = "passed"
            app.open_more()
            assert app.more_menu.attach_to is app.more_button
            assert app.buttons["screenshot"].parent is app.more_menu.container
            assert app.buttons["export"].parent is app.more_menu.container
            app.more_menu.export_to_png(str(out / "more_menu.png"))
            app.more_menu.dismiss()
            app.show_source_settings()
            assert app.mode.parent is not None and app.speed.parent is not None
            app.settings_popup.export_to_png(str(out / "source_settings.png"))
            app.settings_popup.dismiss()
            app.show_source_settings()
            app.settings_popup.dismiss()
            app.show_display_settings()
            assert app.overlays.parent is app.display_card
            app.display_popup.export_to_png(str(out / "display_settings.png"))
            app.display_popup.dismiss()
            app.show_display_settings()
            app.display_popup.dismiss()
            report["secondary_actions_and_settings"] = "passed"
            app.show_source_settings()
            Clock.schedule_once(capture_settings, 0.3)
    except Exception as error:
        errors.append(str(error))
        app.stop()


def capture_settings(_):
    app.settings_popup.export_to_png(str(out / "source_settings.png"))
    app.settings_popup.dismiss()
    app.show_display_settings()
    Clock.schedule_once(capture_display, 0.3)


def capture_display(_):
    app.display_popup.export_to_png(str(out / "display_settings.png"))
    app.display_popup.dismiss()
    app.open_more()
    Clock.schedule_once(capture_menu, 0.3)


def capture_menu(_):
    app.more_menu.export_to_png(str(out / "more_menu.png"))
    app.more_menu.dismiss()
    report["checks"] = "passed"
    app.stop()


Clock.schedule_once(lambda _: Clock.schedule_once(check, 0.5), 0)
app.run()
(out / "report.json").write_text(
    json.dumps({"report": report, "errors": errors}, indent=2)
)
print(json.dumps({"report": report, "errors": errors}, indent=2))
if errors:
    raise SystemExit(1)
