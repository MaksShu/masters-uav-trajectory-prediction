"""Bounded CPU preparation; GPU texture uploads remain on the Kivy thread."""

from dataclasses import dataclass
from queue import Queue, Empty, Full
from threading import Event, Thread
from time import perf_counter, monotonic
import cv2


@dataclass(frozen=True)
class PreparedFrame:
    result: object
    rgb: object
    conversion_ms: float
    thumbnails: dict


class FramePreparer:
    def __init__(self):
        self.input, self.output = Queue(1), Queue(1)
        self.stopping = Event()
        self.last_thumbnail = 0.0
        self.thread = Thread(target=self._work, name="display-preparation", daemon=True)
        self.thread.start()

    @staticmethod
    def latest(queue, value):
        try:
            queue.get_nowait()
        except Empty:
            pass
        try:
            queue.put_nowait(value)
        except Full:
            pass

    def submit(self, result):
        self.latest(self.input, result)

    def _work(self):
        while not self.stopping.is_set():
            try:
                result, thumbnails_enabled = self.input.get(timeout=0.05)
            except Empty:
                continue
            started = perf_counter()
            frame = result.packet.frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            thumbnails = {}
            now = monotonic()
            if thumbnails_enabled and now - self.last_thumbnail >= 0.2:
                h, w = frame.shape[:2]
                for track in result.tracks:
                    x1, y1, x2, y2 = map(int, track.bbox)
                    crop = frame[
                        max(0, y1) : max(0, min(h, y2)), max(0, x1) : max(0, min(w, x2))
                    ]
                    if crop.size:
                        thumbnails[track.track_id] = cv2.cvtColor(
                            cv2.resize(crop, (80, 80)), cv2.COLOR_BGR2RGB
                        )
                self.last_thumbnail = now
            self.latest(
                self.output,
                PreparedFrame(
                    result, rgb, (perf_counter() - started) * 1000, thumbnails
                ),
            )

    def poll(self):
        try:
            return self.output.get_nowait()
        except Empty:
            return None

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=0.2)


def video_rectangle(bounds, frame_size):
    x, y, width, height = bounds
    frame_width, frame_height = frame_size
    scale = min(width / max(1, frame_width), height / max(1, frame_height))
    return (
        x + (width - frame_width * scale) / 2,
        y + (height - frame_height * scale) / 2,
        scale,
    )


def map_points(points, bounds, frame_size):
    x, y, scale = video_rectangle(bounds, frame_size)
    return [
        value
        for px, py in points
        for value in (x + px * scale, y + (frame_size[1] - py) * scale)
    ]


def dashed_segments(flat_points, length, gap):
    """Build visible stroke segments; dash styles work with thick Kivy lines too."""
    import math

    if not length or not gap:
        return [list(flat_points)] if len(flat_points) >= 4 else []
    vertices = list(zip(flat_points[::2], flat_points[1::2]))
    result, current = [], []
    drawing, remaining = True, float(length)
    for start, end in zip(vertices, vertices[1:]):
        x, y = start
        dx, dy = end[0] - x, end[1] - y
        distance = math.hypot(dx, dy)
        if distance <= 1e-9:
            continue
        unit_x, unit_y = dx / distance, dy / distance
        while distance > 1e-9:
            step = min(distance, remaining)
            next_x, next_y = x + unit_x * step, y + unit_y * step
            if drawing:
                if not current:
                    current.extend([x, y])
                current.extend([next_x, next_y])
            x, y = next_x, next_y
            distance -= step
            remaining -= step
            if remaining <= 1e-9:
                if drawing and current:
                    result.append(current)
                    current = []
                drawing = not drawing
                remaining = length if drawing else gap
    if current:
        result.append(current)
    return result
