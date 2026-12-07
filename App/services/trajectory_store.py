"""Bounded track buffers and interpolation on the model's time grid."""

from collections import deque
import numpy as np


def resample_history(samples, count, hz, max_gap):
    if len(samples) < 2:
        return None
    values = np.asarray(samples, dtype=float)
    times = values[:, 0]
    if not np.isfinite(values).all() or np.any(np.diff(times) <= 0):
        raise ValueError("History must contain finite, strictly increasing timestamps")
    grid = times[-1] - np.arange(count - 1, -1, -1) / hz
    if grid[0] < times[0] - 1e-9:
        return None
    relevant = times[max(0, np.searchsorted(times, grid[0], side="right") - 1) :]
    if np.any(np.diff(relevant) > max_gap):
        return None
    return np.column_stack([np.interp(grid, times, values[:, axis]) for axis in (1, 2)])


class TrajectoryStore:
    def __init__(self, config):
        self.config = config
        self.buffers = {}
        self.first_seen = {}

    def add(self, observation, center=None):
        buffer = self.buffers.setdefault(
            observation.track_id, deque(maxlen=self.config.history_capacity)
        )
        self.first_seen.setdefault(observation.track_id, observation.timestamp)
        if buffer and observation.timestamp <= buffer[-1][0]:
            raise ValueError("Track time must advance")
        buffer.append(
            (observation.timestamp, *(observation.center if center is None else center))
        )

    def expire(self, timestamp):
        for track_id, buffer in list(self.buffers.items()):
            if timestamp - buffer[-1][0] > self.config.track_ttl_seconds:
                del self.buffers[track_id]
                del self.first_seen[track_id]

    def history(self, track_id):
        return resample_history(
            self.buffers.get(track_id, ()),
            self.config.history_points,
            self.config.model_hz,
            self.config.max_gap_seconds,
        )

    def trail(self, track_id):
        return [
            sample[1:]
            for sample in list(self.buffers.get(track_id, ()))[
                -self.config.trail_points :
            ]
        ]

    def count(self, track_id):
        samples = self.buffers.get(track_id, ())
        if not samples:
            return 0
        # Count only the segment after the last gap that exceeded the limit.
        samples = list(samples)
        start = samples[-1][0]
        for left, right in zip(
            reversed(samples[:-1]), reversed(samples[1:])
        ):
            if right[0] - left[0] > self.config.max_gap_seconds:
                break
            start = left[0]
        return min(
            self.config.history_points,
            int((samples[-1][0] - start) * self.config.model_hz + 1e-7) + 1,
        )
