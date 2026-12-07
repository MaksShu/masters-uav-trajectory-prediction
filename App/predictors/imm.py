import numpy as np
from App.predictors.imm_core import MultiObjectIMM


class IMMPredictor:
    """Replay the same resampled history as Transformer, on the same time step."""

    def __init__(self, config):
        self.config = config
        self.tracks = {}

    def predict(self, history, width, height):
        history = np.asarray(history, dtype=float)
        if (
            history.ndim != 2
            or history.shape[1] != 2
            or len(history) < 2
            or not np.isfinite(history).all()
        ):
            raise ValueError("IMM history must contain at least two finite 2D points")
        if not np.isfinite([width, height]).all() or width <= 0 or height <= 0:
            raise ValueError("Invalid frame dimensions")
        positions = history * [width, height]
        manager = MultiObjectIMM(dt=1 / self.config.model_hz)
        entry = manager.create_track(0, positions[0])
        velocity = (positions[1] - positions[0]) * self.config.model_hz
        entry["imm"].initialize_from_detection(
            positions[0],
            speed_guess=float(np.linalg.norm(velocity)),
            yaw_guess=float(np.arctan2(velocity[1], velocity[0])),
        )
        for point in positions[1:]:
            manager.update({0: point})
        return np.asarray(
            manager.predict_track_future(0, self.config.forecast_points)
        ).reshape(-1, 2)

    def reset(self):
        self.tracks.clear()

    def retain(self, ids):
        self.tracks = {tid: value for tid, value in self.tracks.items() if tid in ids}

    def predict_track_pixels(self, track_id, history, timestamp):
        """Assimilate only new samples, in the camera-reference pixel basis."""
        positions = np.asarray(history, dtype=float)
        dt = 1 / self.config.model_hz
        times = timestamp - np.arange(len(positions) - 1, -1, -1) * dt
        cached = self.tracks.get(track_id)
        if cached is None or timestamp <= cached[1] or cached[1] < times[0] - 1e-8:
            manager = MultiObjectIMM(dt=dt)
            imm = manager.create_track(0, positions[0])["imm"]
            velocity = (positions[1] - positions[0]) / dt
            imm.initialize_from_detection(
                positions[0],
                float(np.linalg.norm(velocity)),
                float(np.arctan2(velocity[1], velocity[0])),
            )
            last = times[0]
        else:
            imm, last = cached
        grid = np.arange(last + dt, timestamp + 1e-8, dt)
        if not len(grid) or grid[-1] < timestamp - 1e-8:
            grid = np.r_[grid, timestamp]
        for target in grid:
            interval = target - last
            if interval <= 1e-9:
                continue
            point = [np.interp(target, times, positions[:, axis]) for axis in (0, 1)]
            for model in imm.models:
                model.Q *= interval / model.dt
                model.dt = interval
            imm.step(point)
            last = target
        for model in imm.models:
            model.Q *= dt / model.dt
            model.dt = dt
        self.tracks[track_id] = imm, timestamp
        return np.asarray(imm.forecast_positions(self.config.forecast_points))
