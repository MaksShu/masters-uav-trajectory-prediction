from time import perf_counter, monotonic
import numpy as np
from App.core.frame_packet import FrameResult, TrackObservation
from App.services.trajectory_store import TrajectoryStore
from App.services.camera_motion import CameraMotion, transform_points


class ProcessingPipeline:
    def __init__(self, config, detector, tracker, predictions):
        self.config, self.detector, self.tracker, self.predictions = (
            config,
            detector,
            tracker,
            predictions,
        )
        self.store = TrajectoryStore(config)
        self.camera = CameraMotion() if config.camera_mode == "compensated" else None
        self.forecasts = {}

    def reset(self):
        self.tracker.reset()
        self.store = TrajectoryStore(self.config)
        self.forecasts.clear()
        if hasattr(self.predictions, "reset"):
            self.predictions.reset()
        if self.camera:
            self.camera.reset()

    def set_predictor(self, name):
        if hasattr(self.predictions, "active_predictor"):
            if self.predictions.active_predictor != name:
                self.predictions.active_predictor = name
                self.forecasts.clear()

    def process(self, packet):
        start = perf_counter()
        detections = self.detector.detect(packet.frame)
        detector_done = perf_counter()
        transform = np.eye(3)
        camera_ready = True
        if self.camera:
            motion = self.camera.update(
                packet.frame, np.asarray(detections).reshape(-1, 6)[:, :4]
            )
            transform = self.camera.reference_to_image
            camera_ready = self.camera.ready
            if self.camera.rebase:
                self.store = TrajectoryStore(self.config)
                self.forecasts.clear()
                if hasattr(self.predictions, "reset"):
                    self.predictions.reset()
            elif hasattr(self.tracker, "apply_camera_motion"):
                self.tracker.apply_camera_motion(motion)
        camera_done = perf_counter()
        inverse = np.linalg.inv(transform) if self.camera else transform
        rows = self.tracker.update(detections, packet.frame)
        tracking_done = perf_counter()
        observations = tuple(
            TrackObservation(
                int(row[4]),
                tuple(map(float, row[:4])),
                float(row[6]),
                int(row[5]),
                packet.timestamp,
            )
            for row in rows
            if row is not None
        )
        timings = {
            "detector_ms": (detector_done - start) * 1000,
            "camera_ms": (camera_done - detector_done) * 1000,
            "tracking_ms": (tracking_done - camera_done) * 1000,
        }
        transformer, imm, trails, counts, histories = {}, {}, {}, {}, {}
        self.store.expire(packet.timestamp)
        height, width = packet.frame.shape[:2]
        current_ids = {item.track_id for item in observations}
        if hasattr(self.predictions, "retain"):
            self.predictions.retain(current_ids)
        references = {}
        self.forecasts = {
            track_id: value
            for track_id, value in self.forecasts.items()
            if track_id in current_ids
        }
        for observation in observations:
            track_id = observation.track_id
            center = transform_points([observation.center], inverse)[0]
            self.store.add(observation, center=center)
            trails[track_id] = transform_points(
                self.store.trail(track_id), transform
            ).tolist()
            counts[track_id] = self.store.count(track_id)
            history = self.store.history(track_id)
            if history is None or not camera_ready:
                self.forecasts.pop(track_id, None)
                continue
            cached = self.forecasts.get(track_id)
            interval = (
                1 / self.config.prediction_hz if self.config.mode == "realtime" else 0
            )
            if cached is None or packet.timestamp - cached[0] >= interval - 1e-9:
                # Project the stabilized history into the current frame's pixels.
                histories[track_id] = transform_points(history, transform)
                references[track_id] = history
        if histories:
            outputs, costs = self._predict_histories(
                histories, width, height, packet.timestamp, references, transform
            )
            timings.update(costs)
            for track_id, result in outputs.items():
                self.forecasts[track_id] = (
                    packet.timestamp,
                    {
                        name: transform_points(points, inverse)
                        for name, points in result.items()
                    },
                )
        for track_id, (timestamp, result) in self.forecasts.items():
            age = (packet.timestamp - timestamp) * self.config.model_hz
            for name, points in result.items():
                grid = np.arange(1, len(points) + 1, dtype=float)
                # Each new frame shortens the usable part of the cached forecast.
                future = grid + age
                future = future[future <= len(points) + 1e-7]
                if not len(future):
                    continue
                shifted = np.column_stack(
                    [np.interp(future, grid, points[:, axis]) for axis in (0, 1)]
                )
                (transformer if name == "transformer" else imm)[track_id] = (
                    transform_points(shifted, transform).tolist()
                )
        timings["forecast_tracks"] = len(histories)
        timings["forecast_reused"] = len(self.forecasts) - len(histories)
        timings["processing_ms"] = (perf_counter() - start) * 1000
        timings["end_to_end_ms"] = (monotonic() - packet.captured_at) * 1000
        return FrameResult(
            packet,
            observations,
            trails,
            transformer,
            imm,
            counts,
            timings,
            self.predictions.state,
            {
                item.track_id: packet.timestamp - self.store.first_seen[item.track_id]
                for item in observations
            },
            self.camera.state if self.camera else "Static",
            transform.tolist() if self.camera else None,
            self.camera.epoch if self.camera else 0,
        )

    def _predict_histories(
        self, histories, width, height, timestamp, references, transform
    ):
        if hasattr(self.predictions, "predict_many_at"):
            outputs, costs = self.predictions.predict_many_at(
                histories, width, height, timestamp, references, transform
            )
        elif hasattr(self.predictions, "predict_many"):
            outputs, costs = self.predictions.predict_many(histories, width, height)
        else:
            outputs, costs = {}, {}
            for track_id, history in histories.items():
                outputs[track_id], cost = self.predictions.predict(
                    history, width, height
                )
                for key, value in cost.items():
                    costs[key] = costs.get(key, 0) + value

        return outputs, costs
