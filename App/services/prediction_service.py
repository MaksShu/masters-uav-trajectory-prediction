import logging
from time import perf_counter
import numpy as np
from App.predictors.imm import IMMPredictor

from App.services.diagnostics import safe_message

log = logging.getLogger(__name__)


class PredictionService:
    def __init__(self, config, transformer=None, imm=None):
        self.config = config
        self.transformer = transformer
        self.imm = imm or IMMPredictor(config)
        self.active_predictor = config.realtime_predictor
        self.failed = False
        self.error = None
        self.state = "Waiting for history" if config.transformer_enabled else "IMM only"

    def predict(self, history, width, height):
        outputs, timings = self.predict_many({0: history}, width, height)
        return outputs[0], timings

    def predict_many(
        self,
        histories,
        width,
        height,
        *,
        timestamp=None,
        reference_histories=None,
        transform=None,
    ):
        ids = list(histories)
        outputs = {tid: {} for tid in ids}
        timings = {}
        if not ids:
            return outputs, timings
        normalized = np.asarray([histories[tid] for tid in ids]) / [width, height]
        if (
            self.config.transformer_enabled
            and not self.failed
            and self.active_predictor == "transformer"
        ):
            started = perf_counter()
            try:
                values = self._predict_transformer(normalized, width, height)
                for tid, value in zip(ids, values):
                    outputs[tid]["transformer"] = value
                self.state = "Ready"
            except (FileNotFoundError, RuntimeError, ValueError, KeyError) as error:
                self.failed, self.state = True, "Transformer error; select IMM"
                self.error = safe_message(error)
                log.error("Transformer unavailable: %s", self.error)
            timings["transformer_ms"] = (perf_counter() - started) * 1000
        if self.config.imm_enabled and self.active_predictor == "imm":
            started = perf_counter()
            for tid, value in zip(ids, normalized):
                if timestamp is not None and hasattr(self.imm, "predict_track_pixels"):
                    from App.services.camera_motion import transform_points

                    points = self.imm.predict_track_pixels(
                        tid, reference_histories[tid], timestamp
                    )
                    outputs[tid]["imm"] = transform_points(points, transform)
                else:
                    outputs[tid]["imm"] = self.imm.predict(value, width, height)
            if self.active_predictor == "imm":
                self.state = "IMM ready"
            timings["imm_ms"] = (perf_counter() - started) * 1000
        for result in outputs.values():
            for name, output in result.items():
                value = np.asarray(output, dtype=float)
                if (
                    value.shape != (self.config.forecast_points, 2)
                    or not np.isfinite(value).all()
                ):
                    raise ValueError(f"Invalid {name} prediction")
                result[name] = value.tolist()
        return outputs, timings

    def predict_many_at(
        self, histories, width, height, timestamp, reference_histories, transform
    ):
        return self.predict_many(
            histories,
            width,
            height,
            timestamp=timestamp,
            reference_histories=reference_histories,
            transform=transform,
        )

    def reset(self):
        if hasattr(self.imm, "reset"):
            self.imm.reset()

    def retain(self, ids):
        if hasattr(self.imm, "retain"):
            self.imm.retain(ids)

    def _predict_transformer(self, normalized, width, height):
        if self.transformer is None:
            from App.predictors.transformer import TransformerPredictor

            self.transformer = TransformerPredictor(
                self.config.trajectory_weights,
                self.config.device,
                self.config.history_points,
                self.config.forecast_points,
                self.config.model_hz,
            )
        if hasattr(self.transformer, "predict_batch"):
            # Limit peak memory use when the frame contains many tracks.
            values = []
            for offset in range(0, len(normalized), 32):
                values.extend(
                    self.transformer.predict_batch(
                        normalized[offset : offset + 32], width, height
                    )
                )
        else:
            values = [
                self.transformer.predict(value, width, height) for value in normalized
            ]

        return values
