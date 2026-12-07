from functools import lru_cache
from threading import Lock


_mps_nms_lock = Lock()
_mps_nms_library = None


def _enable_mps_nms():
    """Supply the missing MPS kernel using Ultralytics' tensor-based NMS."""
    global _mps_nms_library

    import torch
    import torchvision  # noqa: F401 (loads the operator schema)
    from ultralytics.utils.nms import TorchNMS

    with _mps_nms_lock:
        if torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::nms", "MPS"):
            return
        library = torch.library.Library("torchvision", "IMPL", "MPS")
        library.impl("nms", TorchNMS.nms)
        # PyTorch unregisters the implementation when the library is collected.
        _mps_nms_library = library


@lru_cache(maxsize=1)
def _mps_detection_predictor():
    from ultralytics.models.yolo.detect import DetectionPredictor

    class MPSDetectionPredictor(DetectionPredictor):
        def construct_result(self, pred, img, orig_img, img_path):
            # Scale and clip boxes on CPU because MPS can corrupt adjacent coordinates.
            return super().construct_result(pred.cpu(), img, orig_img, img_path)

    return MPSDetectionPredictor


class Detector:
    """Lazy YOLO adapter; accepts BGR arrays as expected by Ultralytics."""

    def __init__(self, config):
        self.config = config
        self.model = None
        self.device = "cpu"

    def detect(self, frame):
        if self.model is None:
            self._load()
        try:
            result = self._predict(frame)
        except (NotImplementedError, RuntimeError) as error:
            message = str(error).lower()
            unsupported = "mps" in message and (
                "not implemented" in message
                or "not currently implemented" in message
                or "not supported" in message
            )
            if self.config.device == "mps" or self.device != "mps" or not unsupported:
                raise
            # Ultralytics caches its backend, so the CPU retry needs a fresh model.
            import logging
            from ultralytics import YOLO

            logging.getLogger(__name__).warning(
                "MPS operation unsupported; retrying detection on CPU"
            )
            self.device = "cpu"
            self.model = YOLO(str(self.config.detector_weights))
            result = self._predict(frame)
        return result.boxes.data.cpu().numpy()

    def _predict(self, frame):
        options = (
            {"predictor": _mps_detection_predictor()} if self.device == "mps" else {}
        )
        return self.model.predict(
            frame,
            conf=self.config.detector_confidence,
            iou=self.config.detector_iou,
            device=self.device,
            verbose=False,
            **options,
        )[0]

    def _load(self):
        from ultralytics import YOLO
        from App.predictors.device import select_device

        if not self.config.detector_weights.is_file():
            raise FileNotFoundError(
                f"Missing detector weights: {self.config.detector_weights}"
            )
        self.device = select_device(self.config.device)
        if self.device == "mps":
            _enable_mps_nms()
        self.model = YOLO(str(self.config.detector_weights))
