"""Bounded background optical flow and robust similarity motion estimation."""

import cv2
import numpy as np


def transform_points(points, matrix):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return points @ matrix[:2, :2].T + matrix[:2, 2]


class CameraMotion:
    def __init__(self, max_width=480, max_features=120):
        self.max_width, self.max_features = max_width, max_features
        self.reset()

    def reset(self):
        self.previous = self.mask = self.shape = None
        self.reference_to_image = np.eye(3)
        self.last_transform = np.eye(3)
        self.state = "Initializing"
        self.rebase = True
        self.ready = False
        self.inliers = 0
        self.epoch = 0

    def update(self, frame, boxes=()):
        h, w = frame.shape[:2]
        scale = min(1.0, self.max_width / w)
        small = (
            cv2.resize(
                frame,
                (round(w * scale), round(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1
            else frame
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for box in boxes:
            x1, y1, x2, y2 = np.asarray(box[:4]) * scale
            margin = 8
            cv2.rectangle(
                mask,
                (max(0, int(x1) - margin), max(0, int(y1) - margin)),
                (
                    min(mask.shape[1] - 1, int(x2) + margin),
                    min(mask.shape[0] - 1, int(y2) + margin),
                ),
                0,
                -1,
            )
        self.rebase, self.ready, self.inliers = False, False, 0
        self.last_transform = np.eye(3)
        try:
            if self.previous is None or self.shape != (h, w):
                return self._failure(
                    "Initializing" if self.previous is None else "Resolution changed"
                )
            points = cv2.goodFeaturesToTrack(
                self.previous, self.max_features, 0.02, 12, mask=self.mask
            )
            if points is None or len(points) < 12:
                return self._failure("Insufficient background features")
            current, valid, _ = cv2.calcOpticalFlowPyrLK(
                self.previous, gray, points, None, winSize=(21, 21), maxLevel=2
            )
            if current is None:
                return self._failure("Background flow unavailable")
            back, back_valid, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.previous, current, None, winSize=(21, 21), maxLevel=2
            )
            if back is None:
                return self._failure("Background flow unavailable")
            old, new = points.reshape(-1, 2), current.reshape(-1, 2)
            keep = valid.ravel().astype(bool) & back_valid.ravel().astype(bool)
            keep &= np.linalg.norm(old - back.reshape(-1, 2), axis=1) < 1.0
            keep &= np.isfinite(new).all(axis=1)
            keep &= (
                (new[:, 0] >= 0)
                & (new[:, 0] < gray.shape[1])
                & (new[:, 1] >= 0)
                & (new[:, 1] < gray.shape[0])
            )
            ids = np.where(keep)[0]
            ids = ids[mask[new[ids, 1].astype(int), new[ids, 0].astype(int)] != 0]
            if len(ids) < 12:
                return self._failure("Insufficient background matches")
            A, inliers = cv2.estimateAffinePartial2D(
                old[ids],
                new[ids],
                method=cv2.RANSAC,
                ransacReprojThreshold=2.0,
                maxIters=500,
                confidence=0.99,
                refineIters=5,
            )
            if A is None or inliers is None or not np.isfinite(A).all():
                return self._failure("Camera transform unavailable")
            good = inliers.ravel().astype(bool)
            self.inliers = int(good.sum())
            if self.inliers < 12 or good.mean() < 0.6:
                return self._failure("Unreliable camera transform")
            extent = np.ptp(old[ids][good], axis=0)
            if np.any(extent < np.array([gray.shape[1], gray.shape[0]]) * 0.2):
                return self._failure("Background matches too localized")
            zoom = np.linalg.norm(A[:, 0])
            angle = abs(np.arctan2(A[1, 0], A[0, 0]))
            if (
                not 0.8 <= zoom <= 1.25
                or angle > np.deg2rad(25)
                or np.linalg.norm(A[:, 2]) > 0.3 * max(gray.shape)
            ):
                return self._failure("Camera jump or scene cut")
            self.last_transform[:2, :2] = A[:, :2]
            self.last_transform[:2, 2] = A[:, 2] / scale
            candidate = self.last_transform @ self.reference_to_image
            if (
                not np.isfinite(candidate).all()
                or np.linalg.cond(candidate[:2, :2]) > 100
                or not 0.05 < np.linalg.norm(candidate[:2, 0]) < 20
            ):
                return self._failure("Unstable camera transform")
            self.reference_to_image = candidate
            self.ready, self.state = True, "Compensated"
        except cv2.error:
            self._failure("Camera estimate unavailable")
        finally:
            self.previous, self.mask, self.shape = gray, mask, (h, w)
        return self.last_transform

    def _failure(self, state):
        self.epoch += 1
        self.reference_to_image = np.eye(3)
        self.last_transform = np.eye(3)
        self.ready, self.rebase, self.state = False, True, state
        return self.last_transform
