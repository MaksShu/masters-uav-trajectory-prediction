import numpy as np
from types import SimpleNamespace


class Tracker:
    def __init__(self, config):
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.factory = BYTETracker
        self.args = SimpleNamespace(
            track_high_thresh=config.track_high_threshold,
            track_low_thresh=config.track_low_threshold,
            new_track_thresh=config.new_track_threshold,
            track_buffer=config.track_buffer,
            match_thresh=config.track_match_threshold,
            fuse_score=True,
        )
        self.backend = BYTETracker(self.args)

    def update(self, detections, frame):
        # ByteTrack needs empty frames too so lost tracks can expire.
        array = np.asarray(detections, dtype=float).reshape(-1, 6)
        from ultralytics.engine.results import Boxes

        rows = self.backend.update(Boxes(array, frame.shape[:2]), frame)
        if rows.size == 0:
            return np.empty((0, 7))
        # Put the class before the score and drop ByteTrack's detection index.
        return rows[:, [0, 1, 2, 3, 4, 6, 5]]

    def apply_camera_motion(self, transform):
        from ultralytics.trackers.byte_tracker import STrack

        STrack.multi_gmc(self.backend.tracked_stracks, transform[:2])
        STrack.multi_gmc(self.backend.lost_stracks, transform[:2])

    def reset(self):
        self.backend.reset()
