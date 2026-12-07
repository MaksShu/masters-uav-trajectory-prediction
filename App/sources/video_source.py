"""Capture adapters with source-owned indexes, timestamps and seek semantics."""

import math
from time import monotonic
from pathlib import PurePosixPath
from urllib.parse import urlsplit, urlunsplit, quote
import cv2
from App.core.frame_packet import FramePacket


LIVE_MEDIA_SUFFIXES = frozenset({".m3u8", ".mpd", ".ts", ".mjpeg", ".mjpg"})
MEDIA_SUFFIXES = LIVE_MEDIA_SUFFIXES | {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}


class VideoSource:
    def __init__(self, location, *, live=False, fallback_fps=30.0, capture=None):
        self.live = live
        if capture is not None:
            self.cap = capture
        elif live:
            self.cap = cv2.VideoCapture(
                str(location),
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    2000,
                ],
            )
        else:
            self.cap = cv2.VideoCapture(str(location))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError("Cannot open video source")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if math.isfinite(fps) and fps > 0 else fallback_fps
        total = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.total_frames = (
            int(total) if not live and math.isfinite(total) and total > 0 else -1
        )
        self.seekable = not live and self.total_frames > 0
        self.index = 0
        self.segment = 0
        self.started_at = monotonic()
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        decoded, frame = self.cap.read()
        if not decoded or frame is None:
            return None
        now = monotonic()
        timestamp = now - self.started_at if self.live else self.index / self.fps
        packet = FramePacket(frame, self.index, timestamp, self.fps, now, self.segment)
        self.index += 1
        return packet

    def seek(self, index):
        if not self.seekable:
            raise ValueError("This source has no seekable timeline")
        index = max(0, min(int(index), self.total_frames - 1))
        if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise RuntimeError("Video backend rejected seek")
        self.index = index
        self.segment += 1

    def close(self):
        self.cap.release()


def open_source(location, config, username=None, password=None):
    location = str(location).strip()
    parts = urlsplit(location)
    live = parts.scheme.lower() in {"rtsp", "rtsps", "rtmp"}
    if live and username:
        host = parts.netloc.rsplit("@", 1)[-1]
        credentials = quote(username, safe="") + ":" + quote(password or "", safe="")
        location = urlunsplit(parts._replace(netloc=credentials + "@" + host))
    elif (
        parts.scheme.lower() in {"http", "https"}
        and PurePosixPath(parts.path.lower()).suffix in MEDIA_SUFFIXES
    ):
        # Direct media endpoints do not require webpage extraction.
        live = PurePosixPath(parts.path.lower()).suffix in LIVE_MEDIA_SUFFIXES
    elif parts.scheme.lower() in {"http", "https"}:
        # yt-dlp is optional until a webpage URL is actually used.
        from yt_dlp import YoutubeDL

        with YoutubeDL(
            {"format": "best[height<=720]/best", "quiet": True, "skip_download": True}
        ) as downloader:
            info = downloader.extract_info(str(location), download=False)
        location = info.get("url")
        if not location:
            raise ValueError("No playable video URL returned")
        live = bool(info.get("is_live"))
    return VideoSource(location, live=live, fallback_fps=config.fallback_fps)
