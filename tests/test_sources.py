from unittest.mock import patch, MagicMock
from App.config.settings import AppConfig
from App.sources.video_source import open_source


def test_direct_http_video_preserves_signed_query_and_bypasses_extractor():
    url = "https://example.test/video.MP4?token=secret"
    with (
        patch("App.sources.video_source.VideoSource") as capture,
        patch("yt_dlp.YoutubeDL") as resolver,
    ):
        open_source(" " + url + " ", AppConfig())
        assert capture.call_args.args[0] == url
        assert capture.call_args.kwargs["live"] is False
        resolver.assert_not_called()


def test_direct_hls_is_opened_as_network_stream():
    with patch("App.sources.video_source.VideoSource") as capture:
        open_source("https://example.test/live.m3u8?token=123", AppConfig())
        assert capture.call_args.kwargs["live"] is True


def test_rtsp_with_credentials_is_not_resolved_as_a_webpage():
    url = "rtsp://user:password@camera.test:554/stream"
    with patch("App.sources.video_source.VideoSource") as capture:
        open_source(url, AppConfig())
        assert capture.call_args.args[0] == url
        assert capture.call_args.kwargs["live"] is True


def test_webpage_still_uses_extractor():
    with (
        patch("yt_dlp.YoutubeDL") as resolver,
        patch("App.sources.video_source.VideoSource") as capture,
    ):
        resolver.return_value.__enter__.return_value.extract_info.return_value = {
            "url": "https://media.test/video",
            "is_live": False,
        }
        open_source("https://example.test/watch?v=123", AppConfig())
        assert capture.call_args.args[0] == "https://media.test/video"
