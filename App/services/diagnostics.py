"""Keep authenticated addresses out of UI notifications and logs."""

import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


def redact(text):
    text = str(text)
    text = re.sub(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^\s/@]+@", r"\1[credentials]@", text)
    text = re.sub(
        r"([?&](?:token|password|passwd|key|secret|auth|signature)=)[^\s&#]+",
        r"\1[redacted]",
        text,
        flags=re.I,
    )
    return text


def display_source(location):
    text = str(location)
    parts = urlsplit(text)
    if parts.scheme in {"http", "https", "rtsp", "rtsps", "rtmp"}:
        return urlunsplit(
            (parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", "")
        )
    return Path(text).name or text


def safe_message(error):
    return redact(f"{type(error).__name__}: {error}")[:2000]
