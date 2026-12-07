import platform
import sys


def select_device(requested="auto"):
    import torch

    # Intel/Rosetta macOS uses the compatible CPU path. An available Metal
    # backend does not imply that this installation supports every model op.
    intel_mac = sys.platform == "darwin" and platform.machine().lower() in {
        "x86_64",
        "amd64",
    }
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return "mps"
    if intel_mac and requested == "auto":
        return "cpu"
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
