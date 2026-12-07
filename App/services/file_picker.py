"""Native macOS selection without an optional Python-to-Objective-C bridge."""

import subprocess


SCRIPT = """try
    set chosenFile to choose file with prompt "Open video"
    return POSIX path of chosenFile
on error number -128
    return ""
end try"""


def choose_macos_file():
    result = subprocess.run(
        ["osascript", "-e", SCRIPT], capture_output=True, text=True, check=True
    )
    return result.stdout.rstrip("\r\n") or None
