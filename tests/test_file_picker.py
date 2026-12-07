from unittest.mock import patch
from subprocess import CompletedProcess, CalledProcessError
import pytest
from App.services.file_picker import choose_macos_file


def test_native_selection_preserves_spaces_and_unicode():
    path = "/Users/example/Videos/Політ test.mp4"
    with patch(
        "App.services.file_picker.subprocess.run",
        return_value=CompletedProcess([], 0, path + "\n", ""),
    ) as run:
        assert choose_macos_file() == path
        assert run.call_args.args[0][0] == "osascript"
        assert run.call_args.kwargs["check"] is True


def test_cancel_is_no_selection():
    with patch(
        "App.services.file_picker.subprocess.run",
        return_value=CompletedProcess([], 0, "\n", ""),
    ):
        assert choose_macos_file() is None


def test_picker_failure_is_reportable():
    with patch(
        "App.services.file_picker.subprocess.run",
        side_effect=CalledProcessError(1, ["osascript"]),
    ):
        with pytest.raises(CalledProcessError):
            choose_macos_file()
