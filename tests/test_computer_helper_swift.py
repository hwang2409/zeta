"""Run the Swift tests of the macOS computer helper (`helpers/macos-computer`).

The helper core is pure logic: its tests use a fake platform and touch no GUI session,
Accessibility, screen capture, or TCC state. They run only on macOS: the package imports
Apple frameworks, and Linux runners also ship a Swift toolchain.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.owned import hang_guard

pytestmark = [
    pytest.mark.platform,
    pytest.mark.skipif(sys.platform != "darwin", reason="the computer helper is macOS only"),
]

PACKAGE = Path(__file__).resolve().parents[1] / "helpers" / "macos-computer"
CLT_DEVELOPER = Path("/Library/Developer/CommandLineTools/Library/Developer")


def _swift_test_command() -> list[str]:
    command = ["swift", "test", "--package-path", str(PACKAGE)]
    developer = subprocess.run(["xcode-select", "-p"], capture_output=True, text=True, check=False).stdout.strip()
    if developer.endswith("CommandLineTools"):
        # Command Line Tools ship swift-testing outside the default search paths.
        frameworks = CLT_DEVELOPER / "Frameworks"
        command += ["-Xswiftc", f"-F{frameworks}", "-Xlinker", f"-F{frameworks}"]
        for rpath in (frameworks, CLT_DEVELOPER / "usr" / "lib"):
            command += ["-Xlinker", "-rpath", "-Xlinker", str(rpath)]
    return command


def test_swift_helper_core() -> None:
    if shutil.which("swift") is None:
        pytest.skip("no Swift toolchain")
    result = subprocess.run(_swift_test_command(), capture_output=True, text=True, timeout=hang_guard(90), check=False)
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-3000:]
    assert " passed after " in result.stdout + result.stderr
