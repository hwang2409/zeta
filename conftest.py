"""Fixtures shared by both testpaths, ``tests`` and the test packages under ``src/zeta``."""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest
from rich.console import Console

pytest_plugins = ("tests.support.home_guard", "tests.support.platform_marks", "tests.support.pytest_shard")


def pytest_configure(config: pytest.Config) -> None:
    """Cap xdist workers when launched via scripts/test-pr.sh (ZETA-632)."""
    if hasattr(config, "workerinput"):
        return
    raw = os.environ.get("_ZETA_TEST_PR_MAX_XDIST_WORKERS")
    if not raw:
        return
    cap = int(raw)
    tx = list(getattr(config.option, "tx", None) or ())
    if tx:
        expanded: list[str] = []
        for spec in tx:
            count, sep, rest = spec.partition("*")
            expanded.extend([rest] * int(count) if sep and count.isdigit() else [spec])
        if len(expanded) > cap:
            config.option.tx = expanded[:cap]
    num = getattr(config.option, "numprocesses", None)
    if isinstance(num, int) and num > cap:
        config.option.numprocesses = cap


@pytest.fixture(autouse=True)
def stable_terminal_defaults(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    """Keep Rich output stable unless a test explicitly probes the environment."""
    if request.node.get_closest_marker("environment_sensitive") is not None:
        yield
        return

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLORTERM", "truecolor")
    assert os.environ["TERM"] == "xterm-256color"
    assert os.environ["COLORTERM"] == "truecolor"

    original_init = Console.__init__

    def init_with_stable_defaults(
        self: Console, *args: object, **kwargs: object
    ) -> None:
        if kwargs.get("force_terminal") is not False:
            kwargs.setdefault("force_terminal", True)
            kwargs.setdefault("color_system", "truecolor")
            kwargs.setdefault("no_color", False)
        original_init(self, *args, **kwargs)

    # test-contract: seam every Console the tests build gets the same colour defaults
    monkeypatch.setattr(Console, "__init__", init_with_stable_defaults)

    yield
