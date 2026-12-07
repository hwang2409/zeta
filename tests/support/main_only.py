"""Skip quarantined flaky tests everywhere except the main-only CI job."""
from __future__ import annotations

import os

import pytest


def main_only(reason: str) -> pytest.MarkDecorator:
    # ci-py312.yml (job main-only-quarantine) sets this on main pushes; PRs skip.
    # Not ZETA_-prefixed: the test home guard strips ZETA_* before collection.
    return pytest.mark.skipif(os.environ.get("RUN_MAIN_ONLY_TESTS") != "1", reason=reason)
