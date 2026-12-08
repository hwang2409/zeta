from __future__ import annotations

import logging

import pytest

from zeta.core.http_privacy import private_http_io


def test_private_http_io_suppresses_loggers_created_after_entry(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    with private_http_io("zeta.test_private."):
        # httpcore creates its loggers on first use, which can be inside the private call.
        logging.getLogger("httpcore.test_late").debug("response headers: fake-secret")
        logging.getLogger("zeta.test_private.late").debug("fake-secret")
        logging.getLogger("zeta.test_public").debug("public inside")
    logging.getLogger("httpcore.test_late").debug("public after")

    assert "fake-secret" not in caplog.text
    assert "public inside" in caplog.text
    assert "public after" in caplog.text
