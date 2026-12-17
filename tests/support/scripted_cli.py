"""Launch the CLI with the test-only scripted backend."""

from __future__ import annotations

from zeta.cli.main import main as cli_main
from zeta.tui import app as tui_app
from zeta.tui import bootstrap

from .tui_backend import FakeInteractiveBackend, scripted_readiness


def _build_backend(provider: str, model: str | None, **_kwargs: object):
    selected = model or {
        "claude": "claude-sonnet-4-6",
        "codex": "gpt-5.6-luna",
        "ollama": "qwen3:4b",
    }[provider]
    return FakeInteractiveBackend(delay=0, model=selected), selected


def main() -> int:
    tui_app.build_backend = _build_backend
    bootstrap.check = scripted_readiness
    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
