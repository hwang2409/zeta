"""``/model`` picker: catalog union, matching, card navigation, keys, completion."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console
from rich.panel import Panel

from tests.support.fake_backend import FakeBackend
from tests.support.owned import hang_guard, owned_app
from zeta.core.slash import create_slash_registry
from zeta.core.store import ConversationStore
from zeta.models.catalog import PROVIDER_MODELS
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp
from zeta.tui.composer import SlashCompleter, build_key_bindings
from zeta.tui.models import known_models, match_models
from zeta.tui.slash_handlers.model_picker import MAX_VISIBLE_ROWS, ModelPicker

OPUS_MODELS = (
    "claude-opus-4-5",
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-opus-5-5",
)


async def wait_until(check: Callable[[], bool]) -> None:
    for _ in range(300):
        if check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition did not become true")


def _plain(panel: Panel) -> str:
    output = StringIO()
    Console(file=output, width=100, force_terminal=False, no_color=True).print(panel)
    return output.getvalue()


async def _accept_model_change(model: str) -> SimpleNamespace:
    return SimpleNamespace(model=model)


def _app(
    tmp_path: Path,
    *,
    provider: str = "claude",
    model: str = "claude-sonnet-4-6",
    loader: Callable[[str], frozenset[str] | None] | None = None,
    full_screen: bool = False,
) -> tuple[TUIApp, StringIO]:
    output = StringIO()
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider=provider,
        model=model,
        on_model_change=_accept_model_change,
        console=Console(file=output, force_terminal=False, width=100),
        model_catalog_loader=loader or (lambda provider: None),
    )
    if full_screen:
        app._active_session = app._make_session()
    return app, output


def test_known_models_merges_static_table_and_live_catalog() -> None:
    merged = known_models("claude", frozenset({"claude-opus-4-1-20250805"}))

    assert merged == tuple(
        sorted({*PROVIDER_MODELS["claude"], "claude-opus-4-1-20250805"})
    )
    assert known_models("codex") == tuple(sorted(PROVIDER_MODELS["codex"]))
    assert known_models("ollama") == ("qwen3:4b", "qwen3:4b-instruct")


def test_match_models_is_a_case_insensitive_substring_filter() -> None:
    assert match_models("OPUS", known_models("claude")) == OPUS_MODELS
    assert match_models(" sol ", known_models("codex")) == ("gpt-5.6-sol",)
    assert match_models("nope", known_models("claude")) == ()


@pytest.mark.asyncio
async def test_model_without_arguments_opens_a_picker_on_the_current_model(
    tmp_path: Path,
) -> None:
    app, _ = _app(tmp_path)

    assert (
        await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(
            app, "/model"
        )
        == ""
    )

    picker = app._model_picker
    assert picker is not None
    assert picker.choices == known_models("claude")
    assert picker.selected == "claude-sonnet-4-6"
    assert picker.query == ""
    assert app.model == "claude-sonnet-4-6"
    rendered = _plain(app._picker_card())
    assert "select a model · claude" in rendered
    assert "❯ claude-sonnet-4-6" in rendered
    assert "current" in rendered
    assert "1M" in rendered
    assert "enter select · esc cancel" in rendered


@pytest.mark.asyncio
async def test_model_substring_with_several_matches_narrows_the_picker(
    tmp_path: Path,
) -> None:
    app, _ = _app(tmp_path)

    assert (
        await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(
            app, "/model opus"
        )
        == ""
    )

    picker = app._model_picker
    assert picker is not None
    assert picker.choices == OPUS_MODELS
    assert picker.query == "opus"
    assert picker.selected == "claude-opus-4-5"
    assert app.model == "claude-sonnet-4-6"
    assert 'matching "opus"' in _plain(app._picker_card())


@pytest.mark.asyncio
async def test_model_unique_substring_switches_directly(tmp_path: Path) -> None:
    app, _ = _app(tmp_path, provider="codex", model="gpt-5.6-luna")

    assert (
        await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(
            app, "/model terra"
        )
    ).startswith("model: gpt-5.6-terra")
    assert app.model == "gpt-5.6-terra"
    assert app._model_picker is None


@pytest.mark.asyncio
async def test_model_exact_name_bypasses_the_picker(tmp_path: Path) -> None:
    app, _ = _app(tmp_path)

    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-opus-4-8")

    assert output.startswith("model: claude-opus-4-8")
    assert app.model == "claude-opus-4-8"
    assert app._model_picker is None


@pytest.mark.asyncio
async def test_model_name_matching_nothing_is_still_used_as_typed(
    tmp_path: Path,
) -> None:
    app, _ = _app(tmp_path)

    output = await create_slash_registry(
        skill_catalog=SkillCatalog.empty()
    ).dispatch_async(app, "/model claude-brand-new")

    assert output == (
        "model: claude-brand-new (model catalog unavailable for claude — using anyway)"
    )
    assert app.model == "claude-brand-new"
    assert app._model_picker is None


@pytest.mark.asyncio
async def test_picker_does_not_open_while_a_turn_is_active(tmp_path: Path) -> None:
    app, _ = _app(tmp_path, provider="codex", model="offline")
    app._active_task = asyncio.create_task(asyncio.sleep(1))

    try:
        output = await create_slash_registry(
            skill_catalog=SkillCatalog.empty()
        ).dispatch_async(app, "/model")
    finally:
        app._active_task.cancel()
        await asyncio.gather(app._active_task, return_exceptions=True)

    assert output == (
        "model: offline (cannot change model while a turn or approval is active)"
    )
    assert app._model_picker is None


@pytest.mark.asyncio
async def test_picker_navigation_wraps_and_select_switches_the_model(
    tmp_path: Path,
) -> None:
    app, output = _app(tmp_path, provider="codex", model="gpt-5.6-luna")
    await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(
        app, "/model"
    )
    picker = app._model_picker
    assert picker is not None and picker.selected == "gpt-5.6-luna"

    app.model_picker_move(1)
    assert picker.selected == "gpt-5.6-sol"
    app.model_picker_move(-1)
    assert picker.selected == "gpt-5.6-luna"
    app.model_picker_move(1)
    assert picker.selected == "gpt-5.6-sol"

    app.model_picker_select()
    assert app._model_picker is None
    try:
        await wait_until(lambda: app.model == "gpt-5.6-sol")
        await wait_until(lambda: "model: gpt-5.6-sol" in output.getvalue())
    finally:
        await app.loop.close()


@pytest.mark.asyncio
async def test_the_picker_card_follows_the_picker_and_never_enters_the_transcript(
    tmp_path: Path,
) -> None:
    app, _ = _app(tmp_path, provider="codex", model="gpt-5.6-luna", full_screen=True)
    async with owned_app(app):
        app._print_system("hello")
        before = len(app._transcript._units)
        await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(
            app, "/model"
        )
        assert "❯ gpt-5.6-luna" in _plain(app._picker_card())

        app.model_picker_move(1)
        assert "❯ gpt-5.6-sol" in _plain(app._picker_card())

        app.model_picker_cancel()
        assert app._picker_card() is None
        assert len(app._transcript._units) == before


@pytest.mark.asyncio
async def test_open_picker_folds_in_the_catalog_when_it_arrives(tmp_path: Path) -> None:
    dated = "claude-opus-4-1-20250805"
    app, _ = _app(tmp_path, loader=lambda provider: frozenset({dated}))

    await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(
        app, "/model opus"
    )
    picker = app._model_picker
    assert picker is not None and dated not in picker.choices

    await wait_until(lambda: app._model_catalog_loaded)

    refreshed = app._model_picker
    assert refreshed is not None
    assert refreshed.choices == (dated, *OPUS_MODELS)
    assert refreshed.selected == picker.selected == "claude-opus-4-5"
    assert refreshed.query == "opus"


@pytest.mark.asyncio
async def test_any_other_submission_dismisses_an_open_picker(tmp_path: Path) -> None:
    app, output = _app(tmp_path, provider="codex", model="offline")
    await create_slash_registry(skill_catalog=SkillCatalog.empty()).dispatch_async(
        app, "/model"
    )
    assert app._model_picker is not None

    app._submit_input("/name")

    assert app._model_picker is None
    try:
        await wait_until(lambda: "session name: (unnamed)" in output.getvalue())
    finally:
        await app.loop.close()


def test_picker_render_windows_long_catalogs_around_the_selection() -> None:
    choices = tuple(f"gpt-{index:02d}" for index in range(30))
    picker = ModelPicker("codex", choices, current="gpt-20")

    assert picker.index == 20
    rendered = _plain(picker.render())
    assert "… 14 more above" in rendered
    assert "… 4 more below" in rendered
    assert "❯ gpt-20" in rendered
    assert "gpt-14" in rendered
    assert "gpt-25" in rendered
    assert "gpt-13" not in rendered
    assert "gpt-26" not in rendered
    assert rendered.count("gpt-") == MAX_VISIBLE_ROWS

    picker.index = 0
    assert "more above" not in _plain(picker.render())


def test_picker_with_choices_keeps_the_highlighted_model() -> None:
    picker = ModelPicker("fake", ("a", "b", "c"), current="zzz")
    picker.move(2)
    refreshed = picker.with_choices(("a", "b", "b2", "c"))

    assert refreshed.selected == "c"
    assert refreshed.current == "zzz"
    with pytest.raises(ValueError, match="at least one choice"):
        ModelPicker("fake", (), current="a")


@pytest.mark.asyncio
async def test_picker_keys_only_fire_on_an_empty_composer() -> None:
    active = True
    moves: list[int] = []
    actions: list[str] = []

    with create_pipe_input() as pipe:
        session = PromptSession(
            input=pipe,
            output=DummyOutput(),
            key_bindings=build_key_bindings(
                on_history_previous=lambda _buffer: None,
                on_history_next=lambda _buffer: None,
                on_interrupt=lambda: None,
                on_exit=lambda: None,
                on_picker_move=moves.append,
                on_picker_select=lambda: actions.append("select"),
                on_picker_cancel=lambda: actions.append("cancel"),
                picker_active=lambda: active,
            ),
            multiline=True,
        )
        session.app.ttimeoutlen = 0.02
        session.app.timeoutlen = 0.02
        task = asyncio.create_task(session.prompt_async(" > "))
        await asyncio.sleep(0.05)

        pipe.send_text("\x1b[B\x1b[A")
        await wait_until(lambda: moves == [1, -1])

        pipe.send_text("typed")
        await wait_until(lambda: session.default_buffer.text == "typed")
        pipe.send_text("\x1b[B\x1b[A")
        await asyncio.sleep(0.1)
        assert moves == [1, -1]
        assert actions == []

        session.default_buffer.reset()
        pipe.send_text("\r")
        await wait_until(lambda: actions == ["select"])
        assert session.default_buffer.text == ""

        pipe.send_text("\x1b")
        await wait_until(lambda: actions == ["select", "cancel"])

        active = False
        pipe.send_text("\x1b[B")
        await asyncio.sleep(0.1)
        assert moves == [1, -1]

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_slash_completer_offers_model_names_after_model() -> None:
    registry = create_slash_registry(skill_catalog=SkillCatalog.empty())
    completer = SlashCompleter(
        registry,
        model_choices=lambda: ("claude-opus-4-8", "claude-sonnet-4-6"),
        current_model=lambda: "claude-sonnet-4-6",
    )
    event = CompleteEvent(completion_requested=True)

    partial = list(completer.get_completions(Document("/model op"), event))
    assert [item.text for item in partial] == ["claude-opus-4-8"]
    assert partial[0].start_position == -2

    everything = list(completer.get_completions(Document("/model "), event))
    assert [item.text for item in everything] == [
        "claude-opus-4-8",
        "claude-sonnet-4-6",
    ]
    assert [item.display_meta_text for item in everything] == ["", "current"]

    assert list(completer.get_completions(Document("/model a b"), event)) == []
    assert list(completer.get_completions(Document("/theme d"), event)) == []
    assert list(completer.get_completions(Document("/model\nop"), event)) == []
    commands = list(completer.get_completions(Document("/mod"), event))
    assert [item.text for item in commands] == ["model"]

    plain = SlashCompleter(registry)
    assert list(plain.get_completions(Document("/model op"), event)) == []


def test_session_completes_models_and_paths(tmp_path: Path) -> None:
    (tmp_path / "file.txt").touch()
    app, _ = _app(tmp_path)
    app.loop.store.cwd = str(tmp_path)
    session = app._make_session()
    event = CompleteEvent(completion_requested=True)

    def complete(text: str):
        return list(session.completer.get_completions(Document(text), event))

    assert [item.text for item in complete("/mod")] == ["model"]
    models = complete("/model sonnet-4-6")
    assert [item.text for item in models] == ["claude-sonnet-4-6"]
    assert models[0].display_meta_text == "current"
    assert [item.text for item in complete("read @fi")] == ["file.txt"]
    assert [item.text for item in complete("/review @fi")] == ["file.txt"]


@pytest.mark.asyncio
async def test_openai_picker_renders_metadata_and_selects_canonical_model(tmp_path, monkeypatch):
    from threading import Event

    from tests.support.tui_render import render_full_screen
    from zeta.models import catalog

    current = "openai:local/custom"
    paid = "openai:router/vendor/paid"
    free = "openai:router/vendor/free"
    long_id = "openai:router/" + "long-id-" * 60
    release = Event()
    started = Event()
    metadata = {
        current: catalog.OpenAIModelMetadata(),
        paid: catalog.OpenAIModelMetadata(131072, tools=True, input_price="0.000002", output_price="0.000006"),
        free: catalog.OpenAIModelMetadata(32768, input_price="0", output_price="0.0"),
        long_id: catalog.OpenAIModelMetadata(65536),
    }
    # test-contract: seam seed and restore the published catalog snapshot
    monkeypatch.setattr(catalog, "_OPENAI_METADATA", metadata)

    def load(_provider):
        started.set()
        assert release.wait(hang_guard(10)), "catalog loader blocked the loop"
        return frozenset(metadata)

    # test-contract: seam construct the runtime with a fake nonblocking catalog owner
    app, _ = _app(tmp_path, provider="openai", model=current, loader=load, full_screen=True)
    async with owned_app(app):
        session = app._active_session
        app._install_full_screen_layout(session)
        try:
            app._open_model_command()
            await wait_until(started.is_set)
            assert app._model_picker is None
        finally:
            release.set()
        await wait_until(lambda: app._model_picker is not None)
        for width, height in ((80, 24), (120, 40)):
            screen = render_full_screen(session, width, height)
            lines = ["".join(screen.data_buffer[y][x].char for x in range(width)) for y in range(height)]
            assert "local/custom" in lines[-1]
            assert "unknown context; using 8,192 tokens" in lines[-1]
            visible = "\n".join(lines)
            assert "openai:" not in visible
            assert all(text in visible for text in ("current", "32K · free", "0.000002/0.000006", "long-id-", "enter select"))
            assert len([line for line in lines if "long-id-" in line]) == 1
        assert "openai:<profile>/" in await app.slash_model("router/vendor/paid")
        assert app.model == current
        completions = list(SlashCompleter(
            app._slash_commands, model_choices=app.model_choices,
        ).get_completions(Document("/model paid"), CompleteEvent()))
        assert [(item.text, item.display_text) for item in completions] == [(paid, "router/vendor/paid")]
        app.model_picker_move(-1)
        assert app._model_picker.selected == paid
        app.model_picker_select()
        await wait_until(lambda: app.model == paid)
