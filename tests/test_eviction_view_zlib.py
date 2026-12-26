"""Eviction views stored as zlib blobs with a bounded delta base (ZETA-240)."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import threading
import zlib
from itertools import pairwise
from pathlib import Path

import pytest

from tests.support.branch_reads import branch_entries, marker_view
from zeta.agent.receipt import encode_json
from zeta.core.checkpoints import ConversationEntry
from zeta.core.context import ContextAssembler
from zeta.core.context_parts.markers import ProjectionCache
from zeta.core.store import ConversationStore
from zeta.core.store import eviction_view as view_module
from zeta.core.store._rows import ResidentRows, RowRef, row_facts
from zeta.core.store.eviction_view import (
    MAX_VIEW_BASE_DEPTH,
    StoredEvictionView,
    eviction_view_items,
    stored_eviction_view,
)
from zeta.memory.reconciler import project_transcript_row
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    with_message_origin,
)
from zeta.storage_format import (
    FEATURE_EPOCHS,
    StorageFeature,
    StorageFormatError,
    advance,
    open_writer,
)

BUDGET = 1000
TAIL = 8
ZLIB_EPOCH = FEATURE_EPOCHS[StorageFeature.EVICTION_VIEW_ZLIB]


def _request(value: str) -> Message:
    return with_message_origin(Message(MessageRole.USER, [TextContent(value)]), MessageOrigin.USER)


def _append_round(store: ConversationStore, index: int) -> None:
    store.append_message(_request(f"request {index}"))
    call_id = f"read-{index}"
    store.append_message(Message(
        MessageRole.ASSISTANT,
        [ToolUseContent(ToolCall(call_id, "read", {"path": f"file-{index}.md", "mode": "text"}))],
    ))
    store.append_message(Message(
        MessageRole.TOOL_RESULT,
        tool_result=ToolResult(call_id, f"output {index}\n" * 800),
    ))


def _wire(messages: list[Message]) -> str:
    return json.dumps([message.to_dict() for message in messages])


def _evict_markers(store: ConversationStore) -> list[ConversationEntry]:
    return [
        entry for entry in branch_entries(store)
        if entry.type == "compaction" and entry.data.get("kind") == "evict"
    ]


def _depth(marker: ConversationEntry, by_id: dict[str, ConversationEntry]) -> int:
    depth = 0
    while (base := marker.data.get("view_base")) is not None:
        marker, depth = by_id[base], depth + 1
    return depth


def _home(root: Path, epoch: int) -> Path:
    advance(root, expected_epoch=0, target_epoch=epoch)
    return root / "sessions"


# --- hand-built rows -------------------------------------------------------


def _message(text: str, **metadata: object) -> dict:
    return Message(MessageRole.ASSISTANT, [TextContent(text)], metadata=dict(metadata)).to_dict()


def _blob(items: object, *, raw: bytes | None = None) -> str:
    stream = zlib.compress(encode_json(items), 6) if raw is None else raw
    return base64.b64encode(stream).decode("ascii")


def _marker(seq: int, marker_id: str, blob: str, base: str | None = None, replaces: list[str] | None = None) -> ConversationEntry:
    data: dict = {
        "summary": "s", "kind": "evict", "source_seq_start": 1, "source_seq_end": 9,
        "replaces": replaces if replaces is not None else ([base] if base else []),
        "view_zlib": blob,
    }
    if base is not None:
        data["view_base"] = base
    return ConversationEntry(seq=seq, id=marker_id, parent_id=None, lane="main", type="compaction", data=data)


FULL = [{"seq": 1, "message": _message("one")}, {"seq": 2, "message": _message("two")}, {"seq": 3, "message": _message("three")}]


def test_a_delta_resolves_to_its_base_items_and_its_own() -> None:
    base = _marker(10, "m0", _blob(FULL))
    changed = {"seq": 2, "message": _message("two, again")}
    delta = _marker(11, "m1", _blob([{"seq": 1}, changed, {"seq": 3}]), base="m0")

    assert eviction_view_items(delta, [base, delta]) == (FULL[0], changed, FULL[2])
    assert eviction_view_items(base, [base, delta]) == tuple(FULL)


def _chain(length: int) -> list[ConversationEntry]:
    rows = [_marker(10, "m0", _blob(FULL))]
    for index in range(1, length):
        rows.append(_marker(10 + index, f"m{index}", _blob([{"seq": 1}, {"seq": 2}, {"seq": 3}]), base=f"m{index - 1}"))
    return rows


def _over_inflate_cap(monkeypatch: pytest.MonkeyPatch) -> tuple[ConversationEntry, list[ConversationEntry]]:
    # test-contract: seam lower the inflate bound so a small blob exceeds it
    monkeypatch.setattr(view_module, "MAX_VIEW_INFLATED_BYTES", 16)
    marker = _marker(10, "m", _blob(FULL))
    return marker, [marker]


def _over_blob_cap(monkeypatch: pytest.MonkeyPatch) -> tuple[ConversationEntry, list[ConversationEntry]]:
    # test-contract: seam lower the stored-blob bound so a small blob exceeds it
    monkeypatch.setattr(view_module, "MAX_VIEW_ZLIB_BYTES", 8)
    marker = _marker(10, "m", _blob(FULL))
    return marker, [marker]


def _single(blob: str) -> tuple[ConversationEntry, list[ConversationEntry]]:
    marker = _marker(10, "m", blob)
    return marker, [marker]


def _deep() -> str:
    nested: object = "x"
    for _ in range(80):
        nested = [nested]
    return _blob([{"seq": 1, "message": {**_message("deep"), "metadata": {"nested": nested}}}])


def _bad_checksum() -> str:
    stream = bytearray(zlib.compress(encode_json(FULL), 6))
    stream[-1] ^= 0xFF
    return _blob(None, raw=bytes(stream))


FAIL_CLOSED = {
    "truncated": lambda mp: _single(_blob(None, raw=zlib.compress(encode_json(FULL), 6)[:-6])),
    "bad base64": lambda mp: _single("not*base64!"),
    "bad checksum": lambda mp: _single(_bad_checksum()),
    "trailing bytes": lambda mp: _single(_blob(None, raw=zlib.compress(encode_json(FULL), 6) + b"x")),
    "over inflate cap": _over_inflate_cap,
    "over blob cap": _over_blob_cap,
    "too deep json": lambda mp: _single(_deep()),
    "not a list": lambda mp: _single(_blob({"seq": 1})),
    "string seq": lambda mp: _single(_blob([{"seq": "1", "message": _message("x")}])),
    "extra item key": lambda mp: _single(_blob([{"seq": 1, "message": _message("x"), "more": 1}])),
    "undecodable message": lambda mp: _single(_blob([{"seq": 1, "message": {"role": "nobody", "content": []}}])),
    "ref in a full view": lambda mp: _single(_blob([{"seq": 1}])),
    "missing base": lambda mp: (
        (m := _marker(11, "m1", _blob([{"seq": 1}]), base="gone")), [m]
    ),
    "base not in replaces": lambda mp: (
        (m := _marker(11, "m1", _blob([{"seq": 1}]), base="m0", replaces=[])),
        [_marker(10, "m0", _blob(FULL)), m],
    ),
    "base is not an evict marker": lambda mp: (
        (m := _marker(11, "m1", _blob([{"seq": 1}]), base="m0")),
        [ConversationEntry(10, "m0", None, "main", "compaction", {"summary": "s", "source_seq_start": 1, "source_seq_end": 2}), m],
    ),
    "depth five": lambda mp: ((rows := _chain(MAX_VIEW_BASE_DEPTH + 2))[-1], rows),
    "dangling ref": lambda mp: (
        (m := _marker(11, "m1", _blob([{"seq": 1}, {"seq": 7}]), base="m0")),
        [_marker(10, "m0", _blob(FULL)), m],
    ),
    "broken base": lambda mp: (
        (m := _marker(11, "m1", _blob([{"seq": 1}]), base="m0")),
        [_marker(10, "m0", "not*base64!"), m],
    ),
}


@pytest.mark.parametrize("case", sorted(FAIL_CLOSED))
def test_an_unusable_stored_view_is_invalid_never_partial(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    marker, branch = FAIL_CLOSED[case](monkeypatch)

    assert eviction_view_items(marker, branch) is None


def test_the_base_chain_is_bounded_at_four_hops() -> None:
    rows = _chain(MAX_VIEW_BASE_DEPTH + 1)

    assert eviction_view_items(rows[-1], rows) == tuple(FULL)
    longer = _chain(MAX_VIEW_BASE_DEPTH + 2)
    assert eviction_view_items(longer[-1], longer) is None


def test_values_equal_in_python_but_not_in_bytes_are_stored_in_full() -> None:
    base = _marker(10, "m0", _blob([
        {"seq": 1, "message": _message("same")},
        {"seq": 2, "message": _message("flag", flag=True)},
    ]))
    view = [
        {"seq": 1, "message": _message("same")},
        {"seq": 2, "message": _message("flag", flag=1)},
    ]
    assert view[1] == json.loads(encode_json(eviction_view_items(base, [base])[1]))

    stored = stored_eviction_view(view, ["m0"], [base])
    written = _marker(11, "m1", stored.view_zlib, base=stored.view_base)

    assert stored.view_base == "m0"
    assert [set(item) for item in json.loads(zlib.decompress(base64.b64decode(stored.view_zlib)))] == [
        {"seq"}, {"seq", "message"},
    ]
    assert encode_json(list(eviction_view_items(written, [base, written]))) == encode_json(view)


def test_a_base_at_the_depth_bound_or_inline_gets_a_full_view() -> None:
    rows = _chain(MAX_VIEW_BASE_DEPTH + 1)
    inline = ConversationEntry(10, "inline", None, "main", "compaction", {
        "summary": "s", "kind": "evict", "source_seq_start": 1, "source_seq_end": 9, "replaces": [], "view": FULL,
    })

    assert stored_eviction_view(FULL, [rows[-1].id], rows).view_base is None
    assert stored_eviction_view(FULL, [rows[-2].id], rows).view_base == rows[-2].id
    assert stored_eviction_view(FULL, ["inline"], [inline]).view_base is None


def test_compaction_facts_restore_four_or_five_values() -> None:
    inline = ConversationEntry(10, "a", None, "main", "compaction", {
        "summary": "s", "kind": "evict", "source_seq_start": 1, "source_seq_end": 9, "replaces": ["x"], "view": FULL,
    })
    delta = _marker(11, "b", _blob([{"seq": 1}]), base="a")

    assert row_facts(inline) == (1, 9, ("x",), "evict")
    assert row_facts(delta) == (1, 9, ("a",), "evict", "a")
    old = RowRef(10, "a", None, "main", "compaction", facts=(1, 9, ("x",), "evict"))
    new = RowRef(11, "b", None, "main", "compaction", facts=(1, 9, ("a",), "evict", "a"))
    assert ResidentRows._compaction_values(old) == (1, 9, ("x",), "evict", None)
    assert ResidentRows._compaction_values(new) == (1, 9, ("a",), "evict", "a")


def test_the_memory_projection_is_the_same_for_every_stored_form() -> None:
    def row(data: dict) -> dict:
        return {"type": "compaction", "data": {"summary": "s", "kind": "evict", "replaces": ["m0"], **data}}

    inline = project_transcript_row(row({"view": FULL}))
    full = project_transcript_row(row({"view_zlib": _blob(FULL)}))
    delta = project_transcript_row(row({"view_zlib": _blob([{"seq": 1}, FULL[1], {"seq": 3}]), "view_base": "m0"}))

    assert inline == full == delta
    assert inline["data"]["view"] == [{"omitted_compaction_entries": 3}]


# --- production eviction path ---------------------------------------------


async def _run_rounds(sessions: Path, rounds: int) -> tuple[list[str], str]:
    store = ConversationStore(sessions, session_id="views")
    try:
        assembler = ContextAssembler(store, token_budget=BUDGET, retained_tail=TAIL)
        warm = []
        for index in range(rounds):
            _append_round(store, index)
            warm.append(_wire((await assembler.assemble_context()).messages))
    finally:
        store.close()
    reopened = ConversationStore(sessions, session_id="views")
    try:
        cold = _wire(await ContextAssembler(reopened, token_budget=BUDGET, retained_tail=TAIL).assemble())
    finally:
        reopened.close()
    return warm, cold


@pytest.mark.asyncio
async def test_inline_and_zlib_homes_assemble_the_same_bytes_also_after_reopen(tmp_path: Path) -> None:
    rounds = 14
    inline_warm, inline_cold = await _run_rounds(_home(tmp_path / "inline", ZLIB_EPOCH - 1), rounds)
    zlib_warm, zlib_cold = await _run_rounds(_home(tmp_path / "zlib", ZLIB_EPOCH), rounds)

    assert zlib_warm == inline_warm
    assert zlib_cold == inline_cold

    inline_store = ConversationStore(tmp_path / "inline" / "sessions", session_id="views")
    zlib_store = ConversationStore(tmp_path / "zlib" / "sessions", session_id="views")
    try:
        inline_markers, zlib_markers = _evict_markers(inline_store), _evict_markers(zlib_store)
        assert all("view" in m.data and "view_zlib" not in m.data for m in inline_markers)
        assert all("view_zlib" in m.data and "view" not in m.data for m in zlib_markers)
        assert [marker_view(inline_store, m) for m in inline_markers] == [
            json.loads(encode_json(marker_view(zlib_store, m))) for m in zlib_markers
        ]
        by_id = {m.id: m for m in zlib_markers}
        depths = [_depth(m, by_id) for m in zlib_markers]
        assert max(depths) == MAX_VIEW_BASE_DEPTH, depths
        assert depths[0] == 0
        # Each marker past the bound starts a new chain with a full view.
        assert all(b in {a + 1, 0} and (a < MAX_VIEW_BASE_DEPTH or b == 0) for a, b in pairwise(depths))
        assert all(row_facts(m)[4:] == ((m.data["view_base"],) if "view_base" in m.data else ()) for m in zlib_markers)
    finally:
        inline_store.close()
        zlib_store.close()


def _resolved_entries(store: ConversationStore, assembler: ContextAssembler) -> set[str]:
    # test-contract: seam inspect every resident entry object for a held resolved view
    entries = [*store._resident_rows.payloads.values(), *(entry for _, entry in assembler._preparation_owner._loaded.values())]
    return {entry.id for entry in entries if entry.resolved_view is not None and entry.resolved_view[2] is not None}


@pytest.mark.asyncio
async def test_only_the_live_marker_keeps_a_resolved_view(tmp_path: Path) -> None:
    store = ConversationStore(_home(tmp_path, ZLIB_EPOCH), session_id="views")
    try:
        assembler = ContextAssembler(store, token_budget=BUDGET, retained_tail=TAIL)
        seen: set[str] = set()
        for index in range(10):
            _append_round(store, index)
            await assembler.assemble_context()
            live = ContextAssembler._active_markers(_evict_markers(store))
            if live:
                assert _resolved_entries(store, assembler) == {live[0].id}
                seen.add(live[0].id)
        assert len(seen) >= 4
    finally:
        store.close()


@pytest.mark.asyncio
async def test_a_forced_preparation_decodes_views_only_off_the_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sessions = _home(tmp_path, ZLIB_EPOCH)
    await _run_rounds(sessions, 8)
    store = ConversationStore(sessions, session_id="views")
    try:
        assembler = ContextAssembler(store, token_budget=BUDGET, retained_tail=TAIL)
        inflate = view_module._inflate
        threads: list[int] = []

        def tracked(blob: object):
            threads.append(threading.get_ident())
            return inflate(blob)

        # test-contract: seam record which thread inflates stored views
        monkeypatch.setattr(view_module, "_inflate", tracked)
        await assembler.prepare_context(force=True)

        assert threads
        assert threading.get_ident() not in threads
    finally:
        store.close()


@pytest.mark.asyncio
async def test_an_unresolvable_live_view_shows_its_sources_and_is_replaced_in_full(tmp_path: Path) -> None:
    sessions = _home(tmp_path, ZLIB_EPOCH)
    await _run_rounds(sessions, 4)
    store = ConversationStore(sessions, session_id="views")
    try:
        (live,) = ContextAssembler._active_markers(_evict_markers(store))
        view = marker_view(store, live)
        leak = {"seq": view[0]["seq"], "message": _message("PARTIAL-LEAK")}
        broken = _blob([leak, *({"seq": item["seq"]} for item in view[1:]), {"seq": 10**6}])
        store.commit_compaction_marker(
            "[deterministic semantic eviction view]", live.data["source_seq_start"], live.data["source_seq_end"],
            replaces=[live.id], expected_parent_id=store.active_branch_head_id(), kind="evict",
            stored_view=StoredEvictionView(broken, live.id, (), 1),
        )
    finally:
        store.close()
    store = ConversationStore(sessions, session_id="views")
    try:
        (broken_marker,) = ContextAssembler._active_markers(_evict_markers(store))
        assert eviction_view_items(broken_marker, branch_entries(store)) is None
        assembler = ContextAssembler(store, token_budget=BUDGET, retained_tail=TAIL)
        context = await assembler.assemble_context()

        assert "PARTIAL-LEAK" not in _wire(context.messages)
        (replacement,) = ContextAssembler._active_markers(_evict_markers(store))
        assert broken_marker.id in replacement.data["replaces"]
        assert "view_zlib" in replacement.data and "view_base" not in replacement.data
        assert marker_view(store, replacement)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_a_home_below_the_epoch_refuses_a_zlib_view_row(tmp_path: Path) -> None:
    await _run_rounds(_home(tmp_path / "new", ZLIB_EPOCH), 4)
    old = _home(tmp_path / "old", ZLIB_EPOCH - 1)
    shutil.copytree(tmp_path / "new" / "sessions" / "views", old / "views")

    # Remote sync validates a snapshot by this read-only open with the target home's lease.
    lease = await asyncio.to_thread(open_writer, old.parent)
    with lease, pytest.raises(StorageFormatError, match="zlib eviction views"):
        ConversationStore(old, session_id="views", _read_only=True, _must_exist=True, _storage_lease=lease)

    store = ConversationStore(old, session_id="fresh")
    try:
        store.append_message(_request("start"))
        with pytest.raises(StorageFormatError, match="zlib eviction views"):
            store.commit_compaction_marker(
                "[deterministic semantic eviction view]", 1, 1, expected_parent_id=store.active_branch_head_id(),
                kind="evict", stored_view=StoredEvictionView(_blob(FULL), None, tuple(FULL), 0),
            )
    finally:
        store.close()


@pytest.mark.asyncio
async def test_a_view_that_turns_invalid_reprojects_like_a_cold_assembler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = ConversationStore(_home(tmp_path, ZLIB_EPOCH), session_id="views")
    try:
        assembler = ContextAssembler(store, token_budget=BUDGET * 40, retained_tail=TAIL)
        small = ContextAssembler(store, token_budget=BUDGET, retained_tail=TAIL)
        for index in range(4):
            _append_round(store, index)
            await small.assemble_context()
        valid = _wire(await assembler.assemble())
        markers = len(_evict_markers(store))
        (live,) = ContextAssembler._active_markers(_evict_markers(store))
        dropped = marker_view(store, live)[0]["seq"]
        sources = store.context_source_seqs

        # test-contract: seam drop one view source from the active set so the live view is invalid
        monkeypatch.setattr(store, "context_source_seqs", lambda: sources() - {dropped})
        warm = _wire(await assembler.assemble())
        cold = _wire(await ContextAssembler(store, token_budget=BUDGET * 40, retained_tail=TAIL).assemble())

        assert warm == cold != valid
        # The invalid view hides nothing: its source rows show again, and nothing is evicted.
        assert len(_evict_markers(store)) == markers
        assert (valid.count("output 0\\n"), warm.count("output 0\\n")) == (0, 800)
    finally:
        store.close()


def test_projection_cache_hands_out_private_copies_of_tail_rows() -> None:
    entry = ConversationEntry(1, "row", None, "main", "message", {"message": _message("tail", note="kept")})
    cache = ProjectionCache()

    first, second = cache.provider_message(entry), cache.provider_message(entry)
    first.content.append(TextContent("poison"))
    first.metadata["poison"] = True
    stored = cache.stored_message(entry)
    stored.metadata["poison"] = True

    assert first is not second and first.content is not second.content
    assert second.to_dict() == cache.provider_message(entry).to_dict() == Message.from_dict(entry.data["message"]).to_dict()
    assert "poison" not in cache.stored_message(entry).metadata
