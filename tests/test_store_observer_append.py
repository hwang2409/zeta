"""An observer snapshot validates only rows appended to the prefix it validated.

After any change to the watched file (appends, rejected rows, torn tails, edits
in place, truncation, replacement by rename), a refreshed observer must hold the
same snapshot, or raise the same error, as a fresh observer of that file.
"""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import pytest

from zeta.core.checkpoints import ConversationIntegrityError
from zeta.core.store import ConversationStore
from zeta.core.store import _log as store_log
from zeta.core.store._log import _FullLoadValidator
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

SESSION = "observed"


def _text(rng: random.Random) -> str:
    # Rows of about 1-3 KiB push the file past the 64 KiB tail fingerprint.
    return "x" * rng.randrange(1000, 3000)


def _observer(root: Path) -> ConversationStore:
    return ConversationStore(
        root, session_id=SESSION, _read_only=True, _observer_snapshot=True
    )


def _snapshot(store: ConversationStore) -> tuple[object, ...]:
    rows = store._resident_rows
    return (
        [
            (ref.seq, ref.id, ref.parent_id, ref.type, ref.offset, ref.length)
            for ref in rows.rows
        ],
        [store.entry(ref).to_dict() for ref in rows.rows],
        [ref.id for ref in store.branch_refs()],
        {
            name: getattr(store, name)
            for name in _FullLoadValidator._STATE_ATTRIBUTES
        },
        store._log_offset,
        store._log_prefix_fingerprint,
    )


def _error(exc: ConversationIntegrityError) -> tuple[object, ...]:
    return (
        type(exc).__name__,
        str(exc),
        getattr(exc, "kind", None),
        getattr(exc, "reason_code", None),
        getattr(exc, "row_number", None),
        getattr(exc, "byte_offset", None),
    )


def _fresh(root: Path) -> tuple[str, tuple[object, ...]]:
    try:
        store = _observer(root)
    except ConversationIntegrityError as exc:
        return "error", _error(exc)
    try:
        return "ok", _snapshot(store)
    finally:
        store.close()


def _refreshed(store: ConversationStore) -> tuple[str, tuple[object, ...]]:
    try:
        store.refresh()
    except ConversationIntegrityError as exc:
        return "error", _error(exc)
    return "ok", _snapshot(store)


def _grow(writer: ConversationStore, rng: random.Random, pending: list[str]) -> None:
    """Append 1-3 valid rows: messages, approval requests and answers, forks."""
    for _ in range(rng.randrange(1, 4)):
        choice = rng.random()
        if choice < 0.15:
            call = ToolCall(f"call-{rng.getrandbits(32)}", "bash", {"cmd": "pwd"})
            writer.append_message_with_approval_requests(
                Message(MessageRole.ASSISTANT, [ToolUseContent(call)]),
                [(call.id, call)],
            )
            pending.append(call.id)
        elif choice < 0.25 and pending:
            call_id = pending.pop()
            writer.resolve_approval(call_id, rng.choice(["allow", "deny"]))
            writer.append_message(
                Message(
                    MessageRole.TOOL_RESULT,
                    [TextContent("ok")],
                    tool_result=ToolResult(call_id, "ok"),
                )
            )
        elif choice < 0.3 and not pending:
            checkpoint = writer.append_checkpoint(f"cp-{rng.getrandbits(16)}")
            writer.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(_text(rng))])
            )
            writer.append_fork(str(checkpoint.seq))
        elif choice < 0.65:
            writer.append_message(
                with_message_origin(
                    Message(MessageRole.USER, [TextContent(_text(rng))]),
                    MessageOrigin.USER,
                )
            )
        else:
            writer.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(_text(rng))])
            )


def _rejected_row(source: bytes, rng: random.Random) -> bytes:
    last = source.rstrip(b"\n").rsplit(b"\n", 1)[-1] + b"\n"
    return rng.choice(
        [
            last,  # duplicate id and sequence
            b'{"seq": 999, "id": "bad-seq", "type": "message"}\n',
            b"not json\n",
            b"[1]\n",
            last.replace(b'"type":"message"', b'"type":"no_such_type"'),
        ]
    )


def _replace(path: Path, data: bytes) -> None:
    temp = path.with_name("conversation.jsonl.new")
    temp.write_bytes(data)
    os.replace(temp, path)


def _run(tmp_path: Path, seed: int, steps: int) -> list[str]:
    rng = random.Random(seed)
    source_root, observed_root = tmp_path / "source", tmp_path / "observed"
    writer = ConversationStore(source_root, session_id=SESSION)
    observer: ConversationStore | None = None
    pending: list[str] = []
    ops: list[str] = []
    try:
        for _ in range(30):
            writer.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(_text(rng))])
            )
        shutil.copytree(source_root, observed_root)
        path = observed_root / SESSION / "conversation.jsonl"
        cursor = len(path.read_bytes())
        observer = _observer(observed_root)
        for step in range(steps):
            op = rng.choices(
                [
                    "grow", "burst", "rejected", "torn", "edit", "truncate",
                    "replace", "restore",
                ],
                weights=[10, 1, 2, 2, 1, 1, 1, 3],
            )[0]
            ops.append(op)
            current = path.read_bytes()
            if op in {"grow", "burst"}:
                # A burst appends more than a quarter of the file at once.
                for _ in range(1 if op == "grow" else 20):
                    _grow(writer, rng, pending)
                source = writer.path.read_bytes()
                with path.open("ab") as handle:
                    handle.write(source[cursor:])
                cursor = len(source)
            elif op == "rejected":
                with path.open("ab") as handle:
                    handle.write(_rejected_row(current, rng))
            elif op == "torn":
                _grow(writer, rng, pending)
                source = writer.path.read_bytes()
                cut = rng.randrange(cursor + 1, len(source))
                with path.open("ab") as handle:
                    handle.write(source[cursor:cut])
                cursor = cut
            elif op == "edit":
                # Same length, same inode: flip one padding byte anywhere.
                where = [i for i in range(len(current)) if current[i : i + 1] == b"x"]
                if where:
                    fd = os.open(path, os.O_WRONLY)
                    try:
                        os.pwrite(fd, b"y", rng.choice(where))
                    finally:
                        os.close(fd)
            elif op == "truncate":
                os.truncate(path, rng.randrange(1, len(current)))
            elif op == "replace":
                _replace(path, current)
            else:
                source = writer.path.read_bytes()
                _replace(path, source)
                cursor = len(source)
            refreshed, fresh = _refreshed(observer), _fresh(observed_root)
            assert refreshed == fresh, (seed, step, " ".join(ops))
    finally:
        writer.close()
        if observer is not None:
            observer.close()
    return ops


def test_refreshed_observer_matches_a_fresh_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suffix_installs = [0]
    original = ConversationStore._install_observer_append

    def counted(self: ConversationStore, *args: object) -> bool:
        installed = original(self, *args)
        suffix_installs[0] += installed
        return installed

    # test-contract: complexity proves the suffix path ran, not only the full path
    monkeypatch.setattr(ConversationStore, "_install_observer_append", counted)
    ops: list[str] = []
    for seed in range(8):
        ops += _run(tmp_path / str(seed), seed, steps=30)

    assert set(ops) == {
        "grow", "burst", "rejected", "torn", "edit", "truncate", "replace", "restore"
    }
    assert suffix_installs[0] >= 30, suffix_installs[0]


def test_pure_append_validates_only_the_new_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = ConversationStore(tmp_path, session_id=SESSION)
    observer: ConversationStore | None = None
    try:
        for index in range(40):
            writer.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(f"row {index} " * 200)])
            )
        observer = _observer(tmp_path)
        decodes = [0]
        original = store_log.load_session_json

        def counted(data: bytes) -> object:
            decodes[0] += 1
            return original(data)

        # test-contract: complexity row decodes are the O(file) cost this pins
        monkeypatch.setattr(store_log, "load_session_json", counted)
        writer.append_message(Message(MessageRole.ASSISTANT, [TextContent("new 1")]))
        writer.append_message(Message(MessageRole.ASSISTANT, [TextContent("new 2")]))
        observer.refresh()

        assert decodes[0] == 2, f"a pure append decoded {decodes[0]} rows, not 2"
        assert _snapshot(observer) == _fresh(tmp_path)[1]
    finally:
        writer.close()
        if observer is not None:
            observer.close()
