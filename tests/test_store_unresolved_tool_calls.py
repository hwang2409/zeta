"""unresolved_tool_call_ids answers from the resident fold, equal to a branch decode."""

import random
from pathlib import Path

import pytest

from zeta.core.checkpoints import ConversationIntegrityError
from zeta.core.store import ConversationStore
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


def _user(text: str) -> Message:
    return with_message_origin(Message(MessageRole.USER, [TextContent(text)]), MessageOrigin.USER)


def _calls(*ids: str) -> Message:
    return Message(MessageRole.ASSISTANT, [ToolUseContent(ToolCall(i, "bash", {"command": i})) for i in ids])


def _result(call_id: str) -> Message:
    return Message(MessageRole.TOOL_RESULT, [TextContent("ok")], tool_result=ToolResult(call_id, "ok"))


def _decoded(store: ConversationStore) -> list[str]:
    """The branch decode the fold answer replaces: every message row, read from disk."""
    messages = [
        Message.from_dict(store.entry(ref).data["message"])
        for ref in store.branch_refs() if ref.type == "message"
    ]
    results = {m.tool_result.tool_call_id for m in messages if m.tool_result is not None}
    return list(dict.fromkeys(
        item.tool_call.id
        for m in messages for item in m.content
        if isinstance(item, ToolUseContent) and item.tool_call.id not in results
    ))


def _random_step(store: ConversationStore, rng: random.Random, calls: list[str], n: int) -> None:
    roll = rng.random()
    if roll < 0.3:
        fresh = [f"c{n}-{k}" for k in range(rng.randint(1, 3))]
        if rng.random() < 0.3:
            # code-tool nested calls ride in the same call row as their parent
            fresh += [f"{fresh[0]}:code:{k}" for k in range(rng.randint(1, 2))]
        if calls and rng.random() < 0.15:
            fresh.append(rng.choice(calls))  # a repeated call id
        calls.extend(fresh)
        store.append_message(_calls(*fresh))
    elif roll < 0.55 and calls:
        store.append_message(_result(rng.choice(calls)))
    elif roll < 0.62:
        store.append_message(_user(f"u{n}"))
    elif roll < 0.7:
        tip = store.branch_refs()[-1].seq
        start = rng.randint(1, tip)
        store.append_compaction_marker(f"s{n}", start, rng.randint(start, tip))
    elif roll < 0.78:
        store.append_checkpoint(f"cp{n}")
    elif roll < 0.86:
        checkpoints = [ref.seq for ref in store.branch_refs() if ref.type == "checkpoint"]
        if checkpoints:
            store.append_fork(str(rng.choice(checkpoints)))  # rewind
    elif roll < 0.92:
        users = [ref.id for ref in store.branch_refs() if getattr(ref.facts, "is_user_forkpoint", False)]
        if users:
            store.append_message_fork(rng.choice(users))
    else:
        others = [branch.head.id for branch in store.list_branches() if not branch.is_current]
        if others:
            store.switch_to_branch(rng.choice(others))


@pytest.mark.parametrize("seed", range(12))
def test_fold_answer_equals_branch_decode_over_generated_branches(tmp_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    store = ConversationStore(tmp_path, session_id=f"gen-{seed}")
    calls: list[str] = []
    fast = 0
    try:
        store.append_message(_user("go"))
        for n in range(120):
            try:
                _random_step(store, rng, calls, n)
            except (ConversationIntegrityError, ValueError):
                pass  # a step the store refuses changes nothing
            assert store.unresolved_tool_call_ids() == _decoded(store), f"seed {seed} step {n}"
            fast += store.delivery_fold.covers_branch(store.branch_refs()[-1].id)
        session_id = store.session_id
    finally:
        store.close()
    assert fast >= 100, "the fold must answer on (almost) every step, or the parity proves nothing"
    reopened = ConversationStore(tmp_path, session_id=session_id)
    try:
        assert reopened.delivery_fold.covers_branch(reopened.branch_refs()[-1].id)
        assert reopened.unresolved_tool_call_ids() == _decoded(reopened)
    finally:
        reopened.close()


def test_interrupted_parallel_calls_and_a_result_on_another_branch(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="cases")
    try:
        user = store.append_message(_user("go"))
        store.append_message(_calls("a", "b", "a:code:0", "c"))
        interrupted = store.append_message(_result("b"))
        assert store.unresolved_tool_call_ids() == ["a", "a:code:0", "c"] == _decoded(store)
        # the results for "a" and "c" land on a sibling branch only
        store.append_message_fork(user.id)
        store.append_message(_calls("a", "c"))
        store.append_message(_result("c"))
        store.append_message(_result("a"))
        assert store.unresolved_tool_call_ids() == [] == _decoded(store)
        store.switch_to_branch(interrupted.id)
        assert store.unresolved_tool_call_ids() == ["a", "a:code:0", "c"] == _decoded(store)
    finally:
        store.close()


def test_a_fold_not_built_along_the_branch_falls_back_to_the_decode(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, session_id="fallback")
    try:
        store.append_message(_user("go"))
        store.append_message(_calls("x", "y"))
        store.append_message(_result("y"))
        # A fold whose chain proof is broken (as after a warm open that
        # applied only some rows) must not answer: the decode does.
        broken = store.delivery_fold.staged()
        broken.open_tool_calls = {"stale": None}
        broken.chain_intact = False
        store._delivery_fold = broken
        assert not store.delivery_fold.covers_branch(store.branch_refs()[-1].id)
        assert store.unresolved_tool_call_ids() == ["x"]
    finally:
        store.close()


def test_resume_of_a_large_store_does_not_decode_every_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = ConversationStore(tmp_path, session_id="large")
    try:
        store.append_message(_user("go"))
        for i in range(300):
            store.append_message(_calls(f"c{i}"))
            store.append_message(_result(f"c{i}"))
        store.append_message(_calls("open-1", "open-2"))
        session_id = store.session_id
    finally:
        store.close()
    decodes = 0
    entry = ConversationStore.entry

    def counting_entry(self: ConversationStore, *args: object, **kwargs: object) -> object:
        nonlocal decodes
        decodes += 1
        return entry(self, *args, **kwargs)

    monkeypatch.setattr(ConversationStore, "entry", counting_entry)
    resumed = ConversationStore(tmp_path, session_id=session_id)
    try:
        opened = decodes
        assert resumed.unresolved_tool_call_ids() == ["open-1", "open-2"]
        assert decodes - opened == 0, f"resume decoded {decodes - opened} rows to find unresolved tool calls"
    finally:
        resumed.close()


def test_a_warm_open_that_skips_rows_never_answers_from_the_fold(tmp_path: Path) -> None:
    # A warm open folds only the last 1024 rows, so its fold chain does not
    # reach the root: the fold must not claim the branch, even after appends
    # make its last applied row the tip again.
    with ConversationStore(tmp_path, session_id="warm-skip") as store:
        store.append_many([
            ("message", {"message": Message(MessageRole.ASSISTANT, [TextContent(f"m{i}")]).to_dict()})
            for i in range(1100)
        ])
    with ConversationStore(tmp_path, session_id="warm-skip") as warm:
        assert not warm.delivery_fold.covers_branch(warm.branch_refs()[-1].id), "the warm route must skip rows"
        warm.append_message(_calls("x", "y"))
        warm.append_message(_result("y"))
        assert not warm.delivery_fold.covers_branch(warm.branch_refs()[-1].id)
        assert warm.unresolved_tool_call_ids() == ["x"] == _decoded(warm)
