"""agent_status <handle> and agent_output open only the stores on the path to the
handle, and report_status comes from the live store, not a reopened transcript."""

from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.test_agent_status_finished_skip import _DAMAGED_ROW, _spawn
from zeta.core.store import ConversationStore
from zeta.protocol.types import ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog

# root -> root:1 -> {root:1:1 -> root:1:1:1, root:1:2 (corrupt transcript)};
# root -> root:2 (finished, completed twice) -> root:2:1; root -> root:3 (finished).
_PLAN = (
    ("root", "root:1", False), ("root:1", "root:1:1", False), ("root:1:1", "root:1:1:1", False),
    ("root:1", "root:1:2", False), ("root", "root:2", True), ("root:2", "root:2:1", False),
    ("root", "root:3", True),
)


def _completion(store: ConversationStore, handle: str, report: dict | None) -> None:
    data = store._agent_notification_data(
        handle,
        child_session_path=str(store.session_dir / "agents" / handle.rsplit(":", 1)[1]),
        description=handle,
        status="completed",
        text="done",
        report=report,
    )
    with store._append_lock():
        store._append_row_unlocked("notification", data)


def _build_tree(tmp_path: Path) -> ConversationStore:
    root = ConversationStore(tmp_path, session_id="root")
    stores = {"root": root}
    try:
        for index, (parent, handle, finished) in enumerate(_PLAN, start=1):
            stores[handle] = _spawn(stores[parent], handle, finished=finished, index=index)
    finally:
        for handle, store in stores.items():
            if handle != "root":
                store.close()
    with (root.session_dir / "agents" / "1" / "agents" / "2" / "conversation.jsonl").open("ab") as handle:
        handle.write(_DAMAGED_ROW)
    # A resumed child completes twice: the last report_status wins. A later
    # completion without a report keeps the earlier report_status.
    _completion(root, "root:2", {"status": "blocked", "summary": "first run"})
    _completion(root, "root:2", {"status": "done", "summary": "second run"})
    _completion(root, "root:3", {"status": "failed", "summary": "only report"})
    _completion(root, "root:3", None)
    return root


async def _calls(
    root: ConversationStore, monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, dict]]
) -> list[tuple[dict, list[Path]]]:
    """Run each tool call; return its result and the stores it opened read-only."""
    from zeta.tools.agent import subtree

    opened: list[Path] = []
    original_open = subtree._open_snapshot

    def tracked_open(path: Path, **kwargs) -> ConversationStore:
        opened.append(path.absolute())
        return original_open(path, **kwargs)

    # test-contract: seam count the stores one call opens
    monkeypatch.setattr(subtree, "_open_snapshot", tracked_open)
    loop = AgentLoop(FakeBackend([]), root, max_turns=1, skill_catalog=SkillCatalog.empty())
    results = []
    try:
        for name, arguments in calls:
            opened.clear()
            result = await loop.tool_registry.execute(ToolCall("path-call", name, arguments))
            results.append((result, list(opened)))
    finally:
        await loop.close()
    return results


@pytest.mark.asyncio
async def test_handle_form_opens_only_the_path_to_the_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_tree(tmp_path)
    try:
        agents = (root.session_dir / "agents").absolute()
        (status_1, opened_1), (status_11, opened_11), (output_1, opened_out) = await _calls(
            root, monkeypatch, [
                ("agent_status", {"handle": "root:1"}),
                ("agent_status", {"handle": "root:1:1"}),
                ("agent_output", {"handle": "root:1"}),
            ],
        )
        # No descendant of the handle and no caller transcript is opened.
        assert opened_1 == [agents / "1"]
        assert opened_11 == [agents / "1", agents / "1" / "agents" / "1"]
        assert opened_out == [agents / "1"]
        assert output_1["isError"] is False
        # The corrupt root:1:2 below the handle never showed in the handle row.
        assert status_1["isError"] is False
        (row,) = status_1["structuredContent"]["children"]
        assert row["handle"] == "root:1"
        assert "unreadable" not in str(row.get("reason", ""))
        assert status_11["structuredContent"]["children"][0]["handle"] == "root:1:1"
    finally:
        root.close()


@pytest.mark.asyncio
async def test_report_status_is_the_last_reported_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_tree(tmp_path)
    try:
        results = await _calls(
            root, monkeypatch, [
                ("agent_status", {"handle": "root:2"}),
                ("agent_status", {"handle": "root:3"}),
                ("agent_status", {"handle": "root:1"}),
                ("agent_status", {}),
            ],
        )
        (twice, _), (unreported_last, _), (none, _), (listed, opened_list) = results
        assert twice["structuredContent"]["children"][0]["report_status"] == "done"
        assert unreported_last["structuredContent"]["children"][0]["report_status"] == "failed"
        assert "report_status" not in none["structuredContent"]["children"][0]
        assert root.session_dir.absolute() not in opened_list
        # The live index matches a fresh read of the same log.
        with ConversationStore(root.session_dir.parent, session_id="root", _read_only=True) as fresh:
            assert dict(fresh.agent_report_statuses()) == dict(root.agent_report_statuses())
        assert dict(root.agent_report_statuses()) == {"root:2": "done", "root:3": "failed"}
        assert listed["isError"] is False
    finally:
        root.close()
