"""An append keeps the resident payload set without rescanning every row.

After any mix of appends the incremental state must equal a full rebalance.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from zeta.core.checkpoints import ConversationEntry
from zeta.core.store import ConversationStore
from zeta.core.store._rows import ResidentRows
from zeta.protocol.types import Message, MessageRole, TextContent


def _assistant(text: str) -> Message:
    return Message(MessageRole.ASSISTANT, [TextContent(text)])


def _state(rows: ResidentRows) -> tuple[object, ...]:
    return (
        sorted(rows._pinned),
        sorted(rows.payloads),
        list(rows._payload_lru),
        rows._payload_lru_bytes,
        rows.resident_payload_bytes,
        [ref.seq for ref in rows.context_refs()],
        [ref.seq for ref in rows.branch_refs()],
    )


def _rebalanced(rows: ResidentRows) -> tuple[object, ...]:
    full = rows.clone()
    full._rebalance_resident()
    return _state(full)


class _History:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.seq = 0
        self.entries: list[ConversationEntry] = []
        self.markers: list[str] = []

    def entry(self) -> ConversationEntry:
        self.seq += 1
        rng, seq = self.rng, self.seq
        tail = self.entries[-1].id if self.entries else None
        # Mostly linear; sometimes fork from an older row.
        parent = (
            self.rng.choice(self.entries).id
            if self.entries and rng.random() < 0.05
            else tail
        )
        kind = rng.choices(
            ["message", "approval", "notification", "warning", "marker"],
            [50, 5, 25, 10, 10],
        )[0]
        data: dict[str, object]
        if kind == "marker":
            start = rng.randint(1, seq)
            replaces = (
                [rng.choice(self.markers)] if self.markers and rng.random() < 0.4 else []
            )
            data = {
                "source_seq_start": start,
                "source_seq_end": rng.randint(start, seq),
                "replaces": replaces,
                "kind": "evict",
            }
            entry_type = "compaction"
        elif kind == "notification":
            data = {"kind": "agent", "task_id": f"t{seq}"}
            entry_type = "notification"
        elif kind == "warning":
            data = {"kind": "note", "message": "w"}
            entry_type = "warning"
        else:
            data = {"message": _assistant(f"row {seq}" * rng.randint(1, 4)).to_dict()}
            if kind == "approval":
                data["approval_requests"] = [{"request_id": f"r{seq}"}]
            entry_type = "message"
        entry = ConversationEntry(seq, f"e{seq}", parent, "main", entry_type, data)
        if entry_type == "compaction":
            self.markers.append(entry.id)
        self.entries.append(entry)
        return entry


@pytest.mark.parametrize("cache_bytes", [0, 2_000])
@pytest.mark.parametrize("seed", range(6))
def test_appends_keep_the_resident_set_of_a_full_rebalance(
    seed: int, cache_bytes: int
) -> None:
    rng = random.Random(seed)
    history = _History(rng)
    rows = ResidentRows()
    rows.payload_cache_bytes = cache_bytes
    offset = 0
    for step in range(400):
        if rng.random() < 0.2:
            batch = [history.entry() for _ in range(rng.randint(2, 20))]
            rows.extend(batch, start_offset=offset)
            offset += sum(ref.length for ref in rows.rows[-len(batch) :])
        else:
            entry = history.entry()
            rows.append(entry, offset=offset)
            offset += rows.rows[-1].length
        if step % 7 == 0:
            rows.bind_source(0, (1, 2, 3), step)
        assert _state(rows) == _rebalanced(rows), f"seed {seed} step {step}"
    assert len(rows.rows) > 2 * ResidentRows._RECENT_WINDOW


def test_store_append_does_not_rescan_resident_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = [0]
    original = ResidentRows._required_payloads

    def counted(rows: ResidentRows) -> set[int]:
        calls[0] += 1
        return original(rows)

    with ConversationStore(tmp_path, session_id="rescan") as store:
        store.append_many(
            [
                ("message", {"message": _assistant(f"row {i}").to_dict()})
                for i in range(200)
            ]
        )
        # test-contract: complexity a full required-payload scan is the O(rows) cost this pins
        monkeypatch.setattr(ResidentRows, "_required_payloads", counted)
        for i in range(5):
            store.append_message(_assistant(f"one {i}"))
        store.append_many(
            [("message", {"message": _assistant("batch").to_dict()})] * 3
        )
        assert calls[0] == 0, "a linear append must not rescan every resident row"
        after = _state(store._resident_rows)
    with ConversationStore(tmp_path, session_id="rescan", _must_exist=True) as reopened:
        # a full load rebalances; the appended state must match it
        assert _state(reopened._resident_rows) == after
