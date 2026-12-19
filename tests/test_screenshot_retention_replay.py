"""Replay measurement node: run only inside replay_session.py's copied home."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import zeta
import zeta.core.context as context_module
from zeta.context_accounting import message_token_count
from zeta.context_eviction import EVICTION_KIND, valid_eviction_view
from zeta.core.context import ContextAssembler
from zeta.core.context_parts.screenshot_retention import (
    SCREENSHOT_STUB_PREFIX,
    screenshot_stub_text,
)
from zeta.core.context_parts.types import _ContextItem
from zeta.core.session import SessionManager
from zeta.protocol.types import (
    ImageContent,
    Message,
    MessageRole,
    RedactedThinkingContent,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolImageBlock,
    ToolResult,
    ToolUseContent,
    flatten_tool_content,
)
from zeta.providers.anthropic_payload import build_messages_payload


class _NoCompletionBackend:
    """Backend stub that raises on any completion and exposes preserved_thinking."""

    def __init__(self, *, preserved_thinking: bool) -> None:
        self._preserved_thinking = preserved_thinking
        self.calls = 0

    @property
    def preserved_thinking(self) -> bool:
        return self._preserved_thinking

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        raise AssertionError("replay must not call a completion backend")


@dataclass(frozen=True, slots=True)
class _RoundSnapshot:
    label: str
    total_tokens: int
    floor_tokens: int
    stored_view_comp_images: int | None
    view_comp_images: int
    raw_comp_images: int
    req_comp_images: int
    req_total_images: int


def _small_png_base64(seed: int) -> str:
    img = Image.new("RGB", (8, 8), color=(seed % 256, (seed * 29) % 256, (seed * 61) % 256))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _image_block(seed: int) -> ToolImageBlock:
    return {
        "type": "image",
        "data": _small_png_base64(seed),
        "mimeType": "image/png",
    }


def _computer_images_in_message(message: Message, call_ids: set[str]) -> list[str]:
    result = message.tool_result
    if result is None or result.tool_call_id not in call_ids or result.content_blocks is None:
        return []
    return [block["data"] for block in result.content_blocks if block["type"] == "image"]


def _all_images_in_message(message: Message) -> list[str]:
    images = [
        block.data for block in message.content if isinstance(block, ImageContent)
    ]
    result = message.tool_result
    if result is not None and result.content_blocks is not None:
        images.extend(
            block["data"]
            for block in result.content_blocks
            if block["type"] == "image"
        )
    return images


def _strip_cache_control(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_cache_control(v)
            for k, v in value.items()
            if k != "cache_control"
        }
    if isinstance(value, list):
        return [_strip_cache_control(item) for item in value]
    return value


def _thinking_prefix_hashes(messages: Sequence[Message]) -> dict[str, str]:
    payload = build_messages_payload(
        messages,
        [],
        model="claude-opus-5-5",
        max_tokens=16_384,
        thinking_budget=8_192,
    )
    hashes: dict[str, str] = {}
    wire_messages = payload["messages"]
    for idx, msg in enumerate(wire_messages):
        if msg["role"] != "assistant" or not isinstance(msg["content"], list):
            continue
        keys: list[str] = []
        for block in msg["content"]:
            if block.get("type") == "thinking":
                keys.append(f"sig:{block['signature']}")
            elif block.get("type") == "redacted_thinking":
                keys.append(f"redacted:{block['data']}")
        if not keys:
            continue
        prefix = _strip_cache_control(wire_messages[:idx])
        digest = hashlib.sha256(
            json.dumps(prefix, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        for key in keys:
            hashes[key] = digest
    return hashes


def _measure_floor_tokens(
    assembler: ContextAssembler, items: Sequence[_ContextItem]
) -> int:
    system = assembler._system_prompt_message()
    system_messages = [] if system is None else [system]
    boundary = assembler._tail_boundary(items)
    latest_user = assembler._latest_user_index(items)
    committed = assembler._committed_messages(
        items, boundary, system_messages, latest_user
    )
    return assembler._count(committed)


def _original_image_signatures(store: Any) -> tuple[int, dict[int, tuple[str, ...]]]:
    """Snapshot image hashes of the session's original rows before synthetic rounds."""
    max_seq = 0
    signatures: dict[int, tuple[str, ...]] = {}
    for ref in store.branch_refs():
        entry = store.entry(ref)
        max_seq = max(max_seq, entry.seq)
        if entry.type != "message":
            continue
        msg = Message.from_dict(entry.data["message"])
        imgs = _all_images_in_message(msg)
        if imgs:
            signatures[entry.seq] = tuple(
                hashlib.sha256(data.encode("ascii")).hexdigest() for data in imgs
            )
    return max_seq, signatures


async def _run_pass(
    store: Any,
    *,
    label: str,
    preserved_thinking: bool,
    projection_on: bool,
    original_max_seq: int,
    original_images: dict[int, tuple[str, ...]],
) -> tuple[dict[str, _RoundSnapshot], list[_RoundSnapshot]]:
    backend = _NoCompletionBackend(preserved_thinking=preserved_thinking)
    assembler = ContextAssembler(store, token_budget=140_000, backend=backend)

    synthetic_call_ids: set[str] = set()
    synthetic_assistant_seqs: set[int] = set()
    seen_synthetic_images: list[str] = []
    stubbed_synthetic_images: set[str] = set()
    dropped_thinking_seqs: set[int] = set()
    window_prefix_hashes: dict[str, str] = {}
    key_snapshots: dict[str, _RoundSnapshot] = {}
    all_snapshots: list[_RoundSnapshot] = []

    def current_items() -> list[_ContextItem]:
        refs = store.context_refs()
        branch = [store.entry(ref) for ref in refs]
        return assembler._visible_items(
            branch,
            active_source_seqs=store.context_source_seqs(),
            pinned_source_seqs={
                row.id: store.pinned_source_seq(row)
                for row in branch
                if row.type == "compaction"
            },
        )

    def inspect_step(
        step_label: str,
        context_messages: Sequence[Message],
        context_tokens: int,
        *,
        eviction_round: int | None = None,
    ) -> _RoundSnapshot:
        items = current_items()
        floor_tokens = _measure_floor_tokens(assembler, items)

        view_comp_images = sum(
            len(_computer_images_in_message(item.message, synthetic_call_ids))
            for item in items
            if item.entry is not None and item.entry.type == "compaction"
        )
        raw_comp_images = sum(
            len(_computer_images_in_message(item.message, synthetic_call_ids))
            for item in items
            if item.entry is not None and item.entry.type == "message"
        )
        req_comp_img_list = [
            data
            for msg in context_messages
            for data in _computer_images_in_message(msg, synthetic_call_ids)
        ]
        req_total_images = sum(
            len(_all_images_in_message(msg)) for msg in context_messages
        )

        stored_view_comp_images: int | None = None
        if eviction_round is not None:
            marker = store.latest_compaction_marker()
            assert marker is not None and marker.data.get("kind") == EVICTION_KIND
            assert valid_eviction_view(marker, store.context_source_seqs())
            stored_view_comp_images = sum(
                len(
                    _computer_images_in_message(
                        Message.from_dict(rec["message"]), synthetic_call_ids
                    )
                )
                for rec in marker.data["view"]
            )

        if projection_on:
            # Exactly 1 computer image in every request after round 1.
            assert len(req_comp_img_list) == 1, (
                f"{label} {step_label}: expected 1 computer image, got {len(req_comp_img_list)}"
            )
            # No stubbed computer image ever comes back.
            live = req_comp_img_list[0]
            assert live not in stubbed_synthetic_images, (
                f"{label} {step_label}: stubbed image resurrected"
            )
            for prior in seen_synthetic_images:
                if prior != live:
                    stubbed_synthetic_images.add(prior)

            # Session's own image rows still present in the request stay unchanged.
            for item in items:
                if (
                    item.entry is not None
                    and item.entry.type == "message"
                    and item.entry.seq <= original_max_seq
                    and item.entry.seq in original_images
                ):
                    actual = tuple(
                        hashlib.sha256(d.encode("ascii")).hexdigest()
                        for d in _all_images_in_message(item.message)
                    )
                    assert actual == original_images[item.entry.seq], (
                        f"{label} {step_label}: original image row seq={item.entry.seq} changed"
                    )

            if preserved_thinking:
                if eviction_round is not None:
                    window_prefix_hashes.clear()
                # Minor 2: once thinking is dropped from a synthetic assistant item,
                # it is never sent again for that source_seq.
                for item in items:
                    if (
                        item.entry is None
                        or item.message.role is not MessageRole.ASSISTANT
                    ):
                        continue
                    seq = item.source_seq
                    if seq not in synthetic_assistant_seqs:
                        continue
                    has_thinking = any(
                        isinstance(b, (ThinkingContent, RedactedThinkingContent))
                        for b in item.message.content
                    )
                    if has_thinking:
                        assert seq not in dropped_thinking_seqs, (
                            f"{label} {step_label}: thinking resurrected for seq={seq}"
                        )
                    else:
                        dropped_thinking_seqs.add(seq)
                # Minor 2: within windows without eviction, every sent thinking block's
                # wire prefix hash stays unchanged across consecutive assemblies.
                for key, digest in _thinking_prefix_hashes(context_messages).items():
                    previous = window_prefix_hashes.get(key)
                    if previous is None:
                        window_prefix_hashes[key] = digest
                    else:
                        assert previous == digest, (
                            f"{label} {step_label}: thinking prefix changed for {key}"
                        )

        snap = _RoundSnapshot(
            label=step_label,
            total_tokens=context_tokens,
            floor_tokens=floor_tokens,
            stored_view_comp_images=stored_view_comp_images,
            view_comp_images=view_comp_images,
            raw_comp_images=raw_comp_images,
            req_comp_images=len(req_comp_img_list),
            req_total_images=req_total_images,
        )
        all_snapshots.append(snap)
        return snap

    for round_num in range(1, 63):
        call_id = f"replay-{label}-comp-{round_num}"
        synthetic_call_ids.add(call_id)
        asst_entry = store.append_message(
            Message(
                MessageRole.ASSISTANT,
                [
                    ThinkingContent(
                        f"replay thought {round_num}",
                        signature=f"replay-sig-{label}-{round_num}",
                    ),
                    ToolUseContent(
                        ToolCall(call_id, "computer", {"action": "screenshot"})
                    ),
                ],
            )
        )
        synthetic_assistant_seqs.add(asst_entry.seq)
        img_block = _image_block(round_num)
        seen_synthetic_images.append(img_block["data"])
        flat = flatten_tool_content([img_block])
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent(flat)],
                tool_result=ToolResult(call_id, flat, content_blocks=[img_block]),
            )
        )

        ctx = await assembler.assemble_context(backend=backend)
        assert backend.calls == 0
        snap = inspect_step(f"r{round_num}", ctx.messages, ctx.token_count)
        if round_num in (21, 41, 61, 62):
            key_snapshots[f"r{round_num}"] = snap
        if projection_on and round_num >= 21:
            assert snap.view_comp_images == 0, (
                f"{label} r{round_num}: expected 0 view computer images, got {snap.view_comp_images}"
            )
            assert snap.raw_comp_images == 1, (
                f"{label} r{round_num}: expected 1 raw computer image, got {snap.raw_comp_images}"
            )

        if round_num in (20, 40, 60):
            evicted = await assembler.assemble_context(
                backend=backend, force=True, bypass_eviction_hysteresis=True
            )
            assert backend.calls == 0
            ev_snap = inspect_step(
                f"ev{round_num}",
                evicted.messages,
                evicted.token_count,
                eviction_round=round_num,
            )
            key_snapshots[f"ev{round_num}"] = ev_snap
            if projection_on:
                # Minor 3: stored view holds 1 live image; eviction assembly itself
                # holds 1 view image (still newest until the next round).
                assert ev_snap.stored_view_comp_images == 1
                assert ev_snap.view_comp_images == 1
                assert ev_snap.raw_comp_images == 0
                assert ev_snap.req_comp_images == 1

    return key_snapshots, all_snapshots


@pytest.mark.asyncio
async def test_repeated_eviction_with_screenshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = os.environ.get("SCREENSHOT_REPLAY_SESSION_ID")
    if not session_id:
        pytest.skip("requires SCREENSHOT_REPLAY_SESSION_ID under replay_session.py")
    run_id = os.environ.get("SCREENSHOT_REPLAY_RUN_ID") or os.environ.get(
        "ZETA_REPLAY_RUN_ID"
    )
    assert run_id, "refusing to run replay without ZETA_REPLAY_RUN_ID"
    home_raw = os.environ.get("SCREENSHOT_REPLAY_HOME") or os.environ.get("ZETA_HOME")
    assert home_raw, "refusing to run replay without replay home"
    home = Path(home_raw)
    assert home.parent.name.startswith("zeta-replay-"), (
        "refusing to open a non-replay ZETA_HOME"
    )
    attestation = json.loads((home / ".replay-home-v1.json").read_text(encoding="utf-8"))
    assert attestation.get("run_id") == run_id, "replay attestation run_id mismatch"
    assert session_id in attestation.get("allowed_session_ids", ()), (
        "session_id not authorized by replay attestation"
    )
    files = [item for item in home.rglob("*") if item.is_file()]
    assert all(item.stat().st_nlink == 1 for item in files)

    head = (
        await asyncio.to_thread(
            subprocess.check_output, ["git", "rev-parse", "HEAD"], text=True
        )
    ).strip()
    print(
        f"head={head} import={zeta.__file__} session={session_id} single_link_files={len(files)}"
    )

    manager = await asyncio.to_thread(SessionManager, home)
    opened = await asyncio.to_thread(manager.open, session_id)

    # Size of one synthetic stubbed round (for bounded cycle-to-cycle floor growth check).
    sample_stub = screenshot_stub_text(_image_block(1))
    assert sample_stub.startswith(SCREENSHOT_STUB_PREFIX)
    one_stub_round_tokens = message_token_count(
        Message(
            MessageRole.ASSISTANT,
            [ToolUseContent(ToolCall("sample-1", "computer", {"action": "screenshot"}))],
        )
    ) + message_token_count(
        Message(
            MessageRole.TOOL_RESULT,
            [TextContent(sample_stub)],
            tool_result=ToolResult(
                "sample-1",
                sample_stub,
                content_blocks=[
                    {
                        "type": "text",
                        "text": sample_stub,
                        "truncated": False,
                        "full_size": len(sample_stub.encode("utf-8")),
                    }
                ],
            ),
        )
    )

    with opened.store as store:
        store.bind_owner_thread()
        original_max_seq, original_images = _original_image_signatures(store)
        store.append_checkpoint("screenshot-replay-base")

        # Pass 1: projection OFF (Minor 3: monkeypatch zeta.core.context.project_screenshots).
        with monkeypatch.context() as off_patch:
            off_patch.setattr(
                context_module,
                "project_screenshots",
                lambda items, *, preserved_thinking=False, memo=None: list(items),
            )
            off_keys, _ = await _run_pass(
                store,
                label="off",
                preserved_thinking=False,
                projection_on=False,
                original_max_seq=original_max_seq,
                original_images=original_images,
            )

        # Pass 2a: projection ON, non-preserved backend, forked from original head.
        store.append_fork("screenshot-replay-base")
        on_std_keys, _ = await _run_pass(
            store,
            label="on_std",
            preserved_thinking=False,
            projection_on=True,
            original_max_seq=original_max_seq,
            original_images=original_images,
        )

        # Pass 2b: projection ON, preserved backend, forked from original head.
        store.append_fork("screenshot-replay-base")
        on_pres_keys, _ = await _run_pass(
            store,
            label="on_pres",
            preserved_thinking=True,
            projection_on=True,
            original_max_seq=original_max_seq,
            original_images=original_images,
        )

    for pass_name, keys in (
        ("off", off_keys),
        ("on_std", on_std_keys),
        ("on_pres", on_pres_keys),
    ):
        for step in ("ev20", "r21", "ev40", "r41", "ev60", "r61", "r62"):
            s = keys[step]
            print(
                f"pass={pass_name} step={step} total={s.total_tokens} floor={s.floor_tokens} "
                f"stored_view_comp_imgs={s.stored_view_comp_images} "
                f"view_comp_imgs={s.view_comp_images} raw_comp_imgs={s.raw_comp_images} "
                f"req_comp_imgs={s.req_comp_images} req_total_imgs={s.req_total_images}"
            )

    off_d1 = off_keys["ev40"].floor_tokens - off_keys["ev20"].floor_tokens
    off_d2 = off_keys["ev60"].floor_tokens - off_keys["ev40"].floor_tokens
    for pass_name, keys in (("on_std", on_std_keys), ("on_pres", on_pres_keys)):
        d1 = keys["ev40"].floor_tokens - keys["ev20"].floor_tokens
        d2 = keys["ev60"].floor_tokens - keys["ev40"].floor_tokens
        print(
            f"summary pass={pass_name} floor_delta_20_40={d1} (off={off_d1}) "
            f"floor_delta_40_60={d2} (off={off_d2}) stub_round_tokens={one_stub_round_tokens}"
        )
        assert d1 <= off_d1, f"{pass_name}: cycle 1 floor growth {d1} > off {off_d1}"
        assert d2 <= off_d2, f"{pass_name}: cycle 2 floor growth {d2} > off {off_d2}"
        assert d1 <= one_stub_round_tokens, (
            f"{pass_name}: cycle 1 floor growth {d1} > stub round {one_stub_round_tokens}"
        )
        assert d2 <= one_stub_round_tokens, (
            f"{pass_name}: cycle 2 floor growth {d2} > stub round {one_stub_round_tokens}"
        )
