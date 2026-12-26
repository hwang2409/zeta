import asyncio
import os
from pathlib import Path

import pytest

from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.approval._sessions_guard import SESSIONS_PROTECTED
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry

DENY, ALLOW = ApprovalDecision.DENY, ApprovalDecision.ALLOW


async def test_agent_tool_calls_cannot_mutate_the_live_session_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    home, work, replay = tmp_path / "home", tmp_path / "work", tmp_path / "replay-home"
    sessions = home / "sessions"
    for directory in (sessions / "s1", home / "scratch", home / "logs", work, replay / "sessions" / "s1"):
        directory.mkdir(parents=True)
    (sessions / "s1" / "conversation.jsonl").write_text("{}\n")
    (work / "link").symlink_to(sessions)
    s, scratch = sessions, home / "scratch"
    log = f"{s}/s1/conversation.jsonl"
    rows = [
        ("bash", {"command": f"cp -al {s}/s1 {scratch}/home-tree/sessions/"}, DENY),  # f09bbf90
        ("bash", {"command": f"cp -l {log} {scratch}/x"}, DENY),
        ("bash", {"command": f"ln {log} {scratch}/x"}, DENY),
        ("bash", {"command": f"rsync -a --link-dest={s}/s1 {scratch}/a {scratch}/b"}, DENY),
        ("bash", {"command": f"rm -rf {s}/s1"}, DENY),
        ("bash", {"command": f"mv {s}/s1 {scratch}/s1"}, DENY),
        ("bash", {"command": f"cp {scratch}/x {s}/s1/x"}, DENY),
        ("bash", {"command": f"rm -rf {home}"}, DENY),
        ("bash", {"command": "rm -rf ~/home"}, DENY),
        ("bash", {"command": f"rm -rf {home}/sess*"}, DENY),
        ("bash", {"command": f"echo x > {s}/s1/meta.json"}, DENY),
        ("bash", {"command": 'rm -rf "$ZETA_HOME/sessions/s1" 2>/dev/null'}, DENY),
        ("bash", {"command": f"cd {s} && rm -rf s1"}, DENY),
        ("bash", {"command": "rm -rf s1", "cwd": str(s)}, DENY),
        ("bash", {"command": "rm -rf link/s1"}, DENY),
        ("bash", {"command": f"bash -c 'rm -rf {s}/s1'"}, DENY),
        ("bash", {"command": f"find {s} -name '*.tmp' -delete"}, DENY),
        ("bash", {"command": f"find -L {s} -delete"}, DENY),
        ("bash", {"command": f"cd {s} && find -delete"}, DENY),
        ("bash", {"command": f"cp -rt {s} {scratch}/evil"}, DENY),
        ("bash", {"command": f"cp -t{s} {scratch}/evil"}, DENY),
        ("bash", {"command": "cd && rm -rf home/sessions"}, DENY),
        ("bash", {"command": f"cd -- {home} && rm -rf sessions"}, DENY),
        ("bash", {"command": f"cd -P {home} && rm -rf sessions"}, DENY),
        ("write", {"path": f"{s}/s1/meta.json", "content": "{}"}, DENY),
        ("edit", {"path": "link/s1/conversation.jsonl", "old_string": "{}", "new_string": ""}, DENY),
        ("bash", {"command": f"cat {log}"}, ALLOW),
        ("bash", {"command": f"cat > {scratch}/doc.md <<'X'\n- `cp -al <root>/<session> <scratch>`\nX"}, ALLOW),
        ("bash", {"command": f"tail -n 5 {log} 2>/dev/null"}, ALLOW),
        ("bash", {"command": f"rg rm {s}"}, ALLOW),
        ("bash", {"command": f"cp -R {s}/s1 {scratch}/copy"}, ALLOW),
        ("bash", {"command": f"cp -c {log} {scratch}/x"}, ALLOW),
        ("bash", {"command": "uv run python scripts/bench/replay_session.py --session s1 -- true"}, ALLOW),
        ("bash", {"command": f"zeta session delete {s}/s1"}, ALLOW),
        ("bash", {"command": f"rm -rf {replay}"}, ALLOW),
        ("bash", {"command": f"rm -rf {scratch}/x {home}/logs"}, ALLOW),
        ("bash", {"command": f"rm -rf {work}/build"}, ALLOW),
        ("read", {"path": log}, ALLOW),
    ]
    registry = ToolRegistry(work, skill_catalog=SkillCatalog.empty())
    guarded = ApprovalPolicy(default=ALLOW, sessions_dir=sessions)
    unguarded = ApprovalPolicy(default=ALLOW)
    try:
        for tool, arguments, expected in rows:
            capability = registry.resolve_call(tool, arguments)
            assert guarded.decide(capability) is expected, (tool, arguments)
            reason = SESSIONS_PROTECTED if expected is DENY else None
            # Calls that skip approval reach the same guard through the deny check.
            denied = await asyncio.wait_for(guarded.explicit_deny(capability), 10)
            assert (denied and denied.reason) == reason, arguments
            # Allow-mode top-level and delegated-child calls authorize here.
            child_cwd = os.path.join(work, str(arguments.get("cwd", "")))
            for delegated, cwd in ((False, None), (True, child_cwd)):
                decision = guarded._evaluate_capability(capability, str(work), cwd, delegated)
                assert (decision.decision, decision.reason) == (expected, reason), arguments
            assert unguarded.decide(capability) is ALLOW, arguments
    finally:
        await registry.close()
