import asyncio
import os
from pathlib import Path

import pytest

from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.approval._sessions_guard import SESSIONS_PROTECTED
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry

DENY, ALLOW = ApprovalDecision.DENY, ApprovalDecision.ALLOW


def _tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    monkeypatch.setenv("HOME", str(tmp_path))
    home, work, replay = tmp_path / "home", tmp_path / "work", tmp_path / "replay-home"
    sessions = home / "sessions"
    for directory in (sessions / "s1", home / "scratch", home / "logs", work, replay / "sessions" / "s1"):
        directory.mkdir(parents=True)
    (sessions / "s1" / "conversation.jsonl").write_text("{}\n")
    (work / "link").symlink_to(sessions)
    return home, work, replay


async def _assert_guard(
    sessions: Path, work: Path, rows: list[tuple[str, dict[str, str], ApprovalDecision]]
) -> None:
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


async def test_agent_tool_calls_cannot_mutate_the_live_session_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, work, replay = _tree(tmp_path, monkeypatch)
    sessions = home / "sessions"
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
    await _assert_guard(sessions, work, rows)


async def test_heredoc_bodies_and_quotes_are_data_not_redirects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, work, _ = _tree(tmp_path, monkeypatch)
    s = home / "sessions"
    cd, f = f"cd {s}/s1; ", f"{s}/s1/f"
    rows = [
        # Read-only scans from inside a session directory (field study: 88 false denials).
        ("bash", {"command": cd + "python3 - <<'E'\nimport json\nn = 0\nif n>50: print(n)\nE"}, ALLOW),
        ("bash", {"command": cd + "python3 - <<E\nok = n >= 3000\nE\necho done"}, ALLOW),
        ("bash", {"command": cd + "python3 - <<-\"E\"\n\tprint('a->b', 'x 2>&1')\n\tE"}, ALLOW),
        ("bash", {"command": cd + "grep -c 'n>50' conversation.jsonl 2>&1 | head"}, ALLOW),
        ("bash", {"command": cd + 'echo "a -> b >= c" > /dev/null'}, ALLOW),
        ("bash", {"command": cd + "cat <<< 'n > 50' # done"}, ALLOW),
        ("bash", {"command": cd + "echo $'a > b' $((n>2))"}, ALLOW),
        ("bash", {"command": cd + "cat <<A <<'B'\nn>1\nA\nm>2\nB"}, ALLOW),
        # A CI tmp path such as `popen-gw0` is not a Python shell call.
        ("bash", {"command": cd + "python3 - <<'E'\n# /tmp/popen-gw0\nif n>50: print(n)\nE"}, ALLOW),
        # Real writes stay denied.
        ("bash", {"command": cd + "echo x > out"}, DENY),
        ("bash", {"command": f"echo x >> {f}"}, DENY),
        ("bash", {"command": f"echo x >| {f}"}, DENY),
        ("bash", {"command": f"echo x &> {f}"}, DENY),
        ("bash", {"command": f"echo x 2>{f}"}, DENY),
        ("bash", {"command": f"echo x 2>&1 >&{f}"}, DENY),
        ("bash", {"command": 'echo x >"$ZETA_HOME/sessions/s1/f"'}, DENY),
        ("bash", {"command": f"echo x | tee {f}"}, DENY),
        ("bash", {"command": f"cat > {f} <<'E'\nn>50\nE"}, DENY),
        ("bash", {"command": cd + "cat <<'E'\nn>50\nE\necho x > out"}, DENY),
        ("bash", {"command": f"bash <<'E'\nrm -rf {s}/s1\nE"}, DENY),
        ("bash", {"command": f"cat <<'E' | sh\nmv {s}/s1 {work}/s1\nE"}, DENY),
        ("bash", {"command": f"cat <<E\n$(ln -s x {f})\nE"}, DENY),
        ("bash", {"command": f'echo "$(cp /dev/null {f})"'}, DENY),
        # Input the lexer cannot read falls back to the quote-blind scan.
        ("bash", {"command": cd + "python3 - <<'E'\nif n>50: print(n)\n"}, DENY),
        ("bash", {"command": f'echo "x > {f}'}, DENY),
        ("bash", {"command": f"echo x >$'{f}'"}, DENY),
        # Constructs the lexer does not model fall back too: a case pattern `)`,
        # an expanding heredoc delimiter (Bash reads it literally), `#` in `((`.
        ("bash", {"command": f'echo "$(case a in a) echo x >{f};; esac)"'}, DENY),
        ("bash", {"command": f"cat <<E\n$(case a in a) echo x >{f};; esac)\nE"}, DENY),
        ("bash", {"command": f'echo "$(time -p case a in a) echo x >{f};; esac)"'}, DENY),
        ("bash", {"command": f"cat <<E | {{sh,}}\necho x >{f}\nE"}, DENY),
        ("bash", {"command": f'echo "$(ca\\\nse a in a) echo x >{f};; esac)"'}, DENY),
        ("bash", {"command": f"shopt -s extglob\n!( #) ; echo x >{f}"}, DENY),
        ("bash", {"command": f"cat <<E\nE\\\n\necho x >{f}\nE"}, DENY),
        ("bash", {"command": f"cat <<$HOME\n$HOME\necho x >{f}\n{tmp_path}"}, DENY),
        ("bash", {"command": f"(( x #)) ; echo x >{f}"}, DENY),
        # `#` after process substitution continues the word; a queued heredoc does not
        # close inside a later `$(`.
        ("bash", {"command": f"cat <(true)# >{f}"}, DENY),
        ("bash", {"command": f"cat >(cat)# >{f}"}, DENY),
        ("bash", {"command": f"echo <(true)#; echo hi >{f}"}, DENY),
        ("bash", {"command": f"cat <<E $(true\n>{f}\nE\n)"}, DENY),
        ("bash", {"command": f"cat <<E; echo $(true\n>{f}\nE\n)"}, DENY),
    ]
    await _assert_guard(s, work, rows)


async def test_text_a_later_command_may_run_is_not_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, work, _ = _tree(tmp_path, monkeypatch)
    s = home / "sessions"
    f, log = f"{s}/s1/f", f"{s}/s1/conversation.jsonl"
    rows = [
        # `${...}` runs the substitutions inside it.
        ("bash", {"command": f"echo ${{x:-$(rm {log})}}"}, DENY),
        ("bash", {"command": f'echo "${{x:-$(rm {log})}}"'}, DENY),
        ("bash", {"command": f"echo ${{x:-`rm {log}`}}"}, DENY),
        ("bash", {"command": f": ${{x:-$(touch {f})}}"}, DENY),
        ("bash", {"command": f"echo ${{x:=$(echo hi > {f})}}"}, DENY),
        # `eval` runs its joined arguments.
        ("bash", {"command": f"eval 'echo x > {f}'"}, DENY),
        ("bash", {"command": f'eval "echo x > {f}"'}, DENY),
        ("bash", {"command": f"command eval 'echo x > {f}'"}, DENY),
        ("bash", {"command": f'eval "$(cat <<E\nrm {log}\nE\n)"'}, DENY),
        ("bash", {"command": f"eval rm {log}"}, DENY),
        # A heredoc or here-string reaches a shell later or on another line.
        ("bash", {"command": f"cat > /tmp/x.sh <<'E'\nrm {log}\nE\nsh /tmp/x.sh"}, DENY),
        ("bash", {"command": f"sh <<< 'echo x > {f}'"}, DENY),
        ("bash", {"command": f"cat <<E |\nrm {log}\nE\nsh"}, DENY),
        ("bash", {"command": f"cat <<E | sort |\nrm {log}\nE\nsh"}, DENY),
        ("bash", {"command": f"cat <<E && true |\nrm {log}\nE\nsh"}, DENY),
        ("bash", {"command": f"xargs -I{{}} rm {{}} <<< {log}"}, DENY),
        # Any command may run its input, so a shell line in a heredoc body stays code.
        *(
            ("bash", {"command": f"python3 - <<'E'\nimport os\ns = '''\nrm -rf {s}/s1\n'''\n{call}\nE"}, DENY)
            for call in (
                "vars(os)['sys'+'tem'](s)",
                "os.__dict__['sys'+'tem'](s)",
                "__import__('operator').methodcaller('sys'+'tem', s)(os)",
                "__builtins__.__dict__['__imp'+'ort__']('o'+'s').__dict__['sys'+'tem'](s)",
            )
        ),
        ("bash", {"command": f"sort --compress-program=sh -S 1k <<'E'\nrm -rf {s}/s1\nE"}, DENY),
        *(
            ("bash", {"command": f"cat <<'E' | {reader}\n{line}\nE"}, DENY)
            for reader in ("env -u cat sh", "sudo -u cat bash", "xargs -I cat sh -c cat")
            for line in (f"rm -rf {s}/s1", f"echo x > {f}")
        ),
        # A `>` in text stays a redirect when a command may run that text.
        ("bash", {"command": f"echo 'echo x > {f}' | sh"}, DENY),
        ("bash", {"command": f"X=sh; echo 'echo x > {f}' | $X"}, DENY),
        ("bash", {"command": f"cat <<E |\necho x > {f}\nE\nsh"}, DENY),
        ("bash", {"command": f"cat > /tmp/x.sh <<'E'\necho x > {f}\nE\nsh /tmp/x.sh"}, DENY),
        ("bash", {"command": f"trap 'echo x > {f}' EXIT"}, DENY),
        ("bash", {"command": f"awk 'BEGIN {{ print 1 > \"{f}\" }}'"}, DENY),
        ("bash", {"command": f"declare 'a[$(echo x > {f})]=1'"}, DENY),
        ("bash", {"command": f'declare "a[\\$(echo x > {f})]=1"'}, DENY),
        # A wrapper option's value is not the command.
        ("bash", {"command": f"env -u cat rm {log}"}, DENY),
    ]
    await _assert_guard(s, work, rows)
