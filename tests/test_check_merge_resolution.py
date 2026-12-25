from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from scripts.check_merge_resolution import (
    Item,
    _item_in,
    _report_final_moves,
    _source_parser,
    item_key,
    parse_revisions,
)
from scripts.check_merge_resolution import (
    main as cli_main,
)

SCRIPT = Path(
    os.environ.get(
        "SCRIPT", Path(__file__).parents[1] / "scripts/check_merge_resolution.py"
    )
)


def run(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["python", str(SCRIPT), *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )


def repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@e"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    return tmp_path


def commit(r: Path, message: str) -> None:
    subprocess.run(["git", "add", "."], cwd=r, check=True)
    subprocess.run(["git", "commit", "-qm", message], cwd=r, check=True)


def test_item_in_uses_keyed_lookup_without_iterating_values():
    class ValuesCountingDict(dict):
        values_calls = 0

        def values(self):
            self.values_calls += 1
            return super().values()

    item = Item("src/a.py", "def", "check", 1)
    items = ValuesCountingDict({item_key(item): item})

    assert _item_in(items, item)
    assert items.values_calls == 0


def test_final_moves_index_final_tree_once_for_all_findings(capsys):
    count = 200
    class ValuesCountingDict(dict):
        values_calls = 0

        def values(self):
            self.values_calls += 1
            return super().values()

    class IterCountingList(list):
        iter_calls = 0

        def __iter__(self):
            self.iter_calls += 1
            return super().__iter__()

    findings, final_items, final_lines = [], ValuesCountingDict(), IterCountingList()
    for n in range(count):
        lost = Item("src/a.py", "def", f"f{n}", n, fingerprint=f"body{n}")
        findings.append(lost)
        moved = Item("src/b.py", "def", f"f{n}", n, fingerprint=f"body{n}")
        final_items[item_key(moved)] = moved
        findings.append(Item("src/a.py", "pr-line", f"f@{n}", n, f"emit({n})", "f", "fp"))
        final_lines.append(Item("src/c.py", "pr-line", f"g@{n}", n, f"emit({n})", "g", "fp"))
    findings.append(Item("src/a.py", "def", "gone", 0, fingerprint="body"))

    remaining = _report_final_moves(findings, final_items, final_lines)

    assert remaining == findings[-1:]
    assert capsys.readouterr().out.count("moved/restored later") == 2 * count
    # Indexes are built once, so the final tree is not scanned again per finding or candidate.
    assert final_items.values_calls <= 2
    assert final_lines.iter_calls <= 1


@pytest.mark.parametrize(
    ("name", "branch_text", "merge_text", "expected"),
    (
        ("bad", "before\nremoved\nafter\n", "before\nremoved\nafter\n", True),
        ("allowed", "before\nremoved\nremoved\nafter\n", "before\nremoved\nremoved\nafter\n", True),
        ("whitespace", "before\ndanger()\nafter\n", "before\ndanger( )\nafter\n", True),
    ),
)
def test_main_deletion_readded_is_flagged_unless_branch_added_it(
    tmp_path: Path, name: str, branch_text: str, merge_text: str, expected: bool
):
    (tmp_path / name).mkdir()
    r = repo(tmp_path / name)
    (r / "src").mkdir()
    base_text = "before\nremoved\nafter\n" if name != "whitespace" else "before\ndanger()\nafter\n"
    (r / "src/a.py").write_text(base_text)
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text(branch_text)
    if branch_text == base_text:
        (r / "branch.txt").write_text("branch change\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("before\nafter\n")
    commit(r, "main deletes line")
    _set_origin_main(r)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    (r / "src/a.py").write_text(merge_text)
    commit(r, "merge")
    result = run(r)
    assert (result.returncode == 1) is expected
    if expected:
        assert "a.py" in result.stdout
        assert "main deletion re-added" in result.stdout
        assert "keep main's deletion or justify it in the PR" in result.stdout


def test_main_deleted_block_moved_in_merge_is_flagged(tmp_path: Path):
    r = tmp_path / "moved"
    r.mkdir()
    merge, _ = _public_line_case(
        r,
        "before()\nremoved()\nafter()\n",
        "before()\nremoved()\nafter()\n",
        "before()\nafter()\n",
        "removed()\nbefore()\nafter()\n",
        "removed()\nbefore()\nafter()\n",
    )
    result = run(r, merge)
    assert result.returncode == 1
    assert "main deletion re-added" in result.stdout


def test_branch_edit_overlapping_main_deletion_is_flagged(tmp_path: Path):
    r = tmp_path / "edited"
    r.mkdir()
    merge, _ = _public_line_case(
        r,
        "before()\ndanger()\nafter()\n",
        "before()\ndanger(arg)\nafter()\n",
        "before()\nafter()\n",
        "before()\ndanger(arg)\nafter()\n",
        "before()\ndanger(arg)\nafter()\n",
    )
    result = run(r, merge)
    assert result.returncode == 1
    assert "main deletion re-added" in result.stdout


@pytest.mark.parametrize(
    ("name", "branch_text", "merge_text"),
    (
        ("moved", "before()\nremoved()\nafter()\n", "removed()\nbefore()\nafter()\n"),
        (
            "readded_in_place",
            "before()\nremoved()\nafter()\n# b\n",
            "before()\nremoved()\nafter()\n# b\n",
        ),
    ),
)
def test_readded_main_deletion_is_flagged_under_final(
    tmp_path: Path, name: str, branch_text: str, merge_text: str
):
    # CI always passes --final (scripts/ci_merge_resolution.sh), so the rule must still
    # fire when the re-added block is still present in the final tree.
    r = tmp_path / name
    r.mkdir()
    merge, final = _public_line_case(
        r,
        "before()\nremoved()\nafter()\n",
        branch_text,
        "before()\nafter()\n",
        merge_text,
        merge_text,
    )
    result = run(r, merge, "--final", final)
    assert result.returncode == 1
    assert "main deletion re-added" in result.stdout


def test_readded_main_deletion_removed_later_is_cleared_under_final(tmp_path: Path):
    # A later commit drops the re-added block, so --final must clear the finding.
    r = tmp_path / "fixed_later"
    r.mkdir()
    merge, final = _public_line_case(
        r,
        "before()\nremoved()\nafter()\n",
        "before()\nremoved()\nafter()\n# b\n",
        "before()\nafter()\n",
        "before()\nremoved()\nafter()\n# b\n",
        "before()\nafter()\n# b\n",
    )
    result = run(r, merge, "--final", final)
    assert result.returncode == 0
    assert "removed again in the final tree" in result.stdout


def test_branch_edit_reusing_common_line_is_not_flagged(tmp_path: Path):
    # Branch edits a line inside main's deleted block to a common line ("return None")
    # that already lives elsewhere; keeping main's deletion is correct, not a re-add.
    r = tmp_path / "common_line"
    r.mkdir()
    base = "def a():\n    x = 1\n    return x\n\ndef b():\n    return None\n"
    branch = "def a():\n    x = 1\n    return None\n\ndef b():\n    return None\n"
    main = "def b():\n    return None\n"
    merge, _ = _public_line_case(r, base, branch, main, main, main)
    result = run(r, merge)
    assert result.returncode == 0
    assert "clean merge" in result.stdout


@pytest.mark.parametrize("text", [
    'before()\nvalue = "a b"\nafter()\n',
    "before()\n# a b\nafter()\n",
    'before()\nvalue = f"a b"\nafter()\n',
    'before()\nvalue = f"""a\n b"""\nafter()\n',
])
def test_python_string_and_comment_whitespace_is_not_normalized(tmp_path: Path, text: str):
    r = tmp_path / "token_text"
    r.mkdir()
    changed = text.replace("a b", "ab").replace("\n b", "\nb")
    merge, _ = _public_line_case(r, text, text + "# branch\n", "before()\nafter()\n", changed, changed)
    result = run(r, merge)
    assert result.returncode == 0


def test_intentional_branch_duplicate_is_allowed(tmp_path: Path):
    r = tmp_path
    merge, _ = _public_line_case(
        r,
        "before\nremoved\nafter\n",
        "before\nremoved\nremoved\nafter\n",
        "before\nremoved\nafter\n",
        "before\nremoved\nremoved\nafter\n",
        "before\nremoved\nremoved\nafter\n",
    )
    assert run(r, merge).returncode == 0


def test_main_empty_file_still_checks_readded_block(tmp_path: Path):
    r = tmp_path
    merge, _ = _public_line_case(
        r,
        "def danger():\n    pass\n",
        "def danger():\n    pass\n",
        "",
        "def danger():\n    pass\n",
        "def danger():\n    pass\n",
    )
    result = run(r, merge)
    assert result.returncode == 1
    assert "main deletion re-added" in result.stdout


def test_dropped_membership_element_flagged(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text(
        'EVENTS = {"CHILD_MESSAGE_DELIVERED"}\n'
        "def check(event):\n"
        "    return event.type in EVENTS\n"
    )
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text(
        'EVENTS = {"CHILD_MESSAGE_DELIVERED"}\n'
        "def check(event):\n"
        '    return event.type in ("CONFIG_CHANGED", "CHILD_MESSAGE_DELIVERED")\n'
    )
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text(
        'EVENTS = {"CHILD_MESSAGE_DELIVERED", "MAIN"}\n'
        "def check(event):\n"
        "    return event.type in EVENTS\n"
    )
    commit(r, "main")
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True
    )
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    (r / "src/a.py").write_text(
        'EVENTS = {"CHILD_MESSAGE_DELIVERED"}\n'
        "def check(event):\n"
        "    return event.type in EVENTS\n"
    )
    commit(r, "bad merge")
    result = run(r)
    assert result.returncode == 1
    assert "CONFIG_CHANGED" in result.stdout
    assert "check|event.type" in result.stdout


def test_dropped_main_function_flagged(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def kept(): pass\ndef lost(): pass\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("def kept(): pass\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text(
        "def kept(): pass\ndef lost(): pass\ndef newer(): pass\n"
    )
    commit(r, "main")
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True
    )
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    subprocess.run(["git", "checkout", "branch", "--", "src/a.py"], cwd=r, check=True)
    commit(r, "merge")
    result = run(r)
    assert result.returncode == 1
    assert "newer" in result.stdout


def test_branch_side_intended_deletion_not_flagged(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def old(): pass\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("")
    commit(r, "delete")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("def old(): pass\ndef new(): pass\n")
    commit(r, "add")
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True
    )
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    subprocess.run(["git", "checkout", "branch", "--", "src/a.py"], cwd=r, check=True)
    commit(r, "merge")
    assert run(r).returncode == 1  # new is still a loss; old is not reported
    assert "old" not in run(r).stdout


def test_allowed_drop_passes(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def lost(): pass\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("def lost(): pass\ndef added(): pass\n")
    commit(r, "main")
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True
    )
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    subprocess.run(["git", "checkout", "branch", "--", "src/a.py"], cwd=r, check=True)
    commit(r, "merge-resolution: src/a.py def added -> intentional")
    assert run(r).returncode == 0


def test_pr_body_explains_dropped_symbol(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def lost(): pass\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("def branch(): pass\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("def lost(): pass\ndef added(): pass\n")
    commit(r, "main")
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True
    )
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    subprocess.run(["git", "checkout", "branch", "--", "src/a.py"], cwd=r, check=True)
    commit(r, "merge")
    body = tmp_path / "pr-body"
    body.write_text("merge-resolution: src/a.py def added -> intentional\n")

    assert run(r).returncode == 1
    explained = run(r, "--pr-body-file", str(body))
    assert explained.returncode == 0
    assert "clean merge" in explained.stdout


def test_new_constant_value_flagged(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("WRITER_EPOCH = 1\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("WRITER_EPOCH = 2\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("WRITER_EPOCH = 3\n")
    commit(r, "main")
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True
    )
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    subprocess.run(["git", "checkout", "branch", "--", "src/a.py"], cwd=r, check=True)
    (r / "src/a.py").write_text("WRITER_EPOCH = 4\n")
    commit(r, "merge")
    assert run(r).returncode == 1
    assert "WRITER_EPOCH" in run(r).stdout


def _set_origin_main(r: Path) -> None:
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "main"], cwd=r, check=True
    )


def test_collection_lookup_is_local_for_correct_two_file_merge(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text(
        'EVENTS = {"A"}\ndef check(event): return event in EVENTS\n'
    )
    (r / "src/z.py").write_text('EVENTS = {"Z"}\n')
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/z.py").unlink()
    commit(r, "branch deletes z")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text(
        'EVENTS = {"A", "B"}\ndef check(event): return event in EVENTS\n'
    )
    (r / "src/z.py").write_text('EVENTS = {"Z", "C"}\n')
    commit(r, "main adds a and changes z")
    _set_origin_main(r)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    (r / "src/z.py").unlink()
    commit(
        r,
        "correct merge deletes z\n\nmerge-resolution: src/z.py collection element EVENTS -> intentional",
    )
    assert run(r).returncode == 0


def test_membership_imports_resolve_and_report_only_missing_element(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text(
        "from . import render\ndef check(event): return event in render.EVENTS\n"
    )
    (r / "src/render.py").write_text('EVENTS = {"A"}\n')
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/render.py").write_text('EVENTS = {"A", "B"}\n')
    commit(r, "branch adds b")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text('def check(event): return event in ("A", "B")\n')
    commit(r, "main inlines events")
    _set_origin_main(r)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=True
    )
    (r / "src/a.py").write_text(
        "from . import render\ndef check(event): return event in render.EVENTS\n"
    )
    (r / "src/render.py").write_text('EVENTS = {"A"}\n')
    commit(r, "bad merge loses b")
    result = run(r)
    assert result.returncode == 1
    assert "element \"'B'\"" in result.stdout
    assert "element \"'A'\"" not in result.stdout


def test_collection_lookup_cannot_hide_two_file_loss(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text(
        'EVENTS = {"A"}\ndef check(event): return event in EVENTS\n'
    )
    (r / "src/z.py").write_text('EVENTS = {"Z"}\n')
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/z.py").write_text('EVENTS = {"Z", "B"}\n')
    commit(r, "branch adds b")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text(
        'EVENTS = {"A", "B"}\ndef check(event): return event in EVENTS\n'
    )
    commit(r, "main adds a")
    _set_origin_main(r)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=True
    )
    subprocess.run(
        ["git", "checkout", "-q", "branch", "--", "src/a.py"], cwd=r, check=True
    )
    commit(
        r,
        "bad merge\n\nmerge-resolution: src/a.py collection element EVENTS -> intentional",
    )
    result = run(r)
    assert result.returncode == 1
    assert "src/a.py membership element check|event" in result.stdout


def test_renamed_function_owns_no_merge_element_finding(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text(
        'EVENTS = {"A"}\ndef old(event): return event in EVENTS\n'
    )
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text(
        'EVENTS = {"A"}\ndef new(event): return event in EVENTS\n'
    )
    commit(r, "rename")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text(
        'EVENTS = {"A", "B"}\ndef old(event): return event in EVENTS\n'
    )
    commit(r, "main adds b")
    _set_origin_main(r)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    (r / "src/a.py").write_text(
        'EVENTS = {"A", "B"}\ndef new(event): return event in EVENTS\n'
    )
    commit(r, "clean rename merge")
    assert run(r).returncode == 0


def test_non_merge_is_clean(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("x = 1\n")
    commit(r, "one")
    assert run(r).returncode == 0
    assert "not a two-parent merge" in run(r).stdout


def _make_conflict_merge(r: Path) -> str:
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def kept(): pass\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "b"], cwd=r, check=True)
    (r / "src/a.py").write_text("def branch(): pass\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("def main(): pass\n")
    commit(r, "main")
    _set_origin_main(r)
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", "b"], cwd=r, check=False)
    (r / "src/a.py").write_text(
        "def main(): pass\n<<<<<<< HEAD\ndef branch(): pass\n>>>>>>> b\n"
    )
    commit(r, "unresolved")
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()


def test_unresolved_conflict_is_one_fatal_diagnostic(tmp_path: Path):
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def kept(): pass\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("def branch(): pass\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("def main(): pass\n")
    commit(r, "main")
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True
    )
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    (r / "src/a.py").write_text(
        "def main(): pass\n<<<<<<< HEAD\ndef branch(): pass\n>>>>>>> branch\n"
    )
    commit(r, "unresolved")
    merge = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    result = run(r, merge)
    assert result.returncode == 2
    assert "merge does not parse:" in result.stderr
    assert "src/a.py:" in result.stderr
    assert "main:" not in result.stdout


def _final_loss(
    r: Path,
    main_text: str,
    branch_text: str,
    merge_text: str,
    final_text: str | None = None,
    final_path: str = "src/a.py",
    merge_extra: tuple[str, str] | None = None,
) -> tuple[str, str]:
    (r / "src").mkdir()
    (r / "src/a.py").write_text("base = 1\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text(branch_text)
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text(main_text)
    commit(r, "main")
    _set_origin_main(r)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    (r / "src/a.py").write_text(merge_text)
    if merge_extra is not None:
        extra_path, extra_text = merge_extra
        extra = r / extra_path
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text(extra_text)
    commit(r, "merge")
    merge = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    if final_text is None:
        return merge, merge
    target = r / final_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(final_text)
    commit(r, "final")
    final = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    return merge, final


def _final_marker_case(r: Path, case: str) -> tuple[str, str, int, str] | None:
    if case == "fixed marker":
        merge = _make_conflict_merge(r)
        (r / "src/a.py").write_text("def main(): pass\ndef branch(): pass\n")
        commit(r, "fix")
        final = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=r, text=True
        ).strip()
        return merge, final, 0, "fixed later"
    if case == "final marker":
        merge = _make_conflict_merge(r)
        return merge, merge, 2, "merge does not parse"
    if case == "parse allow-list":
        merge = _make_conflict_merge(r)
        body = r / "body.txt"
        body.write_text("merge-resolution: src/a.py parse -> intentional\n")
        return merge, body.as_posix(), 0, "allowed merge parse diagnostic"
    return None


def _final_case(r: Path, case: str) -> tuple[str, str, int, str]:
    if case == "unrelated same-name def":
        return (
            *_final_loss(
                r,
                "def helper(): return 1\n",
                "def branch(): pass\n",
                "base = 1\n",
                "def helper(): return 2\n",
                "src/b.py",
            ),
            1,
            "def helper",
        )
    if case == "true move":
        return (
            *_final_loss(
                r,
                "base = 1\ndef helper(): return 1\n",
                "base = 1\ndef branch(): pass\n",
                "base = 1\ndef branch(): pass\n",
                "def helper(): return 1\n",
                "src/b.py",
            ),
            0,
            "moved/restored later: src/b.py",
        )
    if case == "restored in place":
        return (
            *_final_loss(
                r,
                "def helper(): return 1\n",
                "def branch(): pass\n",
                "base = 1\n",
                "def helper(): return 1\n",
            ),
            0,
            "moved/restored later: src/a.py",
        )
    if case == "element unrelated":
        return (
            *_final_loss(
                r,
                'TARGET = {"lost"}\n',
                'TARGET = {"lost"}\n',
                "TARGET = set()\n",
                'OTHER = {"lost"}\n',
                "src/b.py",
            ),
            1,
            "TARGET",
        )
    if case == "element restored":
        return (
            *_final_loss(
                r,
                'TARGET = {"lost"}\n',
                'TARGET = {"lost"}\n',
                "TARGET = set()\n",
                'TARGET = {"lost"}\n',
            ),
            0,
            "moved/restored later: src/a.py",
        )
    if case == "constant different value":
        return (
            *_final_loss(r, "VALUE = 1\n", "VALUE = 2\n", "VALUE = 3\n", "VALUE = 4\n"),
            1,
            "VALUE",
        )
    if case == "constant moved same value":
        return (
            *_final_loss(
                r,
                "base = 1\nVALUE = 1\n",
                "base = 1\nVALUE = 2\n",
                "base = 1\nVALUE = 2\n",
                "VALUE = 1\n",
                "src/b.py",
            ),
            0,
            "moved/restored later: src/b.py",
        )
    if case == "constant duplicate final":
        merge, final = _final_loss(
            r,
            "VALUE = 1\n",
            "VALUE = 2\n",
            "base = 1\n",
            "VALUE = 1\n",
            "src/b.py",
        )
        (r / "src/c.py").write_text("VALUE = 1\n")
        commit(r, "duplicate final constant")
        final = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=r, text=True
        ).strip()
        return merge, final, 1, "VALUE"
    if case == "class moved with member":
        return (
            *_final_loss(
                r,
                "base = 1\nclass Box:\n    value = 1\n    def method(self): return 1\n",
                "base = 1\nclass Branch:\n    pass\n",
                "base = 1\nclass Branch:\n    pass\n",
                "class Box:\n    value = 1\n    def method(self): return 1\n",
                "src/b.py",
            ),
            0,
            "moved/restored later: src/b.py",
        )
    if case == "element same-named collection moved":
        merge, final = _final_loss(
            r,
            'TARGET = {"lost"}\n',
            'TARGET = {"lost"}\n',
            "TARGET = set()\n",
            'TARGET = {"lost"}\n',
            "src/b.py",
        )
        (r / "src/a.py").unlink()
        commit(r, "move final collection")
        final = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=r, text=True
        ).strip()
        return merge, final, 0, "moved/restored later: src/b.py"
    if case == "duplicate final collection":
        merge, final = _final_loss(
            r,
            'TARGET = {"lost"}\n',
            'TARGET = {"lost"}\n',
            "TARGET = set()\n",
            'TARGET = {"lost"}\n',
            "src/b.py",
        )
        (r / "src/c.py").write_text('TARGET = {"lost"}\n')
        commit(r, "duplicate final collection")
        final = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=r, text=True
        ).strip()
        return merge, final, 1, "TARGET"
    if case == "dispatch restored":
        return (
            *_final_loss(
                r,
                'def route(name):\n    return name == "mcp"\n',
                "def branch(): pass\n",
                "base = 1\n",
                'def route(name):\n    return name == "mcp"\n',
            ),
            0,
            "moved/restored later: src/a.py",
        )
    if case == "dispatch other function":
        return (
            *_final_loss(
                r,
                'def route(name):\n    return name == "mcp"\n',
                "def branch(): pass\n",
                "base = 1\n",
                'def other(name):\n    return name == "mcp"\n',
            ),
            1,
            "route",
        )
    if case.startswith("checked merge collision"):
        merge, _ = _final_loss(
            r,
            "def helper(): return 1\n",
            "def branch(): pass\n",
            "base = 1\n",
            merge_extra=("src/b.py", "def helper(): return 1\n"),
        )
        final = {
            "checked merge collision full": merge,
            "checked merge collision short": merge[:7],
            "checked merge collision HEAD": "HEAD",
        }[case]
        return merge, final, 1, "def helper"
    if case == "checked merge":
        return (
            *_final_loss(
                r, "def helper(): return 1\n", "def branch(): pass\n", "base = 1\n"
            ),
            1,
            "def helper",
        )
    marker_case = _final_marker_case(r, case)
    if marker_case is not None:
        return marker_case
    raise AssertionError(f"unknown final case: {case}")


@pytest.mark.parametrize(
    ("case", "expected", "needle"),
    [
        ("unrelated same-name def", 1, "def helper"),
        ("true move", 0, "moved/restored later: src/b.py"),
        ("restored in place", 0, "moved/restored later: src/a.py"),
        ("element unrelated", 1, "TARGET"),
        ("element restored", 0, "moved/restored later: src/a.py"),
        ("constant different value", 1, "VALUE"),
        ("constant moved same value", 0, "moved/restored later: src/b.py"),
        ("constant duplicate final", 1, "VALUE"),
        ("class moved with member", 0, "moved/restored later: src/b.py"),
        ("element same-named collection moved", 0, "moved/restored later: src/b.py"),
        ("duplicate final collection", 1, "TARGET"),
        ("dispatch restored", 0, "moved/restored later: src/a.py"),
        ("dispatch other function", 1, "route"),
        ("checked merge collision full", 1, "def helper"),
        ("checked merge collision short", 1, "def helper"),
        ("checked merge collision HEAD", 1, "def helper"),
        ("checked merge", 1, "def helper"),
        ("fixed marker", 0, "fixed later"),
        ("final marker", 2, "merge does not parse"),
        ("parse allow-list", 0, "allowed merge parse diagnostic"),
    ],
)
def test_final_head_identity_table(
    tmp_path: Path, case: str, expected: int, needle: str
) -> None:
    r = repo(tmp_path)
    merge, final_or_body, expected_code, expected_line = _final_case(r, case)
    assert expected_code == expected
    args = (
        ("--pr-body-file", final_or_body)
        if case == "parse allow-list"
        else ("--final", final_or_body)
    )
    result = run(r, merge, *args)
    output = result.stdout + result.stderr
    assert result.returncode == expected
    assert expected_line in output
    if case.startswith("checked merge collision"):
        assert "moved/restored later" not in output


def _api_repo(r: Path) -> None:
    (r / "src").mkdir()
    (r / "src/api.py").write_text("def shared(): pass\n")
    commit(r, "base")


def _merge_loss(
    r: Path, *, into: str, from_branch: str, message: str = "merge"
) -> tuple[str, str, str, str]:
    subprocess.run(["git", "checkout", "-q", into], cwd=r, check=True)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", from_branch], cwd=r, check=True
    )
    p1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    p2 = subprocess.check_output(
        ["git", "rev-parse", "MERGE_HEAD"], cwd=r, text=True
    ).strip()
    subprocess.run(["git", "rm", "-qf", "src/main_only.py"], cwd=r, check=True)
    commit(r, message)
    merge = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    return merge, p1, p2, "main_only"


def _direct_case(
    r: Path, *, into: str = "main", message: str = "merge"
) -> tuple[str, str, str, str]:
    _api_repo(r)
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/branch.py").write_text("def branch_only(): pass\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/main_only.py").write_text("def main_only(): pass\n")
    commit(r, "main")
    main = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", main], cwd=r, check=True
    )
    return _merge_loss(
        r,
        into=into,
        from_branch="branch" if into == "main" else "main",
        message=message,
    )


def _train_case(
    r: Path,
    *,
    newer: bool,
    depth: int = 1,
    plain: bool = False,
    synced_pr: bool = False,
    stacked_pr: bool = False,
) -> tuple[str, str, str, str]:
    _api_repo(r)
    initial = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    subprocess.run(["git", "branch", "origin-side", initial], cwd=r, check=True)
    subprocess.run(["git", "checkout", "-q", "origin-side"], cwd=r, check=True)
    (r / "src/origin.py").write_text("def origin(): pass\n")
    commit(r, "origin")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/main.py").write_text("def main(): pass\n")
    commit(r, "main")
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "origin-side"], cwd=r, check=True
    )
    commit(r, "origin merge")
    base = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    subprocess.run(["git", "branch", "train", base], cwd=r, check=True)
    subprocess.run(["git", "checkout", "-qb", "train-side", base], cwd=r, check=True)
    (r / "src/main_only.py").write_text("def main_only(): pass\n")
    (r / "src/train.py").write_text("def train(): pass\n")
    commit(r, "train change")
    train_change = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    origin_main = base
    if newer:
        (r / "src/newer.py").write_text("def newer(): pass\n")
        commit(r, "newer main")
        pr_base = "main"
        origin_main = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=r, text=True
        ).strip()
    else:
        subprocess.run(
            ["git", "checkout", "-qb", "pr-side", initial], cwd=r, check=True
        )
        (r / "src/pr.py").write_text("def pr(): pass\n")
        commit(r, "older pr")
        if synced_pr:
            # the PR branch merges main, then adds a plain commit (#1050's shape).
            subprocess.run(
                ["git", "merge", "--no-ff", "--no-edit", base], cwd=r, check=True
            )
            (r / "src/pr_fix.py").write_text("def pr_fix(): pass\n")
            commit(r, "pr fix after main merge")
        if stacked_pr:
            # the PR stacks on a PR the train already merged (#1085's shape).
            subprocess.run(
                ["git", "merge", "--no-ff", "--no-edit", train_change],
                cwd=r,
                check=True,
            )
            (r / "src/pr_fix.py").write_text("def pr_fix(): pass\n")
            commit(r, "pr fix after stacking")
        pr_base = "pr-side"
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", origin_main],
        cwd=r,
        check=True,
    )
    subprocess.run(["git", "checkout", "-q", "train"], cwd=r, check=True)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", train_change], cwd=r, check=True
    )
    commit(r, "train merge 1")
    for index in range(1, depth):
        subprocess.run(
            ["git", "checkout", "-qb", f"train-side-{index}", "HEAD"], cwd=r, check=True
        )
        (r / f"src/train{index}.py").write_text(f"def train{index}(): pass\n")
        commit(r, f"train change {index + 1}")
        subprocess.run(["git", "checkout", "-q", "train"], cwd=r, check=True)
        subprocess.run(
            ["git", "merge", "--no-ff", "--no-commit", f"train-side-{index}"],
            cwd=r,
            check=True,
        )
        commit(r, f"train merge {index + 1}")
    if plain:
        # a plain fix commit on the train between merges (train #1053's 72a6596d).
        (r / "src/train_fix.py").write_text("def train_fix(): pass\n")
        commit(r, "train plain fix")
    train_merge = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    subprocess.run(["git", "checkout", "-q", pr_base], cwd=r, check=True)
    if newer:
        (r / "src/pr.py").write_text("def pr(): pass\n")
        commit(r, "newer pr")
    pr_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    subprocess.run(["git", "checkout", "-q", "train"], cwd=r, check=True)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", pr_head], cwd=r, check=True
    )
    # the stacked PR also carries main_only, so plain shapes lose the fix commit.
    loss = "train_fix" if plain else "main_only"
    subprocess.run(["git", "rm", "-qf", f"src/{loss}.py"], cwd=r, check=True)
    commit(r, "train result")
    merge = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=r, text=True
    ).strip()
    return merge, train_merge, pr_head, loss


def _branch_merge_case(r: Path, shape: str) -> tuple[str, str, str, str]:
    """Build review b1's merges, where "brings a side" cannot tell a train from a PR."""

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=r, text=True).strip()

    def add(name: str, base: str) -> None:
        git("checkout", "-q", "-B", name, base)
        (r / f"src/{name}.py").write_text(f"def {name}(): pass\n")
        commit(r, name)

    def merge(into: str, side: str) -> None:
        git("checkout", "-q", into)
        git("merge", "--no-ff", "--no-edit", side)

    _api_repo(r)
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    if shape == "pr-merges-pr-with-merge":
        # PR head P merges PR Q, which merged branch R; the merge drops P's own file.
        add("r_side", "main")
        add("q_side", "main")
        merge("q_side", "r_side")
        add("q_fix", "q_side")
        add("p_side", "main")
        into, side, loss = "p_side", "q_fix", "p_side"
    else:
        # train merges A and stacked B, adds a plain fix, then merges C, which
        # stacks on B and merged outside branch D; the merge drops the train fix.
        add("a_side", "main")
        add("b_side", "a_side")
        add("d_side", "main")
        git("checkout", "-q", "-B", "c_side", "b_side")
        merge("c_side", "d_side")
        add("c_fix", "c_side")
        git("checkout", "-q", "-B", "train", "main")
        merge("train", "a_side")
        merge("train", "b_side")
        add("train_fix", "train")
        into, side, loss = "train_fix", "c_fix", "train_fix"
    git("checkout", "-q", into)
    p1 = git("rev-parse", "HEAD")
    git("merge", "--no-ff", "--no-commit", side)
    git("rm", "-qf", f"src/{loss}.py")
    commit(r, "lossy merge")
    return git("rev-parse", "HEAD"), p1, git("rev-parse", side), loss


@pytest.mark.parametrize("case", ["lost line", "renamed owner"])
def test_pr_side_line_table(tmp_path: Path, case: str) -> None:
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def check():\n    return 1\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("def check():\n    added = 2\n    return 1\n")
    commit(r, "branch addition")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text(
        "def renamed():\n    return 1\n" if case == "renamed owner" else "def check():\n    return 3\n"
    )
    commit(r, "main edit")
    _set_origin_main(r)
    subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False
    )
    (r / "src/a.py").write_text(
        "def renamed():\n    added = 2\n    return 1\n"
        if case == "renamed owner"
        else "def check():\n    return 3\n"
    )
    commit(r, "merge")
    result = run(r)
    assert (result.returncode == 0) is (case == "renamed owner")
    if case == "lost line":
        assert "pr-line" in result.stdout



def test_pr_line_count_subtracts_base_and_main_copies(tmp_path: Path) -> None:
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def check():\n    emit()\n    anchor()\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("def check():\n    emit()\n    anchor()\n    emit()\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("def check():\n    anchor()\n")
    commit(r, "main removes base copy")
    _set_origin_main(r)
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False)
    (r / "src/a.py").write_text("def check():\n    anchor()\n    emit()\n")
    commit(r, "merge keeps pr copy")
    result = run(r)
    assert result.returncode == 0
    assert "pr-line" not in result.stdout


def test_pr_line_final_exact_restore_and_modified_restore(tmp_path: Path) -> None:
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def check():\n    return 1\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("def check():\n    added = 2\n    return 1\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("def check():\n    return 1\n\ndef added():\n    return 3\n")
    commit(r, "main")
    _set_origin_main(r)
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False)
    (r / "src/a.py").write_text("def check():\n    return 3\n\ndef added():\n    return 3\n")
    commit(r, "lost merge")
    merge = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    (r / "src/a.py").write_text("def check():\n    added = 2\n    return 3\n\ndef added():\n    return 3\n")
    commit(r, "exact restoration")
    exact = run(r, merge, "--final", "HEAD")
    assert exact.returncode == 0
    (r / "src/a.py").write_text("def check():\n    added = 999\n    return 3\n\ndef added():\n    return 3\n")
    commit(r, "modified restoration")
    modified = run(r, merge, "--final", "HEAD")
    assert modified.returncode == 1
    assert "pr-line" in modified.stdout


def _public_line_case(
    r: Path, base_text: str, branch_text: str, main_text: str, merge_text: str, final_text: str
) -> tuple[str, str]:
    repo(r)
    (r / "src").mkdir()
    (r / "src/a.py").write_text(base_text)
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text(branch_text)
    if branch_text == base_text:
        (r / "branch-note.txt").write_text("branch change\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text(main_text)
    (r / "main-note.txt").write_text("main\n")
    commit(r, "main")
    main = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", main], cwd=r, check=True)
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False)
    (r / "src/a.py").write_text(merge_text)
    commit(r, "merge")
    merge = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    (r / "src/a.py").write_text(final_text)
    (r / "final-note.txt").write_text("final\n")
    commit(r, "final")
    final = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    return merge, final


def test_pr_line_final_multiset_and_insertion_table(tmp_path: Path) -> None:
    cases = [
        (
            "two identical lines lost, final restores one",
            "def f():\n    one()\n",
            "def f():\n    one()\n    emit()\n    emit()\n",
            "def f():\n    one()\n",
            "def f():\n    one()\n",
            "def f():\n    one()\n    emit()\n",
            1,
            "emit()",
        ),
        (
            "two identical lines lost, final restores both",
            "def f():\n    one()\n",
            "def f():\n    one()\n    emit()\n    emit()\n",
            "def f():\n    one()\n",
            "def f():\n    one()\n",
            "def f():\n    one()\n    emit()\n    emit()\n",
            0,
            "moved/restored later",
        ),
        (
            "pr-line unique move under final",
            "def f():\n    one()\n",
            "def f():\n    one()\n    emit()\n",
            "def f():\n    one()\n",
            "def f():\n    one()\n",
            "def g():\n    one()\n    emit()\n",
            0,
            "moved/restored later",
        ),
        (
            "ambiguous move",
            "def f():\n    one()\n",
            "def f():\n    one()\n    emit()\n",
            "def f():\n    one()\n",
            "def f():\n    one()\n",
            "def g():\n    emit()\n    one()\ndef h():\n    emit()\n",
            1,
            "emit()",
        ),
        (
            "insertion inside main replacement",
            "one()\ntwo()\n",
            "one()\nadded()\ntwo()\n",
            "main()\n",
            "main()\n",
            "main()\n",
            0,
            "clean merge",
        ),
        (
            "independent identical lines lose branch copy",
            "def check():\n    anchor()\n    tail()\n",
            "def check():\n    anchor()\n    return None\n    tail()\n",
            "def check():\n    anchor()\n    tail()\n    return None\n",
            "def check():\n    anchor()\n    tail()\n    return None\n",
            "def check():\n    anchor()\n    tail()\n    return None\n",
            1,
            "return None",
        ),
        (
            "restored by final with marker",
            "def check():\n    return 1\n",
            "def check():\n    added = 2\n    added = 3\n    return 1\n",
            "def check():\n    return 3\n",
            "def check():\n    return 3\n",
            "def check():\n    added = 2\n    return 3\n",
            1,
            "suggested override:",
        ),
    ]
    for name, base, branch, main, merge_text, final, expected, needle in cases:
        r = tmp_path / name.replace(" ", "_")
        r.mkdir()
        merge, final_revision = _public_line_case(r, base, branch, main, merge_text, final)
        checker_args = (
            (r, merge)
            if name == "independent identical lines lose branch copy"
            else (r, merge, "--final", final_revision)
        )
        result = run(*checker_args)
        output = result.stdout + result.stderr
        assert result.returncode == expected, name
        assert needle in output, name
        if name == "restored by final with marker":
            marker = next(
                line for line in output.splitlines()
                if line.startswith("suggested override: ")
            )
            body = r / "body"
            body.write_text(
                marker.removeprefix("suggested override: ").replace(
                    "<reason>", "intentional"
                )
            )
            assert run(
                r, merge, "--final", final_revision, "--pr-body-file", str(body)
            ).returncode == 0


def test_source_cache_preserves_path_and_revision_attribution() -> None:
    parse = _source_parser()
    a, b, values = "src/a.py", "src/b.py", "src/values.py"
    consumer = "from values import ALLOWED\ndef check(x): return x in ALLOWED\n"
    sources = {
        (revision, path): consumer
        for revision in ("before", "after") for path in (a, b)
    }
    sources["before", values] = "ALLOWED = ['old']\n"
    sources["after", values] = "\nALLOWED = ['new']\n"
    items, unresolved, error = parse_revisions(
        parse, ["before", "after"], {a, b, values}, sources
    )
    assert error is None and not unresolved
    for revision, line, value in (("before", 1, "'old'"), ("after", 2, "'new'")):
        assert {
            (item.path, item.line, item.value)
            for item in items[revision].values() if item.kind == "membership element"
        } == {(a, line, value), (b, line, value)}
    for path in (a, b):
        with pytest.raises(SyntaxError) as error_at_path:
            parse(path, "\ndef broken(:\n")
        assert (error_at_path.value.filename, error_at_path.value.lineno) == (path, 2)


def test_cli_parses_each_exact_path_and_source_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = repo(tmp_path)
    (r / "src").mkdir()
    a, b = "src/a.py", "src/b.py"
    before, after = "x = 1", "x = 2"
    (r / a).write_text(before)
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / a).write_text(after)
    (r / b).write_text(after)
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "main-note.txt").write_text("main")
    commit(r, "main")
    _set_origin_main(r)
    subprocess.run(["git", "merge", "--no-ff", "branch"], cwd=r, check=True)

    calls = Counter()
    real_parse = ast.parse

    def count_parse(source, filename="<unknown>", *args, **kwargs):
        if filename in {a, b}:
            calls[filename, source] += 1
        return real_parse(source, filename, *args, **kwargs)

    monkeypatch.chdir(r)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    monkeypatch.setattr(ast, "parse", count_parse)
    assert cli_main() == 0
    assert calls == {(a, before): 1, (a, after): 1, (b, after): 1}


def _require_historical_commit(revision: str) -> Path:
    repo_root = Path(__file__).parents[1]
    present = subprocess.run(
        ["git", "cat-file", "-e", f"{revision}^{{commit}}"],
        cwd=repo_root, check=False,
    )
    if present.returncode:
        if os.environ.get("CI"):
            raise AssertionError(
                f"historical commit {revision} is absent from the CI checkout"
            )
        pytest.skip(f"historical commit {revision} is absent from this local checkout")
    return repo_root


def test_historical_pr_line_rows_628344f0_are_public_cli_regressions() -> None:
    repo_root = _require_historical_commit("628344f0")
    result = run(repo_root, "628344f0")
    output = result.stdout + result.stderr
    assert "pr-line SlashHandlerMixin._show_accounts_picker" in output
    assert "pr-line ServerSlashSession.slash_accounts" in output
    assert "pr/branch parent line" in output


def test_historical_pr_line_rows_f8ccd8fb_are_public_cli_regressions() -> None:
    repo_root = _require_historical_commit("f8ccd8fb")
    result = run(repo_root, "f8ccd8fb")
    output = result.stdout + result.stderr
    for expected in (
        "tests/test_server_mcp_tool_filter.py: pr-line <module>@",
        "tests/test_mcp_oauth.py: pr-line <module>@",
        "tests/test_mcp_oauth.py: pr-line _monkey_home@",
        "src/zeta/tui/cards/mcp_manager.py: pr-line <module>@",
    ):
        assert expected in output



def _criss_cross_line_case(r: Path) -> tuple[str, list[str]]:
    repo(r)
    (r / "src").mkdir()
    base_text = "def check():\n    anchor()\n"
    (r / "src/a.py").write_text(base_text)
    commit(r, "base")
    base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    subprocess.run(["git", "checkout", "-qb", "left"], cwd=r, check=True)
    (r / "src/a.py").write_text("def check():\n    main_line()\n    anchor()\n")
    commit(r, "main change")
    left_tip = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    subprocess.run(["git", "checkout", "-qb", "right", base], cwd=r, check=True)
    (r / "src/a.py").write_text(base_text + "    shared_pr_line()\n")
    commit(r, "shared pr")
    right_tip = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    subprocess.run(["git", "checkout", "-q", "left"], cwd=r, check=True)
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", right_tip], cwd=r, check=True)
    commit(r, "train includes main")
    with (r / "src/a.py").open("a") as handle:
        handle.write("    branch_only()\n")
    commit(r, "branch line after shared bases")
    left_parent = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    subprocess.run(["git", "checkout", "-q", "right"], cwd=r, check=True)
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", left_tip], cwd=r, check=True)
    commit(r, "main includes shared pr")
    right_parent = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", right_parent], cwd=r, check=True)
    subprocess.run(["git", "checkout", "-q", "right"], cwd=r, check=True)
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", left_parent], cwd=r, check=True)
    (r / "src/a.py").write_text(
        "def check():\n    main_line()\n    anchor()\n    shared_pr_line()\n"
    )
    commit(r, "train result")
    merge = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    bases = subprocess.check_output(
        ["git", "merge-base", "--all", left_parent, right_parent], cwd=r, text=True
    ).splitlines()
    return merge, bases


def _shared_line_bases_case(r: Path) -> tuple[str, tuple[str, ...]]:
    merge, bases = _criss_cross_line_case(r)
    assert len(bases) == 2
    base_sources = [
        subprocess.check_output(["git", "show", f"{base}:src/a.py"], cwd=r, text=True)
        for base in bases
    ]
    assert sum("shared_pr_line" in text for text in base_sources) == 1
    return merge, ()


def _conflicting_bases_case(r: Path) -> tuple[str, tuple[str, ...]]:
    def head() -> str:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()

    def write(value: int, extra: str = "") -> None:
        (r / "src/a.py").write_text(
            f"def f():\n    return {value}\n\n\ndef g():\n    anchor()\n{extra}"
        )

    def merge_in(other: str, value: int, extra: str = "") -> str:
        subprocess.run(
            ["git", "merge", "--no-ff", "--no-commit", other], cwd=r, capture_output=True, check=False
        )
        write(value, extra)
        commit(r, f"merge {other}")
        return head()

    repo(r)
    (r / "src").mkdir()
    write(0)
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "left"], cwd=r, check=True)
    write(1)
    commit(r, "left base")
    left_base = head()
    subprocess.run(["git", "checkout", "-qb", "right", "main"], cwd=r, check=True)
    write(2)
    commit(r, "right base")
    right_base = head()
    subprocess.run(["git", "checkout", "-q", "left"], cwd=r, check=True)
    branch = merge_in(right_base, 1, "    branch_only()\n")
    subprocess.run(["git", "checkout", "-q", "right"], cwd=r, check=True)
    main = merge_in(left_base, 2)
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", main], cwd=r, check=True)
    bases = subprocess.check_output(["git", "merge-base", "--all", branch, main], cwd=r, text=True)
    assert set(bases.split()) == {left_base, right_base}
    merge = merge_in(branch, 2)
    (r / "src/b.py").write_text("later = 1\n")
    commit(r, "later commit")
    return merge, ("--main-sha", main, "--final", head())


@pytest.mark.parametrize(
    ("case", "diagnostic"),
    [
        (_shared_line_bases_case, "src/a.py"),
        (_conflicting_bases_case, "merge bases conflict on src/a.py; using base "),
    ],
    ids=["shared line in one base", "bases conflict, final given"],
)
def test_criss_cross_base_view_keeps_real_loss_red(tmp_path: Path, case, diagnostic: str) -> None:
    merge, args = case(tmp_path)
    result = run(tmp_path, merge, *args)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "branch_only()" in result.stdout
    assert diagnostic in result.stdout


def test_train_with_shared_pr_uses_all_merge_bases() -> None:
    repo_root = Path(__file__).parents[1]
    merge = "2190c1d670ab3534507656c7be3d0ed326804428"
    main_parent = "8326c22af6f7aa8cb20e1583005d03dbe82334e3"
    present = subprocess.run(
        ["git", "cat-file", "-e", f"{merge}^{{commit}}"], cwd=repo_root, check=False
    )
    if present.returncode:
        if os.environ.get("CI"):
            raise AssertionError(f"historical commit {merge} is absent from the CI checkout")
        pytest.skip(f"historical commit {merge} is absent from this local checkout")
    bases = subprocess.check_output(
        ["git", "merge-base", "--all", f"{merge}^1", f"{merge}^2"],
        cwd=repo_root,
        text=True,
    ).splitlines()
    assert set(bases) == {
        "84189d472e5a3c771745cbbf4ddaf82ec7499f59",
        "c289d017bac5af939d4dbf3042df6039f3d59f34",
    }
    result = run(repo_root, merge, "--main-sha", main_parent, "--final", merge)
    assert result.returncode in {0, 1}
    assert ("clean merge" in result.stdout) or ("main deletion re-added" in result.stdout)


def test_pr_line_group_marker_requires_current_digest(tmp_path: Path) -> None:
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def check():\n    return 1\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("def check():\n    added = 2\n    return 1\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("def check():\n    return 1\n\nadded = 2\n")
    commit(r, "main")
    _set_origin_main(r)
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False)
    (r / "src/a.py").write_text("def check():\n    return 1\n")
    commit(r, "merge")
    result = run(r)
    line = next(line for line in result.stdout.splitlines() if ": pr-line " in line)
    name = line.split("pr-line ", 1)[1].split(":", 1)[0]
    owner, digest = name.rsplit("@", 1)
    marker = next(line for line in result.stdout.splitlines() if line.startswith("suggested override: "))
    printed = marker.removeprefix("suggested override: ")
    assert printed.startswith(f"merge-resolution: src/a.py pr-lines {owner}@")
    group = hashlib.sha256(f"{name}=added = 2".encode()).hexdigest()[:12]
    assert printed.split("@", 1)[1].split(" ", 1)[0] == group
    body = tmp_path / "body"
    body.write_text(
        f"{printed[:-8]}intentional\nmerge-resolution: src/a.py constant added -> intentional\n"
    )
    assert run(r, "--pr-body-file", str(body)).returncode == 0
    body.write_text(f"merge-resolution: src/a.py pr-lines {owner}@{digest} -> stale\n")
    assert run(r, "--pr-body-file", str(body)).returncode == 1


_TRAIN_HEAD_SHAPES = {
    "train-plain",
    "train-plain-newer",
    "train-plain-synced-pr",
    "train-plain-stacked-pr",
    "train-plain-wrong",
    "train-stacked-pr-carries-all-train-head",
}


@pytest.mark.parametrize(
    ("shape", "expected", "refusal"),
    [
        ("pr", 0, False),
        ("main-into-branch", 1, False),
        ("train-1", 0, False),
        ("train-older", 0, False),
        ("train-newer", 0, False),
        ("train-newer-wrong", None, True),
        ("train-plain", 0, False),
        ("train-plain-newer", 0, False),
        ("train-plain-synced-pr", 0, False),
        ("train-plain-stacked-pr", 0, False),
        ("train-plain-wrong", None, True),
        ("train-plain-no-train-head", None, True),
        ("pr-merges-pr-with-merge", None, True),
        ("train-stacked-pr-carries-all", None, True),
        ("train-stacked-pr-carries-all-train-head", 0, False),
        ("both", None, True),
        ("neither", None, True),
        ("wrong", None, True),
        ("right", 1, False),
        ("update-branch", 1, False),
    ],
)
def test_parent_selection_table(
    tmp_path: Path, shape: str, expected: int | None, refusal: bool
) -> None:
    args: tuple[str, ...] = ()
    if shape == "pr-merges-pr-with-merge" or shape.startswith("train-stacked"):
        r = repo(tmp_path)
        merge, p1, p2, loss = _branch_merge_case(r, shape)
    elif shape.startswith("train"):
        r = repo(tmp_path)
        merge, p1, p2, loss = _train_case(
            r,
            newer=shape in {"train-newer", "train-newer-wrong", "train-plain-newer"},
            depth=1 if shape == "train-1" else 2,
            plain=shape.startswith("train-plain"),
            synced_pr=shape == "train-plain-synced-pr",
            stacked_pr=shape == "train-plain-stacked-pr",
        )
    else:
        r = repo(tmp_path)
        merge, p1, p2, loss = _direct_case(
            r,
            into="branch"
            if shape in {"main-into-branch", "right", "wrong", "update-branch"}
            else "main",
            message="Merge branch 'main' into branch"
            if shape == "update-branch"
            else "merge",
        )
    if shape in _TRAIN_HEAD_SHAPES:
        # CI passes --train-head only for train/* head refs.
        args = ("--train-head", merge)
    if shape == "both":
        subprocess.run(
            ["git", "checkout", "-qb", "later", f"{merge}^1^"], cwd=r, check=True
        )
        (r / "later").write_text("later\n")
        commit(r, "later")
        subprocess.run(
            ["git", "merge", "--no-ff", "--no-edit", merge], cwd=r, check=True
        )
        subprocess.run(
            ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True
        )
    elif shape == "neither":
        subprocess.run(
            ["git", "checkout", "-qb", "unrelated", f"{merge}^1^"], cwd=r, check=True
        )
        (r / "unrelated").write_text("unrelated\n")
        commit(r, "unrelated")
        subprocess.run(
            ["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True
        )
    if shape in {"train-newer-wrong", "train-plain-wrong"}:
        args = (*args, "--main-sha", p2)
    elif shape == "wrong":
        # guard: this direct-shape refusal already held on 707549ed.
        args = ("--main-sha", p1)
        expected = None
        refusal = True
    elif shape == "right":
        args = ("--main-sha", p2)
    result = run(r, merge, *args)
    if refusal:
        assert result.returncode == 2
        if shape == "wrong":
            assert f"disagrees with the identified main parent {p2}" in result.stderr
            assert "main parent:" not in result.stdout
        elif shape in {"train-newer-wrong", "train-plain-wrong"}:
            assert f"disagrees with the identified main parent {p1}" in result.stderr
            assert "main parent:" not in result.stdout
        else:
            assert "cannot identify exactly one main parent" in result.stderr
    else:
        assert result.returncode == 1
        chosen = (p1, p2)[expected]
        assert f"main parent: {chosen}" in result.stdout
        assert loss in result.stdout


def _stacked_merge(tmp_path: Path) -> tuple[Path, str, str]:
    """A merge commit that drops main's newer(); its explanation lives in the base PR."""
    tmp_path.mkdir()
    r = repo(tmp_path)
    (r / "src").mkdir()
    (r / "src/a.py").write_text("def kept(): pass\n")
    commit(r, "base")
    subprocess.run(["git", "checkout", "-qb", "branch"], cwd=r, check=True)
    (r / "src/a.py").write_text("def kept(): pass\ndef branch(): pass\n")
    commit(r, "branch")
    subprocess.run(["git", "checkout", "-q", "main"], cwd=r, check=True)
    (r / "src/a.py").write_text("def kept(): pass\ndef newer(): pass\n")
    commit(r, "main")
    main_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=r, check=True)
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", "branch"], cwd=r, check=False)
    subprocess.run(["git", "checkout", "branch", "--", "src/a.py"], cwd=r, check=True)
    commit(r, "merge")
    merge_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r, text=True).strip()
    return r, merge_sha, main_sha


def _pull(number: int, body: str, **changes: str) -> dict:
    head_repo = changes.get("head_repo", "hwang2409/zeta")
    return {
        "number": number,
        "body": body,
        "user": {"login": changes.get("author", "hwang2409")},
        "base": {"ref": changes.get("base", "main"), "repo": {"full_name": "hwang2409/zeta"}},
        "head": {"repo": {"full_name": head_repo}},
        "state": changes.get("state", "open"),
        "merged_at": changes.get("merged_at"),
    }


OVERRIDE = "merge-resolution: src/a.py def newer -> dropped on purpose in #972"


# Each ignored row changes one field of the "base PR lends its line" row.
@pytest.mark.parametrize(
    ("case", "returncode", "expected"),
    [
        ("base PR lends its line", 0, "borrowed overrides: override lines from #972"),
        ("fork head", 1, "did not borrow overrides: no PR with a matching override line; skipped: #972 (fork head)"),
        ("other author", 1, "skipped: #972 (other author)"),
        ("base not main", 1, "skipped: #972 (base feature)"),
        ("closed without merge", 1, "skipped: #972 (closed without merge)"),
        ("merged lender", 0, "borrowed overrides: override lines from #972"),
        ("lookup for another commit", 1, "did not borrow overrides: lookup is for commit {main}, not {merge}"),
        ("api error 403", 1, "did not borrow overrides: PR lookup failed: gh api exit 1: API rate limit exceeded"),
        ("conflicting candidates", 1, "did not borrow overrides: conflicting override lines in #972, #973"),
    ],
)
def test_stacked_pr_borrows_override_from_base_pr(
    tmp_path: Path, case: str, returncode: int, expected: str
) -> None:
    r, merge_sha, main_sha = _stacked_merge(tmp_path / "repo")
    own = _pull(1056, "stacked on #972, no override lines here")
    pulls: object = [own, _pull(972, OVERRIDE)]
    lookup_commit, error = merge_sha, None
    if case == "fork head":
        pulls = [own, _pull(972, OVERRIDE, head_repo="someone/zeta")]
    elif case == "other author":
        pulls = [own, _pull(972, OVERRIDE, author="someone")]
    elif case == "base not main":
        pulls = [own, _pull(972, OVERRIDE, base="feature")]
    elif case == "closed without merge":
        pulls = [own, _pull(972, OVERRIDE, state="closed")]
    elif case == "merged lender":
        pulls = [own, _pull(972, OVERRIDE, state="closed", merged_at="2026-11-08T00:00:00Z")]
    elif case == "lookup for another commit":
        lookup_commit = main_sha
    elif case == "api error 403":
        pulls, error = {"message": "API rate limit exceeded", "status": "403"}, "gh api exit 1"
    elif case == "conflicting candidates":
        pulls = [own, _pull(972, OVERRIDE), _pull(973, OVERRIDE.replace("#972", "#973"))]
    body = tmp_path / "body.md"
    body.write_text(own["body"])
    lookup = tmp_path / "pulls.json"
    lookup.write_text(
        json.dumps({"commit": lookup_commit, "pr": 1056, "author": "hwang2409", "error": error, "pulls": pulls})
    )

    result = run(r, merge_sha, "--pr-body-file", str(body), "--borrow-file", str(lookup))

    assert expected.format(main=main_sha, merge=merge_sha) in result.stdout, result.stdout + result.stderr
    assert result.returncode == returncode, result.stdout + result.stderr
    if returncode:
        assert "newer" in result.stdout
