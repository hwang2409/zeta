#!/bin/sh
set -eu

usage() {
    cat <<'USAGE'
usage: sh scripts/test-pr.sh [--plan] [--record PATH] [TEST_PATH[::NODE]...]

Sync this worktree's .venv (uv sync --locked), run focused tests with its
python after an import check, and write a record under
${ZETA_TEST_RECORD_DIR:-~/.zeta/scratch/test-runs}. With no TEST_PATH, select
each test file under tests/ or src/**/tests/ that the branch changed (since the
origin/main merge base, uncommitted, or untracked), run each alone, then all
together. Explicit TEST_PATHs replace that selection and must exist.

Every run writes a JSON plan next to the record (RECORD minus .txt plus
.plan.json): {"head", "dirty", "dirty_tree_digest", "status",
"targets": [{"path", "reason"}]}.

  --plan         print the plan JSON and exit; run no tests
  --record PATH  write the record to PATH

exit codes:
  0  tests passed, or nothing changed
  1  tests failed: pytest exited nonzero (the record keeps "pytest exit N")
  2  refused: run from the main checkout, uv sync failed, wrong zeta import,
     bad option, or a missing explicit path
  3  no behavioral target selected: non-test files changed, no test changed
USAGE
}

root=$(git rev-parse --show-toplevel)
cd "$root"
tab=$(printf '\t')
record=
plan_only=
args=
while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --plan)
            plan_only=1
            shift
            ;;
        --record)
            [ "$#" -ge 2 ] || { echo "test-pr: --record needs a path" >&2; exit 2; }
            record=$2
            shift 2
            ;;
        --record=*)
            record=${1#*=}
            shift
            ;;
        -*)
            echo "test-pr: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            # Fail before the import check and pytest: a missing path is a contract error.
            [ -e "${1%%::*}" ] || { echo "test-pr: explicit path not found: $1" >&2; exit 2; }
            args="$args
$1"
            shift
            ;;
    esac
done

if [ -z "$record" ]; then
    branch=$(git branch --show-current | tr '/' '-')
    if [ -z "$branch" ]; then
        branch=$(basename "$(git rev-parse --show-toplevel)")
    fi
    short_head=$(git rev-parse --short HEAD)
    timestamp=$(date -u +%Y%m%dT%H%M%SZ)
    record="${ZETA_TEST_RECORD_DIR:-$HOME/.zeta/scratch/test-runs}/$branch-$short_head-$timestamp-$$.txt"
fi
mkdir -p "$(dirname "$record")"

session_tmp=
active_cmd=
active_tee=
in_launch=
caught_signal=

cleanup() {
    [ -n "${session_tmp:-}" ] || return 0
    chmod -R u+rwx -- "$session_tmp" 2>/dev/null || true
    rm -rf -- "$session_tmp" 2>/dev/null || true
    session_tmp=
}

kill_owned_group() {
    pid=$1
    # Each isolated command owns its own session/process group (pgid == pid, distinct
    # from the runner and caller). Signal both -pid and pid directly so the narrow
    # pre-setsid launch window is also covered without ever signaling our own group.
    kill -TERM -- "-$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
    tries=0
    while [ "$tries" -lt 20 ]; do
        if ! kill -0 -- "-$pid" 2>/dev/null && ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        # Re-signal the group in case setsid() completed right after the first signal.
        kill -TERM -- "-$pid" 2>/dev/null || true
        sleep 0.05
        tries=$((tries + 1))
    done
    if kill -0 -- "-$pid" 2>/dev/null || kill -0 "$pid" 2>/dev/null; then
        kill -KILL -- "-$pid" 2>/dev/null || true
        kill -KILL "$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
    tries=0
    while kill -0 -- "-$pid" 2>/dev/null && [ "$tries" -lt 20 ]; do
        kill -KILL -- "-$pid" 2>/dev/null || true
        sleep 0.05
        tries=$((tries + 1))
    done
}

handle_signal() {
    sig=$1
    trap '' HUP INT TERM QUIT
    trap - EXIT
    if [ -n "${active_cmd:-}" ]; then
        kill_owned_group "$active_cmd"
        active_cmd=
    fi
    if [ -n "${active_tee:-}" ]; then
        kill -TERM "$active_tee" 2>/dev/null || true
        wait "$active_tee" 2>/dev/null || true
        active_tee=
    fi
    cleanup
    trap - "$sig"
    kill -s "$sig" "$$"
}

on_signal() {
    sig=$1
    if [ -n "${in_launch:-}" ]; then
        caught_signal=$sig
        return 0
    fi
    handle_signal "$sig"
}

trap cleanup EXIT
trap 'on_signal HUP' HUP
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal QUIT' QUIT

isolated() {
    scratch=$1
    shift
    # Establish an isolated session/process group (pgid == pid) and prepare/validate
    # private homes using stdlib-only Python before execing the target command directly.
    exec python3 -I -S -c '
import os
import pwd
import sys
from pathlib import Path

if os.getpgrp() != os.getpid():
    os.setsid()

scratch = Path(sys.argv[1])
root = Path(sys.argv[2])
cmd = sys.argv[3:]

scratch.mkdir(mode=0o700)
home = scratch / "home"
zeta_home = home / ".zeta"
tmux_tmpdir = home / "tmux"
tmpdir = scratch / "tmp"
for directory in (home, zeta_home, tmux_tmpdir, tmpdir):
    directory.mkdir(mode=0o700)

real_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve(strict=True)
for name, directory in (
    ("HOME", home),
    ("ZETA_HOME", zeta_home),
    ("TMUX_TMPDIR", tmux_tmpdir),
):
    if directory.resolve(strict=True).is_relative_to(real_home):
        raise SystemExit(f"test-pr: refusing: {name} resolves inside the login home")

venv = root / ".venv"
venv_bin = str(venv / "bin")
path_env = os.environ.get("PATH", "")
os.environ.update(
    {
        "HOME": str(home),
        "ZETA_HOME": str(zeta_home),
        "TMUX_TMPDIR": str(tmux_tmpdir),
        "TMPDIR": str(tmpdir),
        "VIRTUAL_ENV": str(venv),
        "PATH": f"{venv_bin}:{path_env}" if path_env else venv_bin,
        "ZETA_TEST_TCC_GUARD": "1",
    }
)
tests_dir = root / "tests"
if tests_dir.is_dir():
    existing = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = f"{tests_dir}:{existing}" if existing else str(tests_dir)
os.environ.pop("TMUX", None)
os.environ.pop("TMUX_PANE", None)

try:
    os.execvp(cmd[0], cmd)
except FileNotFoundError as exc:
    sys.stderr.write(f"test-pr: {cmd[0]}: {exc.strerror}\n")
    raise SystemExit(127)
except PermissionError as exc:
    sys.stderr.write(f"test-pr: {cmd[0]}: {exc.strerror}\n")
    raise SystemExit(126)
' "$scratch" "$root" "$@"
}

# The main checkout's venv can be the editable install every live zeta session imports.
[ "$(cd "$(git rev-parse --git-common-dir)" && pwd -P)" != "$(cd "$root" && pwd -P)/.git" ] ||
    { echo "test-pr: refusing: $root is the main checkout; run from a worktree under .worktrees/ so uv sync cannot rewrite the shared venv" >&2; exit 2; }
# Sync under the real HOME: isolation hides uv's cache and managed Pythons.
env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT uv sync --locked --quiet ||
    { echo "test-pr: refusing: uv sync --locked failed (is uv.lock out of date with pyproject.toml?)" >&2; exit 2; }
session_tmp=$(mktemp -d /tmp/zeta-test-pr.XXXXXXXX) || exit $?
session_tmp=$(cd "$session_tmp" && pwd -P) || exit $?
python="$root/.venv/bin/python"
import_dir="$session_tmp/i"
import_out="$session_tmp/import.out"
in_launch=1
isolated "$import_dir" "$python" -c 'import zeta; print(zeta.__file__)' >"$import_out" &
active_cmd=$!
in_launch=
if [ -n "$caught_signal" ]; then
    handle_signal "$caught_signal"
fi
import_status=0
wait "$active_cmd" || import_status=$?
active_cmd=
imported=$(cat "$import_out")
chmod -R u+rwx -- "$import_dir" 2>/dev/null || true
rm -rf -- "$import_dir" "$import_out"
if [ "$import_status" -ne 0 ]; then
    echo "test-pr: refusing: cannot import zeta with $python" >&2
    exit 2
fi
source=$(cd "$root/src" && pwd -P)
case "$(realpath "$imported")" in
    "$source"/*) ;;
    *)
        echo "test-pr: refusing: zeta imports from $imported, outside $source" >&2
        exit 2
        ;;
esac

head=$(git rev-parse HEAD)
dirty_files=$( {
    git diff HEAD --name-only
    git ls-files --others --exclude-standard -- tests src
} )
dirty_digest=$( {
    git diff HEAD
    git ls-files --others --exclude-standard -- tests src | while IFS= read -r file; do
        printf '\n--- %s ---\n' "$file"
        cat "$file"
    done
} | sha256sum | cut -d' ' -f1 )

reason() { awk -v reason="$1" '{print $0 "\t" reason}'; }
test_target='^(src/.+/)?tests/.*test_[^/]*[.]py$'
non_test_changes=
if [ -n "$args" ]; then
    planned=$(printf '%s\n' "$args" | sed '/^$/d' | reason "explicit path")
else
    base=$(git merge-base origin/main HEAD) || { echo "test-pr: no origin/main merge base" >&2; exit 2; }
    planned=$( {
        git diff --diff-filter=ACMRTUXB --name-only "$base" | reason "changed since origin/main merge base"
        git diff --diff-filter=ACMRTUXB --name-only | reason "uncommitted change"
        git ls-files --others --exclude-standard -- tests src | reason "untracked test file"
    } | awk -F "$tab" -v target="$test_target" '$1 ~ target && !seen[$1]++' | sort -t "$tab" -k1,1 )
    # Untracked non-test files are scratch, not a branch change. Test helpers
    # (conftest.py, tests/support/) are not targets, so they count here.
    non_test_changes=$(git diff --name-only "$base" | grep -Ev "$test_target" || true)
fi
targets=$(printf '%s\n' "$planned" | cut -f1 | sed '/^$/d')

if [ -n "$targets" ]; then
    status=selected
elif [ -n "$non_test_changes" ]; then
    status=no_behavioral_target
else
    status=no_changes
fi

plan=${record%.txt}.plan.json
printf '%s\n' "$planned" | python3 -I -S -c '
import json, sys
head, dirty, digest, status = sys.argv[1:]
targets = [dict(zip(("path", "reason"), line.split("\t", 1))) for line in sys.stdin.read().splitlines() if line]
print(json.dumps({"head": head, "dirty": dirty == "1", "dirty_tree_digest": digest, "status": status, "targets": targets}, indent=2))
' "$head" "$([ -n "$dirty_files" ] && echo 1 || echo 0)" "$dirty_digest" "$status" >"$plan"

{
    printf 'head sha: %s\n' "$head"
    printf 'dirty-tree digest: %s\n' "$dirty_digest"
    printf 'zeta.__file__: %s\n' "$imported"
    printf 'record: %s\n' "$record"
    printf 'plan: %s\n' "$plan"
} >"$record"

if [ -n "$plan_only" ]; then
    cat "$plan"
    printf 'result: plan only (%s); no tests run\n' "$status" >>"$record"
    [ "$status" != no_behavioral_target ] || exit 3
    exit 0
fi

case $status in
    no_changes)
        echo "test-pr: no changed tests; no tests run"
        printf 'result: no changed tests; no tests run\n' >>"$record"
        exit 0
        ;;
    no_behavioral_target)
        echo "test-pr: no behavioral target selected: non-test files changed but no test file changed; pass test paths explicitly" >&2
        printf 'result: no behavioral target selected; no tests run\n' >>"$record"
        exit 3
        ;;
esac

run_seq=0
run() {
    label=$1
    shift
    run_seq=$((run_seq + 1))
    run_dir="$session_tmp/r$run_seq"
    mkdir -m 700 "$run_dir" || exit $?
    fifo="$run_dir/pipe"
    mkfifo "$fifo" || exit $?
    printf '\ncommand: isolated %s\n' "$*" | tee -a "$record"
    # Stream through a FIFO so top-level wait gets pytest's exact exit code and
    # remains interruptible by catchable signals for reliable group/temp cleanup.
    in_launch=1
    tee -a "$record" "$run_dir/output" <"$fifo" &
    active_tee=$!
    if [ -n "$caught_signal" ]; then
        in_launch=
        handle_signal "$caught_signal"
    fi
    isolated "$run_dir/s" "$@" >"$fifo" 2>&1 &
    active_cmd=$!
    in_launch=
    if [ -n "$caught_signal" ]; then
        handle_signal "$caught_signal"
    fi
    cmd_status=0
    wait "$active_cmd" || cmd_status=$?
    active_cmd=
    tee_status=0
    wait "$active_tee" || tee_status=$?
    active_tee=
    if [ "$tee_status" -ne 0 ]; then
        chmod -R u+rwx -- "$run_dir" 2>/dev/null || true
        rm -rf -- "$run_dir"
        echo "test-pr: incomplete capture: $label" >&2
        exit 1
    fi
    {
        printf '\nrun: %s\ncounts: ' "$label"
        grep -Eo '[0-9]+ (passed|failed|skipped|xfailed|xpassed|error|errors)' "$run_dir/output" |
            awk '{printf "%s ", $0} END {if (!NR) printf "not reported"; print ""}'
        printf 'pytest exit %s\n' "$cmd_status"
    } >>"$record"
    chmod -R u+rwx -- "$run_dir" 2>/dev/null || true
    rm -rf -- "$run_dir"
    if [ "$cmd_status" -ne 0 ]; then
        echo "test-pr: failed: $label (pytest exit $cmd_status)" >&2
        exit 1
    fi
}

set --
while IFS= read -r target; do
    [ -n "$target" ] || continue
    set -- "$@" "$target"
done <<EOF
$targets
EOF
if [ "$#" -eq 1 ]; then
    run "file $1 (all changed tests)" "$python" -m pytest -q "$1"
else
    for target do
        run "file $target" "$python" -m pytest -q "$target"
    done
    run "all changed tests" "$python" -m pytest -q "$@"
fi
echo "test-pr: passed"
