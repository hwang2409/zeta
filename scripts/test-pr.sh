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

isolated() (
    scratch=$(mktemp -d /tmp/zeta-test-pr.XXXXXXXX) || exit $?
    scratch=$(cd "$scratch" && pwd -P) || exit $?
    trap 'rm -rf -- "$scratch"' EXIT
    trap 'exit 1' HUP INT TERM
    # TMPDIR here makes pytest's basetemp die with the trap; /tmp keeps AF_UNIX paths short.
    export HOME="$scratch/home" ZETA_HOME="$scratch/home/.zeta" TMUX_TMPDIR="$scratch/home/tmux" TMPDIR="$scratch/tmp"
    # What `uv run` set: tests that spawn a bare `python` must get this venv.
    export VIRTUAL_ENV="$root/.venv" PATH="$root/.venv/bin:$PATH"
    unset TMUX TMUX_PANE
    mkdir -m 700 "$HOME" "$ZETA_HOME" "$TMUX_TMPDIR" "$TMPDIR" || exit $?
    # Isolated stdlib only: validate before the venv can import project or plugin code.
    python3 -I -S - <<'PY' || exit $?
import os
import pwd
from pathlib import Path

real_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve(strict=True)
for name in ("HOME", "ZETA_HOME", "TMUX_TMPDIR"):
    if Path(os.environ[name]).resolve(strict=True).is_relative_to(real_home):
        raise SystemExit(f"test-pr: refusing: {name} resolves inside the login home")
PY
    "$@"
)

# The main checkout's venv can be the editable install every live zeta session imports.
[ "$(cd "$(git rev-parse --git-common-dir)" && pwd -P)" != "$(cd "$root" && pwd -P)/.git" ] ||
    { echo "test-pr: refusing: $root is the main checkout; run from a worktree under .worktrees/ so uv sync cannot rewrite the shared venv" >&2; exit 2; }
# Sync under the real HOME: isolation hides uv's cache and managed Pythons.
env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT uv sync --locked --quiet ||
    { echo "test-pr: refusing: uv sync --locked failed (is uv.lock out of date with pyproject.toml?)" >&2; exit 2; }
python="$root/.venv/bin/python"
imported=$(isolated "$python" -c 'import zeta; print(zeta.__file__)') ||
    { echo "test-pr: refusing: cannot import zeta with $python" >&2; exit 2; }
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

run() (
    label=$1
    shift
    capture=$(mktemp -d /tmp/zeta-test-pr-output.XXXXXXXX)
    trap 'rm -rf -- "$capture"' EXIT
    trap 'exit 1' HUP INT TERM
    printf '\ncommand: isolated %s\n' "$*" | tee -a "$record"
    # POSIX sh reports tee's status for the pipeline, so save pytest's separately.
    tee_status=0
    {
        status=0
        isolated "$@" || status=$?
        printf '%s\n' "$status" >"$capture/status"
    } 2>&1 | tee -a "$record" "$capture/output" || tee_status=$?
    if ! IFS= read -r status <"$capture/status" || [ "$tee_status" -ne 0 ]; then
        echo "test-pr: incomplete capture: $label" >&2
        exit 1
    fi
    {
        printf '\nrun: %s\ncounts: ' "$label"
        grep -Eo '[0-9]+ (passed|failed|skipped|xfailed|xpassed|error|errors)' "$capture/output" |
            awk '{printf "%s ", $0} END {if (!NR) printf "not reported"; print ""}'
        printf 'pytest exit %s\n' "$status"
    } >>"$record"
    if [ "$status" -ne 0 ]; then
        echo "test-pr: failed: $label (pytest exit $status)" >&2
        exit 1
    fi
)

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
