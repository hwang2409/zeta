#!/bin/sh
set -eu

root=$(git rev-parse --show-toplevel)
cd "$root"
record=
args=
while [ "$#" -gt 0 ]; do
    case "$1" in
        --record)
            [ "$#" -ge 2 ] || { echo "test-pr: --record needs a path" >&2; exit 2; }
            record=$2
            shift 2
            ;;
        --record=*)
            record=${1#*=}
            shift
            ;;
        *)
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
    trap 'rm -rf -- "$scratch"' EXIT
    trap 'exit 1' HUP INT TERM
    export HOME="$scratch/home" ZETA_HOME="$scratch/home/.zeta" TMUX_TMPDIR="$scratch/home/tmux"
    unset TMUX TMUX_PANE
    mkdir -m 700 "$HOME" "$ZETA_HOME" "$TMUX_TMPDIR" || exit $?
    # Isolated stdlib only: validate before uv can import project or plugin code.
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

imported=$(isolated uv run python -c 'import zeta; print(zeta.__file__)')
source=$(cd "$root/src" && pwd -P)
case "$(realpath "$imported")" in
    "$source"/*) ;;
    *)
        echo "test-pr: refusing: zeta imports from $imported, outside $source" >&2
        exit 2
        ;;
esac

head=$(git rev-parse HEAD)
dirty_digest=$( {
    git diff HEAD
    git ls-files --others --exclude-standard -- tests | while IFS= read -r file; do
        printf '\n--- %s ---\n' "$file"
        cat "$file"
    done
} | sha256sum | cut -d' ' -f1 )

changed=$( {
    git diff --diff-filter=ACMRTUXB --name-only "$(git merge-base origin/main HEAD)"
    git diff --diff-filter=ACMRTUXB --name-only
    git ls-files --others --exclude-standard -- tests
} | awk '$0 ~ "^tests/.*test_[^/]*[.]py$"' | sort -u )

if [ -n "$args" ]; then
    targets=$(printf '%s\n' "$args" | sed '/^$/d')
elif [ -n "$changed" ]; then
    targets=$changed
else
    targets=
fi

{
    printf 'head sha: %s\n' "$head"
    printf 'dirty-tree digest: %s\n' "$dirty_digest"
    printf 'zeta.__file__: %s\n' "$imported"
    printf 'record: %s\n' "$record"
} >"$record"

if [ -z "$targets" ]; then
    echo "test-pr: no changed tests; no tests run"
    printf 'result: no changed tests; no tests run\n' >>"$record"
    exit 0
fi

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
        [ "${status:-0}" -eq 0 ] || exit "$status"
        exit 1
    fi
    {
        printf '\nrun: %s\ncounts: ' "$label"
        grep -Eo '[0-9]+ (passed|failed|skipped|xfailed|xpassed|error|errors)' "$capture/output" |
            awk '{printf "%s ", $0} END {if (!NR) printf "not reported"; print ""}'
        printf 'exit code: %s\n' "$status"
    } >>"$record"
    if [ "$status" -ne 0 ]; then
        echo "test-pr: failed: $label (exit $status)" >&2
        exit "$status"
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
    run "file $1 (all changed tests)" uv run pytest -q "$1"
else
    for target do
        run "file $target" uv run pytest -q "$target"
    done
    run "all changed tests" uv run pytest -q "$@"
fi
echo "test-pr: passed"
