#!/bin/bash
# host-wide cap on concurrent local test runs (pytest, vitest, bun test, test-pr.sh) across all projects.
# interface (binding, 2026-12-30): zeta test-pr.sh (ZETA-632) and ggen depend on this slot dir and format
# (test-slots/slot.N/{pid,cmd}, default 3 slots). tell the zeta project before changing either.
# the mini has 10 cores and 16 GB and also runs the live services; unbounded parallel runs drove load to 30
# with 0% idle and heavy memory compression (NM-308 audit). this wrapper waits for one of N slots, runs the
# command, and frees the slot on exit (also on kill: a slot whose pid is gone is reclaimed).
# usage: test-slot.sh [-n slots] <command...>     (default slots: $TEST_SLOTS or 3)
#        test-slot.sh status
# keep xdist at -n 4 or less inside a slot; never -n auto on this host.
set -uo pipefail
D="$HOME/.zeta/scratch/neenmachine/local-ci/test-slots"
mkdir -p "$D"
slots=${TEST_SLOTS:-3}
if [[ "${1:-}" == "-n" ]]; then slots=$2; shift 2; fi
if [[ "${1:-}" == "status" || $# -eq 0 ]]; then
  for f in "$D"/slot.*; do [[ -d "$f" ]] || continue
    pid=$(cat "$f/pid" 2>/dev/null); kill -0 "$pid" 2>/dev/null && echo "$(basename "$f"): pid $pid $(cat "$f/cmd" 2>/dev/null)"
  done; exit 0
fi
held=""
claim() {
  for i in $(seq 1 "$slots"); do
    s="$D/slot.$i"
    if mkdir "$s" 2>/dev/null; then echo $$ > "$s/pid"; echo "$PWD: $*" | cut -c1-200 > "$s/cmd"; held="$s"; return 0; fi
    pid=$(cat "$s/pid" 2>/dev/null)
    # reclaim a slot whose owner died (pid file written right after mkdir; give a fresh slot 5 s)
    if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then rm -rf "$s"
    elif [[ -z "$pid" && $(( $(date +%s) - $(stat -f %m "$s") )) -gt 5 ]]; then rm -rf "$s"; fi
  done
  return 1
}
waited=0
until claim "$@"; do
  (( waited % 60 == 0 )) && echo "test-slot: all $slots slots busy, waiting ($waited s)" >&2
  sleep 2; waited=$((waited + 2))
done
trap 'rm -rf "$held"' EXIT
trap 'exit 130' INT TERM
"$@"
