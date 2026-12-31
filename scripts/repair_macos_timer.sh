#!/bin/sh
# Host timer for the protected main macOS revert controller (ZETA-639, `merge_gate.py repair-macos`).
#
# Deploy on the always-on host that runs the merge gate, as the admin whose gh login the gate uses:
#   1. a dedicated worktree that only follows origin/main, never edited by hand:
#        git -C ~/fun/zeta worktree add --detach ~/fun/zeta/.worktrees/repair-macos origin/main
#      it shares the gate state of every lane (<git-common-dir>/merge-gate), so the controller sees the same
#      receipts, queue, and locks as each `merge_gate.py run`.
#   2. a crontab entry every 3 minutes (the shared 180 s GitHub poll budget; one pass makes a bounded set of reads):
#        */3 * * * * /bin/sh ~/fun/zeta/.worktrees/repair-macos/scripts/repair_macos_timer.sh ~/fun/zeta/.worktrees/repair-macos
#      a timer, not a merge, starts every pass, so a red main with no later merge or a crashed pass is picked up.
#   3. off switch: remove the crontab line. Revert PRs already open stay ordinary PRs; close one to stop it.
#
# Reentrancy: this script's lock dir serialises the worktree update; the pass itself takes repair.lock (a flock
# a killed pass frees), so an overlapping tick exits at once. A pass never waits for CI and never takes the merge
# lock; the gate run it starts for a revert PR is detached and holds its own pr lock.
# The worktree only moves forward to origin/main; a dirty tree or a checked-out branch stops the timer (logged), so
# the controller never runs code that is not on main. Logs: ~/Library/Logs/zeta-merge-gate/repair-macos.log.
set -u
wt=${1:?usage: repair_macos_timer.sh <worktree that follows origin/main>}
dir=$HOME/Library/Logs/zeta-merge-gate
lock=$dir/repair-timer.lock
mkdir -p "$dir" || exit 1
exec >> "$dir/repair-macos.log" 2>&1
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) repair-timer: $*"; }
# A lock older than 10 minutes belongs to a tick that died before its trap ran.
find "$lock" -maxdepth 0 -mmin +10 -exec rmdir {} \; 2>/dev/null
mkdir "$lock" 2>/dev/null || exit 0
trap 'rmdir "$lock"' EXIT
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin

if git -C "$wt" symbolic-ref -q HEAD >/dev/null; then
  log "$wt has a branch checked out; it must be detached at origin/main"; exit 1
fi
if [ -n "$(git -C "$wt" status --porcelain --untracked-files=no)" ]; then
  log "$wt has local edits; not running"; exit 1
fi
git -C "$wt" fetch -q origin main || { log "git fetch failed; next tick retries"; exit 0; }
if ! git -C "$wt" merge-base --is-ancestor HEAD origin/main; then
  log "$wt is not an ancestor of origin/main; not running"; exit 1
fi
git -C "$wt" checkout -q --detach origin/main || { log "checkout of origin/main failed"; exit 1; }
# a child, not exec: the EXIT trap must run to remove the lock dir, or every later tick exits at mkdir
cd "$wt" && python3 scripts/merge_gate.py repair-macos
