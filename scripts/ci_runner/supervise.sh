#!/bin/sh
# Publisher of MACOS_RUNNER for the self-hosted macOS runner (ZETA-583). A crontab entry of the
# admin who ran install.sh runs it every minute, with that admin's gh login. It sets the repository
# variable MACOS_RUNNER to `self-hosted` while the repository variable MACOS_RUNNER_ENABLED is
# exactly 1 (the bring-up gate and off switch, docs/testing.md), the ghrunner runner is running and
# idle, / has at least min_free_gib free, and the 5-minute load average is below 1.5 times the CPU
# count, and to `hosted` otherwise, so a new macOS run picks the self-hosted runner only when it can
# start at once on a host that is not overloaded: a starved job fails timing tests that pass on
# hosted runners (2026-12-30: load 51 on 10 CPUs made two tests 6-20x slower).
# ci-macos-fallback.yml covers a runner that dies after a run picked it. The LaunchDaemon
# dev.zeta.ghrunner keeps the runner itself running. It logs only changes, to
# ~/Library/Logs/zeta-ci-runner/supervise.log.
set -u
repo=hwang2409/zeta
min_free_gib=25
runner=/Users/ghrunner/runner/bin
dir=$HOME/Library/Logs/zeta-ci-runner
lock=$dir/supervise.lock

[ "$(id -u)" != 0 ] || { echo "run as the admin with the gh login, not root" >&2; exit 1; }
mkdir -p "$dir" || exit 1
exec >> "$dir/supervise.log" 2>&1
# A lock older than 10 minutes belongs to a supervisor that died.
find "$lock" -maxdepth 0 -mmin +10 -exec rmdir {} \; 2>/dev/null
mkdir "$lock" 2>/dev/null || exit 0
trap 'rmdir "$lock"' EXIT
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

# Set MACOS_RUNNER to $1 when it changed, and every 15 minutes in case someone else changed it.
publish() {
  state_file=$dir/macos-runner-var
  if [ "$(cat "$state_file" 2>/dev/null)" = "$1" ] && [ -z "$(find "$state_file" -mmin +15 2>/dev/null)" ]; then
    return
  fi
  if gh variable set MACOS_RUNNER -R "$repo" --body "$1" >/dev/null 2>&1; then
    [ "$(cat "$state_file" 2>/dev/null)" = "$1" ] || log "MACOS_RUNNER=$1"
    echo "$1" > "$state_file"
  else
    log "could not set MACOS_RUNNER=$1"
  fi
}

export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin
free_gib=$(df -g / | awk 'NR == 2 {print $4}')
# Load average and CPU count as integers; any read error reads as busy.
load5=$(sysctl -n vm.loadavg 2>/dev/null | awk '$3 ~ /^[0-9]+(\.[0-9]+)?$/ {printf "%d", $3}')
cpus=$(sysctl -n hw.ncpu 2>/dev/null)
# Any error reading the gate reads as off.
enabled=$(gh variable get MACOS_RUNNER_ENABLED -R "$repo" 2>/dev/null) || enabled=
if [ "$enabled" = 1 ] && pgrep -u ghrunner -f "$runner/Runner.Listener" >/dev/null &&
  ! pgrep -u ghrunner -f "$runner/Runner.Worker" >/dev/null &&
  [ "${free_gib:-0}" -ge "$min_free_gib" ] && [ -n "$load5" ] && [ "${cpus:-0}" -gt 0 ] &&
  [ $((load5 * 2)) -lt $((cpus * 3)) ]; then
  publish self-hosted
else
  publish hosted
fi
