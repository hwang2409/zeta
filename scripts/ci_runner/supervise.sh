#!/bin/sh
# Supervisor of the self-hosted macOS runner (ZETA-583). cron runs it every minute (install.sh).
# It starts the runner when it is not running, inside the sandbox, at low priority, with a clean
# environment. It keeps disk use bounded: below min_free_gib free on / it stops an idle runner (the
# workflows then fall back to GitHub-hosted runners), and once an hour it trims old runner logs and
# a large uv cache. It logs only changes.
set -u
root=$HOME/ci-runner
min_free_gib=25
max_cache_kib=$((3 * 1024 * 1024))
lock=$root/tmp/supervise.lock

# A lock older than 10 minutes belongs to a supervisor that died.
find "$lock" -maxdepth 0 -mmin +10 -exec rmdir {} \; 2>/dev/null
mkdir "$lock" 2>/dev/null || exit 0
trap 'rmdir "$lock"' EXIT
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

free_gib=$(df -g / | awk 'NR == 2 {print $4}')
running=0
pgrep -f "$root/runner/bin/Runner.Listener" >/dev/null && running=1
busy=0
pgrep -f "$root/runner/bin/Runner.Worker" >/dev/null && busy=1

if [ "$free_gib" -lt "$min_free_gib" ]; then
  if [ $running = 1 ] && [ $busy = 0 ]; then
    pkill -f "$root/runner/bin/Runner" && log "stopped the idle runner: ${free_gib} GiB free < ${min_free_gib}"
  fi
  exit 0
fi

if [ "$(date +%M)" = 00 ] && [ $busy = 0 ]; then
  find "$root/runner/_diag" -type f -mtime +7 -delete 2>/dev/null
  cache_kib=$(du -sk "$root/home/.cache" 2>/dev/null | awk '{print $1}')
  if [ "${cache_kib:-0}" -gt "$max_cache_kib" ]; then
    rm -rf "$root/home/.cache" && log "removed the job cache (${cache_kib} KiB)"
  fi
  if [ -f "$root/log/runner.log" ] && [ "$(wc -c < "$root/log/runner.log")" -gt 10485760 ]; then
    mv "$root/log/runner.log" "$root/log/runner.log.old"
  fi
fi

[ $running = 1 ] && exit 0
[ -f "$root/runner/.runner" ] || { log "not registered: run install.sh"; exit 0; }
cd "$root/runner" || exit 1
env -i HOME="$root/home" TMPDIR="$root/tmp/" PATH=/usr/bin:/bin:/usr/sbin:/sbin LANG=en_US.UTF-8 \
  ACTIONS_RUNNER_HOOK_JOB_STARTED="$root/etc/job_started.sh" \
  /usr/bin/nohup /usr/bin/nice -n 10 /usr/bin/sandbox-exec -f "$root/etc/runner.sb" ./run.sh \
  >> "$root/log/runner.log" 2>&1 < /dev/null &
log "started the runner (pid $!, ${free_gib} GiB free)"
