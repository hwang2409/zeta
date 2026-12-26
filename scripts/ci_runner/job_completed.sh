#!/bin/sh
# Job-completed hook of the self-hosted macOS runner (ZETA-583). The runner runs it as ghrunner
# after every job (ACTIONS_RUNNER_HOOK_JOB_COMPLETED). It keeps the job cache bounded: when
# $HOME/.cache (uv and pip caches) is over 3 GiB, it removes it. install.sh copies it to a
# root-owned folder, so a job cannot change it.
set -u
max_kib=$((3 * 1024 * 1024))
cache_kib=$(du -sk "$HOME/.cache" 2>/dev/null | awk '{print $1}')
if [ "${cache_kib:-0}" -gt "$max_kib" ]; then
  rm -rf "$HOME/.cache" && echo "removed the job cache (${cache_kib} KiB)"
fi
exit 0
