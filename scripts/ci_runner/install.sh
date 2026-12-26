#!/bin/sh
# Install the self-hosted macOS GitHub Actions runner for hwang2409/zeta (ZETA-583) on this Mac,
# as the current user, with no sudo. Run it from a zeta checkout:
#   sh scripts/ci_runner/install.sh            install or repair, register when needed
#   sh scripts/ci_runner/install.sh uninstall  stop, unregister, remove the cron entry and the folder
#
# Layout (everything in one folder, outside ~/.zeta and every zeta checkout):
#   ~/ci-runner/etc     sandbox profile, job hook, supervisor; jobs cannot write here
#   ~/ci-runner/runner  the GitHub runner; jobs run in runner/_work
#   ~/ci-runner/home    HOME of every job; ~/ci-runner/tmp is TMPDIR
#   ~/ci-runner/log     supervisor and runner output
# One runner (one job at a time). A user crontab entry runs etc/supervise.sh every minute: cron
# starts at boot without a login, so the runner comes back after a reboot. The runner and every job
# run inside etc/runner.sb (sandbox-exec): no access to the user's home outside ~/ci-runner, to
# /Volumes, to the keychain, to TCC, or to Apple events. The registration token goes from gh to
# config.sh through the environment; it is never printed.
set -eu

repo=hwang2409/zeta
name=neenmachine-mini
labels=zeta-mini
version=2.339.1
sha256=7858ee3f0b31047857e4d2a5ab1858ac57dc585152033cc3c806434376826962
root=$HOME/ci-runner
here=$(cd "$(dirname "$0")" && pwd)
marker="# zeta-ci-runner"

[ "$(id -u)" != 0 ] || { echo "run as the user, not root" >&2; exit 1; }
case "$root/" in
  "$HOME/.zeta/"* | "$HOME/fun/zeta/"*) echo "refusing: $root is inside ~/.zeta or ~/fun/zeta" >&2; exit 1 ;;
esac

stop_runner() {
  crontab -l 2>/dev/null | grep -v "$marker" | crontab - || true
  pkill -f "$root/runner/bin/Runner" 2>/dev/null || true
}

if [ "${1:-}" = uninstall ]; then
  stop_runner
  gh variable set MACOS_RUNNER -R "$repo" --body hosted
  if [ -f "$root/runner/.runner" ]; then
    ACTIONS_RUNNER_INPUT_TOKEN=$(gh api -X POST "repos/$repo/actions/runners/remove-token" --jq .token) \
      sh -c 'cd "$1" && ./config.sh remove' sh "$root/runner"
  fi
  rm -rf "$root"
  echo "removed the runner, its cron entry, and $root"
  exit 0
fi
[ $# = 0 ] || { echo "usage: sh install.sh [uninstall]" >&2; exit 1; }

mkdir -p "$root"
chmod 700 "$root"
# The new profile and hook must apply: stop the runner (this ends a running job); the supervisor
# starts it again at the end of this script.
pkill -f "$root/runner/bin/Runner" 2>/dev/null || true
n=0
while pgrep -f "$root/runner/bin/Runner" >/dev/null && [ $n -lt 30 ]; do sleep 1; n=$((n + 1)); done
mkdir -p "$root/runner" "$root/home" "$root/tmp" "$root/log"
# etc is replaced whole: a stale hook or profile never survives a reinstall.
rm -rf "$root/etc.new"
mkdir "$root/etc.new"
cp "$here/job_started.sh" "$here/supervise.sh" "$root/etc.new/"
sed "s|@HOME@|$HOME|g" "$here/runner.sb" > "$root/etc.new/runner.sb"
chmod 555 "$root/etc.new"/*
chmod 555 "$root/etc.new"
[ ! -d "$root/etc" ] || { chmod -R u+w "$root/etc"; rm -rf "$root/etc"; }
mv "$root/etc.new" "$root/etc"

if [ ! -x "$root/runner/run.sh" ]; then
  tarball="$root/tmp/actions-runner-$version.tar.gz"
  /usr/bin/curl -fsSL -o "$tarball" \
    "https://github.com/actions/runner/releases/download/v$version/actions-runner-osx-arm64-$version.tar.gz"
  echo "$sha256  $tarball" | shasum -a 256 -c -
  tar -xzf "$tarball" -C "$root/runner"
  rm -f "$tarball"
fi

if [ ! -f "$root/runner/.runner" ]; then
  # Registration runs inside the same sandbox as the runner, with a clean environment.
  token=$(gh api -X POST "repos/$repo/actions/runners/registration-token" --jq .token)
  env -i HOME="$root/home" TMPDIR="$root/tmp/" PATH=/usr/bin:/bin:/usr/sbin:/sbin \
    ACTIONS_RUNNER_INPUT_TOKEN="$token" \
    /usr/bin/sandbox-exec -f "$root/etc/runner.sb" /bin/sh -c \
    'cd "$1" && ./config.sh --unattended --replace --url "https://github.com/$2" --name "$3" --labels "$4" --work _work' \
    sh "$root/runner" "$repo" "$name" "$labels"
  token=
fi

entry="* * * * * /bin/sh $root/etc/supervise.sh >> $root/log/supervise.log 2>&1 $marker"
{ crontab -l 2>/dev/null | grep -v "$marker" || true; echo "$entry"; } | crontab -
/bin/sh "$root/etc/supervise.sh" >> "$root/log/supervise.log" 2>&1
sleep 5

echo "--- checks"
crontab -l | grep -q "$marker" && echo "cron entry: present"
pgrep -f "$root/runner/bin/Runner.Listener" >/dev/null && echo "runner: running" || echo "runner: NOT running (see $root/log)"
for path in "$HOME/.zeta" "$HOME/Documents" /Volumes; do
  if /usr/bin/sandbox-exec -f "$root/etc/runner.sb" /bin/ls "$path" >/dev/null 2>&1; then
    echo "READABLE in the sandbox: $path (expect denied)"
  else
    echo "denied in the sandbox: $path"
  fi
done
gh api "repos/$repo/actions/runners" --jq ".runners[] | select(.name == \"$name\") | \"github: \\(.name) \\(.status) busy=\\(.busy) labels=\\([.labels[].name] | join(\",\"))\""
