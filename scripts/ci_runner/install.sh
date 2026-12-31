#!/bin/sh
# Install the self-hosted macOS GitHub Actions runner for hwang2409/zeta (ZETA-583) on this Mac.
#
# Run once as an admin from a zeta checkout; the registration token goes on stdin:
#   gh api -X POST repos/hwang2409/zeta/actions/runners/registration-token --jq .token | sudo sh scripts/ci_runner/install.sh
# Rerun with an empty stdin (`sudo sh scripts/ci_runner/install.sh < /dev/null`) to repair an
# already registered runner. Remove everything (the remove token is optional; without it, delete
# the runner in the repository settings):
#   gh api -X POST repos/hwang2409/zeta/actions/runners/remove-token --jq .token | sudo sh scripts/ci_runner/install.sh uninstall
#
# It creates the standard user `ghrunner` with its own primary group (not staff, not admin, no
# password, hidden, no shell), the runner in /Users/ghrunner/runner, a root-owned hook folder,
# and the LaunchDaemon dev.zeta.ghrunner, which starts the runner at boot without a login. Jobs
# run as ghrunner; Unix permissions keep them out of the other users' homes. A crontab entry of
# the admin who ran sudo runs supervise.sh every minute to publish MACOS_RUNNER with that admin's
# gh login; it stays `hosted` until the repository variable MACOS_RUNNER_ENABLED is 1, which is set
# after the proof run passes (docs/testing.md, bring-up). Rerunning it is safe; it stops the
# runner first, which ends a running job. The token is never printed or put on a command line.
set -eu

repo=hwang2409/zeta
name=neenmachine-mini
labels=zeta-mini
user=ghrunner
id_number=550
home=/Users/$user
dir=$home/runner
label=dev.zeta.ghrunner
plist=/Library/LaunchDaemons/$label.plist
version=2.339.1
sha256=7858ee3f0b31047857e4d2a5ab1858ac57dc585152033cc3c806434376826962
hook_dir=/usr/local/libexec/zeta-ghrunner
marker="# zeta-ci-runner"
here=$(cd "$(dirname "$0")" && pwd)
cd /

[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
operator=${SUDO_USER:-}
[ -n "$operator" ] && [ "$operator" != root ] || { echo "run with sudo from the admin account that has the gh login" >&2; exit 1; }
mode=install
case "$#:${1:-}" in
  0:) ;;
  1:uninstall) mode=uninstall ;;
  *) echo "usage: <token> | sudo sh install.sh [uninstall]" >&2; exit 1 ;;
esac

token=
if [ ! -t 0 ]; then IFS= read -r token || true; fi

# Run "$@" as $user with a clean environment; stdin passes through.
as_runner() {
  sudo -u $user env -i HOME=$home/home TMPDIR=$home/tmp/ PATH=/usr/bin:/bin:/usr/sbin:/sbin "$@"
}

# $1: config.sh arguments after the token. The token goes to config.sh only through its stdin
# and then ACTIONS_RUNNER_INPUT_TOKEN, never through argv.
config() {
  printf '%s\n' "$token" | as_runner /bin/sh -c \
    'cd "$1" && IFS= read -r ACTIONS_RUNNER_INPUT_TOKEN && export ACTIONS_RUNNER_INPUT_TOKEN && shift && exec ./config.sh "$@" < /dev/null' \
    sh "$dir" "$@"
}

remove_cron() {
  { crontab -u "$operator" -l 2>/dev/null | grep -v "$marker" || true; } | crontab -u "$operator" -
}

# Stop the runner first: no job (which runs as $user) may change $home while root writes in it.
launchctl bootout system/$label 2>/dev/null || true
# A job process can outlive its daemon (setsid, nohup): end every $user process.
if dscl . -read /Users/$user >/dev/null 2>&1; then
  pkill -9 -u $user 2>/dev/null || true
  n=0
  while pgrep -u $user >/dev/null && [ $n -lt 30 ]; do sleep 1; n=$((n + 1)); done
fi
# $home belongs to $user, so root must not follow a link a job left there.
for path in $home $dir $home/home $home/tmp; do
  [ ! -L "$path" ] || { echo "refusing: $path is a symlink" >&2; exit 1; }
done

if [ $mode = uninstall ]; then
  rm -f "$plist"
  remove_cron
  sudo -u "$operator" -H env PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin \
    gh variable set MACOS_RUNNER -R $repo --body hosted >/dev/null 2>&1 ||
    echo "could not set MACOS_RUNNER; run: gh variable set MACOS_RUNNER -R $repo --body hosted"
  if [ -n "$token" ] && [ -f "$dir/.runner" ]; then
    config remove
  else
    echo "not unregistered: delete runner $name in the repository settings"
  fi
  rm -rf "$hook_dir"
  for deny in /usr/lib/cron/cron.deny /usr/lib/cron/at.deny; do
    [ ! -f "$deny" ] || sed -i '' "/^$user\$/d" "$deny"
  done
  dscl . -delete /Users/$user 2>/dev/null || true
  dscl . -delete /Groups/$user 2>/dev/null || true
  rm -rf "$home"
  echo "removed the runner, its LaunchDaemon, the cron entry, the user $user, and $home"
  exit 0
fi

if ! dscl . -read /Groups/$user >/dev/null 2>&1; then
  dscl . -list /Groups PrimaryGroupID | awk '{print $2}' | grep -qx $id_number && { echo "gid $id_number is taken" >&2; exit 1; }
  dscl . -create /Groups/$user
  dscl . -create /Groups/$user PrimaryGroupID $id_number
  dscl . -create /Groups/$user Password '*'
fi
if ! dscl . -read /Users/$user >/dev/null 2>&1; then
  dscl . -list /Users UniqueID | awk '{print $2}' | grep -qx $id_number && { echo "uid $id_number is taken" >&2; exit 1; }
  dscl . -create /Users/$user
  dscl . -create /Users/$user UniqueID $id_number
  dscl . -create /Users/$user PrimaryGroupID $id_number
  dscl . -create /Users/$user RealName "GitHub Actions runner"
  dscl . -create /Users/$user NFSHomeDirectory $home
  dscl . -create /Users/$user UserShell /usr/bin/false
  dscl . -create /Users/$user Password '*'
  dscl . -create /Users/$user IsHidden 1
fi
install -d -m 700 -o $user -g $user $home
install -d -m 700 -o $user -g $user $dir $home/home $home/tmp
# No job may schedule work that outlives it (and could swap a folder for a link between the checks).
for deny in /usr/lib/cron/cron.deny /usr/lib/cron/at.deny; do
  grep -qx $user "$deny" 2>/dev/null || echo $user >> "$deny"
done
for path in $home $dir $home/home $home/tmp; do
  [ ! -L "$path" ] || { echo "refusing: $path is a symlink" >&2; exit 1; }
done

# The hook folder is replaced whole and owned by root: jobs cannot change a hook or the supervisor.
rm -rf "$hook_dir"
install -d -m 755 -o root -g wheel "$hook_dir"
for script in job_started.sh job_completed.sh supervise.sh; do
  install -m 755 -o root -g wheel "$here/$script" "$hook_dir/$script"
done

if [ ! -x "$dir/run.sh" ]; then
  tarball=$home/tmp/actions-runner-$version.tar.gz
  as_runner /usr/bin/curl -fsSL -o "$tarball" \
    "https://github.com/actions/runner/releases/download/v$version/actions-runner-osx-arm64-$version.tar.gz"
  echo "$sha256  $tarball" | shasum -a 256 -c -
  as_runner /usr/bin/tar -xzf "$tarball" -C "$dir"
  as_runner /bin/rm -f "$tarball"
fi

if [ -n "$token" ]; then
  # config.sh refuses a configured folder; --replace takes over the name on GitHub.
  as_runner /bin/rm -f "$dir/.runner" "$dir/.credentials" "$dir/.credentials_rsaparams"
  config --unattended --replace --url "https://github.com/$repo" --name $name --labels $labels --work _work
elif [ ! -f "$dir/.runner" ]; then
  echo "not registered and no token on stdin; usage is at the top of this script" >&2
  exit 1
fi
token=

cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$label</string>
  <key>UserName</key><string>$user</string>
  <key>GroupName</key><string>$user</string>
  <key>WorkingDirectory</key><string>$dir</string>
  <key>ProgramArguments</key>
  <array><string>$dir/run.sh</string></array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>HOME</key><string>$home/home</string>
    <key>TMPDIR</key><string>$home/tmp/</string>
    <key>PATH</key><string>/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>ACTIONS_RUNNER_HOOK_JOB_STARTED</key><string>$hook_dir/job_started.sh</string>
    <key>ACTIONS_RUNNER_HOOK_JOB_COMPLETED</key><string>$hook_dir/job_completed.sh</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>ProcessType</key><string>Standard</string>
  <key>Nice</key><integer>10</integer>
</dict>
</plist>
EOF
chown root:wheel "$plist"
chmod 644 "$plist"
launchctl bootstrap system "$plist"

entry="* * * * * /bin/sh $hook_dir/supervise.sh $marker"
{ crontab -u "$operator" -l 2>/dev/null | grep -v "$marker" || true; echo "$entry"; } | crontab -u "$operator" -
sleep 5

echo "--- checks (each line says what it expects)"
for group in staff admin; do
  printf 'member of %s (expect: not a member): ' $group
  dsmemberutil checkmembership -U $user -G $group
done
for path in /Users/*; do
  [ "$path" = $home ] || [ "$path" = /Users/Shared ] && continue
  if sudo -u $user /bin/ls "$path" >/dev/null 2>&1; then echo "READABLE by $user: $path (expect denied)"; else echo "denied: $path (expect denied)"; fi
done
# A volume with ownership disabled (for example a USB disk) is open to every user.
for path in /Volumes/*; do
  [ -e "$path" ] && [ ! -L "$path" ] || continue
  if sudo -u $user /bin/ls "$path" >/dev/null 2>&1; then
    echo "LISTABLE by $user: $path (permissions do not protect it; expect only volumes without private data)"
  else
    echo "not listable by $user: $path"
  fi
done
printf 'cron entry of %s (expect: present): ' "$operator"
crontab -u "$operator" -l 2>/dev/null | grep -q "$marker" && echo present || echo MISSING
printf 'daemon %s (expect: state = running): ' $label
launchctl print system/$label 2>/dev/null | awk '$1 == "state" {print; found = 1} END {if (!found) print "NOT LOADED"}'
[ ! -d "/Users/$operator/ci-runner" ] ||
  echo "note: /Users/$operator/ci-runner is the old runner folder; stop it (pkill -f /Users/$operator/ci-runner/runner/bin/Runner) and delete it"
echo "MACOS_RUNNER: set by the cron entry within a minute; log: /Users/$operator/Library/Logs/zeta-ci-runner/supervise.log"
echo "next: gh workflow run ci-macos-main.yml --ref main -f self_hosted=true; when green: gh variable set MACOS_RUNNER_ENABLED --body 1 (docs/testing.md)"
