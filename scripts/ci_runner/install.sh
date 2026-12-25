#!/bin/sh
# Install the self-hosted macOS GitHub Actions runner for hwang2409/zeta (ZETA-583).
#
# Run once as an admin on the runner Mac:
#   sudo sh install.sh "<ssh public key line of the machine that registers the runner>"
#
# It creates the standard user `ghrunner` with its own primary group (not staff, not admin, no
# password, hidden), two runner folders in its home, the root-owned job hook, and one
# LaunchDaemon per runner that starts as soon as the runner is registered. It does not register
# the runners: registration needs a token, and the registering machine does it over ssh as
# ghrunner (see register below). Rerunning it is safe; it stops both runners first, which ends
# any job they are running.
#
# Register (from the machine with gh admin access; the token goes only to config.sh):
#   for n in 1 2; do gh api -X POST repos/hwang2409/zeta/actions/runners/registration-token --jq .token |
#     ssh ghrunner@<host> "IFS= read -r t; cd runner-$n && ./config.sh --unattended --replace \
#       --url https://github.com/hwang2409/zeta --name neenerpro-$n --labels zeta-neenerpro \
#       --work _work --token \"\$t\""; done
set -eu

user=ghrunner
id_number=550
home=/Users/$user
version=2.339.1
sha256=7858ee3f0b31047857e4d2a5ab1858ac57dc585152033cc3c806434376826962
hook_dir=/usr/local/libexec/zeta-ghrunner
here=$(cd "$(dirname "$0")" && pwd)
cd /

[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
[ $# = 1 ] && [ -n "$1" ] || { echo "usage: sudo sh install.sh '<ssh public key>'" >&2; exit 1; }
pubkey=$1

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
  dscl . -create /Users/$user UserShell /bin/zsh
  dscl . -create /Users/$user Password '*'
  dscl . -create /Users/$user IsHidden 1
fi
# The group exists only while Remote Login allows "only these users"; with "all users" any user may
# ssh in. Never create it: that would lock everyone else out of ssh.
if dscl . -read /Groups/com.apple.access_ssh >/dev/null 2>&1; then
  dseditgroup -o edit -a $user -t user com.apple.access_ssh
else
  echo "note: no com.apple.access_ssh group (Remote Login off or open to all users); not created"
fi

# Stop the runners first: no job (which runs as $user) may change $home while root writes in it.
for n in 1 2; do launchctl bootout system/dev.zeta.ghrunner.$n 2>/dev/null || true; done
# A job process can outlive its daemon (setsid, nohup, an ssh session): end every $user process.
pkill -9 -u $user 2>/dev/null || true
# $home belongs to $user, so root must not follow a link a job left there.
for path in $home $home/.ssh $home/.ssh/authorized_keys; do
  [ ! -L "$path" ] || { echo "refusing: $path is a symlink" >&2; exit 1; }
done
install -d -m 700 -o $user -g $user $home $home/.ssh
keyfile=$(mktemp /tmp/zeta-ghrunner-key.XXXXXX)
printf '%s\n' "no-port-forwarding,no-agent-forwarding,no-X11-forwarding $pubkey" > "$keyfile"
# install replaces the target file; it does not write through it.
install -S -m 600 -o $user -g $user "$keyfile" $home/.ssh/authorized_keys
rm -f "$keyfile"

install -d -m 755 -o root -g wheel $hook_dir
install -m 755 -o root -g wheel "$here/job_started.sh" $hook_dir/job_started.sh

tarball=$home/actions-runner-osx-arm64-$version.tar.gz
if [ ! -f "$tarball" ]; then
  sudo -u $user /usr/bin/curl -fsSL -o "$tarball.part" \
    "https://github.com/actions/runner/releases/download/v$version/actions-runner-osx-arm64-$version.tar.gz"
  echo "$sha256  $tarball.part" | shasum -a 256 -c -
  sudo -u $user mv "$tarball.part" "$tarball"
fi

for n in 1 2; do
  dir=$home/runner-$n
  if [ ! -x "$dir/run.sh" ]; then
    sudo -u $user mkdir -p "$dir"
    sudo -u $user tar -xzf "$tarball" -C "$dir"
  fi
  # A separate HOME and TMPDIR per runner: two jobs at once never share a cache, venv, or temp dir.
  sudo -u $user mkdir -p $home/home-$n $home/tmp-$n
  label=dev.zeta.ghrunner.$n
  plist=/Library/LaunchDaemons/$label.plist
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
  <array>
    <string>/bin/sh</string><string>-c</string>
    <string>until [ -f .runner ]; do sleep 30; done; exec ./run.sh</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>HOME</key><string>$home/home-$n</string>
    <key>TMPDIR</key><string>$home/tmp-$n/</string>
    <key>PATH</key><string>/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>ACTIONS_RUNNER_HOOK_JOB_STARTED</key><string>$hook_dir/job_started.sh</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
</dict>
</plist>
EOF
  chown root:wheel "$plist"
  chmod 644 "$plist"
  launchctl bootstrap system "$plist"
done

echo "--- checks (each must say what it expects)"
for group in staff admin; do
  printf 'member of %s (expect: not a member): ' $group
  dsmemberutil checkmembership -U $user -G $group
done
for path in /Users/*; do
  [ "$path" = $home ] || [ "$path" = /Users/Shared ] && continue
  if sudo -u $user /bin/ls "$path" >/dev/null 2>&1; then echo "READABLE by $user: $path (expect denied)"; else echo "denied: $path"; fi
done
launchctl print system/dev.zeta.ghrunner.1 | grep -E '^\s*state' || true
echo "done: now register the runners (see the top of this script)"
