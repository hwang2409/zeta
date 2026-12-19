#!/bin/sh
# Build ZetaComputer.app from helpers/macos-computer (macOS only, Command Line Tools swiftc).
#
#   sh scripts/build-computer-helper.sh [--out DIR] [--identity NAME]
#
# Builds a release binary, stages DIR/ZetaComputer.app (default:
# helpers/macos-computer/.build/stage), and signs it only when --identity names a
# code-signing identity (the user's local self-signed certificate). It never installs,
# launches, or grants anything: `zeta computer install` moves the bundle into place.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
package="$root/helpers/macos-computer"
out="$package/.build/stage"
identity=""
while [ $# -gt 0 ]; do
  case "$1" in
    --out) out=$2; shift 2 ;;
    --identity) identity=$2; shift 2 ;;
    *) echo "usage: $0 [--out DIR] [--identity NAME]" >&2; exit 2 ;;
  esac
done

[ "$(uname -s)" = Darwin ] || { echo "build-computer-helper: macOS only" >&2; exit 2; }

swift build -c release --package-path "$package" --product ZetaComputer
binary="$(swift build -c release --package-path "$package" --show-bin-path)/ZetaComputer"

app="$out/ZetaComputer.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp "$binary" "$app/Contents/MacOS/ZetaComputer"
cp "$package/Info.plist" "$app/Contents/Info.plist"
plutil -lint "$app/Contents/Info.plist" >/dev/null

if [ -n "$identity" ]; then
  codesign --force --sign "$identity" --identifier dev.zeta.computer-helper --options runtime "$app"
  codesign --verify --strict "$app"
fi
echo "$app"
