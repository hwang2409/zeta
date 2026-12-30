#!/bin/sh
# System prerequisites for zeta on GitHub Actions runners.
set -eu

if command -v rg >/dev/null 2>&1; then
  rg --version
  exit 0
fi

case "${RUNNER_OS:-}" in
  Linux)
    sudo apt-get update -q
    sudo apt-get install -y ripgrep
    rg --version
    ;;
  macOS)
    # Use the runner's job temp directory, not Homebrew or a shared cache.
    # Digests come from the upstream 15.1.0 release metadata; review on upgrade.
    version=15.1.0
    case "${RUNNER_ARCH:-}" in
      ARM64) arch=aarch64; digest=378e973289176ca0c6054054ee7f631a065874a352bf43f0fa60ef079b6ba715 ;;
      X64) arch=x86_64; digest=64811cb24e77cac3057d6c40b63ac9becf9082eedd54ca411b475b755d334882 ;;
      *) echo "unsupported macOS runner architecture: ${RUNNER_ARCH:-unset}" >&2; exit 1 ;;
    esac
    : "${RUNNER_TEMP:?missing GitHub Actions job temp directory}" "${GITHUB_PATH:?missing GitHub Actions path file}"
    tool_dir=$(mktemp -d "$RUNNER_TEMP/zeta-ripgrep.XXXXXXXX")
    release="ripgrep-$version-$arch-apple-darwin"
    archive="$tool_dir/$release.tar.gz"
    trap 'rm -f "$archive"' EXIT
    curl -q --fail --silent --show-error --location --proto '=https' \
      --connect-timeout 15 --max-time 90 --retry 2 \
      --output "$archive" "https://github.com/BurntSushi/ripgrep/releases/download/$version/$release.tar.gz"
    printf '%s  %s\n' "$digest" "$archive" | shasum -a 256 -c -
    tar -xOzf "$archive" "$release/rg" > "$tool_dir/rg"
    chmod 700 "$tool_dir/rg"
    "$tool_dir/rg" --version
    printf '%s\n' "$tool_dir" >> "$GITHUB_PATH"
    ;;
  *) echo "runner prerequisite missing: install ripgrep" >&2; exit 1 ;;
esac
