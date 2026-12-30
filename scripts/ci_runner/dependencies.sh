#!/bin/sh
# System prerequisites for zeta on GitHub Actions runners.
set -eu

if ! command -v rg >/dev/null 2>&1; then
  if [ "${RUNNER_ENVIRONMENT:-}" = self-hosted ]; then
    echo "runner prerequisite missing: install ripgrep and put rg on the runner user's PATH" >&2
    exit 1
  fi
  case "${RUNNER_OS:-}" in
    Linux) sudo apt-get update -q; sudo apt-get install -y ripgrep ;;
    macOS) HOMEBREW_NO_AUTO_UPDATE=1 brew install ripgrep ;;
    *) echo "runner prerequisite missing: install ripgrep" >&2; exit 1 ;;
  esac
fi
rg --version
