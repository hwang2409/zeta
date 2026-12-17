"""Regenerate or check the installer section in README from release/config.toml."""

import argparse
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
START = '<!-- BEGIN GENERATED INSTALL -->\n'
END = '<!-- END GENERATED INSTALL -->\n'


def section():
    base = tomllib.loads((ROOT / 'release/config.toml').read_text())['public_base_url']
    return f'''## install zeta

The installer supports macOS 11 or later and glibc Linux 2.28 or later on
arm64 and x86-64. It needs the system shell and download tools, not Git,
Python, uv, or sudo.

Hosting is not open yet. When releases are available, set `release` to the
release ID, download its immutable installer from the trusted release origin,
then run it:

```sh
release='<release-id>'
curl -fSLo install.sh "{base}/releases/$release/install.sh" && sh install.sh
```

Use `sh install.sh repair` to retry with the same release. To update or switch
back, run the immutable installer for the release you want. An existing zeta
from another installer must be removed first. If the installer prints a PATH
command, run it in your shell; the installer does not edit shell profiles.

The installer publishes `~/.local/bin/zeta`, keeps releases and its receipt
in `~/.local/share/zeta-install`, and keeps verified archives in
`~/.cache/zeta-install`. It ignores XDG path overrides. All operations use the
same lock, `~/.zeta-installer.lock`, and wait up to 300 seconds.

Run `sh install.sh uninstall` to remove the install and its cache. It keeps
shared directories, the lock, and all zeta accounts, credentials, and sessions.

Then run `zeta` in a terminal. First-run setup lets you log in to Claude or
Codex, choose a saved account, or connect to Ollama. For scripted or headless
setup, see [accounts](docs/accounts.md#first-run).
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    readme = ROOT / 'README.md'
    old = readme.read_text()
    before, rest = old.split(START)
    _, after = rest.split(END)
    new = before + START + section() + END + after
    if args.check:
        if old != new:
            parser.exit(1, 'README install section is out of sync; run scripts/release/sync_install_docs.py\n')
    else:
        readme.write_text(new)


if __name__ == '__main__':
    main()
