# zeta

my agent harness.

<!-- BEGIN GENERATED INSTALL -->
## install zeta

The installer supports macOS 11 or later and glibc Linux 2.28 or later on
arm64 and x86-64. It needs the system shell and download tools, not Git,
Python, uv, or sudo.

Hosting is not open yet. When releases are available, set `release` to the
release ID, download its immutable installer from the trusted release origin,
then run it:

```sh
release='<release-id>'
curl -fSLo install.sh "https://zeta.invalid/releases/$release/install.sh" && sh install.sh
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

Then log in with `zeta login anthropic --account default` or
`zeta login codex --account default`.
<!-- END GENERATED INSTALL -->

You can also run `zeta` in a terminal to log in to Claude or Codex, choose a
saved account, or connect to Ollama. For scripted or headless setup, see
[accounts](docs/accounts.md#first-run).
