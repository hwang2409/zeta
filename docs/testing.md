# Testing

Production provider names are `claude`, `codex`, and `ollama`. Unit tests inject
deterministic backends through the runtime backend-factory seam.

External UI harnesses that must launch `zeta serve` can set the test-only
`ZETA_TEST_SCRIPTED_PROVIDER=1` environment variable and select any real provider
and model from the catalog. The server then uses a deterministic echo backend
while retaining that real provider and model in protocol data. This variable is
not a supported user configuration surface.

## weekly session cost report

Run `uv run python scripts/bench/session_cost_report.py --since <iso-time> --until <iso-time>` once a week. Add `--json` for machine-readable output; the script reads sessions only and makes no model calls.

## self-hosted macOS runner

Shard 1 of each macOS run can run on a self-hosted runner (ZETA-583): one runner, `neenmachine-mini`,
labels `self-hosted, macOS, ARM64, zeta-mini`, on the always-on Mac mini, as the Mac's user, one job
at a time. `sh scripts/ci_runner/install.sh` sets it up and registers it with a token from `gh`;
`install.sh uninstall` removes it. The repository variable `MACOS_RUNNER` selects it; unset or
`hosted`, every macOS job runs on `macos-latest`. The runner's supervisor sets the variable every
minute: `self-hosted` while the runner is running and idle, `hosted` while it is busy, stopped, or
short of disk, so a run waits for the runner only in the minute before the supervisor notices.
Shard 2 and every rerun (attempt 2 or later) always run hosted.

| job | `MACOS_RUNNER=self-hosted` | unset or other |
| --- | --- | --- |
| `ci-macos-label.yml`, PR from a branch of this repository, shard 1, attempt 1 | self-hosted | `macos-latest` |
| `ci-macos-label.yml`, PR from a fork | `macos-latest` | `macos-latest` |
| `ci-macos-main.yml`, push to main, shard 1, attempt 1 | self-hosted | `macos-latest` |
| `ci-macos-main.yml`, manual dispatch | `macos-latest` | `macos-latest` |

Everything lives in `~/ci-runner` (outside `~/.zeta` and every checkout). A user crontab entry runs
`~/ci-runner/etc/supervise.sh` every minute; cron starts at boot without a login, so the runner
survives a reboot. The supervisor starts the runner at `nice 10` inside the sandbox profile
`scripts/ci_runner/runner.sb` with a clean environment (`HOME=~/ci-runner/home`, no Homebrew on
`PATH`). The profile denies the rest of the home folder (`~/.zeta`, checkouts, TCC-protected
folders, keychain files), `/Volumes`, writes to `~/ci-runner/etc`, TCC and data-protection keychain
services, and Apple events, so a job cannot cause a permission prompt. Below 25 GiB free on `/` the
supervisor stops the idle runner.

GitHub has no fallback from an offline or busy self-hosted runner: a job waits up to 24 hours.
When the Mac dies after a run picked the runner, `ci-macos-fallback.yml` (every 5 minutes, running
`scripts/ci_runner/fallback.py`) cancels the run once its self-hosted job has waited over 15 minutes
and reruns its failed jobs, which then run hosted.
The merge gate waits on a run the fallback cancelled (it never reruns it itself) and reads its rerun's result.

Fork safety does not rest on the workflow: a fork PR runs its own copy of the workflow files and
can change `runs-on`. The runner's job-started hook (`scripts/ci_runner/job_started.sh`, in
`~/ci-runner/etc`) fails every job before its first step unless it is a push to main or a
`pull_request` whose head repository is this one, in one of the two macOS workflows. Fork PR
workflows also need a maintainer's approval (fork PR approval policy: all external contributors).
The hook does not guard against same-repo code: a job can change the runner folder for later jobs.
Only branches of this repository (write access) are trusted.
