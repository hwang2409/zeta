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

Both shards of each macOS run can run sequentially on a self-hosted runner (ZETA-583, ZETA-639): one runner, `neenmachine-mini`,
labels `self-hosted, macOS, ARM64, zeta-mini`, on the always-on Mac mini, one job at a time, as the
standard macOS user `ghrunner`. The admin runs one root command once, with the registration token
on stdin:
`gh api -X POST repos/hwang2409/zeta/actions/runners/registration-token --jq .token | sudo sh scripts/ci_runner/install.sh`;
`sudo sh scripts/ci_runner/install.sh uninstall` removes everything. The repository variable
`MACOS_RUNNER` selects it; unset or `hosted`, every macOS job runs on `macos-latest`. A crontab
entry of that admin runs `supervise.sh` every minute with the admin's `gh` login: `self-hosted`
while the repository variable `MACOS_RUNNER_ENABLED` is exactly `1`, the runner is running and
idle, and `/` has at least 25 GiB free, `hosted` otherwise, so a run waits for the runner only in
the minute before the supervisor notices.

Bring-up (a new or reinstalled runner takes no PR or main job until a proof run passes):

```
install (admin, sudo, token on stdin)
  -> gh workflow run ci-macos-main.yml --ref main -f self_hosted=true
     wait for green: both shards on the self-hosted runner, so `ps` and the telemetry tests pass as ghrunner
  -> gh variable set MACOS_RUNNER_ENABLED --body 1      (on)
off: gh variable set MACOS_RUNNER_ENABLED --body 0      (supervise.sh publishes hosted within a minute)
```

The proof run never falls back to hosted: `fallback.py` skips manual dispatches, so shard 2 waits
for shard 1 on the one runner. The proof run has a separate concurrency group so a push to main
cannot replace a pending proof. Keep scheduling disabled until both shards pass on the mini in
attempt 1. To repeat a proof, dispatch a new run: every rerun (attempt 2 or later) uses hosted
runners. Outside a proof, when `MACOS_RUNNER=self-hosted`, both shards of a member PR or push to
main also target the self-hosted runner in attempt 1 and execute sequentially on the one runner.

| job | `MACOS_RUNNER=self-hosted` | unset or other |
| --- | --- | --- |
| `ci-macos-label.yml`, PR from a branch of this repository, both shards, attempt 1 | self-hosted | `macos-latest` |
| `ci-macos-label.yml`, PR from a fork | `macos-latest` | `macos-latest` |
| `ci-macos-main.yml`, push to main, both shards, attempt 1 | self-hosted | `macos-latest` |
| `ci-macos-main.yml`, manual dispatch on main with `self_hosted` true (proof run), both shards, attempt 1 | self-hosted | self-hosted |
| `ci-macos-main.yml`, other manual dispatch | `macos-latest` | `macos-latest` |
| any rerun (attempt 2 or later) | `macos-latest` | `macos-latest` |

```
launchd (system) -- dev.zeta.ghrunner --> /Users/ghrunner/runner/run.sh   (user ghrunner, nice 10, low-priority IO)
                                            HOME=/Users/ghrunner/home, TMPDIR=/Users/ghrunner/tmp/, jobs in runner/_work
                                            hooks: /usr/local/libexec/zeta-ghrunner/job_started.sh, job_completed.sh (root-owned)
cron (admin)   -- every minute ----------> /usr/local/libexec/zeta-ghrunner/supervise.sh -> gh variable set MACOS_RUNNER
```

The LaunchDaemon starts at boot without a login (FileVault is off on the Mac mini) and restarts the
runner when it exits. `ghrunner` has its own group, no password, no shell, and is hidden; it is not
in `staff` or `admin`. Isolation is Unix permissions only: the admin's home is mode 750, so
`ghrunner` cannot read `~/.zeta`, checkouts, or the keychain, and it cannot write the root-owned
hooks. A volume with ownership disabled (for example a USB disk under `/Volumes`) is not protected
by permissions, and neither is a folder whose mode lets other users read it; `install.sh` prints
which homes and volumes `ghrunner` can list. The job-completed hook removes the job cache (`$HOME/.cache`) when it is over 3 GiB.

GitHub has no fallback from an offline or busy self-hosted runner: a job waits up to 24 hours.
Because both shards share the single sequential runner (one job at a time), the second shard queues
while the first runs. `ci-macos-fallback.yml` (every 5 minutes, running `scripts/ci_runner/fallback.py`)
never cancels a run while any self-hosted shard of that same run is `in_progress`, and time spent
waiting behind a sibling of the same run does not count toward the 15-minute threshold: once a
self-hosted sibling has completed, a queued self-hosted shard's remaining wait is measured from
`max(job.created_at, sibling.completed_at)`. It also never cancels or retries a run that already has
a `failure` or `timed_out` job (neither on active fallback nor stranded repair), so a real test
failure is never rerun into a false green or hidden by whole-run cancellation; if the runner stays
unavailable for 24 hours, GitHub cancels only the unacquired queued job and the aggregate check
still runs and fails red. When the Mac dies or stays unavailable and a queued self-hosted job waits
over 15 minutes with no self-hosted sibling `in_progress` and no failed/timed-out job, `fallback.py`
cancels the run and reruns its failed jobs, which then run on `macos-latest` in attempt 2
(preserving any shard that already passed); a run superseded by a newer commit on its branch or a
closed PR is only cancelled.
The merge gate waits on a run the fallback cancelled (it never reruns it itself) and reads its rerun's result.

Fork safety does not rest on the workflow: a fork PR runs its own copy of the workflow files and
can change `runs-on`. The runner's job-started hook (`scripts/ci_runner/job_started.sh`, root-owned
in `/usr/local/libexec/zeta-ghrunner`) fails every job before its first step unless it is a push to main or a
`pull_request` whose head repository is this one, in one of the two macOS workflows, or a manual
dispatch of `ci-macos-main.yml` on main (dispatch needs write access). Fork PR
workflows also need a maintainer's approval (fork PR approval policy: all external contributors).
The hook does not guard against same-repo code: a job can change the runner folder and `ghrunner`'s home for later jobs.
Only branches of this repository (write access) are trusted.
