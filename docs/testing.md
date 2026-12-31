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

## macOS on PRs

macOS is optimistic (ZETA-639): `scripts/merge_gate.py run` merges on the required checks and `merge resolution`
and never waits for PR macOS, whatever the PR's labels. PR macOS (`ci-macos-label.yml`: the platform subset plus
the PR's changed test files) runs only when the merge gate requests it, as advisory signal: the gate adds the
`macos-run` label, which runs it on the current head (ZETA-643). A push and the `macos` label start nothing, so the
few macOS slots stay free for main macOS and the required Linux jobs. Main runs the full macOS suite after each merge; a red main macOS names the
PRs in its range and holds PRs that change a failing test file until main is green again, unless the PR head's own
macOS check is green at that moment. When that head has no macOS result, the gate starts one (it re-adds the
label, once per head) and exits 1; re-run it after macOS is green.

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
idle, `/` has at least 25 GiB free, and the 5-minute load average is below 1.5 times the CPU
count, `hosted` otherwise, so a run waits for the runner only in the minute before the supervisor
notices, and a busy host sends jobs to hosted runners instead of running them starved. The guard
acts only when a job starts; load that rises during a job can still slow it.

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
launchd (system) -- dev.zeta.ghrunner --> /Users/ghrunner/runner/run.sh   (user ghrunner, nice 10, normal IO priority)
                                            HOME=/Users/ghrunner/home, TMPDIR=/Users/ghrunner/tmp/, jobs in runner/_work
                                            hooks: /usr/local/libexec/zeta-ghrunner/job_started.sh, job_completed.sh (root-owned)
cron (admin)   -- every minute ----------> /usr/local/libexec/zeta-ghrunner/supervise.sh -> gh variable set MACOS_RUNNER
```

The daemon keeps normal IO priority and QoS (`ProcessType Standard`, no `LowPriorityIO`): with
throttled IO a job's cold Python startups stall behind any sustained disk writer on the host, and
timing tests then fail that pass on hosted runners (2026-12-30, ZETA-583). `Nice 10` and the
supervisor's load check keep the host usable.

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
`max(job.created_at, sibling.completed_at)`. When the Mac dies or stays unavailable and a queued
self-hosted job waits over 15 minutes with no self-hosted sibling `in_progress`, `fallback.py`
cancels the run and falls back to `macos-latest` in attempt 2 (a run superseded by a newer commit
on its branch or a closed PR is only cancelled): if no job has failed or timed out, it calls
`rerun-failed-jobs` (preserving any shard that already passed); if a sibling already has a
`failure` or `timed_out` conclusion, it reruns only the cancelled queued shard job
(`actions/jobs/{id}/rerun`, never `rerun-failed-jobs`), so the red shard keeps its result and the
aggregate check reruns red. Stranded cancelled runs are repaired the same way.
Main verification in the merge gate waits on a run the fallback cancelled (it never reruns it itself) and reads its rerun's result.

Fork safety does not rest on the workflow: a fork PR runs its own copy of the workflow files and
can change `runs-on`. The runner's job-started hook (`scripts/ci_runner/job_started.sh`, root-owned
in `/usr/local/libexec/zeta-ghrunner`) fails every job before its first step unless it is a push to main or a
`pull_request` whose head repository is this one, in one of the two macOS workflows, or a manual
dispatch of `ci-macos-main.yml` on main (dispatch needs write access). Fork PR
workflows also need a maintainer's approval (fork PR approval policy: all external contributors).
The hook does not guard against same-repo code: a job can change the runner folder and `ghrunner`'s home for later jobs.
Only branches of this repository (write access) are trusted.
