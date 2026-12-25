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

The macOS shards can run on a self-hosted runner (ZETA-583): two runner instances on one Mac, label
`zeta-neenerpro`, as the standard user `ghrunner` (own group, not staff or admin, no password).
`scripts/ci_runner/install.sh` sets it up; the comment at its top shows how to register. The
repository variable `MACOS_RUNNER` selects it; unset, every macOS job runs on `macos-latest`.

| job | `MACOS_RUNNER=self-hosted` | unset or other |
| --- | --- | --- |
| `ci-macos-label.yml`, PR from a branch of this repository | self-hosted | `macos-latest` |
| `ci-macos-label.yml`, PR from a fork | `macos-latest` | `macos-latest` |
| `ci-macos-main.yml`, push to main | self-hosted | `macos-latest` |
| `ci-macos-main.yml`, manual dispatch | `macos-latest` | `macos-latest` |

Fork safety does not rest on the workflow: a fork PR runs its own copy of the workflow files and
can change `runs-on`. The runner's job-started hook (`scripts/ci_runner/job_started.sh`, root-owned
on the runner Mac) fails every job before its first step unless it is a push to main or a
`pull_request` whose head repository is this one, in one of the two macOS workflows. Fork PR
workflows also need a maintainer's approval (fork PR approval policy: all external contributors).
The hook does not guard against same-repo code: `ghrunner` owns the runner folder, so a same-repo
job can change the runner for later jobs. Only branches of this repository (write access) are
trusted.

GitHub has no fallback from an offline self-hosted runner: a job waits in the queue until the
runner comes back (at most 24 hours). Turn the runner on with
`gh variable set MACOS_RUNNER --body self-hosted` only after it shows online in
`gh api repos/hwang2409/zeta/actions/runners`. When the runner Mac goes offline,
`gh variable delete MACOS_RUNNER`, then cancel and rerun the waiting workflow. The runner starts
only after FileVault is unlocked at boot.
