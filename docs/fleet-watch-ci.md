# Fleet CI Watcher (`zeta fleet watch-ci`)

`zeta fleet watch-ci` is the normal pre-merge CI observation producer for the
fleet child board. It polls one exact GitHub pull request head through the
existing `gh` CLI and publishes bounded, typed check-run and legacy commit
status snapshots into the local child's durable CI ledger (`fleet-ci-v1.json`)
through `zeta.fleet_board.CiScope`, `reserve_ci`, and `publish_ci`.

`scripts/merge_gate.py` remains the sole merge authority. `watch-ci` never
merges, updates branches, reruns workflows, or reads/prints secret values.

## Command

```console
zeta fleet watch-ci \
  --repo OWNER/REPO \
  --pr N \
  --root ROOT \
  --child CHILD \
  --head SHA
```

Required arguments:

- `--repo OWNER/REPO`: exact GitHub repository (`owner/repo`).
- `--pr N`: positive pull request number.
- `--root ROOT`: exact local root session ID under `$ZETA_HOME/sessions/`.
- `--child CHILD`: exact local child instance ID owned by `ROOT` (validated
  against `agent_lifecycle.json`).
- `--head SHA`: expected full 40-hex or 64-hex commit SHA.

Optional bounds:

- `--poll-seconds SECONDS`: delay between repeat polls (minimum and default:
  `60`).
- `--rate-limit-seconds SECONDS`: minimum backoff on GitHub HTTP `429` or
  rate-limit `403` responses (minimum and default: `300`; longer `Retry-After`
  or `X-RateLimit-Reset` windows are honored up to the deadline).
- `--deadline-minutes MINUTES`: maximum total watch duration (default: `60`,
  maximum: `240`).

## Ordinary PR Opening and Head-Change Workflow

1. **Opening a linked PR:** immediately after pushing the branch and opening
   the PR, start `zeta fleet watch-ci` as the **single** background check
   watcher for `(ROOT, CHILD, OWNER/REPO, N)` with the exact opened `--head SHA`.
   Run it **in place of** `gh pr checks --watch`, never alongside `gh pr checks
   --watch` or a second `watch-ci` process.
2. **Observing progress:** before each GitHub fetch, `watch-ci` reserves an
   ordered host-local generation via `reserve_ci`. It fetches the PR head
   (`pulls/{pr}`), all paginated check runs (`commits/{head}/check-runs`), and
   all paginated legacy commit statuses (`commits/{head}/status`), applies the
   merge gate's check-selection rules (latest run ID per check; skipped
   `pytest (macos-latest)` duplicate-label runs ignored), and publishes the
   complete typed snapshot via `publish_ci`. Early `queued`, `pending`, and
   `failed` states are written as soon as observed while polling continues
   until every observed check on `--head` reaches a terminal state.
3. **When the PR head changes:** after pushing a new commit to the PR, do not
   launch a duplicate watcher while the old watcher is still running:
   - Either wait for the running watcher's next poll to detect the new PR head,
     publish a typed `superseded` observation (`checks=()`), and exit with code
     `3`, or stop the old watcher with `SIGTERM` first.
   - Then start **one** new `zeta fleet watch-ci` with the new `--head SHA`.
   - A per-`(child, repo, pr)` non-blocking file lock refuses any duplicate
     watcher with exit code `6` before polling or reserving a generation.
4. **Before merge:** once CI is green and review/macOS preconditions are met,
   hand off to `scripts/merge_gate.py`, which remains sole merge authority.

## Snapshot Honesty and Output Contract

- **No partial or truncated snapshots:** if pagination hits the page limit,
  observed unique item counts fall short of `total_count`, a legacy status
  response SHA mismatches, a check item is malformed, the check count exceeds
  `MAX_CI_CHECKS`, or a GitHub request returns an error, `watch-ci` exits `4`
  (`incomplete`) without calling `publish_ci` on partial data.
- **No bare status scraping:** the durable source of truth is the child's
  `fleet-ci-v1.json` ledger read via `zeta.fleet_board`. On exit, `watch-ci`
  prints one compact typed JSON summary (`schema: "zeta.fleet_watch_ci_v1"`) to
  stdout containing only scope identity, outcome, generation, publish result,
  poll count, and per-state check counts — never command output, check logs,
  URLs, prompts, or secrets.

## Exit Codes

| Code | Outcome | Meaning |
| ---: | --- | --- |
| `0` | `passed` | Every observed check on `--head` is terminal and none failed or were canceled |
| `1` | `failed` / `canceled` / `closed` | Terminal red/canceled check on `--head`, or PR closed with no checks |
| `2` | — | Invalid CLI arguments, disallowed root flag, or invalid/unowned local root/child |
| `3` | `superseded` | PR head moved away from `--head`; typed superseded observation published |
| `4` | `incomplete` | Truncated, partial, malformed, or failed GitHub snapshot (nothing partial published) |
| `5` | `timeout` | `--deadline-minutes` reached (or rate-limit backoff exceeds remaining deadline) |
| `6` | — | Another `watch-ci` process is already active for this `(root, child, repo, pr)` |
| `130` / `143` | — | Stopped cleanly by `SIGINT` / `SIGTERM` |
