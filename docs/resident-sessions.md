# Foreground resident relay sessions

`zeta resident` runs one supervisable, non-interactive, top-level project session
in the foreground so it stays present on relay and processes exact-sender
authorized project-inbox assignments. It is a general Zeta lifecycle, not a
host-specific daemon or supervisor unit.

## CLI surface

```console
zeta resident run --session <32-hex-session-id> --project <project-id>
zeta resident health --session <32-hex-session-id>
```

- `resident run` opens the exact existing top-level project session, restores its
  saved relay presence without making a startup model call, forces automatic
  project memory off, and processes trusted relay assignments until shutdown or a
  fatal structural/storage error.
- `resident run` never creates, picks, continues, or substitutes a session; it
  never reads stdin, writes assistant output to stdout, opens a user socket, or
  daemonizes. Disallowed root flags (`--continue`, `--resume`, `--no-session`,
  `--provider`, `--model`, `--auto-memory`, `--format`, etc.) exit `2`.
- `resident health` reads the derived health file for the exact 32-hex session ID
  and prints one compact JSON line matching `zeta.resident_health_v1`. Valid
  live, degraded, stopped, and stale snapshots exit `0`; absent, malformed, or
  unsafe snapshots exit `65`.

### Exit codes

| Code | Meaning |
| ---: | --- |
| `0` | Clean `SIGTERM` or orderly shutdown |
| `2` | CLI syntax error or disallowed root flag |
| `65` | Missing, malformed, child, fork, or unopenable session; or absent/invalid health snapshot |
| `66` | Missing, unavailable, or mismatched project or saved relay address |
| `67` | Structural policy error, including a missing resident budget (`assignment_budget_missing`; the message names `/resident-budget enable [no-assignment-ceiling] [no-token-ceiling]`). A root with no ceiling by choice starts normally |
| `68` | Session is already owned by another live process |
| `69` | Home writer epoch does not support version-3 resident budgets (prints exact advance command) |
| `70` | Unreadable, corrupt, or unsafe budget/storage failure (`assignment_budget_unreadable` or `project_inbox_error`) |
| `130` | `SIGINT` / operator abort |

Recoverable relay or provider credential/network faults do not terminate
`resident run`; the process stays live in `degraded` state and recovers when
conditions clear.

## Storage epoch policy

On `main`, advance `WRITER_EPOCH` only if an older reader or writer would
damage persisted data, for example by dropping or overwriting it. Keep the
epoch for additive fields that older readers can safely ignore and older
writers preserve on rewrite.

Check the first-parent history of `main` before advancing. Land at most one
advance in any rolling seven-day window. Combine necessary incompatible
changes in one advance rather than advancing for each feature.

In the PR, name the old revision and use the
[stored-format predecessor probe](../scripts/storage_format_compatibility.py)
to show how its reader and writer handle candidate data. For an advance, show
that the old build refuses the advanced home without writing, and cover
restoring the entire pre-advance home backup (see **Whole-home refusal and
rollback** under [feature-branch development epoch safety](#feature-branch-development-epoch-safety)).

## Feature-branch development epoch safety

On the feature branch (`feature/node-session`), resident assignment budgets add
version 3 of the existing `session_tree_budget.json` ledger (no new stored file
or key) gated by `StorageFeature.SESSION_TREE_BUDGET_RESIDENT_V1` at development
writer epoch `22`.

- **Disposable homes only:** never advance a real `~/.zeta` or hosted home on a
  feature branch. Always isolate testing and qualification in a dedicated
  disposable `ZETA_HOME` directory.
- **Whole-home backup before advancing:** stop every Zeta process using the
  disposable home, take a full copy of that home with real copies (file link
  count `1`; never hard-link session files), and only then run
  `zeta storage-format advance`.
- **Whole-home refusal and rollback:** any pre-development (epoch `21`) build
  refuses an advanced home through the whole-home writer gate without modifying
  any file. Rolling back requires stopping all processes and restoring the entire
  pre-advance home backup. Never delete `session_tree_budget.json`, hand-edit
  `storage-format.json`, or downgrade a ledger file in place.
- **Port gate:** porting to `main` collapses development epochs to then-current
  `main + 1` and requires explicit storage approval before advancing any real or
  hosted home.

## First-run setup (outside `resident run`)

`resident run` is read/execute-only and never creates sessions, joins a new relay
address, or upgrades/creates the resident budget ledger. Perform one-time setup
in a disposable `ZETA_HOME` before launching `resident run`:

1. **Create a disposable home and project/session normally:**
   - Set `ZETA_HOME=/path/to/disposable-home` (not `~/.zeta`).
   - Initialize or register the project (`zeta project init` / `zeta project create`)
     and create one top-level project session with the desired provider, model,
     and non-interactive approval allow rules in `$ZETA_HOME/settings.toml`
     (for example allowing `inbox(claim)`, `inbox(done)`, `relay(send)`, and any
     permitted work tools).
2. **Enroll and save relay presence:**
   - Enroll the machine (`zeta relay enroll --server <https-origin> --machine <slug>`).
   - Join relay once from that top-level session so its desired relay address is
     saved on the session metadata.
3. **Configure exact authorized senders (ZETA-559):**
   - Set a non-empty exact, case-sensitive sender list on the session via
     `/relay-authority set <machine>/<project-id>/<name>...` (or negotiated
     `relay_assignment_senders_v1` in `zeta serve`).
   - Messages from nonmembers or case-mismatched addresses remain `information`
     and never trigger a resident model turn.
4. **Stop all processes, back up the whole home, and advance its epoch:**
   - Stop every Zeta process using `$ZETA_HOME`.
   - Back up the entire `$ZETA_HOME` directory with real copies (never hard links).
   - Advance explicitly:

   ```console
   zeta storage-format advance --expected-epoch 21 --target-epoch 22
   ```

5. **Provision the version-3 resident budget while the root is idle:**
   - Either open the idle top-level session in the TUI and run
     `/resident-budget enable [no-assignment-ceiling] [no-token-ceiling]`
     (the flags choose no ceiling for that metric; they need storage epoch 26,
     `zeta storage-format advance --expected-epoch 25 --target-epoch 26`), or configure it over `zeta serve` with
     `session_tree_budget_v1`, `session_tree_budget_windows_v1`, and
     `resident_health_v1` negotiated (`assignment_limit: 200`,
     `token_limit: 5000000`, `request_limit: 9223372036854775807`,
     `provider_turn_limit: 9223372036854775807`, `kind: "utc_day"`,
     `warning_percents: [80]`; with `resident_budget_ceiling_v1`, `null` for no ceiling).
   - Running the same command on a resident root changes only a real difference
     (one receipt and one config-changed event); a repeated `enable` is a no-op.
     A version-2 root upgrades to the default ceilings, then the chosen ceilings
     apply as one change in the same command. A cleared root converts only while idle.
   - Do not copy credential files into sessions; authenticate provider accounts
     normally in `$ZETA_HOME` when live model execution is needed.
6. **Run in the foreground and inspect health:**

   ```console
   zeta resident run --session <32-hex-session-id> --project <project-id>
   zeta resident health --session <32-hex-session-id>
   ```

## Health and control surfaces

`resident run` publishes derived health atomically to
`$ZETA_HOME/run/resident.<session_id>.json` (`0600` file in `0700` directory,
regular single-link file; not a stored key) and refreshes it every 15 seconds
off the event-loop thread.

- **CLI:** `zeta resident health --session <32-hex>` prints the full
  `zeta.resident_health_v1` JSON object.
- **TUI:** `/resident-health <full-session-id>` renders the same snapshot;
  `/resident-budget` and `/status` show the viewed session's assignment counts
  only (child views never inherit parent resident state).
- **`zeta serve`:** negotiating `resident_health_v1` on protocol `1.2` exposes
  controller-only `resident_health` (`controller_read`; read-only observers
  receive `-32008 observer_read_only`, and unnegotiated callers receive
  `-32601`). See [serve-protocol.md](serve-protocol.md#resident-assignment-budgets-and-health-resident_health_v1).
- **Liveness and `stale`:** live states (`starting`, `ready`, `degraded`,
  `stopping`) are verified against `sessions/<session_id>/runtime.lease`
  (`headless` surface, exact PID, and a 60-second freshness window). After a
  hard crash (`SIGKILL`) or lease loss, health reads report
  `process.state: "stale"` and `process.exit_code: null`. PID reuse alone never
  satisfies liveness.
- **Closed reasons and privacy:** `relay.reason`, `inbox.reason`, and
  `provider.reason` use a fixed enum (`assignment_budget_missing`,
  `assignment_budget_unreadable`, `relay_offline`,
  `relay_credentials_unavailable`, `relay_credentials_invalid`,
  `project_inbox_error`, `provider_credentials_unavailable`,
  `provider_auth_failed`, `provider_offline`, `budget_exhausted`,
  `runtime_error`). No prompt, sender list, credential, account identifier,
  assignment body, or free-form exception appears in health.

## Restart, crash recovery, quotas, outage, and shutdown

- **Daily UTC quotas:** by default 200 distinct admitted trusted assignments and 5,000,000
  observed provider tokens per UTC day (all provider attempts in the root tree
  count; automatic memory is always off). The owner may choose no assignment
  and/or no token ceiling; health and `/resident-budget` then show `no ceiling`.
  Without an assignment ceiling, ids are admitted until the 1 MiB ledger, minus a
  reserve for turn markers, is full; further trusted items stay `new` in the inbox,
  and health shows `deferred: n (ledger capacity)`. Over-limit items receive deterministic
  terminal refusals (`assignment_limit` or `token_limit`). There is no midnight
  replay queue, and backward clock movement never reopens an older UTC day.
- **Execution-start barrier:** newly admitted assignments start in `reserved` and
  atomically transition to `started` immediately before provider/tool execution.
  - A crash while `reserved` (before the barrier) re-executes once on restart
    without double-charging the daily assignment count.
  - A crash while `started` (after the barrier) never calls the model again. If
    the inbox item is already `done` (or `turn_end` already recorded it), that
    outcome is authoritative and the ledger row is retired cleanly; otherwise
    startup stages and sends one `outcome_unknown` reply.
- **Idempotent terminal replies:** resident terminal replies (`assignment_limit`,
  `token_limit`, `provider_unavailable`, `ledger_capacity`, `outcome_unknown`)
  use deterministic `reply_id = sha256("zeta-resident-reply-v1:" + assignment_id)[:32]`.
  The immutable `reply_intent` is persisted before network send; retries after a
  crash or outage reuse the exact `reply_id` (relay `201` -> `200`, zero
  duplicate messages), commit `relay_accepted`, and only then complete the inbox
  with `reply=None`.
- **Relay outage and bounded 512-record capacity:** `resident_reconciliation` is
  capped at 512 active records (768-byte worst-case canonical-JSON projection per
  active row under the 1 MiB ledger ceiling). Under a relay outage with more than
  200 ordered assignments, only the capacity-fitting stable prefix enters
  reconciliation; excess rows stay durably `new` without bypass or ledger error,
  and unresolved records survive UTC rollover. When active-row reservation blocks
  a provider mutation before dispatch, the call returns `BudgetCapacityRefusal`
  (`ledger_capacity`, zero provider starts) while keeping the ledger open.
- **Provider credential recovery:** missing credentials, revoked tokens (`401`),
  and transient account-store lock timeouts degrade `provider` while keeping
  relay presence `live`. Repairing credentials or clearing the transient fault
  recovers automatically on the next admission without restarting `resident run`.
- **Ordered `SIGTERM` shutdown:** signal handlers only set the shutdown latch,
  stopping new scans/scheduling and deferring terminal `outcome_unknown`
  reconciliation for any interrupted `started` assignment until the next startup.
  Shutdown follows the exact close order (detach wake/notification -> close relay
  -> terminate owned child and background shell process groups -> close backends
  -> release execution lease -> publish `stopped` health). Clean `SIGTERM` may
  leave a remote caller pending until restart, keeping shutdown bounded; the next
  startup emits one `outcome_unknown` before admitting new assignments.

## Qualification procedure

Run focused verification from the feature worktree using `sh scripts/test-pr.sh`
(never the full suite, and never from the main checkout):

```sh
sh scripts/test-pr.sh \
  tests/test_resident_assignment_budget.py \
  tests/test_resident_lifecycle.py \
  tests/test_resident_execution.py \
  tests/test_resident_health.py \
  tests/test_resident_qualification.py \
  tests/test_cli.py \
  tests/test_status_card.py \
  tests/test_server_session_tree_budget.py
```

These tests qualify disposable advanced-home setup, old-build refusal and
whole-home rollback, exact CLI/help/completion surfaces, real `zeta resident run`
and `zeta resident health` subprocess lifecycle, `SIGKILL` crash boundaries,
`SIGTERM` deferral and owned background-shell cleanup, live provider credential
recovery, UTC/token boundaries, the >200 relay-outage rollover matrix, and real
TUI/serve render paths.

### Remaining host-qualification and port-gate checks

Automated worktree tests intentionally do not include host-specific supervisor
configuration, live external infrastructure, or real `~/.zeta` migration. Before
requesting a port to `main`, operators must still collect:

1. Green Linux and `macos`-labeled CI runs on the final `feature/node-session` head.
2. Live host smoke qualification against a real HTTPS relay server and real
   provider credentials in a disposable `ZETA_HOME` (never a real `~/.zeta`).
3. Any host-specific process supervision (such as `launchd` or `systemd` unit
   configuration) managed outside this repository or in its dedicated ticket.
4. Port-gate storage approval with the collapsed `main + 1` epoch, final v3
   schema, and whole-home rollback statement.
