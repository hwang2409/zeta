# performance probes

these scripts are exploratory performance tools. they are not ci checks and no
wall-clock result is a pass/fail gate. record the load average beside every
number, and rank results by operation counts and scaling before noisy timings.

## shared safety rules

run one probe at a time under the shared `lockf` lock. a probe reads a real
session only inside a home that `replay_session.py` copied and attested
(`--replay-home --session-id <id>`); it validates the attestation, uses
`$ZETA_HOME` in place, and makes no copy of its own. outside an attested home
it refuses before any session open or write:

```sh
lockf -k ~/.zeta/scratch/perf/bench.lock \
  uv run python scripts/bench/replay_session.py --session <id> -- \
  uv run python scripts/bench/store_probes.py open --replay-home --session-id <id>
```

both entry points run inside one per-run sandbox (`sandbox.py`) under
`~/.zeta/scratch/perf/sandbox-*`:

- the replayed session is pinned to the local ollama stub (`provider`,
  `model`, `selected_accounts`), because resume uses the provider stored in the
  session, not the command-line provider. receipts that name the source
  session are pointed at the replay copy, so no probe reads the real home.
  probes that need smaller transcripts cut the copy in place, largest
  fraction first, and delete its derived indexes.
- credential sources are removed from the environment of the script and every
  child (`*_API_KEY`, `*_TOKEN`, `*_SECRET`, and `ANTHROPIC`/`OPENAI`/`CLAUDE`/
  `CODEX` names). `CODEX_HOME`, `CLAUDE_CONFIG_DIR`, `ZETA_HOME`, and
  `ZETA_ACCOUNT_HOME` point inside the sandbox, so no fallback reaches
  `~/.codex/auth.json`, `~/.claude`, the keychain, or the real account home.
- a network guard (a python audit hook, also loaded in every child through
  `sitecustomize`) refuses any connect or name lookup to a host other than
  `127.0.0.1`/`localhost` and any keychain read. a refusal fails the run.
  before any probe, the run fails if a probed session names another provider.
- on exit, including an exception or `SIGTERM`, owned processes are stopped
  (process group `SIGTERM`, wait, `SIGKILL`, wait) and the sandbox is deleted.
  a `SIGKILL` of the script itself leaves the sandbox behind.
- every timed sample stores its own 1-minute load reading:
  `"samples": [[ms, load], ...]`, with p50/p95 from the elapsed values and the
  `load_range` beside them.

## `bench.py`

`bench.py` exercises the pty tui, startup, turn start, idle, and `zeta serve`.
its `--probe` values are `store`, `scaling`, `context`, `serve`, and `tui`.
`--tree` selects the checkout whose `src/` is measured; the script re-executes
with that tree on `PYTHONPATH` and reports the imported file paths. profiles are
written under `~/.zeta/scratch/perf/profiles/`.

```sh
uv run python scripts/bench/bench.py --tree .worktrees/main-ref --probe tui
```

without `--replay-home` the probes use a fresh synthetic session. with
`--replay-home --session-id <id> --head <sha> --probe ...` they run on the
attested session in place (`--head` and `--tree` name the clean measured
checkout); `--replay-home` without `--probe` only checks the attestation.

(the tui run includes startup, turn start, idle, and rendering measurements.)
the tui probe uses the real console entry point on a controlling pty. it uses a
local ollama stub through `ZETA_OLLAMA_BASE_URL` and measures prompt startup,
turn start, key input, idle, rendering, and the stubbed stream. the serve probe
uses the real serve protocol. the store probe reports `open_resume`, `snapshot`,
and `snapshot_rows`; the context probe calls the production context assembler.
scaling reports `snapshot_ms_per_mb` and `snapshot_us_per_row` at 10%, 50%, and
100% transcript sizes.

## `store_probes.py` and `store_probes_more.py`

`store_probes.py` is the command-line entry point. each run takes
`--replay-home --session-id <id>` (a replayed session, in place) or `--fresh`
(a new synthetic session in a temp home). it supports these probes:

- `open`: session open and public transcript snapshot reads. by default the
  history index is deleted before each open (the stale-index path);
  `--keep-index` keeps it after one warm-up open. `open_json_loads_per_row`
  shows the decode count per row;
- `append`: synchronous and asynchronous append paths;
- `evict`: context eviction (`--events N`); reports per event the
  `bytes_written`, `marker_bytes`, and the marker share, plus the share of
  transcript bytes held by eviction markers before the events;
- `context`: turn-start context assembly; `request` is the steady-state
  per-request cost (prepare plus assemble after an untimed head move) and
  `request_message_from_dict` its decode count;
- `children`: child-agent rpc and receipt work;
- `serve`: `zeta serve` requests. `--child-history` instead reads
  `child_run_history` over the two largest children: one reader on one child,
  one reader alternating A, B, A, B, and two concurrent readers on different
  children, with per-page ms and `child_store_opens` per phase (replay with
  `--with-children`);
- `search`: transcript search and memory preparation;
- `approvals`: `--fresh` only. N approved tool calls (request, resolution,
  tool result) for N = 50, 100, 200 on a new store each, with per-append ms
  of the first and last 10 calls and op counts at N.

`children`, `search`, and `serve --child-history` need a replayed session.

`store_probes_more.py` supplies the probe implementations other than `open`
and `append`. each probe runs timed samples, operation counting, and a
separate cprofile pass. results go under `~/.zeta/scratch/perf/store/`;
profiles go under `~/.zeta/scratch/perf/profiles/`.

## `replay_session.py`

`replay_session.py` runs one trusted command against copies of named, closed
sessions in its own temporary `ZETA_HOME`, and deletes that home on exit:

```sh
uv run python scripts/bench/replay_session.py --session <id> -- <command>
```

it copies each named root session, the storage format, and linked project
context. it does not copy the session's child-agent tree (`agents/`), which is
often most of a long session's size (6.9 of 7.0 GB for one retained session).
add `--with-children` only when the command reads child stores. it refuses live
sessions, needs 20 GiB free before each copy, and checks that every copied file
has one link.

### wrapper-issued replay-home attestation

after `copy_replay_home()` succeeds and before spawning the child command,
`replay_session.py` creates `$ZETA_HOME/.replay-home-v1.json` with mode `0600`,
fsyncs the file and copied-home directory, and writes:

```json
{"version":1,"run_id":"<32 lowercase hex>","allowed_session_ids":["<sorted unique ids>"]}
```

it sets `ZETA_REPLAY_RUN_ID=<run_id>` in the child environment only; the source
environment never receives it, and the attestation stores no source path,
credentials, or session content.

`bench.py --replay-home` runs only inside a wrapper-attested replay home and
never copies a session:

```sh
uv run python scripts/bench/replay_session.py --session <id> -- \
  uv run python scripts/bench/bench.py --replay-home --session-id <id> --head <40-char-sha>
```

before any `SessionManager`, session file, settings, telemetry, receiver, or
TUI open, `replay_attestation.validate_replay_home()` refuses the run unless:

1. `ZETA_HOME` is absolute and resolves to a directory;
2. `.replay-home-v1.json` is a regular, owner-only (`0600`), one-link,
   non-symlink file directly under that home;
3. `version == 1`, `run_id` is 32 lowercase hex matching `ZETA_REPLAY_RUN_ID`,
   and `allowed_session_ids` contains unique valid session IDs;
4. `--session-id` is in `allowed_session_ids`;
5. `$ZETA_HOME/sessions` and `$ZETA_HOME/sessions/<id>` are real directories
   (not symlinks) contained directly below the attested home and `sessions/`;
6. imported `zeta.__file__`, requested `--head`, `git HEAD`, and clean-tree
   status match the measured worktree (`--tree`).

running `--replay-home` directly against an ordinary home containing a valid
closed session is therefore refused before any production open or write, leaving
the source home unchanged.

### `telemetry-v1` qualification

before the first measured run, publish one passed preflight per selected
session, both at the same exact clean head. use a fresh wrapper copy for each
preflight and each run. preflight is read-only: it measures one fixed block of
20 user/assistant pairs against the production context. it rejects a session
unless the compactible floor is below the calibrated assembly budget and the
assembly budget is below the pressured context. selection takes the midpoint of
the interval and pins the smallest provider budget that reaches it. the block
never grows or repeats.

```sh
uv run python scripts/bench/replay_session.py --session "$SESSION" -- \
  uv run python scripts/bench/bench.py --replay-home --session-id "$SESSION" --head "$HEAD" \
  --preflight-telemetry-v1 --receipt "$PREFLIGHT"
```

for each session, run orders 1–10 in pairs `off/on`, `on/off`, `off/on`,
`on/off`, `off/on`. each run takes its session's preflight and a new receipt
path; all runs name the same intended summary. use fresh run and sample ids
for each run, and one pair id shared by the two runs in each pair.

```sh
uv run python scripts/bench/replay_session.py --session "$SESSION" -- \
  uv run python scripts/bench/bench.py --replay-home --session-id "$SESSION" --head "$HEAD" \
  --workload telemetry-v1 --preflight "$PREFLIGHT" --receipt "$RECEIPT" --output "$SUMMARY" \
  --telemetry "$STATE" --run-id "$RUN" --sample-id "$SAMPLE" --pair-id "$PAIR" --order "$ORDER"
```

with all 20 passed terminal receipts, invoke `bench.py --score-telemetry-pairs`
with `--head`, `--output`, both `--preflight` inputs, and one `--receipt` per
run. schema v2 requires each session's preflight and all ten runs to agree on
all fixture integers and `fixture_proof_digest`. the scorer recomputes the
canonical proof from those integers, the session id, and the exact head and
schema/workload identity. the separate compaction parity digest is only an
off/on pair check. timing and other gate results still come from run receipts;
fresh on runs must report receiver schema 11 `collecting`.

failed artifacts use closed `failure_step` / `failure_code` pairs, not exception
text. `fixture_measure / fixture_measure_failed` means a measurement operation
failed; `fixture_select / fixture_incompatible` means no usable interval;
`fixture_measure / fixture_changed` means a new measurement differs from the
preflight. a missing or failed preflight blocks the start. after any failed or
incomplete run, reject the entire attempt and restart all 20 from fresh copies
and new artifacts after review. schema v1 receipts cannot qualify.
