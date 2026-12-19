# macOS Everyday-Task Computer-Use Suite

Repeatable evaluation harness for macOS desktop tasks driven through Zeta's production headless agent loop (`zeta -p --format json`) with `[computer] executor = "macos"`.

## Prerequisites (real desktop runs)

1. Install and grant the macOS computer-use helper (`ZetaComputer.app`) with Accessibility and Screen Recording permissions, plus capture consent.
2. Log in to one or more subscription OAuth accounts (`zeta accounts login anthropic <label>`). Subscription OAuth only; API-key auth is explicitly stripped and rejected.
3. Run from this worktree's virtualenv (`uv run python -m evals.computer_macos ...`) so the runner launches this worktree's `zeta` binary.

## Commands

```bash
# List available tasks
uv run python -m evals.computer_macos list

# Check helper health (no grants requested, no GUI activation)
uv run python -m evals.computer_macos preflight

# Run all 26 default tasks using the store default account (no --account flag needed)
uv run python -m evals.computer_macos run

# Run specific tasks rotating across subscription accounts
uv run python -m evals.computer_macos run \
  --task finder-rename --task textedit-replace-all --task numbers-total-row \
  --accounts anthropic:work2,anthropic:work3,anthropic:work \
  --max-week-pct 80
```

## Task set (v1, 26 tasks)

- **Web (7, Safari)**: `web-shop-filter`, `web-flight-form`, `web-forum-nav`, `web-sort-results`, `web-table-answer`, `web-save-pdf`, `web-live-fact` (requires a `computer` call while Safari is targeted).
- **Finder (5)**: `finder-rename`, `finder-sort-by-type`, `finder-compress`, `finder-copy-to-dirs`, `finder-tag-red`.
- **TextEdit (4)**: `textedit-write`, `textedit-replace-all`, `textedit-center-bold`, `textedit-double-space`.
- **Pages (2)**: `pages-edit-export-docx`, `pages-export-pdf`.
- **Numbers (3)**: `numbers-total-row`, `numbers-sort`, `numbers-profit-column`.
- **Preview (1)**: `preview-rotate`.
- **Calendar (2)**: `calendar-create-event`, `calendar-reschedule` (gated by scripted local `zeta-eval` setup/teardown below).
- **Cross-app (2)**: `cross-web-to-note`, `cross-folder-index`.

Mail and System Settings are excluded from v1.

## Calendar setup & safety

When a run includes Calendar tasks, the runner first executes a short scripted computer-use setup session (through the same launcher and OAuth isolation as tasks, without AppleScript/JXA/EventKit or `~/Library` reads) to create a local `"On My Mac"` calendar named `zeta-eval` and export it to `zeta-eval-setup.ics` for verification. Because setup is UI-only and cannot inspect Calendar account stores, detecting whether a calendar would land under a synced account (iCloud, Google, etc.) relies mostly on the model's `ACCOUNT_ONLY:` reply plus synced-account markers in the exported `.ics` (an exported synced calendar named `zeta-eval` may carry no such markers on its own). If creation or verification fails or the model replies `ACCOUNT_ONLY:`, both Calendar tasks are recorded with `status: "skipped"` and the reason, and neither task runs. Whenever the setup session ran and did not answer `ACCOUNT_ONLY:`, a matching scripted teardown session deletes any local `zeta-eval` calendar under `"On My Mac"` after the run.

## Outputs

Each run writes under `~/.zeta/scratch/computer-use/runs/<run_id>/`:

- `run.json`: arguments, `zeta` path and git head, macOS version, initial helper status.
- `eval-rules.md`: safety rules appended via `--append-system-prompt`.
- `results.jsonl`: one fsynced JSON object per task trial (`status`, `passed`, `skip_reason`, `failure_class`, `killed_hard`, executor failure counts, turns/tool/screenshot steps, tokens, `quota_before`/`quota_after_cached`, failed transcript path).
- `summary.json`: pass rate overall (`passed / (total - skipped)`, with `skipped` recorded separately) and per category, failure classes, optional `calendar_lifecycle` setup/teardown results, per-account token sums (including Calendar setup/teardown) and quota deltas, and a one-line summary.
- `outputs/<task>/`: small fixture outputs (< 5 MB) copied before fixture cleanup.
- `failed/<task>/`: moved session transcript (link count stays 1) and child stderr tail (`stderr.txt`) for failed tasks.

A non-blocking lock file at `<runs_root>/eval.lock` prevents overlapping runs.

## Safety guarantees (what the runner never touches)

- **Global settings**: never reads or writes `~/.zeta/settings.toml`. Each task runs with an isolated temp `ZETA_HOME` containing only its generated `settings.toml` and `ZETA_ACCOUNT_HOME=<login home>/.zeta`.
- **No credential copies or hard-links**: never copies or hard-links files from `~/.zeta` (preserves shared OAuth refresh-token locking).
- **Subscription OAuth only**: strips `ANTHROPIC_API_KEY`, `ZETA_ALLOW_API_KEY`, `CLAUDE_CONFIG_DIR`, and all API-key/credential environment variables from the child env, asserts they are absent, and verifies the created session `meta.json` names a registered subscription account.
- **Fixture isolation**: seeds and deletes fixtures strictly under `~/zeta-eval/<run_id>/`, refusing symlinks and any path outside that root.
- **No protected folders or private app data**: never reads `~/Library`, `/System`, `~/Documents`, `~/Desktop`, `~/Downloads`, `~/.Trash`, or other apps' databases; never calls `osascript`, `defaults`, `tccutil`, or keychain APIs.
- **Scoped app lifecycle**: quits only the task's own non-Finder apps by pid (SIGTERM -> 5 s -> SIGKILL) after verifying against a mirrored copy of `HardDeny.swift`, and launches in the background with `open -g -F -b <bundle id>`.
- **Graceful stop**: on timeout, Ctrl-C, or a `provider_rate_limit_hold` retry event, sends `SIGINT` to the child process group, waits 12 s grace so OAuth refresh commits cleanly, and only then escalates to `SIGKILL` (recording `killed_hard: true`).

## Known risks

- **Pages & Numbers Untitled documents (design review m10)**: Pages `.docx` fixtures and Numbers `.csv` fixtures import into Untitled documents (we avoid proprietary `.pages`/`.numbers` binary archives); macOS `open -F` keeps Untitled documents across launches, so they can accumulate and reopen on later launches.
- **Save/export panels in sandboxed apps**: 9 tasks rely on save/export panels (`web-save-pdf`, `pages-*`, `numbers-*`, `calendar-*`).
- **RTF/ICS token variations**: `textedit-center-bold`, `textedit-double-space`, and `calendar-*` checks follow the RTF/RFC 5545 specs and Cocoa TextEdit conventions; verify against real app output on the first desktop run.
