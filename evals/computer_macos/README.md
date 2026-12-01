# macOS computer-use eval

run from a clean worktree of the revision under test. the suite drives the in-process zeta agent with only the computer tool. it grades 12 local tasks from Safari fixture submissions or exact TextEdit/Finder file state.

```sh
sh scripts/build-computer-helper.sh "$HOME/.zeta/scratch/cu-improve/helper"
uv run python -m evals.computer_macos.run run --tasks safari-click --trials 1 --output "$HOME/.zeta/scratch/cu-improve/results/smoke.json"
uv run python -m evals.computer_macos.run compare "$HOME/.zeta/scratch/cu-improve/results/smoke.json" "$HOME/.zeta/scratch/cu-improve/results/smoke.json"
```

omit `--tasks` for the full suite. use `run --help` for task ids and options. the default provider/model is `codex/gpt-5.6-luna`. the default helper path is the build location above; `ZETA_COMPUTER_HELPER` overrides it. results default to timestamped JSON under `~/.zeta/scratch/cu-improve/results/`. `compare BASE HEAD` shows per-task medians and suite totals; `—` means missing data. input counts include cached input. unreported usage or unknown pricing is null, not zero. screenshots and session transcripts are not included in the result.

## desktop requirements

- use the unlocked console and leave the fixture app alone during the eval. `desktop.lock` prevents concurrent harness runs, not normal desktop use.
- grant the helper Screen Recording and Accessibility. the harness never requests Automation access. for Safari and Finder it uses an explicit new-window Apple Event only when permission already exists, and otherwise uses LaunchServices only when the app has no windows. if neither applies it skips the trial. `--require-no-existing-windows` skips even when an Automation grant exists. before and after each trial the helper compares pre-existing window identities, titles and any tab URLs accessible through AX, without writing them to the result. do not accept an unexpected prompt mid-run. if the run aborts on a prompt, dismiss it before retrying. Ctrl+Opt+Cmd+Esc kills helper input, and Ctrl-C cancels the run and resets the fixture.
- the harness uses a fresh temporary `ZETA_HOME` with the three app bundle ids allowlisted. it references accounts through `ZETA_ACCOUNT_HOME` without copying credentials. the helper checks ownership and pointer bounds before each event and captures only its claimed window. TextEdit edits disposable files in place; no task needs a file picker. this is not a VM or an OS sandbox; use an idle desktop.
- exit 0 means all trials passed; 1 means some trials failed; 2 means the suite could not run or aborted. completed trial rows remain in the JSON when a suite aborts. do not run the baseline until approved; stop when a suite reaches the lane's time or spend limits.

focused tests use a scripted provider and fake backend. they never touch the desktop:

```sh
sh scripts/test-pr.sh tests/test_computer_eval_harness.py
```

optional live safety check (not CI): `uv run python -m evals.computer_macos.selfcheck` opens two disposable TextEdit documents under the same desktop lock. it uses no model and never contacts a website.
