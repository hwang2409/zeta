# macOS computer-use eval

run from a clean worktree of the revision under test. the suite drives the in-process zeta agent with only the computer tool. it grades local tasks from Chrome for Testing fixture requests or exact TextEdit/Finder file state.

```sh
npx @puppeteer/browsers install chrome@stable --path "$HOME/.zeta/scratch/cu-improve/browsers"
sh scripts/build-computer-helper.sh "$HOME/.zeta/scratch/cu-improve/helper"
uv run python -m evals.computer_macos.run run --tasks browser-click --trials 1 --output "$HOME/.zeta/scratch/cu-improve/results/smoke.json"
uv run python -m evals.computer_macos.run compare "$HOME/.zeta/scratch/cu-improve/results/smoke.json" "$HOME/.zeta/scratch/cu-improve/results/smoke.json"
```

the default group is `v2`, the primary suite. use `--group legacy` for the original 12 smoke/regression tasks, `--group all` for both, or `--tasks` for exact ids. v2 tasks are longer and use more tokens; start with one trial per task for fixture checks. use three trials per task for a calibration pilot and 11 per task per revision to evaluate a +15-point success claim, with a 95% interval. use `run --help` for task ids and options. the default provider/model is `codex/gpt-5.6-luna`. the default helper path is the build location above; `ZETA_COMPUTER_HELPER` overrides it. results default to timestamped JSON under `~/.zeta/scratch/cu-improve/results/`. `compare BASE HEAD` shows per-task medians and suite totals; `—` means missing data. input counts include cached input. unreported usage or unknown pricing is null, not zero. screenshots and session transcripts are not included in the result.

browser-to-textedit tasks keep one agent session across two turns. the harness closes the browser window and verifies existing windows before it claims a separate TextEdit window. both the browser request log and the exact file bytes must pass. these two tasks require no final newline.

## desktop requirements

- use the unlocked console and leave the fixture app alone during the eval. `desktop.lock` prevents concurrent harness runs, not normal desktop use.
- the helper needs existing Screen Recording and Accessibility grants and an enabled kill switch. preflight checks these, the screen lock, and frontmost system dialogs without capturing. never click a system prompt during a run; stop and ask the operator. Ctrl+Opt+Cmd+Esc kills helper input; Ctrl-C cancels and resets the fixture.
- each browser trial starts a child Chrome for Testing process with a throwaway profile and one loopback fixture URL. `ZETA_EVAL_BROWSER` can select a specific installed Chrome for Testing executable. the helper claims only a fixture window in that child; cleanup terminates only that process. TextEdit also runs in a separate instance. Finder uses a new-window Apple Event only with an existing Automation grant, otherwise it uses LaunchServices only if Finder has no windows, or skips. `--require-no-existing-windows` makes the check strict for all three apps.
- the helper compares pre-existing task-app window identities and bounds before opening the fixture, after claim, and after cleanup. no titles or URLs from existing windows appear in artifacts. browser rows include the local fixture's request log (method, path relative to the fixture root when matched, and submitted fields).
- the harness uses a fresh temporary `ZETA_HOME` with the three app bundle ids allowlisted. it references accounts through `ZETA_ACCOUNT_HOME` without copying credentials. the helper checks ownership and pointer bounds before each event and captures only its claimed window. TextEdit edits disposable files in place; no task needs a file picker. this is not a VM or an OS sandbox; use an idle desktop.
- exit 0 means all trials passed; 1 means some trials failed; 2 means the suite could not run or aborted. completed trial rows remain in the JSON when a suite aborts. do not run the baseline until approved; stop when a suite reaches the lane's time or spend limits.

focused tests use a scripted provider and fake backend. they never touch the desktop:

```sh
sh scripts/test-pr.sh tests/test_computer_eval_harness.py
```

optional live safety check (not CI): `uv run python -m evals.computer_macos.selfcheck` opens two disposable TextEdit documents under the same desktop lock. it uses no model and never contacts a website.
