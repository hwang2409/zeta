# zeta

my agent harness. install using `uv tool install --editable .` and then login using `zeta login --provider {anthropic,openai}`

## telemetry capture gate (ZETA-501)

run from a clean checkout. for qualification, use the same exact commit,
python minor version, and lockfile on quiet linux and macos hosts:

```sh
head=$(git rev-parse HEAD)
platform=$(uname -s | tr '[:upper:]' '[:lower:]')
out="$HOME/.zeta/scratch/telemetry-design/slice-2d-gate/$head/$platform"
uv run --locked python scripts/bench/telemetry_capture_gate.py \
  --head "$head" --output "$out/raw.jsonl"
```

for a miniature plumbing check only, add `--smoke` and use a new output
directory. outputs are `raw.jsonl`, `raw.summary.json`, and `raw.log`;
they are not overwritten and are synced and made read-only at exit. a repeat
starts from zero and needs a new output path. exit 0 means a pass for the
mode and platform run, not cross-platform qualification. the command takes the
shared perf lock itself and starts isolated processes; no running session,
receiver, or client must restart for this harness.
