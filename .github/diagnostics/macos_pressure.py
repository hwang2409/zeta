"""One-shot hosted macOS sampler, external pytest plugin, and artifact comparison."""

import argparse
import contextlib
import importlib.metadata
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

LIMITS = {"interval_s": 30, "samples": 180, "process_rows": 1024, "probe_s": 3,
              "string_bytes": 2048, "jsonl_bytes": 64 * 1024**2}
PHASES = ("setup", "call", "teardown")


def timestamp():
    return {"utc": datetime.now(UTC).isoformat(), "monotonic_s": time.monotonic()}


def capped(text):
    return text.encode("utf-8", errors="replace")[:LIMITS["string_bytes"]].decode("utf-8", errors="ignore")


def durable_write(file, data):
    file.write(data)
    file.flush()
    os.fsync(file.fileno())


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        durable_write(file, (json.dumps(value, indent=2) + "\n").encode())
    tmp.replace(path)


class Journal:
    def __init__(self, path):
        self.file = path.open("ab")
        self.full = False
        self.rows_truncated = False

    def append(self, record):
        if self.full:
            return
        line = (json.dumps(record, separators=(",", ":")) + "\n").encode()
        marker = b'{"event":"truncated","reason":"byte limit"}\n'
        self.full = self.file.tell() + len(line) + len(marker) > LIMITS["jsonl_bytes"]
        durable_write(self.file, marker if self.full else line)

    def close(self):
        self.file.close()


_events = None


def pytest_configure(config):
    global _events
    if hasattr(config, "workerinput") or not os.environ.get("PRESSURE_OUTPUT"):
        return
    _events = Journal(Path(os.environ["PRESSURE_OUTPUT"]) / "pytest-events.jsonl")
    config.add_cleanup(_events.close)
    _events.append(dict(event="config", **timestamp(), python=sys.version.split()[0],
                        pytest=importlib.metadata.version("pytest"), xdist=importlib.metadata.version("pytest-xdist"),
                        workers=config.getoption("numprocesses"), scheduler=config.getoption("dist")))


def node_event(event, nodeid, **fields):
    if _events is not None:
        _events.append(dict(event=event, **timestamp(), node=capped(nodeid),
                            file=capped(nodeid.split("::", 1)[0]), **fields))


def pytest_runtest_logstart(nodeid):
    node_event("start", nodeid)


def pytest_runtest_logreport(report):
    gateway = getattr(getattr(report, "node", None), "gateway", None)
    node_event("report", report.nodeid, phase=report.when, duration_s=getattr(report, "duration", None),
               outcome=report.outcome, worker=getattr(report, "worker_id", getattr(gateway, "id", None)))


def pytest_runtest_logfinish(nodeid):
    node_event("finish", nodeid)


def pytest_sessionfinish(exitstatus):
    if _events is not None:
        _events.append(dict(event="sessionfinish", **timestamp(), exitstatus=int(exitstatus)))


def command(*args):
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=LIMITS["probe_s"], check=True).stdout.strip()


def short_command(*args):
    return capped(command(*args))


def vm_state():
    raw = capped(command("vm_stat"))
    page_size = int(re.search(r"page size of (\d+) bytes", raw)[1])
    pages = {key.lower(): int(value) for key, value in re.findall(r"^([^:\n]+):\s+(\d+)\.", raw, re.MULTILINE)}
    if not {"pages free", "pages speculative", "pages occupied by compressor"} <= pages.keys():
        raise ValueError("missing VM counters")
    return {"raw": raw, "page_size": page_size, "pages": pages,
                "bytes": {key: n * page_size for key, n in pages.items()}}


def swap_state():
    raw = capped(command("sysctl", "-n", "vm.swapusage"))
    values = {key: round(float(n) * 1024 ** "BKMGT".index(unit)) for key, n, unit in
              re.findall(r"(total|used|free)\s*=\s*([\d.]+)([BKMGT])", raw)}
    if len(values) != 3:
        raise ValueError("missing swap counters")
    return {"raw": raw, "bytes": values}


def disk_state(path):
    stat = os.statvfs(path)
    return {"free_bytes": stat.f_bavail * stat.f_frsize, "used_bytes": (stat.f_blocks - stat.f_bfree) * stat.f_frsize}


def process_state(root):
    rows = {}
    # BSD ps comm is the executable, unlike command/args.
    for line in command("ps", "-ww", "-axo", "pid=,ppid=,rss=,vsz=,pcpu=,state=,etime=,comm=").splitlines():
        pid, ppid, rss, vsz, cpu, state, etime, *tail = line.split(maxsplit=7)
        executable = tail[0] if tail else ""
        rows[int(pid)] = {"pid": int(pid), "ppid": int(ppid), "rss_bytes": int(rss) * 1024, "vsz_bytes": int(vsz) * 1024,
                              "cpu_pct": float(cpu), "state": capped(state), "etime": capped(etime),
                              "executable": capped(os.path.basename(executable))}
    children = {}
    for pid, row in rows.items():
        children.setdefault(row["ppid"], []).append(pid)
    tree = set()
    pending = [root] if root in rows else []
    while pending:
        pid = pending.pop()
        if pid not in tree:
            tree.add(pid)
            pending.extend(children.get(pid, ()))
    for pid, row in rows.items():
        row["pytest_tree"] = pid in tree
    ranked = sorted(rows.values(), key=lambda row: (not row["pytest_tree"], -row["rss_bytes"], row["pid"]))
    return {"rows": ranked[:LIMITS["process_rows"]], "process_count": len(rows),
                "process_rows_omitted": max(0, len(rows) - LIMITS["process_rows"]),
                "host_rss_bytes": sum(row["rss_bytes"] for row in rows.values()),
                "pytest_rss_bytes": sum(rows[pid]["rss_bytes"] for pid in tree),
                "pytest_descendants": len(tree - {root})}


def probe(record, key, fn, *args):
    try:
        record[key] = fn(*args)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError) as exc:
        record.setdefault("errors", {})[key] = type(exc).__name__


def sample(journal, sequence, start, kind, root, subject, output):
    record = dict(event="sample", **timestamp(), sequence=sequence, kind=kind)
    record["elapsed_s"] = record["monotonic_s"] - start
    probe(record, "load", os.getloadavg)
    probe(record, "vm", vm_state)
    probe(record, "swap", swap_state)
    for name, path in (("workspace", subject), ("temp", os.environ["RUNNER_TEMP"]), ("artifacts", output)):
        probe(record, name, disk_state, path)
    probe(record, "processes", process_state, root)
    if record.get("processes", {}).get("process_rows_omitted") and not journal.rows_truncated:
        journal.append({"event": "process_rows_truncated", "sequence": sequence})
        journal.rows_truncated = True
    journal.append(record)
    pages = record.get("vm", {}).get("bytes", {})
    print(f"pressure {kind} {record['elapsed_s']:.1f}s load={record.get('load')} "
          f"free={pages.get('pages free')} speculative={pages.get('pages speculative')} "
          f"compressor={pages.get('pages occupied by compressor')} swap={record.get('swap', {}).get('bytes', {}).get('used')} "
          f"disk={record.get('workspace', {}).get('free_bytes')} "
          f"tree_rss={record.get('processes', {}).get('pytest_rss_bytes')} errors={list(record.get('errors', {}))}", flush=True)


def run(subject, output, argv):
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "limits.json", LIMITS)
    metadata = {key: os.environ.get(key) for key in ("ImageOS", "ImageVersion", "RUNNER_ARCH", "DIAGNOSTIC_SHA")}
    metadata.update(requested_sha=os.environ["SUBJECT_SHA"], actual_sha=command("git", "rev-parse", "HEAD"),
                    tree_sha=command("git", "rev-parse", "HEAD^{tree}"), command=argv)
    for key, args in {"macos": ("sw_vers",), "kernel": ("uname", "-a"), "uv": ("uv", "--version"),
                          "cpu": ("sysctl", "-n", "machdep.cpu.brand_string"),
                          "logical_cpu": ("sysctl", "-n", "hw.logicalcpu"),
                          "physical_memory": ("sysctl", "-n", "hw.memsize")}.items():
        probe(metadata, key, short_command, *args)
    path = output / "metadata.json"
    write_json(path, metadata)
    (output / "pytest-events.jsonl").touch()
    child = None
    interrupted = None

    def forward(signum, _frame):
        nonlocal interrupted
        interrupted = signum
        if child is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, forward)
    with contextlib.closing(Journal(output / "host-samples.jsonl")) as journal:
        sample(journal, 0, time.monotonic(), "baseline", None, subject, output)
        metadata["start"] = timestamp()
        write_json(path, metadata)
        start = metadata["start"]["monotonic_s"]
        sequence = 1
        try:
            if interrupted is None:
                child = subprocess.Popen(argv, cwd=subject, start_new_session=True)
                if interrupted is not None:
                    forward(interrupted, None)
            deadline = start
            while child is not None and child.poll() is None and interrupted is None:
                if time.monotonic() >= deadline and sequence < LIMITS["samples"] - 1 and not journal.full:
                    sample(journal, sequence, start, "running", child.pid, subject, output)
                    sequence += 1
                    deadline += LIMITS["interval_s"]
                if sequence == LIMITS["samples"] - 1:
                    journal.append({"event": "truncated", "reason": "sample limit"})
                    break
                time.sleep(0.25)
            if child is not None and interrupted is None:
                while child.poll() is None and interrupted is None:
                    time.sleep(0.25)
        finally:
            if child is not None and child.poll() is None:
                forward(interrupted or signal.SIGTERM, None)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    forward(signal.SIGKILL, None)
                    child.wait()
            if child is not None and interrupted is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
            metadata.update(end=timestamp(), pytest_exit=child.returncode if child is not None else None,
                            interrupted=interrupted)
            with (output / "pytest-events.jsonl").open(encoding="utf-8") as file:
                first = file.readline()
            if first.endswith("\n"):
                config = json.loads(first)
                metadata.update({key: config[key] for key in ("python", "pytest", "xdist", "workers", "scheduler")
                                 if key in config})
            write_json(path, metadata)
            sample(journal, sequence, start, "final", None, subject, output)
    code = metadata["pytest_exit"]
    return 128 + interrupted if interrupted else (code if code is not None and code >= 0 else 128 - (code or 1))


def journal_records(path, issues):
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    issues.append(f"{path.name}: unreadable record")
                    break
    except OSError:
        issues.append(f"{path.name}: missing")


def read_subject(path):
    issues, invalid, files, samples, config = [], [], {}, [], {}
    meta, status, session, pending = {}, "", None, Counter()
    try:
        meta = json.loads((path / "metadata.json").read_text())
        status = (path / "subject-status.txt").read_text()
    except (OSError, ValueError):
        issues.append("metadata or terminal subject status missing/unreadable")
    if not path.is_dir():
        issues.append("HOST ARTIFACT MISSING (a lost host cannot upload)")
    if "tracked_check=1" in status.splitlines() or meta.get("requested_sha") != meta.get("actual_sha"):
        invalid.append("subject SHA/tree/cleanliness check failed")
    if "tracked_check=0" not in status.splitlines():
        issues.append("terminal tracked-state verification not successful")
    if "end" not in meta or meta.get("interrupted") or meta.get("pytest_exit") not in (0, 1):
        issues.append("pytest did not reach ordinary completion")
    for event in journal_records(path / "pytest-events.jsonl", issues):
        kind = event["event"]
        if kind == "config":
            config = event
        elif kind == "sessionfinish":
            session = event["exitstatus"]
        elif kind == "truncated":
            issues.append("pytest journal truncated")
        elif kind in ("start", "finish"):
            pending[event["node"]] += 1 if kind == "start" else -1
        elif kind == "report" and event["phase"] in PHASES and event["duration_s"] is not None:
            row = files.setdefault(event["file"], dict.fromkeys(PHASES, 0.0) | {"reports": 0, "nodes": set()})
            row[event["phase"]] += event["duration_s"]
            row["reports"] += 1
            row["nodes"].add(event["node"])
        elif kind == "report" and "non-phase report" not in issues:
            issues.append("non-phase report")
    if session not in (0, 1) or any(pending.values()) or not files:
        issues.append("pytest reports missing or unfinished")
    for event in journal_records(path / "host-samples.jsonl", issues):
        if event["event"] == "sample":
            if "start" in meta:
                event["elapsed_s"] = event["monotonic_s"] - meta["start"]["monotonic_s"]
            samples.append(event)
        elif event["event"] == "truncated":
            issues.append("host journal truncated")
    if not samples or samples[0]["kind"] != "baseline" or samples[-1]["kind"] != "final":
        issues.append("host baseline or final sample missing")
    if samples and any(sample.get("errors") for sample in samples):
        issues.append("host probe errors; per-metric summaries use available samples")
    for row in files.values():
        row["total_s"] = sum(row[phase] for phase in PHASES)
        row["nodes"] = len(row["nodes"])
    return {"metadata": meta, "config": config, "issues": issues, "invalid": invalid, "files": files,
                "resources": resources(meta, samples), "samples": len(samples), "pytest_session_exit": session}


def resources(meta, samples):
    results = {}
    if "start" in meta and "end" in meta:
        results["suite_wall_s"] = meta["end"]["monotonic_s"] - meta["start"]["monotonic_s"]

    def series(name, keys, stats, *, running=False):
        points = []
        for sample in samples:
            if running and sample["kind"] != "running":
                continue
            try:
                values = []
                for path in keys:
                    value = sample
                    for key in path:
                        value = value[key]
                    values.append(value)
                points.append((sample["elapsed_s"], sum(values)))
            except KeyError:
                continue
        if not points:
            return
        times, values = zip(*points, strict=True)
        first, last = values[0], values[-1]
        for stat in stats.split():
            key = f"{name}.{stat}"
            if stat in ("min", "max"):
                extreme = min(values) if stat == "min" else max(values)
                results[key] = extreme
                if stat + "_elapsed" in stats.split():
                    results[key + "_elapsed_s"] = times[values.index(extreme)]
            elif stat == "p95":
                results[key] = sorted(values)[math.ceil(0.95 * len(values)) - 1]
            elif stat == "initial":
                results[key] = first
            elif stat == "final":
                results[key] = last
            elif stat == "change" and len(values) > 1:
                results[key] = last - first
            elif stat == "drop" and len(values) > 1:
                results[key] = first - last
            elif stat == "growth_per_s" and times[-1] > times[0] and list(values) == sorted(values):
                results[key] = (last - first) / (times[-1] - times[0])

    series("free_plus_speculative_bytes", [("vm", "bytes", "pages free"), ("vm", "bytes", "pages speculative")],
           "min min_elapsed")
    series("compressor_bytes", [("vm", "bytes", "pages occupied by compressor")],
           "max max_elapsed final growth_per_s")
    series("swap_used_bytes", [("swap", "bytes", "used")], "initial final max")
    for counter in ("swapins", "swapouts", "pageouts", "pages throttled"):
        series(counter.replace(" ", "_") + "_pages", [("vm", "pages", counter)], "change")
    for volume in ("workspace", "temp", "artifacts"):
        series(f"{volume}_free_bytes", [(volume, "free_bytes")], "initial final min drop")
        series(f"{volume}_used_bytes", [(volume, "used_bytes")], "final growth_per_s")
    for i, minutes in enumerate((1, 5, 15)):
        series(f"load_{minutes}m", [("load", i)], "max p95")
    for key in ("host_rss_bytes", "pytest_rss_bytes", "pytest_descendants", "process_count"):
        series(key, [("processes", key)], "max final")
    series("pytest_rss_bytes", [("processes", "pytest_rss_bytes")], "growth_per_s", running=True)
    return results


def markdown_table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", "&#124;").replace("\n", " ") for value in values) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def compare(feature, main, output):
    subjects = {"feature": read_subject(feature), "main": read_subject(main)}
    f, m = subjects.values()
    fingerprints = ["RUNNER_ARCH", "ImageOS", "ImageVersion", "macos", "logical_cpu", "physical_memory", "uv", "DIAGNOSTIC_SHA", "command"]
    fields = {"metadata": fingerprints, "config": ["python", "pytest", "xdist", "workers", "scheduler"]}
    differences = {}
    for source, keys in fields.items():
        for key in keys:
            a, b = f[source].get(key), m[source].get(key)
            if a is None or b is None:
                differences[key] = "missing"
            elif a != b:
                differences[key] = "different"
    incomplete = any(side["issues"] for side in subjects.values()) or "missing" in differences.values()
    invalid = any(side["invalid"] for side in subjects.values()) or "different" in differences.values()
    status = " / ".join(flag for flag, value in (("INCOMPLETE", incomplete), ("INVALID", invalid)) if value) or "COMPLETE"
    out = [f"# macOS pressure diagnostic — {status}", "",
           ("Summed xdist phase durations measure workload, not the wall-clock critical path. "
           "A high file rank does not establish cause."), ""]
    for name, side in subjects.items():
        out.append(f"- **{name}**: " + ("; ".join(side["issues"] + side["invalid"]) or "evidence complete"))
    out.extend(["", "## Runner and suite configuration", ""])
    runner_rows = [(key, f[source].get(key), m[source].get(key), differences.get(key, ""))
                   for source, keys in fields.items() for key in keys]
    runner_rows.extend((key, f["metadata"].get(key), m["metadata"].get(key), "")
                       for key in ("actual_sha", "cpu", "kernel", "pytest_exit"))
    out += markdown_table(("field", "feature", "main", "match issue"), runner_rows)

    a, b = f["files"], m["files"]
    names = a.keys() & b.keys() if incomplete else a.keys() | b.keys()
    if incomplete:
        out += [("**Partial evidence:** file tables use only files with phase reports on both sides. "
                "A file may include only a prefix of its reports. Missing files are not fast files."), ""]
    rankings = {}
    for side in (a, b):
        total = sum(row["total_s"] for row in side.values())
        for rank, name in enumerate(sorted(side, key=lambda key: (-side[key]["total_s"], key)), 1):
            side[name].update(rank=rank, percent=100 * side[name]["total_s"] / total if total else 0)
    if invalid:
        out += ["Configuration mismatch or subject mutation: raw measurements only; no interpreted deltas.", ""]
    else:
        deltas = {name: a.get(name, {}).get("total_s", 0) - b.get(name, {}).get("total_s", 0) for name in names}
        rankings["positive_feature_minus_main"] = sorted((name for name in names if deltas[name] > 0),
                                                        key=lambda name: (-deltas[name], name))[:20]
        out += ["## Largest positive feature − main deltas (s)", ""]
        out += markdown_table(("file", "feature s", "feature rank", "main s", "main rank", "delta s"),
                              [(name, f"{a[name]['total_s']:.3f}" if name in a else "absent",
                                a.get(name, {}).get("rank", "—"), f"{b[name]['total_s']:.3f}" if name in b else "absent",
                                b.get(name, {}).get("rank", "—"), f"{deltas[name]:.3f}")
                               for name in rankings["positive_feature_minus_main"]])
    for name, side in (("feature", a), ("main", b)):
        top = sorted(side.keys() & names, key=lambda key: side[key]["rank"])[:20]
        rankings[f"absolute_{name}"] = top
        out += [f"## {name} absolute phase time (s)", ""]
        out += markdown_table(("file", "total", "setup", "call", "teardown", "reports", "nodes", "share %"),
                              [(key, *(f"{side[key][field]:.3f}" for field in ("total_s", *PHASES)),
                                side[key]["reports"], side[key]["nodes"], f"{side[key]['percent']:.2f}") for key in top])
    a, b = f["resources"], m["resources"]
    resource_deltas = {} if invalid else {key: a[key] - b[key] for key in a.keys() & b.keys()}
    def fmt(value):
        if value is None:
            return "—"
        return f"{value:,.3f}" if isinstance(value, float) else f"{value:,}"

    out += ["## Wall time and host resources", "",
            ("Elapsed extrema are relative to suite start. Growth rates are shown only for nondecreasing series. "
            "Partial resource deltas can cover different observation windows."), ""]
    out += markdown_table(("metric", "feature", "main", "feature − main"),
                          [(key, fmt(a.get(key)), fmt(b.get(key)), fmt(resource_deltas.get(key)))
                           for key in sorted(a.keys() | b.keys())])
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.md").write_text("\n".join(out), encoding="utf-8")
    write_json(output / "comparison.json", {"status": status, "subjects": subjects, "configuration_differences": differences,
                                                "rankings": rankings, "resource_deltas": resource_deltas})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    runner = modes.add_parser("run")
    runner.add_argument("--subject", type=Path, required=True)
    runner.add_argument("--output", type=Path, required=True)
    runner.add_argument("argv", nargs=argparse.REMAINDER)
    comparison = modes.add_parser("compare")
    for flag in ("feature", "main", "output"):
        comparison.add_argument(f"--{flag}", type=Path, required=True)
    options = parser.parse_args()
    if options.mode == "run":
        if options.argv[:1] != ["--"] or len(options.argv) < 2:
            parser.error("run requires -- followed by the suite command")
        sys.exit(run(options.subject.resolve(), options.output.resolve(), options.argv[1:]))
    compare(options.feature, options.main, options.output)
