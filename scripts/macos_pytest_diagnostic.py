"""Temporary worker state and host samples for the diagnostic macOS PR."""

import contextlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

_RECEIPT_TEST = 'tests/test_computer_eval_harness.py::test_vm_valid_owned_suite_direct_type_save_without_provider'
_RECEIPT_ARG = re.compile(r'time\.sleep\(30\) [^\n]*?/publish-started$')
_EXECUTABLE = re.compile(r'python[\d.]*|swift(?:c|-frontend|-driver)?|git|perl|uv|pytest|bash|sh|Runner\.(?:Listener|Worker)|zeta-computer-helper')
_state = {}
_worker_file = None


def _stamp():
    return {'utc': datetime.now(UTC).isoformat(), 'monotonic_s': round(time.monotonic(), 3)}


def pytest_configure(config):
    global _worker_file
    worker = getattr(config, 'workerinput', {}).get('workerid', '')
    if re.fullmatch(r'gw(?:[0-9]|[12][0-9]|3[01])', worker) and config.rootpath == Path(__file__).resolve().parents[1]:
        _worker_file = Path(os.environ['ZETA_MACOS_DIAGNOSTIC']) / f'{worker}.json'
        _state.update(worker=worker, pid=os.getpid(), current=None, last=None, receipt={})


def _publish():
    tmp = _worker_file.with_suffix('.tmp')
    with contextlib.suppress(OSError):
        # Close flushes each event; rename keeps a readable previous state if interrupted.
        tmp.write_text(json.dumps(_state) + '\n', encoding='ascii')
        tmp.replace(_worker_file)


def pytest_runtest_logstart(nodeid):
    if _worker_file is not None:
        _state['current'] = _stamp() | {'node': nodeid[:1024]}
        _publish()


def pytest_runtest_logreport(report):
    if (
        _worker_file is not None
        and report.nodeid.startswith(_RECEIPT_TEST + '[')
        and (report.when == 'call' or report.failed)
    ):
        _state['receipt'].setdefault(report.nodeid[:1024], {}).update(_stamp() | {report.when: report.outcome})
        _publish()


def pytest_runtest_logfinish(nodeid):
    if _worker_file is not None:
        _state['last'] = _stamp() | {'node': nodeid[:1024]}
        if nodeid[:1024] in _state['receipt']:
            _state['receipt'][nodeid[:1024]]['finish'] = _state['last']['monotonic_s']
        _state['current'] = None
        _publish()


def _probe(*command):
    try:
        return subprocess.check_output(command, stderr=subprocess.DEVNULL, timeout=3, text=True, errors='replace')
    except (OSError, subprocess.SubprocessError):
        return ''


def _process_tree(root, workers, listing):
    rows = {}
    for line in listing.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or not all(part.isdecimal() for part in parts[:3]):
            continue
        pid, ppid, rss = map(int, parts[:3])
        cpu, elapsed, argv = parts[3:]
        name = os.path.basename(argv.split(maxsplit=1)[0])
        role = 'receipt-child' if _RECEIPT_ARG.search(argv) else name if _EXECUTABLE.fullmatch(name) else 'other'
        rows[pid] = [pid, ppid, rss, cpu, elapsed, role]

    def ancestors(pid):
        seen = set()
        while pid in rows and pid not in seen:
            seen.add(pid)
            pid = rows[pid][1]
        return seen

    # Keep workers, their controller/runner ancestors and receipt children even under a row cap.
    priority = ancestors(root) | set(workers)
    for worker in workers:
        priority |= ancestors(worker)
    counts = dict.fromkeys(workers, 0)
    relevant = []
    for pid, row in rows.items():
        lineage = ancestors(pid)
        if os.getpid() in lineage:
            continue
        for worker in workers.keys() & (lineage - {pid}):
            counts[worker] += 1
        if row[-1] == 'receipt-child' or row[-1] in {'Runner.Listener', 'Runner.Worker'}:
            priority.add(pid)
        if pid in priority or root in lineage or workers.keys() & lineage:
            relevant.append(row)
    relevant.sort(key=lambda row: (row[0] not in priority, -row[2]))
    return {
        'worker_descendants': {workers[pid]: count for pid, count in counts.items()},
        'host_rss_kib_sum': sum(row[2] for row in rows.values()),
        'relevant_process_count': len(relevant),
        'process_pid_ppid_rss_kib_cpu_etime_role': relevant[:48],
    }


def _free_kib(path):
    try:
        disk = os.statvfs(path)
        return disk.f_bavail * disk.f_frsize // 1024
    except OSError:
        return None


def _sample(root, directory):
    states = []
    for path in sorted(directory.glob('gw*.json')):
        with contextlib.suppress(OSError, ValueError):
            states.append(json.loads(path.read_text(encoding='ascii')))
    listing = _probe('/bin/ps', '-ww', '-axo', 'pid=,ppid=,rss=,pcpu=,etime=,command=')
    return _stamp() | {
        'load': os.getloadavg(),
        'free_kib': {'workspace': _free_kib('.'), 'runner_temp': _free_kib(directory)},
        'vm_stat': _probe('/usr/bin/vm_stat')[:2048].splitlines(),
        'ps_available': bool(listing),
        'workers': states,
    } | _process_tree(root, {state['pid']: state['worker'] for state in states}, listing)


def _watch(root, directory):
    next_sample = time.monotonic()
    for _ in range(120):
        if os.getppid() != root:
            break
        line = 'ZETA_MACOS_DIAG ' + json.dumps(_sample(root, directory))
        print(line, flush=True)
        with contextlib.suppress(OSError), (directory / 'samples.log').open('a', encoding='ascii') as log:
            print(line, file=log)
        next_sample += 30
        time.sleep(max(0, next_sample - time.monotonic()))


if __name__ == '__main__':
    _watch(int(sys.argv[1]), Path(os.environ['ZETA_MACOS_DIAGNOSTIC']))
