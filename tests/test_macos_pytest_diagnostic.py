"""Cheap checks for the temporary macOS CI diagnostics."""

import json
from types import SimpleNamespace

from scripts import macos_pytest_diagnostic as diag


def test_worker_state_keeps_receipt_result_after_moving_on(tmp_path, monkeypatch):
    worker_file = tmp_path / 'gw0.json'
    # test-contract: seam isolate the pytest hook state from the calling worker
    monkeypatch.setattr(diag, '_worker_file', worker_file)
    # test-contract: seam isolate the pytest hook state from the calling worker
    monkeypatch.setattr(diag, '_state', {'current': None, 'last': None, 'receipt': {}})
    receipt = diag._RECEIPT_TEST + '[deadline]'
    diag.pytest_runtest_logstart(receipt)
    assert json.loads(worker_file.read_text())['current']['node'] == receipt
    diag.pytest_runtest_logreport(SimpleNamespace(nodeid=receipt, when='call', outcome='passed'))
    diag.pytest_runtest_logfinish(receipt)
    diag.pytest_runtest_logstart('tests/test_next.py::test_next')
    state = json.loads(worker_file.read_text())
    assert state['current']['node'] == 'tests/test_next.py::test_next'
    assert state['last']['node'] == receipt
    assert state['receipt'][receipt]['call'] == 'passed'
    assert state['receipt'][receipt]['finish'] == state['last']['monotonic_s']


def test_process_tree_retains_reparented_receipt_without_argv():
    listing = '''
1 0 10 0.0 00:01 launchd
2 1 10 0.0 00:01 /runner/Runner.Worker
3 2 10 0.0 00:01 bash bootstrap
4 3 10 0.0 00:01 python3 -m pytest
5 4 10 0.0 00:01 python3 --not-logged
6 5 10 0.0 00:01 git --not-logged
7 1 10 0.0 00:01 python3 -c time.sleep(30) /private/path/publish-started
8 1 10 0.0 00:01 python3 unrelated
'''
    tree = diag._process_tree(3, {5: 'gw0'}, listing)
    assert tree['worker_descendants'] == {'gw0': 1}
    assert tree['host_rss_kib_sum'] == 80
    rows = tree['process_pid_ppid_rss_kib_cpu_etime_role']
    assert {row[0]: row[-1] for row in rows} == {
        1: 'other', 2: 'Runner.Worker', 3: 'bash', 4: 'python3', 5: 'python3', 6: 'git', 7: 'receipt-child',
    }
    assert 'not-logged' not in str(rows) and 'private/path' not in str(rows)
