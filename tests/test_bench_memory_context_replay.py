"""Exercise the private replay's safety seams with synthetic data only."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/bench/memory_context_replay.py'
spec = importlib.util.spec_from_file_location('memory_context_replay', SCRIPT)
assert spec is not None and spec.loader is not None
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def test_offline_guard_in_isolated_process(tmp_path):
    code = '''
import importlib.util, os, socket, subprocess, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location('driver', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root = Path(sys.argv[2])
os.environ.clear()
os.environ.update(module.offline_environment(root))
assert 'ANTHROPIC_API_KEY' not in os.environ and 'ODD_TOKEN' not in os.environ
guard = module.OfflineGuard(root)
sys.addaudithook(guard)
import ctypes  # opening the process image itself stays allowed
for attempt, event in (
    (lambda: socket.getaddrinfo('localhost', 80), 'socket.getaddrinfo'),
    (lambda: socket.socket(socket.AF_INET), 'socket.__new__'),
    (lambda: subprocess.run(['security', 'find-generic-password']), 'subprocess.Popen'),
    (lambda: os.system('exit 1'), 'os.system'),
    (lambda: ctypes.CDLL('/System/Library/Frameworks/Security.framework/Security'), 'ctypes.dlopen'),
    (lambda: open(root / '.zeta/secrets/key'), 'open'),
):
    try:
        attempt()
    except module.ReplayError:
        assert guard.attempts[-1] == event
    else:
        raise AssertionError(event)
'''
    child = subprocess.run([sys.executable, '-I', '-c', code, str(SCRIPT), str(tmp_path)],
                           env={**os.environ, 'ANTHROPIC_API_KEY': 'mock', 'ODD_TOKEN': 'mock'},
                           capture_output=True, text=True, timeout=10, check=False)
    assert child.returncode == 0, child.stderr


@pytest.mark.asyncio
async def test_one_exchange_before_each_admission(monkeypatch):
    events = []

    class Store:
        def compaction_marker_count(self):
            return int(events.count('compose') == 2)

    async def compose(_assembler):
        events.append('compose')
        return {'estimated_tokens': 7}

    async def append(_turn):
        events.append('append')

    monkeypatch.setattr(replay, 'compose', compose)
    import asyncio

    attempts = await asyncio.wait_for(replay.pressure_cycle(Store(), None, append), 10)
    assert events == ['append', 'compose', 'append', 'compose']
    assert len(attempts) == 2


def test_fake_entry_proposal_requires_ordered_user_evidence():
    prefix = 'You reconcile durable transcript evidence\nCompleted transcript rows:\n'
    rows = [{'seq': 1, 'authorship': 'assistant'}, {'seq': 2, 'authorship': 'user'}]
    prompt = prefix + json.dumps(rows)
    seqs, reply = replay.memory_reply(prompt, 2, 1)
    assert seqs == [1, 2]
    assert reply['operations'][0]['sources'] == [{'seq_start': 2, 'seq_end': 2}]
    assert replay.digest(reply) == replay.digest(json.loads(replay.encode(reply)))
    with pytest.raises(replay.ReplayError, match='not user-authored'):
        replay.memory_reply(prompt, 1, 1)
    with pytest.raises(replay.ReplayError, match='invalid memory prompt range'):
        replay.memory_reply(prefix + json.dumps(rows[::-1]), 2, 1)


def test_synthetic_production_replay(tmp_path):
    import asyncio

    from zeta.core.session import SessionManager
    from zeta.runtime.project_registry_state import ProjectRegistryState
    from zeta.storage_format import advance

    session_id = 'f' * 32
    advance(tmp_path, expected_epoch=0)
    manager = SessionManager(tmp_path, project_registry_state=ProjectRegistryState(None))
    try:
        opened = manager.create(provider='offline-fixture', model='offline-fixture', cwd=tmp_path,
                                auto_project=False, _session_id=session_id)
        opened.store.close()
    finally:
        manager._release_storage_lease()
    session = tmp_path / 'sessions' / session_id
    (session / 'memory-reconcile.json').write_text('{}')
    shape = replay.prepare(session)
    assert not (session / 'memory-reconcile.json').exists()
    assert shape['rows'] == 1 and set(shape['sha256']) == set(replay.FILES)
    src = Path(sys.modules['zeta'].__file__).parents[1]
    with replay.Sampler(src) as sampler:
        semantic, timings = asyncio.run(asyncio.wait_for(replay.replay(tmp_path, session_id, 32_000, sampler), 10))
    assert len(semantic['cycles']) == len(timings) == 3
    profile = sampler.report()
    assert profile and set(profile) <= {None, 'bootstrap', 'cycle1', 'cycle2', 'cycle3', 'oracle'}
    names = [name for phase in profile.values() for name, _, _ in phase['cumulative']]
    # Profile keys are source-relative function names only.
    assert any(name.startswith('zeta/') for name in names) and not any(name.startswith('/') for name in names)
    for cycle in semantic['cycles']:
        assert all(after['estimated_tokens'] <= 32_000 for after in cycle['after'])
        assert cycle['markers'][-1]['seq'] == cycle['memory']['cursor']


def test_restore_returns_the_home_to_its_fresh_copy(tmp_path):
    home, store = tmp_path / 'home', tmp_path / 'store'
    session = home / 'sessions' / 's'
    (session / 'agents').mkdir(parents=True)
    (session / 'conversation.jsonl').write_text('row\n')
    (session / 'memory-reconcile.json').write_text('{}')
    (session / 'agents' / 'child.jsonl').write_text('child\n')
    initial = replay.snapshot(home, store, Path('sessions', 's', 'agents'))
    assert not (store / 'sessions' / 's' / 'agents').exists()
    with (session / 'conversation.jsonl').open('a') as transcript:
        transcript.write('fixture\n')
    (session / 'memory-reconcile.json').unlink()
    (home / 'projects' / 'p_new').mkdir(parents=True)
    (home / 'projects' / 'p_new' / 'entries.jsonl').write_text('{}')
    replay.restore(home, store, initial)
    assert replay.scan(home) == initial
    assert (session / 'conversation.jsonl').read_text() == 'row\n'
    (session / 'agents' / 'child.jsonl').write_text('changed\n')
    with pytest.raises(replay.ReplayError, match='outside the snapshot'):
        replay.restore(home, store, initial)


def test_stable_digest_masks_bare_hex_row_ids_but_keeps_structure():
    row = '{"id":"%s","replaces":["%s"],"at":"2026-12-06T14:30:44Z"}'
    assert replay.stable_digest(row % ('c37b7da5d1aa0b11', 'c37b7da5d1aa0b11')) == replay.stable_digest(
        row % ('1dcb829cba1a0f22', '1dcb829cba1a0f22'))
    assert replay.stable_digest(row % ('c37b7da5d1aa0b11', 'c37b7da5d1aa0b11')) != replay.stable_digest(
        row % ('c37b7da5d1aa0b11', '1dcb829cba1a0f22'))
