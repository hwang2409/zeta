"""Exercise the private replay's safety seams with synthetic data only."""

import importlib.util
import json
import os
import signal
import subprocess
import sys
from collections import namedtuple
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/bench/memory_context_replay.py'
spec = importlib.util.spec_from_file_location('memory_context_replay', SCRIPT)
assert spec is not None and spec.loader is not None
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def fixture(source, cwd='/before'):
    source.mkdir(parents=True)
    (source / 'meta.json').write_text(json.dumps(dict(
        session_id=replay.SESSION, cwd=cwd, selected_accounts={'mock': 'secret'},
        system_prompt='Synthetic prompt',
    )))
    header = {'type': 'header', 'data': {'session_id': replay.SESSION, 'cwd': cwd}}
    (source / 'conversation.jsonl').write_text(json.dumps(header) + '\n')
    (source / 'memory-reconcile.json').write_text('never copied')


def test_copy_manifest_disk_and_sanitized_header(tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    source, home = tmp_path / 'source', tmp_path / 'home'
    fixture(source)
    disk = namedtuple('Disk', 'free')
    limits = iter((replay.FREE_FLOOR, replay.FREE_FLOOR - 1))
    monkeypatch.setattr(replay.shutil, 'disk_usage', lambda _: disk(next(limits)))
    with pytest.raises(replay.ReplayError, match='less than 20 GiB'):
        replay.seed(source, home)
    assert list(p.name for p in (home / 'raw').iterdir()) == ['meta.json']
    monkeypatch.setattr(replay.shutil, 'disk_usage', lambda _: disk(replay.FREE_FLOOR))
    manifest = replay.seed(source, tmp_path / 'other')
    for entry in manifest:
        assert entry['source'][:2] != entry['dest'][:2]
        assert entry['dest'][-1] == 1 and entry['source_unchanged']
    session, hashes = replay.sanitize(tmp_path / 'other', lambda text: text)
    meta = json.loads((session / 'meta.json').read_bytes())
    header = json.loads((session / 'conversation.jsonl').read_bytes())
    assert meta['cwd'] == header['data']['cwd'] == '/'
    assert meta['selected_accounts'] == {}
    assert set(hashes) == {path.name for path in session.iterdir()} == set(replay.FILES)
    assert not (tmp_path / 'other/raw').exists()


def test_copy_refuses_symlink_and_mutated_source(tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    source = tmp_path / 'source'
    fixture(source)
    alias = tmp_path / 'alias'
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(OSError):
        replay.seed(alias, tmp_path / 'home')
    copy = replay.shutil.copyfileobj

    def mutate(inp, out, **kwargs):
        copy(inp, out, **kwargs)
        with (source / 'meta.json').open('a') as stream:
            stream.write(' ')

    monkeypatch.setattr(replay.shutil, 'copyfileobj', mutate)
    with pytest.raises(replay.ReplayError, match='source changed during copy'):
        replay.seed(source, tmp_path / 'another')


def test_exact_root_cleanup_and_stale_refusal(tmp_path):
    with replay.temp_root(tmp_path) as success:
        assert success.is_dir()
    assert not success.exists()
    with pytest.raises(RuntimeError, match='synthetic'):
        with replay.temp_root(tmp_path) as error:
            raise RuntimeError('synthetic')
    assert not error.exists()
    with pytest.raises(SystemExit) as stopped:
        with replay.temp_root(tmp_path) as terminated:
            signal.raise_signal(signal.SIGTERM)
    assert stopped.value.code == 128 + signal.SIGTERM
    assert not terminated.exists()
    success.mkdir()
    with pytest.raises(replay.ReplayError, match='stale replay root'):
        with replay.temp_root(tmp_path):
            pytest.fail('must not reuse stale root')
    assert success.is_dir()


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
for attempt, event in (
    (lambda: socket.getaddrinfo('localhost', 80), 'socket.getaddrinfo'),
    (lambda: socket.socket(socket.AF_INET), 'socket.__new__'),
    (lambda: subprocess.run(['security', 'find-generic-password']), 'subprocess.Popen'),
    (lambda: os.system('exit 1'), 'os.system'),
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


def test_synthetic_production_replay(tmp_path, monkeypatch):
    import asyncio

    from zeta.core.session import SessionManager
    from zeta.runtime.project_registry_state import ProjectRegistryState
    from zeta.storage_format import advance

    source_home, target_home = tmp_path / 'seed', tmp_path / 'target'
    advance(source_home, expected_epoch=0)
    manager = SessionManager(source_home, project_registry_state=ProjectRegistryState(None))
    try:
        opened = manager.create(provider='offline-fixture', model='offline-fixture', cwd=tmp_path,
                                auto_project=False, _session_id=replay.SESSION)
        opened.store.close()
    finally:
        manager._release_storage_lease()
    monkeypatch.setattr(replay.shutil, 'disk_usage', lambda _: namedtuple('Disk', 'free')(replay.FREE_FLOOR))
    replay.seed(source_home.resolve() / 'sessions' / replay.SESSION, target_home)
    session, _ = replay.sanitize(target_home, lambda text: text)
    semantic, timings = asyncio.run(asyncio.wait_for(replay.replay(target_home, session, 32_000), 10))
    assert len(semantic['cycles']) == len(timings) == 3
    for cycle in semantic['cycles']:
        assert cycle['after']['estimated_tokens'] <= 32_000
        assert cycle['marker']['seq'] == cycle['memory']['cursor']
