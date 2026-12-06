"""Private production replay. See --help; run under the shared bench.lock."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import resource
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack, contextmanager
from pathlib import Path

SESSION = 'fa88d48c694f4d2b82c0bfff351f3805'
FILES = ('meta.json', 'conversation.jsonl')
META = ('version', 'session_id', 'created_at', 'updated_at', 'retained_tail',
        'compaction_budget', 'system_prompt')
FREE_FLOOR = 20 * 2**30
PRESSURE = 'word ' * 3200
MAX_TURNS = 64
SECRET_KEY = re.compile(r'(?:password|passwd|secret|credential|api[_-]?key|access[_-]?token|refresh[_-]?token|authorization|cookies?|selected_accounts|account_switch_sequences)$', re.I)
OPAQUE = re.compile(r'[A-Za-z0-9+/=_-]{96,}|(?:https?://)[^\s/]+:[^\s/]+@')
USAGE = {'input_tokens': 1, 'output_tokens': 1}


class ReplayError(RuntimeError):
    """Only fixed fixture diagnostics belong in this exception."""


def require(condition, diagnostic):
    if not condition:
        raise ReplayError(diagnostic)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, info.st_nlink)


def copy_file(source_fd, name, target):
    free = shutil.disk_usage(target.parent).free
    require(free >= FREE_FLOOR, 'less than 20 GiB free before copy')
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                           dir_fd=source_fd), 'rb') as source:
        before = os.fstat(source.fileno())
        require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1,
                'source must be a regular single-link file')
        with target.open('xb') as dest:
            # Byte streaming cannot use filesystem link or clone operations.
            shutil.copyfileobj(source, dest, length=1024 * 1024)
        after = os.fstat(source.fileno())
        named = os.stat(name, dir_fd=source_fd, follow_symlinks=False)
        require(identity(before) == identity(after) == identity(named), 'source changed during copy')
        dst = target.lstat()
        require(dst.st_size == before.st_size and dst.st_nlink == 1
                and (dst.st_dev, dst.st_ino) != (before.st_dev, before.st_ino), 'unsafe copy destination')
        return {'name': name, 'bytes': dst.st_size, 'free_before': free,
                'source': identity(before), 'dest': identity(dst), 'method': 'streamed bytes',
                'source_unchanged': True}


def seed(source, home):
    raw = home / 'raw'
    raw.mkdir(mode=0o700, parents=True)
    with ExitStack() as stack:
        # Walk from / with no symlink resolution, including every ancestor.
        fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, fd)
        for part in source.parts[1:]:
            fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            stack.callback(os.close, fd)
        manifest = [copy_file(fd, name, raw / name) for name in FILES]
        require(all(tuple(row['source']) == identity(os.stat(row['name'], dir_fd=fd,
                    follow_symlinks=False)) for row in manifest), 'source changed between copies')
    return manifest


def scrub(value, redact):
    if isinstance(value, str):
        return OPAQUE.sub('[opaque omitted]', redact(value))
    if isinstance(value, list):
        return [scrub(item, redact) for item in value]
    if isinstance(value, dict):
        result = {scrub(key, redact): '[omitted]' if SECRET_KEY.search(key) else scrub(item, redact)
                  for key, item in value.items()}
        require(len(result) == len(value), 'redaction collided with another object key')
        return result
    return value


def sanitize(home, redact):
    raw = home / 'raw'
    target = home / 'sessions' / SESSION
    target.mkdir(mode=0o700, parents=True)
    meta = json.loads((raw / FILES[0]).read_bytes())
    require(meta['session_id'] == SESSION and isinstance(meta['cwd'], str), 'metadata identity mismatch')
    with (raw / FILES[1]).open('rb') as inp, (target / FILES[1]).open('xb') as out:
        header = json.loads(inp.readline())
        require(header['type'] == 'header' and header['data']['session_id'] == SESSION
                and header['data']['cwd'] == meta['cwd'], 'transcript header identity mismatch')
        header['data']['cwd'] = '/'
        # Preserve existing row ordering and serialization key order for production prompt rendering.
        out.write(json.dumps(scrub(header, redact)).encode() + b'\n')
        for line in inp:
            require(line.endswith(b'\n'), 'unterminated transcript row')
            row = json.loads(line)
            require(type(row) is dict and row.get('type') != 'header', 'unexpected transcript row')
            out.write(json.dumps(scrub(row, redact)).encode() + b'\n')
    safe = {key: scrub(meta[key], redact) for key in META if key in meta}
    safe.update(cwd='/', provider='offline-fixture', model='offline-fixture', selected_accounts={})
    (target / FILES[0]).write_bytes(encode(safe))
    shutil.rmtree(raw)
    return target, {name: file_digest(target / name) for name in FILES}


@contextmanager
def temp_root(parent):
    prefix = f'zeta-memory-context-{os.getuid()}-'
    stale = next(parent.glob(prefix + '*'), None)
    require(stale is None, f'stale replay root: {stale}')
    caught = None

    def interrupt(number, _frame):
        nonlocal caught
        caught = number
        raise KeyboardInterrupt

    signals = (signal.SIGINT, signal.SIGTERM)
    old = {number: signal.signal(number, interrupt) for number in signals}
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
    root = None
    try:
        root = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        yield root
    finally:
        for number in signals:
            signal.signal(number, signal.SIG_IGN)
        try:
            if root is not None:
                shutil.rmtree(root)
                require(not root.exists(), 'replay root remains after cleanup')
        finally:
            for number, handler in old.items():
                signal.signal(number, handler)
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        if caught is not None:
            raise SystemExit(128 + caught)


def offline_environment(root):
    return {'HOME': str(root), 'ZETA_HOME': str(root),
            **{key: str(root / part) for key, part in {
                'ZETA_ACCOUNT_HOME': 'accounts', 'CODEX_HOME': 'codex',
                'CLAUDE_CONFIG_DIR': 'claude', 'TMPDIR': 'tmp',
                'XDG_CONFIG_HOME': 'config', 'XDG_CACHE_HOME': 'cache',
                'XDG_DATA_HOME': 'data', 'XDG_STATE_HOME': 'state',
            }.items()}}


class OfflineGuard:
    def __init__(self, login_home):
        self.attempts = []
        self.live = tuple(login_home / name for name in
                          ('.zeta', '.codex', '.claude', '.config', '.aws', 'Library/Keychains'))

    def __call__(self, event, args):
        denied = (
            event.startswith('socket.') and (event != 'socket.__new__' or args[1] != socket.AF_UNIX)
            or event.startswith(('subprocess.', 'os.spawn', 'os.posix_spawn', 'os.exec', 'os.fork', 'ctypes.dl'))
            or event in {'os.system', 'os.login_tty', 'pty.spawn'}
        )
        # The source is only opened through the copy owner's read-only directory fds.
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0]))
            denied |= any(path.is_relative_to(root) for root in self.live)
        if denied:
            self.attempts.append(event)
            raise ReplayError('offline guard refused ' + event)


def append_exchange(store, cycle, turn):
    from zeta.protocol.types import (
        Message, MessageOrigin, MessageRole, TextContent, ToolCall, ToolResult,
        ToolUseContent, with_message_origin,
    )

    call = f'fixture-{cycle}-{turn}'
    user = store.append_message(with_message_origin(
        Message(MessageRole.USER, [TextContent(f'Fixture evidence for cycle {cycle}, turn {turn}.')]),
        MessageOrigin.USER,
    ))
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(ToolCall(call, 'read', {'path': 'fixture'}))]))
    store.append_message(Message(MessageRole.TOOL_RESULT, tool_result=ToolResult(call, PRESSURE)))
    store.append_message(Message(MessageRole.ASSISTANT, [TextContent('Fixture exchange complete.')]))
    return user.seq


def memory_reply(prompt, evidence, cycle):
    prefix, sep, suffix = prompt.partition('\nCompleted transcript rows:\n')
    require(sep and prefix.startswith('You reconcile durable transcript evidence'), 'unexpected memory prompt')
    rows = json.loads(suffix)
    seqs = [row['seq'] for row in rows]
    require(seqs and all(type(seq) is int for seq in seqs)
            and seqs == sorted(set(seqs)), 'invalid memory prompt range')
    operations = []
    if evidence in seqs:
        row = rows[seqs.index(evidence)]
        require(row['authorship'] == 'user', 'memory evidence is not user-authored')
        operations.append({'op': 'add', 'kind': 'brief', 'text': f'Fixture cycle {cycle} is complete.',
                           'sources': [{'seq_start': evidence, 'seq_end': evidence}],
                           'reason': 'durable fixture evidence'})
    return seqs, {'operations': operations}


async def compose(assembler):
    context = await assembler.assemble_context()
    request = await assembler.admit_request(context.messages, [])
    require(request.estimated_tokens <= request.token_budget, 'request admission exceeded its budget')
    return {'prompt': digest([message.to_dict() for message in request.messages]),
            'roles': [message.role.value for message in request.messages],
            'context_tokens': context.token_count, 'estimated_tokens': request.estimated_tokens,
            'budget': request.token_budget, 'compacted': context.compacted}


async def pressure_cycle(store, assembler, append):
    count = store.compaction_marker_count()
    attempts = []
    for turn in range(1, MAX_TURNS + 1):
        await append(turn)
        attempts.append(await compose(assembler))
        if store.compaction_marker_count() != count:
            require(store.compaction_marker_count() == count + 1, 'multiple markers for one exchange')
            return attempts
    raise ReplayError('bounded one-exchange cadence did not trigger a marker')


def marker_oracle(store):
    from zeta.context_eviction._fact_floor import (
        FACT_FLOOR_CHAR_CAP, render_fact_floor, validate_fact_floor,
    )

    marker = store.latest_compaction_marker()
    data = dict(marker.data)
    refs = {ref.id: ref.seq for ref in store.branch_refs()}
    data['replaces'] = [refs[row_id] for row_id in data.get('replaces', ())]
    data.pop('telemetry', None)
    span = [data['source_seq_start'], data['source_seq_end']]
    require(0 < span[0] <= span[1] < marker.seq, 'invalid marker span')
    floor = data.get('fact_floor')
    lengths = [0, 0]
    if floor is not None:
        require(validate_fact_floor(floor), 'invalid retained fact floor')
        rendered = render_fact_floor(floor)
        require(rendered is None or len(rendered.content[0].text) <= FACT_FLOOR_CHAR_CAP, 'fact floor too large')
        lengths = [len(floor['oldest']), len(floor['newest'])]
    return {'seq': marker.seq, 'range': span, 'kind': data.get('kind', 'summary'),
            'marker': digest(data), 'summary': digest(data.get('summary')),
            'view_and_receipts': digest(data.get('view')), 'view_bytes': len(encode(data.get('view'))),
            'floor_counts': lengths, 'floor_bytes': len(encode(floor))}


async def replay(home, session_dir, budget):
    from zeta.core.context import ContextAssembler
    from zeta.core.session import SessionManager
    from zeta.memory.auto import AutoMemoryConfig, AutoMemoryReconciler
    from zeta.memory.reconciler import ReconciliationResponse
    from zeta.protocol.types import (
        CompletionBackend, Message, MessageRole, StreamEvent, StreamEventType, TextContent,
    )
    from zeta.providers.completion import owned_completion
    from zeta.runtime.project_registry_state import ProjectRegistryState
    from zeta.project_registry import ProjectRegistry
    from zeta.storage_format import advance, open_writer

    class Completion(CompletionBackend):
        model = provider = 'offline-fixture'
        busy = False

        @owned_completion
        async def complete(self, messages, tool_schemas):
            require(not self.busy and not tool_schemas, 'unexpected compaction dispatch')
            self.busy = True
            try:
                estimate = assembler.estimate_request(messages, tool_schemas)
                require(estimate <= budget, 'compaction dispatch exceeds budget')
                request = digest([message.to_dict() for message in messages])
                summary = f'Fixture summary {request}.'
                completions.append({'request': request, 'source': digest(messages[-1].to_dict()),
                                    'estimate': estimate, 'summary': digest(summary), 'usage': USAGE})
                yield StreamEvent(StreamEventType.MESSAGE_END,
                                  message=Message(MessageRole.ASSISTANT, [TextContent(summary)]),
                                  data={'usage': USAGE})
            finally:
                self.busy = False

    evidence = None
    cycle = 0

    async def append(turn):
        nonlocal evidence
        evidence = await asyncio.to_thread(append_exchange, store, cycle, turn)

    async def invoke(prompt, retry_budget):
        require(all(held is not retry_budget for held in retry_budgets), 'unexpected memory retry')
        retry_budgets.append(retry_budget)
        seqs, reply = memory_reply(prompt, evidence, cycle)
        memory_calls.append({'prompt': digest(prompt), 'range': [seqs[0], seqs[-1]],
                             'reply': digest(reply), 'usage': USAGE})
        return ReconciliationResponse(encode(reply).decode(), USAGE)

    await asyncio.to_thread(advance, home, expected_epoch=0)
    completions, retry_budgets, memory_calls = [], [], []
    with ExitStack() as stack:
        lease = await asyncio.to_thread(open_writer, home)
        stack.callback(lease.close)
        registry = ProjectRegistry(home / 'projects', _storage_lease=lease)
        project = await asyncio.to_thread(registry.create_project, 'Replay', 'Synthetic replay', memory_profile='zeta')
        project_id = project.project_id
        manager = await asyncio.to_thread(SessionManager, home, user_home=home,
                                          project_registry_state=ProjectRegistryState(registry))
        stack.callback(manager._release_storage_lease)
        opened = await asyncio.to_thread(manager.open, SESSION)
        store = opened.store
        stack.callback(store.close)
        await asyncio.to_thread(manager.associate_project, opened.metadata, project_id)
        assembler = ContextAssembler(store, token_budget=budget, retained_tail=opened.metadata.retained_tail,
                                     system_prompt=opened.metadata.system_prompt, backend=Completion())
        stack.callback(assembler.discard_prepared_context)
        reconciler = AutoMemoryReconciler(registry=registry, project_id=project_id,
                                          session_id=SESSION, session_dir=session_dir, invoke=invoke,
                                          storage_lease=await asyncio.to_thread(open_writer, home),
                                          config=AutoMemoryConfig(token_threshold=1, minimum_interval=0,
                                                                  idle_seconds=86400))
        assembler.on_before_eviction = reconciler.before_eviction
        try:
            require(reconciler.state.seq == 0, 'reconciliation state must start fresh')
            bootstrap = await compose(assembler)
            previous = None
            result = []
            elapsed = []
            for cycle in range(1, 4):
                start = time.perf_counter_ns()
                call_offset = len(completions)
                memory_offset = len(memory_calls)
                evidence = None
                before = await compose(assembler)
                marker_count = store.compaction_marker_count()
                attempts = await pressure_cycle(store, assembler, append)
                marker = marker_oracle(store)
                marker['count'] = marker_count + 1
                call_count = len(completions)
                after = await compose(assembler)
                require(len(completions) == call_count and store.compaction_marker_count() == marker['count'],
                        'normal recomposition did not reuse marker')
                if previous is not None:
                    require(marker['range'][1] > previous['range'][1], 'marker range did not advance')
                    if previous['floor_counts'] == marker['floor_counts'] == [8, 16]:
                        require(marker['floor_bytes'] <= previous['floor_bytes'], 'saturated fact floor grew')
                previous = marker
                end = store.active_branch_head_sequence()
                reconciler.activity(end)
                await asyncio.wait_for(reconciler.drain(), 300)
                elapsed.append((time.perf_counter_ns() - start) / 1e6)
                state = reconciler.state
                require(state.seq == end and not state.last_failure and not reconciler.terminal_receipts(),
                        f'memory reconciliation did not reach the durable end: cycle {cycle}, cursor {state.seq}, end {end}')
                view = await asyncio.to_thread(registry._entry_memory_view, project_id)
                entries = view['entries']
                require(len(entries) == cycle, 'memory must publish one entry per cycle')
                receipts = await asyncio.to_thread(registry._entry_memory_log, project_id)
                mirrors = await asyncio.to_thread(registry._entry_memory_mirrors, project_id)
                result.append({'before': before, 'attempts': attempts, 'after': after,
                               'marker': marker, 'completions': completions[call_offset:],
                               'memory': {'calls': memory_calls[memory_offset:], 'cursor': state.seq,
                                          'transcript_bytes': state.transcript_bytes,
                                          'transcript_tokens': state.transcript_tokens,
                                          'entries': digest(entries), 'receipts': [digest(r) for r in receipts],
                                          'mirrors': digest(mirrors)}})
            return {'bootstrap': bootstrap, 'cycles': result}, elapsed
        finally:
            await reconciler.close()


def git(tree, *args):
    return subprocess.check_output(['/usr/bin/git', '-c', 'core.fsmonitor=false', '-C', str(tree), *args], text=True,
                                   env={'PATH': os.defpath, 'HOME': '/var/empty',
                                        'GIT_CONFIG_NOSYSTEM': '1', 'GIT_OPTIONAL_LOCKS': '0'}).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree', type=Path, required=True, help='pristine production checkout')
    parser.add_argument('--sha', required=True, help='expected full production commit SHA')
    parser.add_argument('--output', type=Path, required=True, help='new private JSONL result file')
    args = parser.parse_args()
    require(sys.flags.isolated and sys.flags.no_site and not sys.flags.optimize,
            'start with the worktree virtualenv python -I -S')
    venv = Path(sys.executable).parent.parent
    packages = venv / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
    require((venv / 'pyvenv.cfg').is_file() and packages.is_dir(), 'worktree virtualenv required')
    require(not any(name == 'zeta' or name.startswith('zeta.') for name in sys.modules),
            'zeta imported before the replay guard')
    tree = args.tree.resolve(strict=True)
    sha = git(tree, 'rev-parse', 'HEAD')
    require(sha == args.sha and not git(tree, 'status', '--porcelain', '--untracked-files=all', '--', 'src/'),
            'production tree or SHA mismatch')
    driver = Path(__file__).resolve(strict=True)
    checkout = driver.parents[2]
    provenance = {'measured_sha': sha, 'driver_head': git(checkout, 'rev-parse', 'HEAD'),
                  'driver_sha256': file_digest(driver), 'python': sys.version.split()[0],
                  'platform': sys.platform}
    login = Path.home()
    source = login / '.zeta' / 'sessions' / SESSION
    result_dir = login / '.zeta' / 'scratch' / 'perf' / 'bench-memory-context-1887'
    require(result_dir.resolve(strict=True) == result_dir and args.output.parent == result_dir,
            'output must be in the private replay results directory')
    parent = Path('/tmp').resolve(strict=True)
    require(not parent.is_relative_to(login), 'temporary parent inside live home')
    os.umask(0o077)
    with args.output.open('xb') as output:
        phase = 'temporary root'
        budget = None
        manifest = None
        root = None
        guard = OfflineGuard(login)
        try:
            with temp_root(parent) as root:
                phase = 'offline setup'
                (root / 'tmp').mkdir()
                os.environ.clear()
                os.environ.update(offline_environment(root))
                os.chdir(root)
                logging.disable(logging.CRITICAL)
                sys.dont_write_bytecode = True
                sys.addaudithook(guard)
                sys.path[:0] = [str(tree / 'src'), str(packages)]
                for budget in (32_000, 200_000):
                    manifest = None
                    home = root / str(budget)
                    phase = 'copy'
                    manifest = seed(source, home)
                    phase = 'imports'
                    import zeta
                    from zeta.memory.safety import redact_secrets

                    imported = Path(zeta.__file__).resolve(strict=True)
                    require(imported.is_relative_to(tree / 'src' / 'zeta'), 'wrong production import')
                    phase = 'sanitize'
                    session_dir, hashes = sanitize(home, redact_secrets)
                    phase = 'production journey'
                    semantic, timings = asyncio.run(replay(home, session_dir, budget))
                    require(not guard.attempts, 'production attempted forbidden access')
                    output.write(encode({'budget': budget, **provenance, 'import': str(imported),
                                         'session': SESSION, 'input': hashes, 'copy_manifest': manifest,
                                         'pressure_bytes': len(PRESSURE), 'oracle': semantic,
                                         'resources': {'cycle_ms': timings, 'load1': os.getloadavg()[0],
                                                       'rss_high_water': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                                       'final_transcript_bytes': (session_dir / FILES[1]).stat().st_size}}) + b'\n')
                    output.flush()
        except (Exception, SystemExit) as exc:
            frames = [(Path(f.filename).name, f.name, f.lineno)
                      for f in traceback.extract_tb(exc.__traceback__)]
            output.write(encode({**provenance, 'budget': budget, 'phase': phase, 'copy_manifest': manifest,
                                 'error': type(exc).__name__, 'frames': frames,
                                 'guard_attempts': guard.attempts}) + b'\n')
            if isinstance(exc, ReplayError):
                print(str(exc), file=sys.stderr)
            else:
                print(f'{phase}: {type(exc).__name__}', file=sys.stderr)
            if isinstance(exc, SystemExit):
                return exc.code
            return 1
        finally:
            output.write(encode({'kind': 'cleanup', 'root': str(root),
                                 'removed': root is not None and not root.exists()}) + b'\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
