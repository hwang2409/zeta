"""Private production replay of one retained session at one token budget.

Run only through the session replay owner, which copies the closed session into
a temporary ZETA_HOME and deletes it afterwards; this driver never copies data:

  uv run python scripts/bench/replay_session.py --session ID -- \
    .venv/bin/python -I -S scripts/bench/memory_context_replay.py --session ID ...

Hold the shared bench.lock while running.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import resource
import socket
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path

FILES = ('meta.json', 'conversation.jsonl')
# The live session's reconciliation progress; each run starts from a fresh cursor.
RECONCILE_STATE = ('memory-reconcile.json', 'memory-reconcile-errors.jsonl')
PRESSURE = 'word ' * 3200
MAX_TURNS = 64
SETTLE_COMPOSES = 4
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


def prepare(session_dir):
    """Reset reconciliation progress in the temporary copy; return payload-free input shape."""
    for name in RECONCILE_STATE:
        (session_dir / name).unlink(missing_ok=True)
    rows = {}
    with (session_dir / FILES[1]).open('rb') as transcript:
        for line in transcript:
            kind = json.loads(line).get('type')
            rows[kind] = rows.get(kind, 0) + 1
    prompt = json.loads((session_dir / FILES[0]).read_bytes()).get('system_prompt') or ''
    return {'sha256': {name: file_digest(session_dir / name) for name in FILES},
            'rows': sum(rows.values()), 'row_types': rows, 'system_prompt_chars': len(prompt)}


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
            or event.startswith(('subprocess.', 'os.spawn', 'os.posix_spawn', 'os.exec', 'os.fork'))
            # `import ctypes` opens the running process image; any named library (Security) is refused.
            or event == 'ctypes.dlopen' and args[0] is not None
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
        Message,
        MessageOrigin,
        MessageRole,
        TextContent,
        ToolCall,
        ToolResult,
        ToolUseContent,
        with_message_origin,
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
        FACT_FLOOR_CHAR_CAP,
        render_fact_floor,
        validate_fact_floor,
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


def range_gaps(ranges):
    return [[left[1], right[0]] for left, right in pairwise(ranges) if right[0] > left[1] + 1]


def row_kinds(store, first, count):
    """Payload-free kinds of the transcript rows after the memory cursor."""
    kinds = []
    with store.path.open('rb') as transcript:
        for line in transcript:
            row = json.loads(line)
            seq = row.get('seq')
            if type(seq) is int and first <= seq < first + count:
                message = (row.get('data') or {}).get('message') or {}
                kinds.append([seq, row.get('type'), row.get('lane'), message.get('role'),
                              sorted(message)[:8], row.get('parent_id') is None])
    return kinds


def failure_shape(failure):
    # Production failure messages can quote transcript rows; keep only their shape.
    return failure and [failure.seq_start, failure.seq_end, failure.terminal, len(failure.message),
                        digest(failure.message)]


async def replay(home, session_id, budget):
    from zeta.core.context import ContextAssembler
    from zeta.core.session import SessionManager
    from zeta.memory.auto import AutoMemoryConfig, AutoMemoryReconciler
    from zeta.memory.reconciler import ReconciliationResponse
    from zeta.project_registry import ProjectRegistry
    from zeta.protocol.types import (
        CompletionBackend,
        Message,
        MessageRole,
        StreamEvent,
        StreamEventType,
        TextContent,
    )
    from zeta.providers.completion import owned_completion
    from zeta.runtime.project_registry_state import ProjectRegistryState
    from zeta.storage_format import open_writer

    class Completion(CompletionBackend):
        model = provider = 'offline-fixture'
        busy = 0

        @owned_completion
        async def complete(self, messages, tool_schemas):
            # Production compaction maps at most three sources at once (compaction.py Semaphore(3)).
            require(self.busy < 3 and not tool_schemas, 'unexpected compaction dispatch')
            self.busy += 1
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
                self.busy -= 1

    evidence = None
    cycle = 0

    async def append(turn):
        nonlocal evidence
        evidence = await asyncio.to_thread(append_exchange, store, cycle, turn)

    async def invoke(prompt, retry_budget):
        try:
            require(all(held is not retry_budget for held in retry_budgets), 'unexpected memory retry')
            retry_budgets.append(retry_budget)
            seqs, reply = memory_reply(prompt, evidence, cycle)
        except ReplayError as exc:
            invoke_errors.append([str(exc), len(memory_calls), digest(prompt)])
            raise
        memory_calls.append({'prompt': digest(prompt), 'range': [seqs[0], seqs[-1]],
                             'reply': digest(reply), 'usage': USAGE})
        return ReconciliationResponse(encode(reply).decode(), USAGE)

    completions, retry_budgets, memory_calls, invoke_errors, range_errors = [], [], [], [], []
    with ExitStack() as stack:
        lease = await asyncio.to_thread(open_writer, home)
        stack.callback(lease.close)
        registry = ProjectRegistry(home / 'projects', _storage_lease=lease)
        project = await asyncio.to_thread(registry.create_project, 'Replay', 'Synthetic replay', memory_profile='zeta')
        project_id = project.project_id
        manager = await asyncio.to_thread(SessionManager, home, user_home=home,
                                          project_registry_state=ProjectRegistryState(registry))
        stack.callback(manager._release_storage_lease)
        opened = await asyncio.to_thread(manager.open, session_id)
        store = opened.store
        stack.callback(store.close)
        await asyncio.to_thread(manager.associate_project, opened.metadata, project_id)
        assembler = ContextAssembler(store, token_budget=budget, retained_tail=opened.metadata.retained_tail,
                                     system_prompt=opened.metadata.system_prompt, backend=Completion())
        stack.callback(assembler.discard_prepared_context)
        reconciler = AutoMemoryReconciler(registry=registry, project_id=project_id,
                                          session_id=session_id, session_dir=home / 'sessions' / session_id, invoke=invoke,
                                          storage_lease=await asyncio.to_thread(open_writer, home),
                                          config=AutoMemoryConfig(token_threshold=1, minimum_interval=0,
                                                                  idle_seconds=86400))
        assembler.on_before_eviction = reconciler.before_eviction
        reconcile_range = reconciler._reconcile_range

        async def observed_range(item):
            # Diagnostics only: production isolates range failures, so keep their payload-free frames.
            try:
                return await reconcile_range(item)
            except Exception as exc:
                range_errors.append([item.start, item.end, type(exc).__name__,
                                     [(Path(f.filename).name, f.name, f.lineno)
                                      for f in traceback.extract_tb(exc.__traceback__)][-6:]])
                raise

        reconciler._reconcile_range = observed_range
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
                markers = [marker_oracle(store)]
                call_count = len(completions)
                after = []
                # Recompose without new rows until production stops writing markers; each must be model-free.
                for _ in range(SETTLE_COMPOSES):
                    count = store.compaction_marker_count()
                    after.append(await compose(assembler))
                    require(len(completions) == call_count, f'post-marker recomposition called the model: cycle {cycle}')
                    if store.compaction_marker_count() == count:
                        break
                    markers.append(marker_oracle(store))
                else:
                    raise ReplayError(f'recomposition did not settle: cycle {cycle}, markers {markers}, after {after}')
                marker = markers[-1]
                marker['count'] = store.compaction_marker_count() - marker_count
                if previous is not None:
                    require(marker['range'][1] > previous['range'][1], 'marker range did not advance')
                    if previous['floor_counts'] == marker['floor_counts'] == [8, 16]:
                        require(marker['floor_bytes'] <= previous['floor_bytes'], 'saturated fact floor grew')
                previous = marker
                end = store.active_branch_head_sequence()
                reconciler.activity(end)
                try:
                    await asyncio.wait_for(reconciler.drain(), 300)
                except TimeoutError:
                    ranges = [call['range'] for call in memory_calls]
                    raise ReplayError(f'memory drain timed out: cycle {cycle}, cursor {reconciler.state.seq}, '
                                      f'end {end}, memory calls {len(ranges)}, distinct ranges '
                                      f'{len({tuple(r) for r in ranges})}, first {ranges[:12]}, '
                                      f'last {ranges[-12:]}, invoke errors {invoke_errors[:6]}, '
                                      f'last failure {failure_shape(reconciler.state.last_failure)}, range errors {range_errors[:4]}, '
                                      f'prompt gaps {range_gaps(ranges)[:5]}, rows after cursor '
                                      f'{row_kinds(store, reconciler.state.seq + 1, 12)}') from None
                elapsed.append((time.perf_counter_ns() - start) / 1e6)
                state = reconciler.state
                require(state.seq == end and not state.last_failure and not reconciler.terminal_receipts(),
                        f'memory reconciliation did not reach the durable end: cycle {cycle}, cursor {state.seq}, end {end}')
                view = await asyncio.to_thread(registry._entry_memory_view, project_id)
                entries = view['entries']
                require(len(entries) == cycle, 'memory must publish one entry per cycle')
                receipts = await asyncio.to_thread(registry._entry_memory_log, project_id)
                mirrors = await asyncio.to_thread(registry._entry_memory_mirrors, project_id)
                result.append({'before': before, 'attempts': attempts, 'after': after, 'markers': markers,
                               # Concurrent map dispatch order is scheduling-dependent; summaries keep source order.
                               'completions': sorted(completions[call_offset:], key=encode),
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
    parser.add_argument('--session', required=True, help='retained session ID copied by replay_session.py')
    parser.add_argument('--budget', type=int, required=True, choices=(32_000, 200_000))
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
    provenance = {'measured_sha': sha, 'src_tree': git(tree, 'rev-parse', 'HEAD:src'),
                  'driver_head': git(checkout, 'rev-parse', 'HEAD'),
                  'driver_sha256': file_digest(driver), 'python': sys.version.split()[0],
                  'platform': sys.platform}
    login = Path.home()
    home = Path(os.environ.get('ZETA_HOME', login / '.zeta')).resolve(strict=True)
    live = (login / '.zeta').resolve()
    require(home != live and not home.is_relative_to(live) and not home.is_relative_to(login),
            'run through scripts/bench/replay_session.py; ZETA_HOME must be its temporary copy')
    session_dir = home / 'sessions' / args.session
    result_dir = login / '.zeta' / 'scratch' / 'perf' / 'bench-memory-context-1887'
    require(result_dir.resolve(strict=True) == result_dir and args.output.parent == result_dir,
            'output must be in the private replay results directory')
    os.umask(0o077)
    with args.output.open('xb') as output:
        phase = 'offline setup'
        guard = OfflineGuard(login)
        try:
            shape = prepare(session_dir)
            (home / 'tmp').mkdir(exist_ok=True)
            os.environ.clear()
            os.environ.update(offline_environment(home))
            os.chdir(home)
            logging.disable(logging.CRITICAL)
            sys.dont_write_bytecode = True
            sys.addaudithook(guard)
            sys.path[:0] = [str(tree / 'src'), str(packages)]
            phase = 'imports'
            import zeta

            imported = Path(zeta.__file__).resolve(strict=True)
            require(imported.is_relative_to(tree / 'src' / 'zeta'), 'wrong production import')
            from zeta.context_eviction.token_estimates import estimated_text_tokens

            meta = json.loads((session_dir / FILES[0]).read_bytes())
            shape['system_prompt_tokens'] = estimated_text_tokens(meta.get('system_prompt') or '')
            phase = 'production journey'
            semantic, timings = asyncio.run(replay(home, args.session, args.budget))
            require(not guard.attempts, 'production attempted forbidden access')
            output.write(encode({'budget': args.budget, **provenance, 'import': str(imported),
                                 'session': args.session, 'input': shape,
                                 'pressure_bytes': len(PRESSURE), 'oracle': semantic,
                                 'resources': {'cycle_ms': timings, 'load1': os.getloadavg()[0],
                                               'rss_high_water': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                               'final_transcript_bytes': (session_dir / FILES[1]).stat().st_size}}) + b'\n')
        except Exception as exc:  # noqa: BLE001 - every failure becomes one payload-free result row
            frames = [(Path(f.filename).name, f.name, f.lineno)
                      for f in traceback.extract_tb(exc.__traceback__)]
            causes = []
            cause = exc.__cause__ or exc.__context__
            while cause is not None and len(causes) < 5:
                # Fixture diagnostics only; production messages can carry transcript text.
                causes.append([type(cause).__name__, str(cause) if isinstance(cause, ReplayError) else None,
                               [(Path(f.filename).name, f.name, f.lineno)
                                for f in traceback.extract_tb(cause.__traceback__)][-4:]])
                cause = cause.__cause__ or cause.__context__
            output.write(encode({**provenance, 'budget': args.budget, 'phase': phase,
                                 'error': type(exc).__name__, 'frames': frames, 'causes': causes,
                                 'message': str(exc) if isinstance(exc, ReplayError) else None,
                                 'guard_attempts': guard.attempts}) + b'\n')
            print(str(exc) if isinstance(exc, ReplayError) else f'{phase}: {type(exc).__name__}',
                  file=sys.stderr)
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
