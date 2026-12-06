"""Private production replay of one retained session: alternating base/candidate runs.

Run only through the session replay owner, which copies the closed session into
a temporary ZETA_HOME and deletes it afterwards; this driver never copies data
out of the live home:

  uv run python scripts/bench/replay_session.py --session ID -- \
    .venv/bin/python -I -S scripts/bench/memory_context_replay.py --session ID \
    --budget 32000 --pairs N --base BASE_WORKTREE --candidate CANDIDATE_WORKTREE --output RESULT

The outer process snapshots the copied home once, restores it before every run
and starts each tree's own virtualenv python on this driver with --tree. Run 1
sees the fresh copy; later runs see the restored copy. Hold the shared
bench.lock while running.
"""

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
import socket
import stat
import subprocess
import sys
import threading
import time
import traceback
from contextlib import ExitStack, nullcontext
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


# Random IDs (row ids and reconciliation keys are bare hex; memory entries and projects carry a
# prefix) and wall-clock stamps differ on every run.
VOLATILE = re.compile(rb'(?P<time>\d{4}-\d\d-\d\d(?:T[\d:.]+(?:Z|[+-]\d\d:\d\d)?)?)|\b(?:[a-z]{1,3}_)?[0-9a-f]{16,}\b')


def stable_digest(value):
    """Digest with volatile IDs replaced by first-seen ordinals and timestamps masked."""
    seen = {}

    def mask(match):
        if match.group('time'):
            return b'<time>'
        return b'<id%d>' % seen.setdefault(match.group(), len(seen))

    data = value.encode() if isinstance(value, str) else encode(value)
    return hashlib.sha256(VOLATILE.sub(mask, data)).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# Leaf frames of a thread that waits for work: the event loop in select, a pool worker on its queue.
IDLE_LEAVES = {('selectors.py', 'KqueueSelector.select'), ('selectors.py', 'EpollSelector.select'),
               ('thread.py', '_worker'), ('threading.py', 'Condition.wait')}
PROFILE_TOP = 400  # deep enough that small production frames get a measured share, not only a floor


class Sampler:
    """Payload-free wall-clock stack sampler over all threads, bucketed by journey phase.

    cProfile on 3.12 hooks every thread through one call stack (sys.monitoring), so to_thread
    work corrupts its times. Each tick counts a function once if it is on any working stack
    (cumulative) or is the leaf of one (self). Keys are file and qualname only, never values.
    A tick lands where the running thread gives up the GIL, so self time leans toward sleep and
    I/O call sites; read cumulative shares for attribution.
    """

    INTERVAL = 0.002

    def __init__(self, src):
        self.src = str(src) + os.sep
        self.phases = {}
        self.phase = None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, name='replay-sampler', daemon=True)

    def key(self, code):
        name = code.co_filename
        name = name[len(self.src):] if name.startswith(self.src) else '/'.join(Path(name).parts[-2:])
        return f'{name}:{code.co_qualname}'

    def run(self):
        own = threading.get_ident()
        wall, cpu = time.perf_counter(), time.process_time()
        while not self.stopped.wait(self.INTERVAL):
            bucket = self.phases.setdefault(self.phase, {'ticks': 0, 'idle': 0, 'wall': 0.0, 'cpu': 0.0,
                                                         'cum': {}, 'self': {}})
            # Process CPU next to wall time separates waiting (sleep, I/O) from work per phase.
            now_wall, now_cpu = time.perf_counter(), time.process_time()
            bucket['wall'] += now_wall - wall
            bucket['cpu'] += now_cpu - cpu
            wall, cpu = now_wall, now_cpu
            bucket['ticks'] += 1
            leaves, seen = set(), set()
            for ident, frame in sys._current_frames().items():
                leaf = frame.f_code
                if ident == own or (Path(leaf.co_filename).name, leaf.co_qualname) in IDLE_LEAVES:
                    continue
                leaves.add(self.key(leaf))
                while frame is not None:
                    seen.add(self.key(frame.f_code))
                    frame = frame.f_back
            if not leaves:
                bucket['idle'] += 1
            for name in seen:
                bucket['cum'][name] = bucket['cum'].get(name, 0) + 1
            for name in leaves:
                bucket['self'][name] = bucket['self'].get(name, 0) + 1

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopped.set()
        self.thread.join()

    def report(self):
        def top(counts, ticks):
            ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:PROFILE_TOP]
            return [[name, count, round(100 * count / ticks, 2)] for name, count in ranked]

        return {phase: {'interval_ms': self.INTERVAL * 1000, 'ticks': b['ticks'],
                        'wall_ms': round(b['wall'] * 1000), 'cpu_ms': round(b['cpu'] * 1000),
                        'idle_pct': round(100 * b['idle'] / b['ticks'], 2),
                        'cumulative': top(b['cum'], b['ticks']), 'self': top(b['self'], b['ticks'])}
                for phase, b in self.phases.items() if b['ticks']}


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


def summary_records(store):
    """Diagnostics only: summary markers covered by the latest eviction, their view records, and recall."""
    from zeta.context_eviction import EVICTION_KIND, recall_history

    branch = list(store.stream_rows(store.branch_refs()))
    evictions = [e for e in branch if e.type == 'compaction' and e.data.get('kind') == EVICTION_KIND]
    if not evictions:
        return []
    latest = evictions[-1].data
    view = [item.get('seq') for item in latest.get('view') or ()]
    records = []
    for entry in branch:
        if (entry.type == 'compaction' and entry.data.get('kind') != EVICTION_KIND
                and latest['source_seq_start'] <= entry.seq <= latest['source_seq_end']):
            text = recall_history(store, seq_start=entry.seq, seq_end=entry.seq)
            # [seq, records in the eviction view, recall renders it, recall chars]
            records.append([entry.seq, view.count(entry.seq), f'seq {entry.seq}:' in text, len(text)])
    return records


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


def view_defects(marker, active, types):
    """Payload-free reasons production would treat an eviction view as invalid (valid_eviction_view)."""
    view = marker.data.get('view')
    if not isinstance(view, list):
        return ['view']
    seqs = [item.get('seq') for item in view]
    start, end = marker.data['source_seq_start'], marker.data['source_seq_end']
    defects = [name for name, bad in (
        ('order', seqs != sorted(set(seqs))),
        ('span', any(not start <= seq <= end for seq in seqs)),
        ('inactive', sum(seq not in active for seq in seqs)),
        ('late', any(seq >= marker.seq for seq in seqs))) if bad]
    calls, orphans = set(), 0
    for item in view:
        message = item.get('message') or {}
        if message.get('role') == 'assistant':
            calls.update(block['tool_call']['id'] for block in message.get('content') or ()
                         if isinstance(block, dict) and block.get('type') == 'tool_use')
        elif message.get('role') == 'tool_result' and (message.get('tool_result') or {}).get('tool_call_id') not in calls:
            orphans += 1
    if 'inactive' in defects:
        missing = [[seq, types.get(seq)] for seq in seqs if seq not in active]
        defects[defects.index('inactive')] = ['inactive', len(missing), len(seqs), missing[:4]]
    if 'order' in defects:
        defects[defects.index('order')] = ['order', [seq for seq, after in pairwise(seqs) if after <= seq]]
    return defects + ([['orphan', orphans]] if orphans else [])


def failure_shape(failure):
    # Production failure messages can quote transcript rows; keep only their shape.
    return failure and [failure.seq_start, failure.seq_end, failure.terminal, len(failure.message),
                        digest(failure.message)]


async def replay(home, session_id, budget, sampler=None):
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
        memory_calls.append({'prompt': stable_digest(prompt), 'range': [seqs[0], seqs[-1]],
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
        plan_eviction = assembler._plan_eviction
        plans = []

        def observed_plan(**kwargs):
            # Diagnostics only: why production writes (or reuses) an eviction marker.
            branch = kwargs['branch']
            active = {entry.seq for entry in branch if entry.type in {'message', 'compaction'}}
            types = {entry.seq: entry.type for entry in branch}
            # The store's full-branch source set, which context preparation validates against.
            full = store.context_source_seqs()
            markers = [m for m in assembler._active_markers(branch) if m.data.get('kind') == 'evict']
            plan = plan_eviction(**kwargs)
            plans.append({'outcome': plan.outcome, 'range': [plan.source_start, plan.source_end],
                          'bypass': kwargs['bypass_hysteresis'],
                          'markers': [[m.seq, m.data['source_seq_start'], m.data['source_seq_end'],
                                       view_defects(m, active, types), view_defects(m, full, types)] for m in markers]})
            return plan

        assembler._plan_eviction = observed_plan
        try:
            require(reconciler.state.seq == 0, 'reconciliation state must start fresh')
            if sampler:
                sampler.phase = 'bootstrap'
            bootstrap = await compose(assembler)
            previous = None
            result = []
            elapsed = []
            for cycle in range(1, 4):
                if sampler:
                    sampler.phase = f'cycle{cycle}'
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
                marker['plans'] = [p for p in plans if p['outcome'] == 'marker']
                plans.clear()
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
                if sampler:
                    sampler.phase = 'oracle'
                # Diagnostic recall scan: outside the timed cycle; memory drain does not write the store.
                marker['summary_records'] = await asyncio.to_thread(summary_records, store)
                state = reconciler.state
                # Oversized real rows end as durable terminal receipts; the cursor still has to pass them.
                terminal = [[r.seq_start, r.seq_end, r.attempt_count, r.validation_summary]
                            for r in reconciler.terminal_receipts()]
                pending = state._value['pending_failures']
                failure = state.last_failure
                # A terminal failure stays visible as last_failure; it is settled when its receipt is durable.
                settled = failure is None or failure.terminal and any(
                    [failure.seq_start, failure.seq_end] == r[:2] for r in terminal)
                require(state.seq == end and settled and not pending,
                        f'memory reconciliation did not reach the durable end: cycle {cycle}, cursor {state.seq}, '
                        f'end {end}, last failure {failure_shape(state.last_failure)}, pending {len(pending)}, '
                        f'terminal {terminal[:6]}')
                view = await asyncio.to_thread(registry._entry_memory_view, project_id)
                entries = view['entries']
                require(len(entries) == cycle, 'memory must publish one entry per cycle')
                receipts = await asyncio.to_thread(registry._entry_memory_log, project_id)
                mirrors = await asyncio.to_thread(registry._entry_memory_mirrors, project_id)
                result.append({'before': before, 'attempts': attempts, 'after': after, 'markers': markers,
                               # Concurrent map dispatch order is scheduling-dependent; summaries keep source order.
                               'completions': sorted(completions[call_offset:], key=encode),
                               'memory': {'calls': memory_calls[memory_offset:], 'cursor': state.seq, 'end': end,
                                          'completed_ranges': state._value['completed_ranges'], 'terminal': terminal,
                                          'transcript_bytes': state.transcript_bytes,
                                          'transcript_tokens': state.transcript_tokens,
                                          'entries': stable_digest(entries),
                                          'receipts': [stable_digest(r) for r in receipts],
                                          'mirrors': stable_digest(mirrors)}})
            return {'bootstrap': bootstrap, 'cycles': result}, elapsed
        finally:
            await reconciler.close()


def git(tree, *args):
    return subprocess.check_output(['/usr/bin/git', '-c', 'core.fsmonitor=false', '-C', str(tree), *args], text=True,
                                   env={'PATH': os.defpath, 'HOME': '/var/empty',
                                        'GIT_CONFIG_NOSYSTEM': '1', 'GIT_OPTIONAL_LOCKS': '0'}).strip()


def run_one(args):
    """Child: one guarded production journey; its result row goes to stdout."""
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
    home = replay_home(login)
    session_dir = home / 'sessions' / args.session
    os.umask(0o077)
    with os.fdopen(sys.stdout.fileno(), 'wb', closefd=False) as output:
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
            with Sampler(tree / 'src') if args.profile else nullcontext() as sampler:
                if sampler:
                    sampler.phase = 'setup'
                start = time.perf_counter_ns()
                semantic, timings = asyncio.run(replay(home, args.session, args.budget, sampler))
                journey_ms = (time.perf_counter_ns() - start) / 1e6
            require(not guard.attempts, 'production attempted forbidden access')
            profile = {'profile': sampler.report()} if args.profile else {}
            output.write(encode({'budget': args.budget, **provenance, 'import': str(imported),
                                 'session': args.session, 'input': shape,
                                 'pressure_bytes': len(PRESSURE), 'oracle': semantic,
                                 'resources': {'journey_ms': journey_ms, 'cycle_ms': timings, 'load1': os.getloadavg()[0],
                                               'rss_high_water': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                               'final_transcript_bytes': (session_dir / FILES[1]).stat().st_size,
                                               **profile}}) + b'\n')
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


def replay_home(login):
    home = Path(os.environ.get('ZETA_HOME', login / '.zeta')).resolve(strict=True)
    live = (login / '.zeta').resolve()
    require(home != live and not home.is_relative_to(live) and not home.is_relative_to(login)
            and home.parent.name.startswith('zeta-replay-'),
            'run through scripts/bench/replay_session.py; ZETA_HOME must be its temporary copy')
    return home


def scan(home):
    """Every path under the home: (size, mtime_ns) for non-directories, None for directories."""
    paths = {}
    for path in home.rglob('*'):
        info = path.lstat()
        paths[path.relative_to(home)] = None if stat.S_ISDIR(info.st_mode) else (info.st_size, info.st_mtime_ns)
    return paths


def snapshot(home, store, skip):
    """Copy every file outside `skip` (the large child-agent tree) into `store`; return the fresh scan."""
    initial = scan(home)
    for rel, info in initial.items():
        if info is not None and not rel.is_relative_to(skip):
            (store / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(home / rel, store / rel)
    return initial


def restore(home, store, initial):
    """Delete what a run created, copy back what it changed, and prove the home equals the fresh copy."""
    current = scan(home)
    for rel in sorted(current.keys() - initial.keys(), reverse=True):  # children before their directory
        (home / rel).rmdir() if current[rel] is None else (home / rel).unlink()
    for rel, info in initial.items():
        if info is not None and current.get(rel) != info:
            require((store / rel).is_file(), 'a run changed a file outside the snapshot')
            (home / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(store / rel, home / rel)
    require(scan(home) == initial, 'restored replay home differs from the fresh copy')


def oracle_digest(oracle):
    """Canonical behavior oracle: plan and summary-recall diagnostics are excluded, everything else must match."""
    oracle = json.loads(encode(oracle))
    for cycle in oracle['cycles']:
        for marker in cycle['markers']:
            marker.pop('plans', None)
            marker.pop('summary_records', None)
    return digest(oracle)


def run_pairs(args):
    """Outer: alternate base and candidate runs (ABBA) on one restored copy; one row per run."""
    login = Path.home()
    home = replay_home(login)
    result_dir = login / '.zeta' / 'scratch' / 'perf' / 'bench-memory-context-1887'
    require(result_dir.resolve(strict=True) == result_dir and args.output.parent == result_dir,
            'output must be in the private replay results directory')
    trees = {'base': args.base.resolve(strict=True), 'candidate': args.candidate.resolve(strict=True)}
    shas = {label: git(tree, 'rev-parse', 'HEAD') for label, tree in trees.items()}
    store = home.parent / 'pairs-snapshot'
    os.umask(0o077)
    store.mkdir()
    initial = snapshot(home, store, Path('sessions', args.session, 'agents'))
    with args.output.open('xb') as output:
        for pair in range(args.pairs):
            for label in ('base', 'candidate') if pair % 2 == 0 else ('candidate', 'base'):
                restore(home, store, initial)
                tree = trees[label]
                start = time.perf_counter_ns()
                child = subprocess.run([str(tree / '.venv' / 'bin' / 'python'), '-I', '-S', str(Path(__file__).resolve()),
                                        '--tree', str(tree), '--sha', shas[label], '--session', args.session,
                                        '--budget', str(args.budget), *['--profile'] * args.profile],
                                       stdout=subprocess.PIPE, check=False)
                wall_ms = (time.perf_counter_ns() - start) / 1e6
                lines = child.stdout.splitlines()
                row = json.loads(lines[-1]) if lines else {}
                oracle = 'oracle' in row and oracle_digest(row['oracle'])
                output.write(encode({'pair': pair, 'label': label, 'tree': str(tree), 'exit': child.returncode,
                                     'process_ms': wall_ms, 'oracle_digest': oracle, 'row': row}) + b'\n')
                output.flush()
                print(f'pair {pair} {label} exit {child.returncode} journey_ms '
                      f'{oracle and row["resources"]["journey_ms"]:.0f} oracle {oracle and oracle[:12]}', flush=True)
                require(child.returncode == 0 and oracle, f'{label} run failed in pair {pair}')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True, help='retained session ID copied by replay_session.py')
    parser.add_argument('--budget', type=int, required=True, choices=(32_000, 200_000))
    parser.add_argument('--pairs', type=int, default=1)
    parser.add_argument('--base', type=Path, help='pristine base production worktree')
    parser.add_argument('--candidate', type=Path, help='pristine candidate production worktree')
    parser.add_argument('--output', type=Path, help='new private JSONL result file')
    parser.add_argument('--profile', action='store_true',
                        help='add a payload-free stack-sample profile per phase (perturbs timing; not for A/B)')
    parser.add_argument('--tree', type=Path, help=argparse.SUPPRESS)  # child run, started by the outer loop
    parser.add_argument('--sha', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tree:
        require(args.sha, 'child run requires --sha')
        return run_one(args)
    require(args.base and args.candidate and args.output and args.pairs > 0, 'pairs run requires --base, --candidate, --output')
    return run_pairs(args)


if __name__ == '__main__':
    sys.exit(main())
