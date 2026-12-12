"""Measurement node: run only inside replay_session.py's copied session home."""

import asyncio
import os
import subprocess
import time
from pathlib import Path

import pytest

import zeta
from tests.test_notification_lanes import deliver
from zeta.core.context import ContextAssembler
from zeta.core.session import SessionManager
from zeta.protocol.types import Message, MessageRole, TextContent
from zeta.providers.payload_common import provider_messages


class NoCompletion:
    calls = 0

    def complete(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError('replay must not call a completion backend')


@pytest.mark.asyncio
async def test_repeated_fresh_eviction_growth():
    if not (session_id := os.environ.get('NOTIFICATION_REPLAY_SESSION_ID')):
        pytest.skip('requires a retained session copied by replay_session.py')
    home = Path(os.environ['NOTIFICATION_REPLAY_HOME'])
    assert home.parent.name.startswith('zeta-replay-'), 'refusing to open a non-replay home'
    files = [item for item in home.rglob('*') if item.is_file()]
    assert all(item.stat().st_nlink == 1 for item in files)
    head = (await asyncio.to_thread(subprocess.check_output, ['git', 'rev-parse', 'HEAD'], text=True)).strip()
    print(f'head={head} import={zeta.__file__} single_link_files={len(files)}')
    backend = NoCompletion()
    manager = await asyncio.to_thread(SessionManager, home)
    unknown_before = None
    prior_overflow_idle = 0

    for start, end in ((0, 10), (10, 20)):
        opened = await asyncio.to_thread(manager.open, session_id)
        with opened.store as store:
            store.bind_owner_thread()
            assembler = ContextAssembler(store, token_budget=140_000)
            for index in range(start, end):
                marker_count = store.compaction_marker_count()
                store.append_message(Message(MessageRole.ASSISTANT, [TextContent('post marker growth ' * (300 + index))]))
                if index == 0:
                    await deliver(store, 'child_idle', 'replay:promotion')
                handles = range(21) if index == 0 else (index + 20,)
                for handle in handles:
                    await deliver(store, 'agent_completion', f'replay:{handle}', child_session_path=f'agents/{handle}')
                if index == 10:
                    await deliver(store, 'agent_completion', 'replay:promotion')
                begin = time.monotonic()
                context = await assembler.assemble_context(
                    backend=backend, force=True, bypass_eviction_hysteresis=True,
                )
                projected = provider_messages(context.messages)
                assert backend.calls == 0
                (receipt,) = [m for m in projected if m.metadata.get('eviction_receipt') == 'notification']
                assert store.compaction_marker_count() == marker_count + 1
                lines = receipt.content[0].text.splitlines()
                recent = [line for line in lines if line.startswith('[notification lane ')]
                overflow = [line for line in lines if line.startswith('[notification overflow ')]
                nonlane = [line for line in lines if line.startswith('[notification nonlane]')]
                settled = recent + overflow + nonlane
                unknown = tuple(line for line in lines if line.startswith('[project inbox: settlement unknown]'))
                if unknown_before is None:
                    unknown_before = unknown
                assert unknown == unknown_before and len(unknown) == len(set(unknown))
                promoted = [line for line in recent if line.startswith('[notification lane replay:promotion]')]
                if index < 10:
                    assert not promoted
                elif index == 10:
                    (line,) = promoted
                    assert 'agent_completion=1 child_idle=1' in line
                    assert f'child_idle={prior_overflow_idle - 1}' in overflow[0].split()
                prior_overflow_idle = next(int(word.split('=')[1]) for word in overflow[0].split() if word.startswith('child_idle='))
                assert len(recent) == 16 and len(overflow) == 1 and len(nonlane) <= 1
                assert all(len(line) + 1 <= 640 for line in settled)
                assert all(len(line) + 1 <= 768 for line in lines)
                chars = sum(len(line) + 1 for line in settled)
                assert chars <= 11_520
                print(f'pass={index+1} settled_chars={chars} unknown={len(unknown)} unknown_chars={sum(map(len, unknown))} '
                      f'provider_projections=1 backend_calls={backend.calls} elapsed_s={time.monotonic()-begin:.3f} {overflow[0]}')
