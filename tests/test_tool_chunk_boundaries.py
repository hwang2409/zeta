import hashlib
from pathlib import Path

import pytest

from zeta.protocol.types import ToolCall
from zeta.skills import SkillCatalog
from zeta.tools import ToolRegistry
from zeta.tools.bash import _OutputCapture


@pytest.mark.asyncio
async def test_capture_keeps_later_chunk_when_split_character_does_not_fit() -> None:
    capture = _OutputCapture(3, 7)
    try:
        chunks = [b'a\xe2\x98', b'\x83x', b'b', b'\xff\xe2']
        for chunk in chunks:
            await capture.append_async(chunk)
        await capture.finish_async()
        assert capture.data == b'ab'
        assert capture.truncated
        assert capture.full_size == len(b''.join(chunks))
        assert capture.tail_text == 'a☃xb��'
        # The saved copy stops exactly at its limit, inside the last chunk.
        capture.full_output.seek(0)
        assert capture.full_output.read() == b''.join(chunks)[:7]
        assert capture.saved_size == 7
    finally:
        await capture.aclose()
    assert capture.full_output.closed


@pytest.mark.asyncio
async def test_read_decodes_split_utf8_and_crlf_before_slicing(tmp_path: Path) -> None:
    data = b'a' * 65535 + '☃'.encode() + b'b' * 65532 + b'\n\r\nnext\rfinal'
    target = tmp_path / 'input.txt'
    target.write_bytes(data)
    registry = ToolRegistry(tmp_path, max_output_chars=64, skill_catalog=SkillCatalog.empty())
    try:
        result = await registry.execute(ToolCall('read', 'read', {'path': target.name, 'offset': 1, 'limit': 2}))
    finally:
        await registry.close()
    assert not result['isError']
    assert result['content'] == [{'type': 'text', 'text': '\nnext', 'truncated': False, 'full_size': 5}]
    assert result['structuredContent'] == {
        'path': str(target.resolve()), 'sha256': hashlib.sha256(data).hexdigest(), 'line_count': 3,
    }
