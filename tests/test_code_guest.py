from __future__ import annotations

import asyncio
import json
import threading

import pytest

from tests.support.owned import await_or_fail
from zeta.tools.code._guest import GuestError, run_guest


async def test_guest_runs_dependent_calls_without_ambient_io():
    entered = []

    async def dispatch(name, args, index, approval_wait, wall_left):
        entered.append((name, args, index))
        return {"ok": True, "value": args["x"]}

    result = await await_or_fail(run_guest('''
        const Javy = 'local';
        const a = await tools.read({x: 1});
        const b = await tools.read({x: a + 1});
        output([b, typeof globalThis.Javy, typeof Date, typeof fetch, typeof Math.random]);
        ''', ["read"], dispatch), what="Javy dependent calls")
    assert json.loads(result) == [2, "undefined", "undefined", "undefined", "undefined"]
    assert entered == [("read", {"x": 1}, 1), ("read", {"x": 2}, 2)]


async def test_guest_oversized_reply_leaves_siblings_intact():
    sizes = [6200, 65536, 65514, 6200]
    # Preserve both order and full content, without outputting the large replies to the model.
    async def dispatch(name, args, index, approval_wait, wall_left):
        return {"ok": True, "value": str(index % 10) * sizes[index - 1]}

    result = await await_or_fail(run_guest(f'''
        const replies = await Promise.allSettled({json.dumps(sizes)}.map(() => tools.read({{}})));
        output(replies.map((reply, i) => reply.status === 'fulfilled'
            ? reply.value === String((i + 1) % 10).repeat({json.dumps(sizes)}[i])
            : [reply.reason.name, reply.reason.message]));
        ''', ["read"], dispatch), what="Javy multi-frame replies")
    assert json.loads(result) == [
        True, ["ToolError", "inner result is 65558 bytes; the code bridge limit is 65536 bytes per result"],
        True, True,
    ]


async def test_cancel_drains_host_and_guest():
    both_entered = asyncio.Event()
    blocked = asyncio.Event()
    entered = []
    canceled = []

    async def dispatch(name, args, index, approval_wait, wall_left):
        entered.append(index)
        if len(entered) == 2:
            both_entered.set()
        try:
            await await_or_fail(blocked.wait(), what="pending nested tool must be canceled")
        except asyncio.CancelledError:
            canceled.append(index)
            raise

    task = asyncio.create_task(run_guest('await Promise.all([tools.read({}), tools.read({})]);', ["read"], dispatch))
    try:
        await await_or_fail(both_entered.wait(), what="guest dispatches both calls")
    finally:
        task.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await await_or_fail(task, timeout=20, what="canceled guest is joined")
        finally:
            blocked.set()
    assert sorted(canceled) == [1, 2]
    assert not any(t.name == "zeta-code-guest" for t in threading.enumerate())


async def test_wall_deadline_joins_guest():
    with pytest.raises(TimeoutError):
        await await_or_fail(run_guest("while(true){}", [], None, wall=0.1), what="guest hard wall")
    assert not any(t.name == "zeta-code-guest" for t in threading.enumerate())


async def test_guest_memory_and_missing_output():
    result = await await_or_fail(run_guest('''
        let denied = false;
        try { new ArrayBuffer(48 * 1024 * 1024); } catch { denied = true; }
        output(denied);
        ''', [], None), what="guest memory cap")
    assert result == b"true"
    with pytest.raises(GuestError, match=r"finish with output\(value\)"):
        await await_or_fail(run_guest("42;", [], None), what="guest requires explicit output")


async def test_missing_runtime_does_not_prevent_loading_tool(monkeypatch):
    from zeta.tools.code import _guest

    def missing(name):
        assert name == "wasmtime"
        raise ModuleNotFoundError(name)

    _guest.load_guest.cache_clear()
    monkeypatch.setattr(_guest, "import_module", missing)
    with pytest.raises(GuestError, match=r"uv tool upgrade --reinstall zeta"):
        await await_or_fail(run_guest("output(1);", [], None), what="missing runtime")


async def test_guest_compiles_once_and_keeps_no_state_between_calls(monkeypatch):
    # ZETA-413: a Cranelift compile per call cost ~200 ms and a native memory burst per call.
    import wasmtime

    from zeta.tools.code import _guest

    compiles = []
    compile_module = wasmtime.Module.__init__

    def counting(self, engine, wasm):
        if isinstance(wasm, bytes):
            compiles.append(len(wasm))
        compile_module(self, engine, wasm)

    _guest.load_guest.cache_clear()
    # test-contract: complexity one Cranelift compile per process, not one per call
    monkeypatch.setattr(wasmtime.Module, "__init__", counting)
    seen = []
    for _ in range(3):
        result = await await_or_fail(run_guest('''
            const seen = typeof globalThis.leaked;
            globalThis.leaked = 1;
            output(seen);
            ''', [], None), what="Javy call with cached compile")
        seen.append(json.loads(result))
    assert seen == ["undefined"] * 3, "guest state carried over between calls"
    assert len(compiles) == 1, f"Javy artifact compiled {len(compiles)} times for 3 calls"


async def test_guest_json_undefined_matches_json_stringify_and_rejects_non_json():
    received = []

    async def dispatch(name, args, index, approval_wait, wall_left):
        received.append((name, args))
        return {"ok": True, "value": args}

    result = await await_or_fail(run_guest('''
        const sparse = [];
        sparse[0] = 1;
        sparse[2] = 3;
        const a = await tools.read({path: 'p', offset: undefined, nested: {keep: 1, drop: undefined}, list: [1, undefined, 3]});
        const b = await tools.read();
        const c = await tools.call('read', undefined);
        const bad = [];
        for (const fn of [
            () => output(NaN),
            () => output(Infinity),
            () => output(() => 1),
            () => output(Symbol('x')),
            () => output({fn: () => 1}),
            () => output([Symbol('y')]),
        ]) {
            try { fn(); bad.push('unexpected'); }
            catch (e) { bad.push(e.message); }
        }
        let badArg = 'unexpected';
        try { await tools.read({path: 'p', limit: NaN}); }
        catch (e) { badArg = e.message; }
        output({a, b, c, dropped: undefined, nested: {keep: true, drop: undefined}, list: [1, undefined, 3], sparse, bad, badArg});
        ''', ["read"], dispatch), what="undefined JSON semantics")
    assert received == [
        ("read", {"path": "p", "nested": {"keep": 1}, "list": [1, None, 3]}),
        ("read", {}),
        ("read", {}),
    ]
    assert json.loads(result) == {
        "a": {"path": "p", "nested": {"keep": 1}, "list": [1, None, 3]},
        "b": {},
        "c": {},
        "nested": {"keep": True},
        "list": [1, None, 3],
        "sparse": [1, None, 3],
        "bad": ["value must be JSON-compatible"] * 6,
        "badArg": "value must be JSON-compatible",
    }

    for script in ("output(undefined);", "output();", "output({toJSON() { return undefined; }});"):
        root = await await_or_fail(run_guest(script, [], None), what=f"root undefined: {script}")
        assert root == b"null"


async def test_guest_last_output_wins_and_failed_second_output_preserves_first():
    async def dispatch(name, args, index, approval_wait, wall_left):
        return {"ok": True, "value": f"step-{index}"}

    result = await await_or_fail(run_guest('''
        output("x".repeat(20000));
        const first = await tools.read({x: 1});
        output({phase: 1, first});
        const second = await tools.read({x: 2});
        output({phase: 2, second});
        try { output(NaN); } catch (_) {}
        try { output("z".repeat(2 * 1024 * 1024)); } catch (_) {}
        ''', ["read"], dispatch), what="last output wins")
    assert json.loads(result) == {"phase": 2, "second": "step-2"}


@pytest.mark.parametrize(("error_text", "exact"), [
    ("short nested error", True),
    ("a" * 1024, True),
    ("b" * 1500, False),
    ("é" * 600, False),
], ids=["short", "exact-1kib", "long-ascii", "long-utf8"])
async def test_guest_nested_tool_error_message_visible_and_bounded(error_text, exact):
    async def dispatch(name, args, index, approval_wait, wall_left):
        return {"ok": False, "diagnostic": error_text, "error": {
            "name": "ToolError", "tool": name, "callId": index,
            "content": "private-retry-payload", "structuredContent": None, "canceled": False,
        }}

    with pytest.raises(GuestError) as exc_info:
        await await_or_fail(run_guest("await tools.read({path: 'x'});", ["read"], dispatch), what="nested error")
    prefix = "uncaught ToolError (line 1:13): "
    text = str(exc_info.value)
    assert text.startswith(prefix), text
    body = text.removeprefix(prefix)
    assert len(body.encode("utf-8")) <= 1024
    if exact:
        assert body == error_text
    else:
        assert body.endswith("… [truncated]")
        assert error_text.startswith(body.removesuffix("… [truncated]"))


async def test_guest_json_hook_cannot_see_the_control_error_report():
    async def dispatch(name, args, index, approval_wait, wall_left):
        return {"ok": False, "diagnostic": "safe tool diagnostic", "error": {
            "name": "ToolError", "tool": name, "callId": index,
            "content": "retry payload", "structuredContent": None, "canceled": False,
        }}

    with pytest.raises(GuestError, match="safe tool diagnostic"):
        await await_or_fail(run_guest('''
            Object.prototype.toJSON = function () {
                if (this.op === 'error') throw new Error('control report reached a guest JSON hook');
                if (this.userValue) return 'ordinary user JSON still uses its hook';
                return this;
            };
            const userValue = JSON.stringify({userValue: true});
            if (userValue !== '"ordinary user JSON still uses its hook"') throw new Error('user JSON changed');
            await tools.read({path: 'missing'});
        ''', ["read"], dispatch), what="isolated control error report")


async def test_guest_intrinsic_mutation_cannot_change_nested_diagnostic():
    async def dispatch(name, args, index, approval_wait, wall_left):
        return {"ok": False, "diagnostic": "safe tool diagnostic", "error": {
            "name": "ToolError", "tool": name, "callId": index,
            "content": "private retry payload", "structuredContent": None, "canceled": False,
        }}

    with pytest.raises(GuestError, match=r"uncaught ToolError \(line 2:.*\): safe tool diagnostic"):
        await await_or_fail(run_guest('''
            try { await tools.read({path: 'missing'}); }
            catch (error) {
                Object.defineProperty(error, 'stack', {get() { throw 'guest stack hook'; }});
                String.prototype.slice = () => { throw 'guest slice hook'; };
                Object.defineProperty(Object.getPrototypeOf(Uint8Array.prototype), 'length', {
                    get() { throw 'guest frame length hook'; },
                });
                throw error;
            }
        ''', ["read"], dispatch), what="isolated control error intrinsics")


async def test_guest_string_hooks_cannot_replace_plain_error_report():
    async def dispatch(name, args, index, approval_wait, wall_left):
        pytest.fail(f"unexpected nested call: {name}")

    with pytest.raises(GuestError, match="ordinary error diagnostic"):
        await await_or_fail(run_guest('''
            String.prototype.slice = () => { throw 'guest slice hook'; };
            throw new Error('ordinary error diagnostic');
        ''', [], dispatch), what="isolated plain error report")


async def test_guest_mutated_tool_error_still_reports_original_tool_message():
    async def dispatch(name, args, index, approval_wait, wall_left):
        if args.get("fail"):
            return {"ok": False, "diagnostic": "genuine-tool-failure", "error": {
                "name": "ToolError", "tool": name, "callId": index,
                "content": "private-edit-retry-payload", "structuredContent": None, "canceled": False,
            }}
        return {"ok": True, "value": "secret-read-payload-canary"}

    with pytest.raises(GuestError) as exc_info:
        await await_or_fail(run_guest('''
            const secret = await tools.read({fail: false});
            try { await tools.read({fail: true}); }
            catch (e) { e.name = 'CustomError'; e.message = secret; throw e; }
            ''', ["read"], dispatch), what="mutated tool error rethrow")
    text = str(exc_info.value)
    assert "genuine-tool-failure" in text
    assert "private-edit-retry-payload" not in text
    assert "secret-read-payload-canary" not in text
    assert text.startswith("uncaught ToolError ")
