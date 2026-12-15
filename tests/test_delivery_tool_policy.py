from __future__ import annotations

import hashlib
import itertools
import subprocess
import sys

import pytest

from tests.support.owned import hang_guard
from zeta.core.delivery_tool_policy import PolicyError, PolicyRequest, PolicyRevision


@pytest.mark.parametrize("wire", [None, [], {}, {0: []}, {"tools": [], "extra": 1},
    {"tools": None}, {"tools": ()}, {"tools": "read"}, {"tools": [True]},
    {"approval_mode": "allow"}, {"approval_mode": "ASK"}, {"approval_mode": None},
    {"approval_mode": ["ask"]}, {"approval_mode": True}])
def test_wire_is_a_closed_nonempty_object(wire):
    with pytest.raises(PolicyError):
        PolicyRequest.from_wire(wire)


@pytest.mark.parametrize("selector", ["", " read", "read\n", "a b", "a\tb", "a,b", "*", "a(*)",
    "a(?)", "a[0]", "a()", "(b)", "a(b(c))", "a(b)(c)", "a(b", "a(b))", "a(b),c",
    "a(-b)", "-a", ".a", ":a", "a(/b)", "a\x00", "é", "a(é)", "Ａ"])
def test_malformed_selector_does_not_leak_input(selector):
    with pytest.raises(PolicyError) as error:
        PolicyRequest.from_wire({"tools": [selector]})
    assert str(error.value) == "delivery tool policy is invalid or not a narrowing"


def _max_tools_object():
    # 250 selectors of 128 bytes plus a four-byte ID fill the compact object.
    return [f"x{i:03d}" + "a" * 124 for i in range(250)] + ["xxxx"]


def test_wire_bounds_apply_before_and_after_deduplication():
    selector = "_" + "a" * 127
    assert PolicyRequest.from_wire({"tools": [selector] * 256}).admit_send().contains(selector)
    for tools in ([selector] * 257, [selector + "a"]):
        with pytest.raises(PolicyError):
            PolicyRequest.from_wire({"tools": tools})
    tools = _max_tools_object()
    assert len(PolicyRequest.from_wire({"tools": tools}).canonical_bytes()) == 32768
    for over in ({"tools": tools + ["y"]}, {"tools": tools, "approval_mode": "ask"}):
        with pytest.raises(PolicyError):
            PolicyRequest.from_wire(over)


def test_canonical_bytes_and_digest_ignore_order_and_exact_duplicates_only():
    wire = {"tools": ["srv:A.1-x(_a-.:1)", "read", "Read", "read(a)", "read"], "approval_mode": "ask"}
    equivalent = {"approval_mode": "ask", "tools": ["Read", "read(a)", "read", "srv:A.1-x(_a-.:1)"]}
    expected = b'{"approval_mode":"ask","tools":["Read","read","read(a)","srv:A.1-x(_a-.:1)"]}'
    first, second = map(PolicyRequest.from_wire, (wire, equivalent))
    wire["tools"].clear()
    assert first.canonical_bytes() == second.canonical_bytes() == expected
    assert first.digest() == second.digest() == hashlib.sha256(expected).hexdigest()
    for altered in ({"tools": equivalent["tools"]}, {**equivalent, "approval_mode": "deny"},
                    {**equivalent, "tools": ["read"]}):
        assert PolicyRequest.from_wire(altered).digest() != first.digest()


def test_bare_and_action_ids_do_not_imply_each_other_or_future_actions():
    overlay = PolicyRequest.from_wire({"tools": ["inbox", "batch(list)"]}).admit_send()
    assert overlay.contains("inbox")
    assert overlay.contains("batch", "list")
    assert not overlay.contains("inbox", "list")
    assert not overlay.contains("batch")
    assert not overlay.contains("batch", "future")
    assert not overlay.contains("INBOX")


_TOOL_AXES = (None, (), ("x",), ("x(a)",), ("x", "x(a)"))
_APPROVAL_AXES = (None, "ask", "deny")


def _patch(tools, approval):
    return {**({"tools": list(tools)} if tools is not None else {}),
            **({"approval_mode": approval} if approval is not None else {})}


@pytest.mark.parametrize(("tools", "approval"), [axes for axes in
    itertools.product(_TOOL_AXES, _APPROVAL_AXES) if axes != (None, None)])
def test_strict_product_order_from_every_small_bound_overlay(tools, approval):
    # Extra resolved atom represents the universe outside any tested finite set.
    atoms = {("x", None), ("x", "a"), ("unselected", None)}
    atoms_of = {"x": ("x", None), "x(a)": ("x", "a")}
    current = PolicyRequest.from_wire(_patch(tools, approval)).admit_send()
    before = atoms if tools is None else {atoms_of[t] for t in tools}
    assert {pair for pair in atoms if current.contains(*pair)} == before
    assert current.approval_mode == (approval or "allow")
    for new_tools, new_approval in itertools.product(_TOOL_AXES, _APPROVAL_AXES):
        wire = _patch(new_tools, new_approval)
        if not wire:
            continue
        request = PolicyRequest.from_wire(wire)
        after = before if new_tools is None else {atoms_of[t] for t in new_tools}
        old_rank = _APPROVAL_AXES.index(approval)
        new_rank = old_rank if new_approval is None else _APPROVAL_AXES.index(new_approval)
        if after <= before and new_rank >= old_rank and (after != before or new_rank != old_rank):
            narrowed = current.narrow(request)
            assert {pair for pair in atoms if narrowed.contains(*pair)} == after
            assert narrowed.approval_mode == (new_approval or approval or "allow")
        else:
            with pytest.raises(PolicyError):
                current.narrow(request)
    assert {pair for pair in atoms if current.contains(*pair)} == before
    assert current.approval_mode == (approval or "allow")


def test_admission_and_summary_work_with_all_other_zeta_modules_blocked():
    program = '''
import sys

class NoInventory:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("zeta.") and fullname not in {
            "zeta.core", "zeta.core.delivery_tool_policy",
        }:
            raise AssertionError(fullname)

sys.meta_path.insert(0, NoInventory())
from zeta.core.delivery_tool_policy import PolicyRequest

for name in ("known", "unknown", "hidden", "denied", "code_only", "server__tool(action)"):
    request = PolicyRequest.from_wire({"tools": [name]})
    initial = request.admit_send()
    narrowed = initial.narrow(PolicyRequest.from_wire({"approval_mode": "ask"}))
    assert narrowed.stored_outcome_summary() == {
        "active": True, "tools": "narrowed", "approval_mode": "ask", "source": "local",
    }
'''
    subprocess.run([sys.executable, "-c", program], check=True, timeout=hang_guard(10))


def _stored(**overrides):
    return {"version": 1, "causal_policy_id": "1" * 32, "root_session_id": "root",
            "revision": 1, "previous_revision": 0, "tools": ["inbox", "inbox(list)"],
            "approval_mode": "allow", "policy_request_digest": "a" * 64, **overrides}


@pytest.mark.parametrize("tools,approval,tool_summary", [(["inbox", "inbox(list)"], "allow", "restricted"),
    ([], "deny", "restricted"), (None, "ask", "base")])
def test_stored_roundtrip_and_privacy_safe_summary(tools, approval, tool_summary):
    row = _stored(tools=tools, approval_mode=approval)
    snapshot = PolicyRevision.from_stored(row)
    snapshot.require_successor_of(None)
    assert snapshot.to_stored() == row
    assert snapshot.overlay.contains("inbox", "list") == (tools is None or "inbox(list)" in tools)
    assert snapshot.overlay.contains("inbox", "future") == (tools is None)
    assert snapshot.summary() == {
        "tools": tool_summary, "approval_mode": "base" if approval == "allow" else approval,
        "revision": 1, **({"tool_count": len(tools)} if tools is not None else {}),
    }
    if tools is not None:
        snapshot.to_stored()["tools"].append("mutated")
        assert not snapshot.overlay.contains("mutated")


@pytest.mark.parametrize("overrides", [
    {"extra": 1}, {"version": 2}, {"version": True}, {"version": 1.0},
    {"revision": 0}, {"revision": True}, {"revision": "1"}, {"revision": 2**63},
    {"revision": 2, "previous_revision": 0}, {"previous_revision": False}, {"previous_revision": -1},
    {"causal_policy_id": "F" * 32}, {"causal_policy_id": "1" * 31}, {"causal_policy_id": 1},
    {"root_session_id": "../root"}, {"root_session_id": "a\x00b"}, {"root_session_id": "/root"},
    {"root_session_id": ""}, {"root_session_id": "a" * 129}, {"root_session_id": True},
    {"tools": None}, {"tools": "inbox"}, {"tools": ["inbox(*)"]}, {"tools": ["inbox(list)", "inbox"]},
    {"tools": ["inbox", "inbox"]}, {"tools": ["inbox"] * 257}, {"tools": ["x" * 129]},
    {"tools": sorted(_max_tools_object() + ["y"])}, {"approval_mode": True}, {"approval_mode": "base"},
    {"policy_request_digest": "a" * 63}, {"policy_request_digest": "A" * 64},
    {"policy_request_digest": "g" * 64}, {"policy_request_digest": "a" * 64 + "\n"},
    {"policy_request_digest": False},
])
def test_stored_corruption_is_not_normalized_into_authority(overrides):
    with pytest.raises(PolicyError):
        PolicyRevision.from_stored(_stored(**overrides))


def test_stored_row_requires_all_fields_and_can_combine_maximum_tools_with_approval():
    row = _stored(tools=sorted(_max_tools_object()), approval_mode="deny")
    assert PolicyRevision.from_stored(row).to_stored() == row
    for key in row:
        with pytest.raises(PolicyError):
            PolicyRevision.from_stored({k: v for k, v in row.items() if k != key})


def test_revision_chain_requires_contiguous_identity_and_strict_overlay():
    first = PolicyRevision.from_stored(_stored(approval_mode="ask"))
    first.require_successor_of(None)
    next_row = _stored(revision=2, previous_revision=1, approval_mode="deny", policy_request_digest="b" * 64)
    second = PolicyRevision.from_stored(next_row)
    second.require_successor_of(first)
    for change in ({"revision": 3, "previous_revision": 2}, {"causal_policy_id": "2" * 32},
                   {"root_session_id": "other"}, {"tools": None}, {"tools": ["extra"]},
                   {"approval_mode": "ask"}, {"approval_mode": "allow", "tools": []}):
        with pytest.raises(PolicyError):
            PolicyRevision.from_stored({**next_row, **change}).require_successor_of(first)
    with pytest.raises(PolicyError):
        second.require_successor_of(None)
