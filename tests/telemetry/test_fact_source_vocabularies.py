"""Product vocabularies that the slice-6 typed reader must not silently lose."""

import ast
import inspect
import textwrap
from typing import get_args

from zeta.agent.runner import _run_child
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.approval._facts import _OUTCOMES
from zeta.providers.transport import CodexResponsesTransport
from zeta.runtime.prompt_resume import _notice_kind
from zeta.telemetry import facts
from zeta.telemetry.attempt_output import AttemptOutput
from zeta.tools.websearch.codex import _search_with_account


def _tree(method):
    return ast.parse(textwrap.dedent(inspect.getsource(method)))


def _strings(node):
    return {child.value for child in ast.walk(node) if isinstance(child, ast.Constant) and type(child.value) is str}


def test_child_refusal_tags_match_spawn_gate():
    source = _tree(_run_child)
    gates = {keyword.value.value for node in ast.walk(source) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'failure'
             for keyword in node.keywords if keyword.arg == 'refusal'}
    assert gates == set(get_args(facts.ChildRefusalClass))


def test_resume_notice_tags_match_classifier():
    returned = {node.attr for node in ast.walk(_tree(_notice_kind)) if isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name) and node.value.id == 'ResumeNotice'}
    assert returned == set(facts.ResumeNotice.__members__)


def test_provider_terminal_adapters_match_closed_inventory():
    from zeta.subscription_proxy.codex_wire import CodexWire

    adapter_codes = set()
    for method in (AttemptOutput.finish_provider, CodexResponsesTransport.passthrough):
        adapter_codes |= {value for node in ast.walk(_tree(method)) if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'terminal' for target in node.targets)
                          for value in _strings(node.value)}
    adapter_codes |= {node.attr.lower() for node in ast.walk(_tree(_search_with_account)) if isinstance(node, ast.Attribute)
                      and isinstance(node.value, ast.Name) and node.value.id == 'ProviderTerminal'}
    adapter_codes |= {node.args[1].value for node in ast.walk(_tree(CodexWire.exchange)) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Name) and node.func.id == 'finish_output'}
    # Activity/effect terminal tags do not become provider-attempt terminals:
    # only final_body attaches an operation to AttemptOutput; search owns its own.
    reserved = {'closing', 'partial', 'process_exit', 'refused', 'other'}
    assert adapter_codes.isdisjoint(reserved)
    assert adapter_codes | reserved == set(facts.ProviderTerminal)


def test_native_headless_denial_and_approval_outcomes():
    assert set(_OUTCOMES) == set(ApprovalDecision)
    settle = _tree(ApprovalPolicy._settle_ask)
    gate, = [node for node in ast.walk(settle) if isinstance(node, ast.If) and ast.unparse(node.test) == 'self.asks_deny']
    headless_return, = gate.body
    assert isinstance(headless_return, ast.Return)
    observed = headless_return.value
    assert isinstance(observed, ast.Call) and ast.unparse(observed.func) == 'self._observed_decision'
    headless = facts.Decision.HEADLESS_ASK_DENIED.value
    trigger, decision, *_ = observed.args
    assert isinstance(trigger, ast.Constant) and trigger.value == headless == 'headless_ask_denied'
    assert ast.unparse(decision) == 'ApprovalDecision.DENY'

    # Delivery policy can deny independently of the headless setting.
    for node in ast.walk(settle):
        if not isinstance(node, ast.Return) or node is headless_return or node.value is None:
            continue
        if not any(isinstance(attr, ast.Attribute) and ast.unparse(attr) == 'ApprovalDecision.DENY'
                   for attr in ast.walk(node.value)):
            continue
        for call in ast.walk(node.value):
            if isinstance(call, ast.Call) and ast.unparse(call.func) == 'self._observed_decision':
                triggers = call.args[:1] + [kw.value for kw in call.keywords if kw.arg == 'trigger']
                assert all(not isinstance(arg, ast.Constant) or arg.value != headless for arg in triggers)
