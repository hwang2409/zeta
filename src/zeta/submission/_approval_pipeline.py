"""Approval lifecycle and action handling for the submission pipeline.

These handlers run on the single pipeline consumer and read approval state
off-loop through the store's async approval index. They are a mixin so the
pipeline class stays within the module-size limit while sharing its state.
"""

from __future__ import annotations

import asyncio

from ..core.approval import ApprovalDecision, ApprovalRequest
from ..core.context_parts.code_audit import nested_call_data
from ..tui.cards.agent_message import short_agent_handle
from ..tui.render import approval_row_text, system_row
from .messages import _ApprovalAction, _ApprovalLifecycle, _DurableToolDone
from .model import SubmissionState, _Entry


def _request_label(request: ApprovalRequest) -> str:
    """Name a request the way its approval card does, never by its raw key."""
    return request.label or request.tool_call.name


class ApprovalPipelineMixin:
    """Consumer-side approval handlers for ``SubmissionPipeline``."""

    def _on_approval_lifecycle(self, message: _ApprovalLifecycle) -> None:
        entry = self._entry_for(message.submission)
        if entry is None:
            return
        if message.kind == "approval_start":
            self._approval_owners[message.call.id] = entry.submission
            if entry.state is SubmissionState.PREPROCESSING:
                entry.state = SubmissionState.AWAITING_APPROVAL
            return
        self._approval_owners = {
            key: owner
            for key, owner in self._approval_owners.items()
            if owner is not entry.submission or key != message.call.id
        }
        if entry.state is SubmissionState.AWAITING_APPROVAL:
            entry.state = SubmissionState.PREPROCESSING

    async def _on_approval_action(self, message: _ApprovalAction) -> None:
        policy = self._host._approval_policy
        if policy is None:
            self._ack_action(message)
            return
        request = self._find_request(message.requested_key)
        if request is None:
            self._host._print_system("approval · no matching request")
            self._ack_action(message)
            return
        owner = self._approval_owners.get(request.key)
        durable = (
            owner is None
            and isinstance(request.key, str)
            and await self._host.loop.store.approval_state(request.request_id)
            == (request.tool_call, None)
        )
        if message.decision is ApprovalDecision.ALLOW:
            if message.always:
                parent = request.request_id.rpartition(":code:")[0]
                if (
                    self._host.loop.tool_registry.is_code_mode_call()
                    and request.child_instance_id is not None
                    and parent
                    and nested_call_data(request.request_id, parent)
                ):
                    self._print_answer_row("approval · cannot always allow delegated approvals")
                    self._ack_action(message)
                    return
                try:
                    rule = policy.remember_allow(request)
                except ValueError as exc:
                    self._print_answer_row(
                        f"approval · cannot always allow {_request_label(request)}: {exc}"
                    )
                    self._ack_action(message)
                    return
            policy.approve(request.key)
            decision = "allow"
        else:
            policy.deny(request.key)
            decision = "deny"
            entry = self._entry_for(owner)
            if entry is not None:
                entry.denied = True
                entry.state = SubmissionState.DENIED
        # The resolution row just written is the head: its echo prints, and
        # history shows it again from that row. Ephemeral and delegated
        # resolutions have no row in this store.
        stored = self._host.loop.store.approval_state_now(request.request_id) == (
            request.tool_call,
            decision,
        )
        # Start the resume before any print, so a print failure cannot lose
        # the tool's outcome.
        batch = (
            self._host.loop.prepare_resume_pending_tool(request.tool_call)
            if durable
            else None
        )
        if batch is not None:
            task = asyncio.create_task(
                self._host.loop.resume_pending_tool(
                    batch,
                    event_sink=self._host._handle_tool_event,
                )
            )
            self._durable_tasks[request.request_id] = task
            task.add_done_callback(batch.settle_if_stopped)
            task.add_done_callback(
                lambda completed, request_id=request.request_id: self._send(
                    _DurableToolDone(request_id, completed)
                )
            )
        row = approval_row_text(
            decision, request.tool_call.name, request.tool_call.arguments
        )
        # The stored row names the call; the child or target is display-only.
        if request.child_instance_id is not None:
            row += f" · {self._child_row_label(request, request.child_instance_id)}"
        elif request.label:
            row += f" · {request.label}"
        if stored:
            self._host._print_unit(system_row(row))
        else:
            self._host._print_system(row)
        self._host._echo_in_child_view(row)
        if message.decision is ApprovalDecision.ALLOW and message.always:
            self._print_answer_row(f"approval · always allowed {rule} for this session")
        self._host._present_pending_approvals()
        self._host._invalidate_prompt()
        self._ack_action(message)

    def _print_answer_row(self, row: str) -> None:
        """Print a reply to an approval answer where the answer was typed, child view included."""
        self._host._print_system(row)
        self._host._echo_in_child_view(row)

    def _child_row_label(self, request: ApprovalRequest, child_instance_id: str) -> str:
        """Name the child as the agent list does, unless the request label says more.

        A child request label is "<description>: <tool>"; the row names the tool
        already. An external operation's label carries its title instead, and a
        child the root store does not know resolves only to "child :N".
        """
        agent = self._host._agent_label(child_instance_id)
        detail = request.label
        if not detail:
            return agent
        detail = detail.removesuffix(f": {request.tool_call.name}")
        handle = short_agent_handle(child_instance_id)
        return agent if agent == f"{detail} {handle}" else f"{detail} {handle}"

    def _find_request(self, requested_key: str) -> ApprovalRequest | None:
        return next(
            (request for request in self.pending_approvals if str(request.key) == requested_key),
            None,
        )

    def _abort_approvals(self, entry: _Entry) -> None:
        policy = self._host._approval_policy
        if policy is None:
            return
        # Cancellation is a decision: the live pending view is the strict view
        # (display and strict share _collect_pending_requests); record a canceled
        # result only when this abort actually won.
        for request in self.pending_approvals:
            if self._approval_owners.get(request.key) is not entry.submission:
                continue
            if not policy.abort(request.key):
                continue
            if entry is self._provider_entry and isinstance(request.key, str):
                self._host.loop.finalize_canceled(request.tool_call)
