"""Slash-command handlers for the full-screen terminal UI.

Extracted from ``tui.app`` so the composition root stays under the module line
cap. ``TUIApp`` mixes these in, so they run against its attributes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import time
import webbrowser
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

from prompt_toolkit.enums import EditingMode
from rich.console import RenderableType
from rich.text import Text

from ...accounts import (
    AccountError,
    AccountId,
    AccountListSnapshot,
    AccountUsage,
    account_provider,
)
from ...accounts.login import (
    import_openai_key,
    login_failure_message,
    no_accounts_message,
    oauth_named_account,
    same_identity_warning,
)
from ...accounts.model_admission import wake_listing_refresh
from ...accounts.remote_login import LoginBroker
from ...accounts.selection import default_account_command
from ...accounts.store import rename_account_command
from ...config.settings import load_settings
from ...core.approval import ApprovalDecision
from ...core.commands.model_default import run_model_default
from ...core.commands.permissions import PermissionsInput, PermissionsResult
from ...core.commands.plan_commands import run_implement_command, run_plan_command
from ...core.commands.slash_registry import SlashLock, waiting_message
from ...core.permission_grants import permission_snapshot
from ...core.project_context import project_command_view
from ...core.session import (
    SessionError,
    env_home,
    normalize_session_name,
    persist_metadata_change,
)
from ...core.slash import SlashStatus, SlashStatusSnapshot, build_slash_status
from ...core.transcript_recovery.runtime import (
    TranscriptRepairRequiresUpgrade,
    repair_transcript_for_runtime,
)
from ...fleet.slash import run_fleet_slash
from ...fleet_brief import child_run_id_for_path, read_fleet_brief, render_brief
from ...memory.user_authorization import MemoryMutationAuthorization
from ...model_input import ModelInputEnvelope
from ...models.catalog import live_model_names
from ...models.classes import model_class_rows
from ...project_inbox import InboxError, ProjectInbox
from ...project_memory_commands import run_memory_command
from ...project_registry import ProjectRegistryError
from ...protocol.types import StreamEvent, StreamEventType
from ...providers.factory import build_backend
from ...resident.health import run_resident_health_slash
from ...runtime.root_profile import (
    RootProfileError,
    parse_slash_new_args,
    validate_slash_new_target,
)
from ...runtime.status import capture_slash_status
from ...session_retention import (
    disarm_retention,
    retention_authority,
    retention_status,
)
from ...session_retention.pin import set_retention_pin
from ...telemetry import OTLP_URL
from ...telemetry.health import freeze_live, live_view
from ...tools._shared.user_discovery import trust_project_tools
from .. import theme as _theme
from ..models import known_models, match_models, validate_model_name
from ..render import render_event
from .accounts_picker import AccountsPicker
from .devices_panel import DevicesPanelMixin
from .model_picker import ModelPicker
from .permissions import publish_permissions
from .telemetry_panel import version_notes


def _validate_model_name(provider: str, model: str) -> None:
    validate_model_name(provider, model)


class SlashHandlerMixin(DevicesPanelMixin):
    """Serve the session-state slash commands the registry dispatches."""

    @functools.cached_property
    def slash_lock(self) -> SlashLock:
        """The TUI waits visibly behind the running command."""

        return SlashLock(
            contended=lambda holder: self._print_system(waiting_message(holder)),
            waiting=lambda holder: self._print_system(waiting_message(holder)),
            late_output=lambda output: (
                self._handle_slash_output(output) if isinstance(output, str) else None
            ),
        )

    async def slash_approve(self, args: str) -> str:
        """Approve the request whose card shows y/n on the screen, or the request with this key."""

        return await self._resolve_approval(ApprovalDecision.ALLOW, args.strip() or None)

    async def slash_always(self, args: str) -> str:
        """Allow this tool/action, with any arguments, for the running session."""

        return await self._resolve_approval(
            ApprovalDecision.ALLOW, args.strip() or None, always=True
        )

    def prepare_slash_permissions(self, args: str) -> PermissionsInput:
        registry = self.loop.tool_registry
        policy = registry.approval_policy
        return PermissionsInput(
            args.strip(), self._zeta_home or env_home(),
            permission_snapshot(policy) if policy is not None else None,
            policy.notices if policy is not None else (),
            registry.tool_policy, self.loop.plan_mode,
            self._cli_yolo, self._enforce_approvals,
        )

    def publish_slash_permissions(self, result: PermissionsResult) -> str:
        return publish_permissions(result, self.loop.tool_registry.approval_policy)

    async def slash_deny(self, args: str) -> str:
        """Deny the request whose card shows y/n on the screen, or the request with this key."""

        return await self._resolve_approval(ApprovalDecision.DENY, args.strip() or None)

    async def _resolve_approval(
        self,
        decision: ApprovalDecision,
        requested_key: str | None,
        *,
        always: bool = False,
    ) -> str:
        if requested_key is None:
            # With no key, answer the card that shows the y/n hint on the screen, never another.
            requested_key = self.first_pending_approval_key
            if requested_key is None:
                # The reply goes where the user looks: a scrolled-up or child view hides the transcript tail.
                self.show_status_notice(
                    "approval · no approval on screen; scroll to its card or name its key"
                    if self.pending_approvals
                    else "approval · no matching request"
                )
                return ""
        controller = self._fork_controller
        if controller is None:
            await self.resolve_local_approval(decision, requested_key, always=always)
        else:
            await controller.resolve_approval(decision, requested_key, always=always)
        return ""

    def slash_status_input(self, args: str) -> tuple[bool, SlashStatusSnapshot]:
        card = not args.strip() and self._full_screen_active()
        if card:
            self._consume_overlay_submission()
        return card, self._status_snapshot()

    def slash_status(self) -> SlashStatus:
        return build_slash_status(self._status_snapshot())

    def _status_snapshot(self) -> SlashStatusSnapshot:
        pending = tuple(
            f"{request.key} ({request.label or request.tool_call.name})"
            for request in self.pending_approvals
        )
        viewed_path = self._viewed_session_path()
        if viewed_path == self.loop.store.session_dir:
            viewed_health = self.loop.project_context_health
        else:
            viewed_loop = self.loop._background_owner.project_context_loops.get(
                viewed_path.name
            )
            viewed_health = (
                viewed_loop.project_context_health if viewed_loop is not None else None
            )
        telemetry = live_view(self.telemetry)
        return capture_slash_status(
            self.loop,
            session_id=self.loop.store.session_id,
            provider=self.provider,
            model=self.model,
            context_files=self._context_files,
            vim_mode=self.vim_mode,
            pending_approvals=pending,
            usage_tracker=self._usage_tracker,
            project_context_health=(
                viewed_health.summary if viewed_health is not None else None
            ),
            transcript_session_id=viewed_path.name,
            otel_status=self._otel_status(),
            otel_receiver=self._otel_receiver(telemetry),
            otel_live=freeze_live(telemetry),
            telemetry_home=self._zeta_home or env_home(),
            codex_proxy_configured=self._codex_proxy_configured,
        )

    def _otel_status(self) -> str:
        # TUI-only text: the endpoint stays local and never reaches serve.
        status = self.telemetry.status()
        if status.state == "healthy" and self._otel_endpoint is not None:
            return f"healthy ({urlsplit(self._otel_endpoint).netloc})"
        if status.reason is not None:
            return f"{status.state} ({status.reason.replace('_', ' ')})"
        return status.state

    def _otel_receiver(self, live: dict) -> str | None:
        receiver = self.telemetry.receiver()
        if receiver is None:
            return None
        state = receiver.state if receiver.error is None else f"{receiver.state} ({receiver.error})"
        version = receiver.version
        if version is not None and version["state"] != "compatible":
            theirs, ours = version["receiver_protocol"], version["producer_protocol"]
            if version["state"] == "replacing":
                state = f"{receiver.state} (replacing receiver protocol {theirs})"
            else:
                state = f"{receiver.state} ({receiver.error}: receiver protocol {theirs}, this build {ours})"
        notes = version_notes(version)
        lost = (receiver.capture or {}).get("receiver_down_unrecorded_attempts")
        # An upper bound: the receiver that restarted counted what its predecessor left behind.
        if lost:
            notes.append(f"up to {lost} captures lost at receiver restart")
        lost_text = "".join(f" · {note}" for note in notes)
        if live["last_export_ns"] is None:
            return f"{OTLP_URL} {state}, no export yet{lost_text}"
        age = max(0, (time.time_ns() - live["last_export_ns"]) // 1_000_000_000)
        return f"{OTLP_URL} {state}, last export {live['last_export']} {age}s ago{lost_text}"

    def model_choices(self) -> tuple[str, ...]:
        """Models the picker and the composer completer offer for this provider."""

        return known_models(self.provider)

    @property
    def _picker_active(self) -> bool:
        return (
            self._picker_loading is not None
            or self.accounts_picker_active
            or self.model_picker_active
            or self.remote_picker_active
        )

    def _open_loading_picker(
        self, name: str, load: Callable[[], Awaitable[Any]]
    ) -> None:
        """Own the picker keys from the Enter on, while the picker's rows load.

        Until the rows show, Esc stops the load and other picker keys do
        nothing: Enter would act on a row nobody has seen (switch an account,
        attach a session). ``load`` runs the command through the slash registry,
        under the slash lock, as the pipeline did.
        """

        # A second picker command replaces a load still running.
        self._stop_picker_load()
        self._picker_loading_name = name

        async def run() -> None:
            try:
                output = await load()
            except Exception as exc:  # reported as the pipeline reports a slash failure
                output = f"submission failed: {exc}"
            finally:
                self._end_picker_load(asyncio.current_task())
            if isinstance(output, str):
                self._handle_slash_output(output)

        self._picker_loading = self._open_overlay(lambda: True, run)

    def _stop_picker_load(self) -> None:
        task = self._picker_loading
        # An attach that started finishes: cancelling it would leave the
        # client half attached. The picker closes when it ends.
        if task is None or self._remote_attaching or self._picker_loading_name == "key import":
            return
        task.cancel()
        # The card goes now, also for a load cancelled before it started.
        self._end_picker_load(task)

    def _end_picker_load(self, task: object) -> None:
        if self._picker_loading is not task:
            return
        self._picker_loading = None
        self._invalidate_prompt()

    def _picker_card(self) -> RenderableType | None:
        """The open picker's card, drawn above the composer on every paint."""

        if self._picker_loading is not None:
            label = self._picker_loading_name
            message = " · pending · finish in browser or esc cancel" if label == "OpenRouter login" else " · loading…"
            return Text(label + message, style=_theme.CHROME)
        self._fold_model_picker()  # the listing refresher may have published since the last paint
        picker = self._accounts_picker or self._model_picker or self._remote_picker
        return None if picker is None else picker.render()

    def _close_picker_for_composer_text(self, buffer: Any) -> None:
        """Text typed or pasted into the composer closes a shown picker.

        A picker takes its keys only while the composer is empty; with text in
        it, Enter sends a prompt, which must never go with a picker on screen.
        """

        if buffer.text and self._picker_loading is None and self._picker_active:
            self._picker_cancel()

    def _picker_move(self, delta: int) -> None:
        if self._picker_loading is not None:
            return
        if self.accounts_picker_active:
            self.accounts_picker_move(delta)
        elif self.model_picker_active:
            self.model_picker_move(delta)
        else:
            self.remote_picker_move(delta)

    def _picker_select(self) -> None:
        if self._picker_loading is not None:
            return
        if self.accounts_picker_active:
            self.accounts_picker_select()
        elif self.model_picker_active:
            self.model_picker_select()
        else:
            self.remote_picker_select()

    def _picker_cancel(self) -> None:
        if self._picker_loading is not None:
            login_pending = self._picker_loading_name == "OpenRouter login"
            if self._picker_loading_name != "key import":
                self._stop_picker_load()
                if login_pending:
                    self._print_system("login cancelled")
            return
        if self.accounts_picker_active:
            self.accounts_picker_cancel()
        elif self.model_picker_active:
            self.model_picker_cancel()
        else:
            self.remote_picker_cancel()

    @property
    def model_picker_active(self) -> bool:
        return self._model_picker is not None

    async def _accounts_snapshot(self, context) -> AccountListSnapshot:
        """The account list; with the pool on, also every model class and its walk."""
        snapshot = await context.list_snapshot()
        if snapshot.pool is None:
            return snapshot
        configured = getattr(self.loop.tool_registry, "model_classes", None)
        return dataclasses.replace(snapshot, classes=await asyncio.to_thread(model_class_rows, configured))

    def _show_accounts_picker(self, snapshot: AccountListSnapshot) -> str:
        displays = snapshot.displays
        self._dismiss_accounts_picker()
        picker = AccountsPicker(
            tuple(item.account for item in displays),
            snapshot.selected,
            snapshot.defaults,
            {item.account: item.detail for item in displays if item.detail},
            {item.account: item.label for item in displays},
            {item.account: item.usage for item in displays},
            {item.account for item in displays if not item.available},
            self._accounts_switching_unavailable(),
            background_notice=self._accounts_background_notice(),
            pool=snapshot.pool,
            classes=snapshot.classes,
        )
        self._accounts_picker = picker
        self._invalidate_prompt()
        return ""

    async def _login_account(self, requested: list[str]) -> str:
        context = getattr(self.loop, "account_context", None)
        if context is None:
            return "accounts unavailable for this session"
        unavailable = self._accounts_switching_unavailable()
        if unavailable is not None:
            return f"account unchanged: {unavailable}"
        usage = "usage: /accounts login <provider> <label> [<profile>] [--paste] [--replace]"
        if len(requested) < 3:
            return usage
        _, provider, label, *options = requested
        paste = "--paste" in options
        replace = "--replace" in options
        profiles = [item for item in options if item not in {"--paste", "--replace"}]
        if (len(options) != len(set(options)) or len(profiles) > 1
                or any(item.startswith("-") for item in profiles)):
            return usage
        profile = profiles[0] if profiles else None
        try:
            account = AccountId(provider, label)
            if paste and provider == "openai":
                result = self._key_prompt.result
                if result is None:
                    return "run /accounts login openai <label> --paste in the main full-screen TUI"
                key = await result
                if key is None:
                    return "login cancelled; no key saved"
                await asyncio.to_thread(
                    import_openai_key, context.home, label, key,
                    profile=profile, replace_existing=replace,
                )
            elif provider == "openai":
                await oauth_named_account(
                    context.home, provider, label, profile=profile, replace_existing=replace,
                    on_authorization_url=self._open_login_browser,
                )
            elif options:
                return "usage: /accounts login <provider> <label>"
            else:
                if self._host_logins is None:
                    self._host_logins = LoginBroker(context.home)
                account = await self._host_logins.login_here(provider, label, self._open_login_browser)
        except Exception as exc:
            return login_failure_message(exc)
        warning = await asyncio.to_thread(same_identity_warning, context.home, account)
        receipt = f"logged in as {account}" + (f"\n{warning}" if warning else "")
        try:
            snapshot = await self._accounts_snapshot(context)
        except (AccountError, OSError, ValueError):
            return receipt + "; run /accounts to refresh the list"
        if snapshot.displays:
            self._show_accounts_picker(snapshot)
        return receipt

    @staticmethod
    async def _open_login_browser(url: str) -> None:
        if not await asyncio.to_thread(webbrowser.open, url):
            raise AccountError("could not open a browser; use CLI login or --paste")

    def _open_account_login(self, command: str) -> None:
        parts = command.split()
        paste = parts[:3] == ["/accounts", "login", "openai"] and "--paste" in parts[3:]
        if paste:
            self._key_prompt.open(self._active_session.layout)
        status = "key import" if paste else "OpenRouter login" if parts[2:3] == ["openai"] else "account login"
        self._open_loading_picker(status, lambda: self._run_account_login(command, paste=paste))

    async def _run_account_login(self, command: str, *, paste: bool) -> str:
        try:
            return await self._slash_commands.dispatch_async(self, command)
        finally:
            if paste and self._active_session is not None:
                self._key_prompt.finish(self._active_session.layout)
                self._key_prompt.result = None

    @property
    def account_switch_pending(self) -> bool:
        return getattr(self, "_account_switch_pending", False)

    async def wait_for_account_switch(self) -> None:
        await self._account_switch_finished.wait()

    def _accounts_switching_unavailable(self) -> str | None:
        if getattr(self, "active", False) or getattr(self, "pending_approvals", ()):
            return "switching waits until the turn ends"
        context = self.loop.account_context
        return context.switching_unavailable

    def _accounts_background_notice(self) -> str | None:
        if getattr(self.loop, "background_children_running", False):
            return "running children keep their account"
        return None

    def _block_account_mutation(self) -> bool:
        picker = self._accounts_picker
        if picker is None:
            return True
        unavailable = self._accounts_switching_unavailable()
        if unavailable is None:
            return False
        picker.switching_unavailable = unavailable
        self._repaint_accounts_picker()
        return True

    async def slash_accounts(self, args: str) -> str:
        """List named accounts and open the current-session switcher."""

        context = getattr(self.loop, "account_context", None)
        requested = args.split()
        if requested and requested[0] == "login":
            return await self._login_account(requested)
        if requested and requested[0] == "default":
            if context is None:
                return "accounts unavailable for this session"
            return await asyncio.to_thread(
                default_account_command, context.store, self._zeta_home or env_home(), args
            )
        if requested:
            unavailable = self._accounts_switching_unavailable()
            if unavailable is not None:
                return f"account unchanged: {unavailable}"
            if context is None:
                return "accounts unavailable for this session"
            return await asyncio.to_thread(rename_account_command, context.store, args)
        if context is None:
            return "accounts unavailable for this session"
        snapshot = await self._accounts_snapshot(context)
        if not snapshot.displays:
            unavailable = self._accounts_switching_unavailable()
            return unavailable or no_accounts_message()
        self._show_accounts_picker(snapshot)
        return ""

    @property
    def accounts_picker_active(self) -> bool:
        return self._accounts_picker is not None

    def accounts_picker_move(self, delta: int) -> None:
        picker = self._accounts_picker
        if picker is None:
            return
        picker.move(delta)
        self._repaint_accounts_picker()

    def _repaint_accounts_picker(self) -> None:
        picker = self._accounts_picker
        if picker is None:
            return
        picker.switching_unavailable = self._accounts_switching_unavailable()
        picker.background_notice = self._accounts_background_notice()
        self._invalidate_prompt()

    def accounts_picker_refresh(self) -> None:
        picker = self._accounts_picker
        if picker is None or picker.refreshing:
            return
        picker.refreshing = True
        self._repaint_accounts_picker()

        async def refresh() -> None:
            try:
                refreshed = await asyncio.to_thread(
                    lambda: asyncio.run(
                        AccountUsage(self.loop.account_context.store).refresh_stale()
                    )
                )
            except (AccountError, OSError, RuntimeError, ValueError):
                current = self._accounts_picker
                if current is not None:
                    current.refreshing = False
                    self._repaint_accounts_picker()
                self._print_system("account usage refresh failed")
                return
            current = self._accounts_picker
            if current is None:
                return
            current.refreshing = False
            displays = await asyncio.to_thread(
                self.loop.account_context.store.list_display
            )
            current.usages = {item.account: item.usage for item in displays}
            current.usages.update(refreshed)
            self._repaint_accounts_picker()

        asyncio.create_task(refresh())

    def accounts_picker_default(self) -> asyncio.Task[None] | None:
        if self._block_account_mutation():
            return None
        picker = self._accounts_picker
        if picker is None:
            return None
        account = picker.highlighted

        async def set_default() -> None:
            if self._block_account_mutation():
                return
            try:
                await asyncio.to_thread(
                    self.loop.account_context.store.set_default, account
                )
            except (AccountError, OSError, ValueError) as exc:
                self._print_system(f"default unchanged: {exc}")
                return
            picker.defaults[account.provider] = account
            self._repaint_accounts_picker()

        return asyncio.create_task(set_default())

    def accounts_picker_login(self) -> None:
        if self._block_account_mutation():
            return
        picker = self._accounts_picker
        session = self._active_session
        if picker is None or session is None:
            return
        provider = picker.highlighted.provider
        self._dismiss_accounts_picker()
        session.default_buffer.reset()
        session.default_buffer.insert_text(f"/accounts login {provider} ")
        self._invalidate_prompt()

    def accounts_picker_logout(self) -> asyncio.Task[None] | None:
        if self._block_account_mutation():
            return None
        picker = self._accounts_picker
        if picker is None:
            return None
        account = picker.highlighted
        if picker.logout_confirmation != account:
            picker.logout_confirmation = account
            self._repaint_accounts_picker()
            return None

        async def logout() -> None:
            if self._block_account_mutation():
                return
            try:
                message = await asyncio.to_thread(
                    self.loop.account_context.store.logout,
                    account,
                    sessions_root=self.loop.account_context.home / "sessions",
                )
            except (AccountError, OSError, ValueError) as exc:
                picker.logout_confirmation = None
                self._repaint_accounts_picker()
                self._print_system(f"account unchanged: {exc}")
                return
            snapshot = await self._accounts_snapshot(self.loop.account_context)
            if snapshot.displays:
                self._show_accounts_picker(snapshot)
            else:
                self._dismiss_accounts_picker()
            self._print_system(message)

        return asyncio.create_task(logout())

    def accounts_picker_rename(self) -> None:
        if self._block_account_mutation():
            return
        picker = self._accounts_picker
        session = self._active_session
        if picker is None or session is None:
            return
        account = picker.highlighted
        self._dismiss_accounts_picker()
        session.default_buffer.reset()
        session.default_buffer.insert_text(f"/accounts rename {account} ")
        self._invalidate_prompt()

    def accounts_picker_select(self) -> asyncio.Task[None] | None:
        blocker = getattr(self, "_block_account_mutation", None)
        if blocker is not None and blocker():
            return None
        picker = self._accounts_picker
        current_task = getattr(self, "_account_switch_task", None)
        if picker is None or (current_task is not None and not current_task.done()):
            return None
        account = picker.highlighted
        context = self.loop.account_context

        current_provider = account_provider(self.provider)

        def prepare_backend(selected: AccountId) -> Any:
            if selected.provider != current_provider:
                return None
            backend, _ = build_backend(
                self.provider,
                self.model,
                home=context.home,
                account=selected,
                account_runtime=context.account_runtime,
                token_budget=self.loop.context_assembler.token_budget,
            )
            return backend

        async def switch() -> None:
            switch_account = getattr(self, "_switch_account", None)
            if switch_account is None:
                await SlashHandlerMixin._switch_account(
                    self, account, context, prepare_backend
                )
            else:
                await switch_account(account, context, prepare_backend)

        self._account_switch_pending = True
        finished = getattr(self, "_account_switch_finished", None)
        if finished is not None:
            finished.clear()
        task = asyncio.create_task(switch())
        self._account_switch_task = task
        done = getattr(self, "_account_switch_done", None)
        if done is not None:
            task.add_done_callback(done)
        return task

    async def _switch_account(
        self, account: AccountId, context: Any, prepare_backend: Any
    ) -> None:
        picker = self._accounts_picker
        if picker is None:
            return
        if getattr(self, "active", False) or getattr(self, "pending_approvals", ()):
            unavailable = "switching waits until the turn ends"
        else:
            unavailable = getattr(context, "switching_unavailable", None)
        if unavailable is not None:
            picker.switching_unavailable = unavailable
            self._repaint_accounts_picker()
            return
        try:
            await context.switch_active(
                self.loop,
                account,
                boundary=self.loop.store.active_branch_head_sequence(),
                provider=self.provider,
                build_backend=prepare_backend,
            )
        except (AccountError, OSError, RuntimeError, ValueError) as exc:
            self._print_system(f"account unchanged: {exc}")
            return
        finally:
            self._account_switch_task = None
        self._dismiss_accounts_picker()
        if context.account_state_unknown:
            event = StreamEvent(StreamEventType.ACCOUNT_STATE_UNKNOWN)
            self._print_event_row(event, render_event(event), blank_before=False)
        else:
            self._print_system(f"account: {account}")

    def _account_switch_done(self, task: asyncio.Task[None]) -> None:
        del task
        self._account_switch_pending = False
        finished = getattr(self, "_account_switch_finished", None)
        if finished is not None:
            finished.set()
        invalidate = getattr(self, "_invalidate_prompt", None)
        if invalidate is not None:
            invalidate()

    def accounts_picker_cancel(self) -> None:
        self._dismiss_accounts_picker()
        self._invalidate_prompt()

    def _dismiss_accounts_picker(self) -> None:
        self._accounts_picker = None

    async def slash_pin(self, args: str) -> str:
        if args.strip():
            return "usage: /pin"
        return await asyncio.to_thread(
            set_retention_pin,
            self._zeta_home or env_home(),
            self.loop.store.session_id,
            self.loop.store._storage_lease,
            pinned=True,
        )

    async def slash_unpin(self, args: str) -> str:
        if args.strip():
            return "usage: /unpin"
        return await asyncio.to_thread(
            set_retention_pin,
            self._zeta_home or env_home(),
            self.loop.store.session_id,
            self.loop.store._storage_lease,
            pinned=False,
        )

    async def slash_retention(self, args: str) -> str:
        from ..cards.retention import render_retention_card

        command = args.strip()
        home = self._zeta_home or env_home()
        if command == "":
            history, message = await asyncio.to_thread(
                retention_status, home, self.loop.store._storage_lease
            )
            if history:
                self._print_notice(render_retention_card(history[-1]))
            return message
        if command == "disarm":
            result = await asyncio.to_thread(disarm_retention, home, self.loop.store._storage_lease)
            if result.projection["mode"] != "none" or result.projection["errors"]:
                self._print_notice(render_retention_card(result.projection))
            return result.message
        if command == "arm":
            result = await asyncio.to_thread(
                retention_authority, home, self.loop.store._storage_lease,
                days=lambda: load_settings(home=home).settings.retention_days,
            )
            if result.projection["mode"] != "none" or result.projection["errors"]:
                self._print_notice(render_retention_card(result.projection))
            owner = getattr(self, "_retention_owner", None)
            if result.applied and result.projection["mode"] == "armed" and owner is not None:
                owner.wake(result.projection)
            return result.message
        return "usage: /retention [arm|disarm]"

    def _open_model_command(self) -> None:
        wake_listing_refresh(self.loop.backend)
        if output := self._open_model_picker(self.model_choices(), query=""):
            self._handle_slash_output(output)

    async def slash_model(self, args: str) -> str:
        """Pick a model from a card, or switch straight to a named one."""

        requested = args.strip()
        tokens = requested.split()
        if tokens[:1] == ["default"]:
            return await asyncio.to_thread(
                run_model_default, self._zeta_home or env_home(), tokens[1:]
            )
        wake_listing_refresh(self.loop.backend)
        busy = bool(self.active or self.pending_approvals)
        if not requested:
            if busy:
                return (
                    f"model: {self.model} (cannot change model while a turn or "
                    "approval is active)"
                )
            return self._open_model_picker(self.model_choices(), query="")
        if busy:
            return "model unchanged: cannot change model while a turn or approval is active"
        choices = self.model_choices()
        if requested not in choices:
            # Slash-containing OpenAI arguments are model IDs, not picker filters.
            if self.provider == "openai" and "/" in requested:
                return await self._switch_model(requested)
            matches = match_models(requested, choices)
            if len(matches) == 1:
                requested = matches[0]
            elif matches:
                return self._open_model_picker(matches, query=requested)
        return await self._switch_model(requested)

    def _open_model_picker(self, choices: tuple[str, ...], *, query: str) -> str:
        """Draw the picker card; its keys take over while the composer is empty."""

        self._dismiss_model_picker()
        if not choices:
            return f"no {self.provider} models in the catalog; use /model <name> if you know the model id"
        picker = ModelPicker(self.provider, choices, self.model, query)
        self._model_picker = picker
        self._invalidate_prompt()
        return ""

    def _dismiss_model_picker(self) -> None:
        self._model_picker = None

    def model_picker_move(self, delta: int) -> None:
        picker = self._model_picker
        if picker is None:
            return
        picker.move(delta)
        self._invalidate_prompt()

    def model_picker_select(self) -> None:
        """Run the highlighted choice through the normal ``/model`` path."""

        picker = self._model_picker
        if picker is None:
            return
        choice = picker.selected
        self._dismiss_model_picker()
        self._submit_input(f"/model {choice}")

    def model_picker_cancel(self) -> None:
        if self._model_picker is None:
            return
        self._dismiss_model_picker()
        self._invalidate_prompt()

    def _fold_model_picker(self) -> None:
        """Fold newly published listings into an open picker; pure, so it runs on every paint."""

        picker = self._model_picker
        if picker is None:
            return
        choices = self.model_choices()
        if picker.query:
            choices = match_models(picker.query, choices)
        if choices and choices != picker.choices:
            self._model_picker = picker.with_choices(choices)

    async def _switch_model(self, model: str) -> str:
        try:
            _validate_model_name(self.provider, model)
        except ValueError as exc:
            return f"model unchanged: {exc}"
        listed = live_model_names(self.provider)
        if not listed:
            catalog_warning = (
                f"model catalog unavailable for {self.provider} — using anyway"
            )
        elif model not in listed:
            catalog_warning = (
                f"model not found in {self.provider} catalog — using anyway"
            )
        else:
            catalog_warning = None
        if model == self.model:
            return f"model: {model}"
        if self._on_model_change is None:
            return "model unchanged: model transition is unavailable"
        previous_budget = self.loop.context_assembler.token_budget
        try:
            authoritative = await self._on_model_change(model)
        except Exception as exc:
            return f"model unchanged: {exc}"
        self.model = authoritative.model
        current_budget = self.loop.context_assembler.token_budget
        budget_note = (
            f"context budget {previous_budget:,} -> {current_budget:,}"
            if current_budget != previous_budget
            else None
        )
        notes = [note for note in (catalog_warning, budget_note) if note]
        if notes:
            return f"model: {self.model} ({'; '.join(notes)})"
        return f"model: {self.model}"

    @property
    def plan_mode(self) -> bool:
        override = getattr(self, "_slash_plan_mode", None)
        if override is not None:
            return override
        return self.loop.plan_mode

    @plan_mode.setter
    def plan_mode(self, enabled: bool) -> None:
        self._slash_plan_mode = enabled

    def set_plan_mode(self, enabled: bool):
        if self.loop is self:
            return super().set_plan_mode(enabled)
        return self.loop.set_plan_mode(enabled)

    def invalidate_prompt(self) -> None:
        self._invalidate_prompt()

    def plan_mode_background_blocker(self) -> str | None:
        return self._plan_mode_background_blocker()

    async def slash_plan(self, args: str) -> str | ModelInputEnvelope:
        return await run_plan_command(self, args)

    async def slash_implement(self, args: str) -> str | ModelInputEnvelope:
        return await run_implement_command(self, args)

    def _plan_mode_background_blocker(self) -> str | None:
        work = tuple(getattr(self.loop, "background_work_descriptions", ()))
        if not work:
            return None
        return (
            "plan mode unchanged: background work is active: "
            f"{', '.join(work)}; stop it or wait"
        )

    def toggle_plan_mode(self) -> None:
        """Toggle plan mode from the keyboard, reporting the same notice."""

        async def toggle() -> None:
            self._print_system(await self.slash_plan("toggle"))

        asyncio.create_task(toggle())

    def slash_tools(self, args: str) -> str:
        """List registered tools or trust pending project tools."""

        requested = args.strip().lower()
        discovery = self._external_tools
        pending = discovery.pending_project_tools if discovery is not None else ()
        if requested in {"", "list"}:
            names = sorted(self.loop.tool_registry.registered_names)
            summary = f"tools: {len(names)} registered"
            if names:
                summary = f"{summary} ({', '.join(names)})"
            policy = self.loop.tool_registry.tool_policy
            if policy.allow_layers:
                layers = [", ".join(layer) or "none" for layer in policy.allow_layers]
                summary += f"; allow: {' AND '.join(layers)}"
            if policy.deny:
                summary += f"; deny: {', '.join(policy.deny)}"
            if pending:
                waiting = ", ".join(sorted({tool.module_stem for tool in pending}))
                summary = (
                    f"{summary}; untrusted project tools waiting: {waiting}; "
                    "run /tools trust to enable"
                )
            return summary
        if requested != "trust":
            return "tools: use /tools or /tools trust"
        if self.active or self.pending_approvals:
            return (
                "tools unchanged: cannot trust project tools while a turn or "
                "approval is active"
            )
        if discovery is None or not pending:
            return "tools: no project tools waiting for trust"
        notices, trusted = trust_project_tools(self.loop.tool_registry, discovery)
        self.loop.tool_schemas = tuple(self.loop.tool_registry.schemas)
        for notice in notices:
            self._print_system(notice)
        names = sorted({tool.module_stem for tool in trusted})
        return f"tools: trusted {len(names)} project tool(s): {', '.join(names)}"

    @property
    def new_session_requested(self) -> bool:
        return self._new_session_requested

    @property
    def new_session_overrides(self) -> tuple[str | None, str | None]:
        return getattr(self, "_new_session_overrides", (None, None))

    def request_new_session(
        self, *, profile: str | None = None, model_class: str | None = None
    ) -> None:
        self._new_session_overrides = (profile, model_class)
        self._new_session_requested = True
        self.request_exit()

    @property
    def restart_has_running_work(self) -> bool:
        return self.loop.has_running_work

    @property
    def composer_empty(self) -> bool:
        session = self._active_session
        application = None if session is None else getattr(session, "app", None)
        buffer = getattr(application, "current_buffer", None)
        return buffer is None or not buffer.text

    @property
    def restart_pending(self) -> bool:
        return self._fork_controller is not None and self._fork_controller.restart_pending

    def _maybe_restart_when_idle(self) -> None:
        if self._fork_controller is not None:
            self._fork_controller.notify_restart_idle_check()

    def slash_restart(self, args: str) -> str:
        requested = args.strip()
        if requested not in {"", "now", "cancel"}:
            return "restart unchanged: use /restart, /restart now, or /restart cancel"
        if self._ephemeral_root is not None:
            return "restart unavailable: this session is not persistent"
        if self._fork_controller is None:
            return "restart unavailable: no TUI session controller"
        if requested == "cancel":
            self._fork_controller.cancel_restart()
            return "restart canceled"
        if requested == "" and self._fork_controller.restart_has_running_work:
            self._fork_controller.request_restart_when_idle()
            return "restart pending · waiting for running work · /restart now to cancel it"
        self._fork_controller.request_restart()
        return "restarting from the local checkout..."

    def slash_new(self, args: str) -> str:
        """Signal the CLI wrapper to start a fresh session in this window."""

        try:
            profile, model_class = parse_slash_new_args(args)
        except ValueError as exc:
            return f"new unchanged: {exc}"
        if self.active or self.pending_approvals:
            return (
                "new unchanged: cannot start a new session while a turn or "
                "approval is active"
            )
        if profile is not None or model_class is not None:
            try:
                validate_slash_new_target(
                    profile,
                    model_class,
                    agent_catalog=self.loop.tool_registry.agent_catalog,
                    model_classes=getattr(self.loop.tool_registry, "model_classes", {}),
                )
            except RootProfileError as exc:
                return f"new unchanged: {exc}"
        self.request_new_session(profile=profile, model_class=model_class)
        return "starting a fresh session..."

    async def slash_name(self, args: str) -> str:
        """Persist a session label shown in the resume picker."""

        raw = args.strip()
        if not raw:
            current = getattr(self, "_session_name", "")
            return f"session name: {current}" if current else "session name: (unnamed)"
        if self._on_name_change is None:
            return "session name unchanged: names are unavailable for this session"
        try:
            label = normalize_session_name(raw)
        except SessionError as exc:
            return f"session name unchanged: {exc}"
        try:
            await self._on_name_change(label)
        except SessionError as exc:
            return f"session name unchanged: {exc}"
        self._session_name = label
        return f"session name: {label}"

    async def slash_project(self, args: str) -> str:
        registry = self.loop.project_registry
        if registry is None:
            return "project registry unavailable"
        initialize = args.strip() == "init"
        try:
            view = await asyncio.to_thread(
                project_command_view,
                registry,
                self.loop.store.cwd,
                self.loop.session_metadata.project_id,
                initialize=initialize,
            )
        except (ProjectRegistryError, OSError, SessionError) as exc:
            if initialize:
                return f"could not initialize project: {exc}"
            raise
        if initialize:
            assert view.project is not None
            await persist_metadata_change(
                self.loop.manager,
                self.loop.session_metadata,
                lambda candidate: self.loop.manager.associate_project(
                    candidate, view.project.project_id
                ),
            )
            self.loop._set_runtime_project(self.loop.session_metadata)
        return view.text

    async def slash_memory(self, args: str) -> str:
        """Show, retry, or undo versioned automatic project-memory changes."""
        registry = self.loop.project_registry
        project_id = self.loop.session_metadata.project_id
        if registry is None or project_id is None:
            return "memory: no associated project"
        result = await asyncio.to_thread(
            run_memory_command,
            registry,
            project_id,
            args,
            getattr(self.loop, "memory_reconciler", None),
            MemoryMutationAuthorization.direct_slash(),
        )
        return await result if inspect.isawaitable(result) else result

    async def slash_repair_transcript(self, args: str) -> str:
        """Repair one corrupt root transcript after explicit confirmation."""
        parts = args.split()
        if len(parts) not in {2, 3} or parts[-1] != "confirm":
            return "usage: /repair-transcript <session-id> [<child-run-id>] confirm"
        child_run_id = parts[1] if len(parts) == 3 else None
        try:
            result = await repair_transcript_for_runtime(
                self.loop.manager,
                parts[0],
                child_run_id,
                parent_store=self.loop.store,
                memory_reconciler=getattr(self.loop, "memory_reconciler", None),
            )
        except TranscriptRepairRequiresUpgrade as exc:
            return str(exc)
        return (
            f"repaired transcript {parts[0]}"
            + (f" child {child_run_id}" if child_run_id is not None else "")
            + "; quarantine "
            f"{result.quarantine_id}; retained through sequence "
            f"{result.retained_last_sequence}"
        )

    async def slash_brief(self, args: str) -> str:
        if args.strip():
            return "usage: /brief"
        path = self._viewed_session_path()
        owner = self.loop._background_owner
        root = self.loop.store.session_dir
        root_id = self._decisions_session_id
        if path == root:
            loop, view, scope = self.loop, f"session {self.loop.store.session_id[:8]}", "project queue"
        else:
            # Child store ids are parent-local numbers; only the full run id names one child.
            run_id = child_run_id_for_path(root, path)
            loop = owner.loop_for_run(run_id) if run_id is not None else None
            if loop is None or loop.store.session_dir.absolute() != path.absolute():
                return (
                    f"brief · child {run_id or path.name}: not live in this process, "
                    "so its children cannot be read here; its parent's /brief shows this child's own state"
                )
            view, scope = f"child {run_id}", f"project queue of root session {root_id[:8]}"
        brief = await asyncio.to_thread(
            read_fleet_brief, loop.store, running_handles=owner.active_instance_ids,
            home=self._home, root_session_id=root_id,
        )
        return render_brief(view, brief, attention_scope=scope)

    async def slash_inbox(self, args: str) -> str:
        registry = self.loop.project_registry
        project_id = self.loop.session_metadata.project_id
        if registry is None or project_id is None:
            return "project inbox unavailable: session is not associated with a project"
        try:
            state = await asyncio.to_thread(
                ProjectInbox(
                    registry,
                    sessions_root=registry.root.parent / "sessions",
                ).command,
                project_id,
                args,
                from_session=self.loop.session_metadata.session_id,
            )
        except (InboxError, OSError) as exc:
            return f"project inbox unavailable: {exc}"
        notify = getattr(self.loop, "notify_project_inbox_publication", None)
        if notify is not None and state.startswith("inbox message sent: "):
            notify()
        return state

    async def slash_relay_authority(self, args: str) -> str:
        if self._viewed_session_path() != self.loop.store.session_dir:
            return (
                "relay authority requires a top-level project session"
                if args.strip() else "relay assignment senders: none"
            )
        if args.strip() and (self.active or self.pending_approvals):
            return "relay authority unchanged: wait for the session to become idle"
        return await self.loop.slash_relay_authority(args)

    async def slash_resident_budget(self, args: str) -> str:
        tokens = args.split()
        if self._viewed_session_path() != self.loop.store.session_dir:
            return (
                "resident budget requires an idle top-level root session"
                if tokens else "resident budget: not enabled"
            )
        return await self.loop.slash_resident_budget(
            args, busy=lambda: self.active or bool(self.pending_approvals),
        )

    async def slash_resident_health(self, args: str) -> str:
        home = self._zeta_home or env_home()
        return await asyncio.to_thread(run_resident_health_slash, home, args)

    async def slash_fleet(self, args: str) -> str:
        home = self._zeta_home or env_home()
        current_session_id = (
            self.loop.store.session_id
            if self._viewed_session_path() == self.loop.store.session_dir
            else None
        )
        home_epoch = self.loop.store._storage_lease.observed_epoch
        return await asyncio.to_thread(
            run_fleet_slash,
            home,
            args,
            current_session_id=current_session_id,
            allow_send=True,
            home_epoch=home_epoch,
        )

    def slash_theme(self, args: str) -> str:
        """Show, list, or switch the active TUI theme."""

        home = getattr(self, "_zeta_home", None)
        requested = args.strip()
        if not requested or requested.lower() == "list":
            available = ", ".join(_theme.list_available(home))
            return f"theme: {_theme.active_palette().name} · available: {available}"
        palette, notice = _theme.resolve_palette(requested, home=home)
        if palette is None:
            if notice is not None:
                return f"theme unchanged: {notice}"
            available = ", ".join(_theme.list_available(home))
            return (
                f"theme unchanged: unknown theme {requested!r}; available: {available}"
            )
        _theme.set_active_palette(palette)
        self._on_theme_change()
        message = f"theme: {palette.name}"
        return message if notice is None else f"{message} ({notice})"

    def _on_theme_change(self) -> None:
        """Refresh the prompt style cache and re-render the transcript."""

        # Cached DynamicStyle values were built from the previous palette; drop
        # them so the next _prompt_style() call rebuilds against the new one.
        prompt_styles = getattr(self, "_prompt_styles", None)
        if isinstance(prompt_styles, dict):
            prompt_styles.clear()
        self._rebuild_transcript()
        self._invalidate_prompt()

    async def slash_vim(self, args: str) -> str:
        requested = args.strip().lower()
        if not args:
            return f"vim mode: {'on' if self.vim_mode else 'off'}"
        if requested not in {"on", "off", "toggle"}:
            return "vim mode unchanged: use /vim on, /vim off, or /vim toggle"
        enabled = not self.vim_mode if requested == "toggle" else requested == "on"
        was_enabled = self.vim_mode
        if self._on_vim_mode_change is not None:
            await self._on_vim_mode_change(enabled)
        self.vim_mode = enabled
        if (session := self._active_session or self._session) is not None:
            if was_enabled and not enabled:
                session.app.output.reset_cursor_shape()
                session.app.output.flush()
            session.editing_mode = EditingMode.VI if enabled else EditingMode.EMACS
            session.app.vi_state.reset()
        self._invalidate_prompt()
        return f"vim mode: {'on' if self.vim_mode else 'off'}"


__all__ = ["SlashHandlerMixin"]
