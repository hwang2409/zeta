"""Persistent composer history and draft state."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
import json
import logging
import os
import queue
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from prompt_toolkit.buffer import Buffer
from prompt_toolkit.document import Document

from ...core.checkpoints import ConversationIntegrityError, load_session_json
from ...core.session_files import (
    read_session_file,
    session_root,
    write_json_file,
    write_session_file,
)
from ...input_redaction import redact_oauth_callbacks
from ...storage_format import WriterLease, mapping_mutations

DRAFT_WRITE_DELAY = 0.2
PERSISTENCE_FLUSH_TIMEOUT = 2.0
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _FileAction:
    watermark: int
    action: Callable[[], object]
    completed: Callable[[object], None] | None
    stop: bool = False


class _OrderedFileWriter:
    """Own one ordered daemon thread and expose bounded completion waits."""

    def __init__(self, label: str, failure_sink: Callable[[str], None] | None = None) -> None:
        self._label = label
        self._failure_sink = failure_sink
        self._notice_loop: asyncio.AbstractEventLoop | None = None
        try:
            self._notice_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._notice_loop = None
        self._queue: queue.Queue[_FileAction] = queue.Queue()
        self._lock = threading.Lock()
        self._completed = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None
        self._submitted = 0
        self._processed = 0
        self._failure: tuple[int, BaseException] | None = None
        self._accepting = True
        self._waiters: list[tuple[int, asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        self._reported_failure = False

    def set_notice_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._notice_loop = loop

    def submit(
        self,
        action: Callable[[], object],
        completed: Callable[[object], None] | None = None,
        *,
        stop: bool = False,
    ) -> int:
        try:
            asyncio.get_running_loop()
            wait = False
        except RuntimeError:
            wait = True
        with self._lock:
            if not self._accepting:
                raise RuntimeError(f"{self._label} writer is closed")
            self._submitted += 1
            watermark = self._submitted
            if stop:
                self._accepting = False
            self._queue.put(_FileAction(watermark, action, completed, stop))
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run,
                    name=f"zeta-{self._label.replace(' ', '-')}",
                    daemon=True,
                )
                self._thread.start()
        if wait:
            with self._completed:
                self._completed.wait_for(lambda: self._processed >= watermark)
        return watermark

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            result: object | None = None
            failure: BaseException | None = None
            try:
                result = item.action()
            except Exception as exc:  # noqa: BLE001 - persistence must not crash the TUI
                failure = exc
                self._report_failure(exc)
            self._deliver(item, result, failure)
            with self._lock:
                if self._queue.empty():
                    self._thread = None
                    return

    def _deliver(
        self, item: _FileAction, result: object | None, failure: BaseException | None,
    ) -> None:
        try:
            if failure is None and item.completed is not None:
                item.completed(result)
        except Exception as exc:  # noqa: BLE001 - completion must not stop the writer
            failure = exc
            self._report_failure(exc)
        self._record_outcome(item.watermark, failure, snapshot=not item.stop)

    def _record_outcome(
        self,
        watermark: int,
        failure: BaseException | None,
        *,
        snapshot: bool,
    ) -> None:
        with self._completed:
            self._processed = max(self._processed, watermark)
            if failure is not None:
                self._failure = (watermark, failure)
            elif snapshot and self._failure is not None and watermark >= self._failure[0]:
                self._failure = None
            ready = [waiter for waiter in self._waiters if waiter[0] <= self._processed]
            self._waiters = [waiter for waiter in self._waiters if waiter[0] > self._processed]
            outcomes = [
                (loop, future, self._failure_through(waiter_watermark))
                for waiter_watermark, loop, future in ready
            ]
            self._completed.notify_all()
        for loop, future, outcome in outcomes:
            try:
                loop.call_soon_threadsafe(self._finish_waiter, future, outcome)
            except RuntimeError:
                pass

    def _failure_through(self, watermark: int) -> BaseException | None:
        if self._failure is not None and self._failure[0] <= watermark:
            return self._failure[1]
        return None

    @staticmethod
    def _finish_waiter(
        future: asyncio.Future[None], failure: BaseException | None,
    ) -> None:
        if future.done():
            return
        if failure is None:
            future.set_result(None)
        else:
            future.set_exception(failure)

    async def flush(self, *, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            watermark = self._submitted
            if self._processed >= watermark:
                failure = self._failure_through(watermark)
                if failure is None:
                    return
                raise failure
            future = loop.create_future()
            self._waiters.append((watermark, loop, future))
        try:
            await asyncio.wait_for(asyncio.shield(future), timeout)
        except TimeoutError:
            with self._lock:
                self._waiters = [waiter for waiter in self._waiters if waiter[2] is not future]
            raise

    async def shutdown(
        self,
        finalizer: Callable[[], object] = lambda: None,
        *,
        timeout: float,
    ) -> None:
        with self._lock:
            accepting = self._accepting
        if accepting:
            self.submit(finalizer, stop=True)
        try:
            await self.flush(timeout=timeout)
        except BaseException:
            with self._lock:
                self._accepting = True
            raise

    def _report_failure(self, exc: BaseException) -> None:
        with self._lock:
            if self._reported_failure:
                return
            self._reported_failure = True
        _LOGGER.warning("failed to persist %s: %s", self._label, exc)
        if self._failure_sink is not None:
            notice = (
                "composer draft was not saved; your text remains unsaved. "
                "copy it before exiting."
            )
            if self._notice_loop is not None:
                try:
                    self._notice_loop.call_soon_threadsafe(self._failure_sink, notice)
                except RuntimeError:
                    pass


class DraftPersistence:
    """Persist the current composer text after a short idle delay."""

    def __init__(
        self,
        path: str | Path,
        *,
        delay: float = DRAFT_WRITE_DELAY,
        directory_fd: int | None = None,
        storage_lease: WriterLease | None = None,
        notice_sink: Callable[[str], None] | None = None,
    ) -> None:
        if directory_fd is not None and storage_lease is None:
            raise ValueError("session draft persistence requires a stored-format lease")
        self.path = Path(path)
        self.directory_fd = directory_fd
        self.delay = delay
        self._storage_lease = storage_lease
        self._pending_text: str | None = None
        self._pending_revision: int | None = None
        self._revision = 0
        # Newest revision handed to the ordered writer; the file may hold it
        # before the write reports back, so clearing it must queue an unlink.
        self._written_revision: int | None = None
        self._scheduled: asyncio.TimerHandle | None = None
        self._state_provider: Callable[[], tuple[Mapping[str, Path], int]] | None = None
        self._buffer: Buffer | None = None
        self._changed: Callable[[Buffer], None] | None = None
        self._pending_attachment_tokens: tuple[tuple[str, str], ...] = ()
        self._pending_next_image_token = 1
        self._writer = _OrderedFileWriter("composer draft", notice_sink)

    def set_notice_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._writer.set_notice_loop(loop)

    @property
    def pending_text(self) -> str | None:
        # Keystrokes keep raw text; redact only what leaves this object.
        text = self._pending_text
        return None if text is None else redact_oauth_callbacks(text)

    def load(self) -> str:
        return self.load_state().text

    def load_state(self) -> DraftState:
        try:
            with self._directory() as directory_fd:
                raw = read_session_file(directory_fd, self.path.name).decode("utf-8")
        except (OSError, ValueError):
            return DraftState("")
        try:
            payload = load_session_json(raw.encode("utf-8"))
        except ConversationIntegrityError as exc:
            # Legacy drafts are plain text; structural/encoding failures are not.
            if isinstance(exc.__cause__, json.JSONDecodeError):
                return DraftState(raw)
            return DraftState("")
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return DraftState("")
        raw_tokens = payload.get("attachment_tokens", {})
        tokens = (
            tuple(
                (token, Path(path))
                for token, path in raw_tokens.items()
                if isinstance(token, str) and isinstance(path, str)
            )
            if isinstance(raw_tokens, dict)
            else ()
        )
        next_image_token = payload.get("next_image_token", 1)
        if type(next_image_token) is not int or next_image_token < 1:
            next_image_token = 1
        return DraftState(payload["text"], tokens, next_image_token)

    def schedule(
        self,
        text: str,
        *,
        attachment_tokens: Mapping[str, Path] | None = None,
        next_image_token: int | None = None,
    ) -> None:
        if attachment_tokens is None and self._state_provider is not None:
            attachment_tokens, next_image_token = self._state_provider()
        attachment_tokens = attachment_tokens or {}
        if next_image_token is None:
            next_image_token = 1
        self._revision += 1
        self._pending_text = text
        self._pending_revision = self._revision
        self._pending_attachment_tokens = tuple(
            (token, str(Path(path))) for token, path in attachment_tokens.items()
        )
        self._pending_next_image_token = next_image_token
        if self._scheduled is not None:
            self._scheduled.cancel()
        try:
            event_loop = asyncio.get_running_loop()
        except RuntimeError:
            self.flush()
            return
        self._scheduled = event_loop.call_later(self.delay, self.flush)

    def flush(self) -> None:
        if self._scheduled is not None:
            self._scheduled.cancel()
            self._scheduled = None
        text = self._pending_text
        revision = self._pending_revision
        attachment_tokens = self._pending_attachment_tokens
        next_image_token = self._pending_next_image_token
        if text is None:
            return
        try:
            event_loop = asyncio.get_running_loop()
        except RuntimeError:
            event_loop = None
        if event_loop is not None:
            self._writer.set_notice_loop(event_loop)

        def persisted(_result: object) -> None:
            if event_loop is None:
                self._mark_persisted(revision)
            else:
                try:
                    event_loop.call_soon_threadsafe(self._mark_persisted, revision)
                except RuntimeError:
                    pass

        self._written_revision = revision
        self._submit(
            lambda directory_fd: self._persist(
                text,
                attachment_tokens=attachment_tokens,
                next_image_token=next_image_token,
                directory_fd=directory_fd,
            ),
            completed=persisted,
        )

    def _mark_persisted(self, revision: int) -> None:
        if self._pending_revision == revision:
            self._pending_text = None
            self._pending_revision = None
            self._pending_attachment_tokens = ()
            self._pending_next_image_token = 1

    def _submit(
        self,
        action: Callable[[int | None], None],
        *,
        completed: Callable[[object], None] | None = None,
    ) -> None:
        try:
            owned_fd = os.dup(self.directory_fd) if self.directory_fd is not None else None
        except OSError as exc:
            def fail_ownership(error: OSError = exc) -> None:
                raise error

            self._writer.submit(fail_ownership)
            return

        def run() -> None:
            try:
                action(owned_fd)
            finally:
                if owned_fd is not None:
                    os.close(owned_fd)

        try:
            self._writer.submit(run, completed=completed)
        except Exception:
            if owned_fd is not None:
                os.close(owned_fd)
            raise

    def _persist(
        self,
        text: str,
        *,
        attachment_tokens: tuple[tuple[str, str], ...],
        next_image_token: int,
        directory_fd: int | None = None,
    ) -> None:
        if not text:
            self._unlink(directory_fd)
            return
        with self._directory(create=True, directory_fd=directory_fd) as active_fd:
            value = {
                "text": redact_oauth_callbacks(text),
                "attachment_tokens": dict(attachment_tokens),
                "next_image_token": next_image_token,
            }
            if self._storage_lease is None:
                write_json_file(active_fd, self.path.name, value)
            else:
                self._storage_lease.publish_json(
                    active_fd,
                    self.path.name,
                    mapping_mutations(value),
                    write_session_file,
                )

    async def flush_pending(self) -> None:
        self.flush()
        await self._writer.flush(timeout=PERSISTENCE_FLUSH_TIMEOUT)

    async def shutdown_pending(self) -> None:
        try:
            self.flush()
        finally:
            await self._writer.shutdown(timeout=PERSISTENCE_FLUSH_TIMEOUT)

    def _directory(self, *, create: bool = False, directory_fd: int | None = None):
        active_fd = self.directory_fd if directory_fd is None else directory_fd
        if active_fd is not None:
            return nullcontext(active_fd)
        return session_root(self.path.parent, create=create)

    def _unlink(self, directory_fd: int | None = None) -> None:
        try:
            with self._directory(directory_fd=directory_fd) as active_fd:
                os.unlink(self.path.name, dir_fd=active_fd)
        except FileNotFoundError:
            pass

    def clear(self) -> None:
        self._pending_text = None
        self._pending_revision = None
        self._pending_attachment_tokens = ()
        self._pending_next_image_token = 1
        if self._scheduled is not None:
            self._scheduled.cancel()
            self._scheduled = None
        self._submit(self._unlink)
        self._written_revision = None

    def mark_submitted(self) -> int:
        """Return the draft revision captured by the prompt callback."""

        return self._revision

    def clear_submitted(self, submitted_revision: int) -> bool:
        """Clear only the draft revision captured by one submission."""

        if (
            self._pending_revision is not None
            and self._pending_revision <= submitted_revision
        ):
            self._pending_text = None
            self._pending_revision = None
            if self._scheduled is not None:
                self._scheduled.cancel()
                self._scheduled = None
        if (
            self._written_revision is not None
            and self._written_revision <= submitted_revision
        ):
            self._submit(self._unlink)
            self._written_revision = None
        return True

    def attach(
        self,
        buffer: Buffer,
        *,
        state_provider: Callable[[], tuple[Mapping[str, Path], int]] | None = None,
    ) -> None:
        self.detach()
        self._state_provider = state_provider
        draft = self.load_state()
        if draft.text:
            self._written_revision = self._revision
        if draft.text and not buffer.text:
            buffer.set_document(Document(draft.text, len(draft.text)))

        def changed(_buffer: Buffer) -> None:
            self.schedule(buffer.text)

        self._buffer = buffer
        self._changed = changed
        buffer.on_text_changed += changed

    def detach(self) -> None:
        """Stop observing the composer before its session storage closes."""
        try:
            self.flush()
        finally:
            if self._buffer is not None and self._changed is not None:
                self._buffer.on_text_changed -= self._changed
            self._buffer = None
            self._changed = None
            self._state_provider = None


@dataclass(frozen=True, slots=True)
class DraftState:
    text: str
    attachment_tokens: tuple[tuple[str, Path], ...] = ()
    next_image_token: int = 1
