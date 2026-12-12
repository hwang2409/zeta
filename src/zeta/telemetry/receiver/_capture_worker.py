"""Receiver-side supervisor and attempt-scoped spool broker."""

import os
import re
import select
import socket
import subprocess
import sys
import time

from .._parser_scratch import _RECORD as PARSER_RECORD_BYTES
from ..encrypted_stage import (
    _TX_RECORD_BYTES,
    CIPHERTEXT_RECORD_BYTES,
    CaptureCancelledError,
    FinalizedContent,
)
from ..metadata import RECORD_BYTES, RECORD_STRUCT
from ..spool import CapacityRefused
from ._capture_ipc import BadIPC, receive, send
from .paths import MAX_BYTES

_META_ARGS = {1: range(1, 7), 2: range(1, 6), 3: (0,), 4: (0, 1), 5: (1, 2), 6: (0,)}
_ENCRYPTED_WIDTH = {"stage": CIPHERTEXT_RECORD_BYTES, "tx": _TX_RECORD_BYTES, "parser": PARSER_RECORD_BYTES}
_FAILURES = frozenset({'cancelled', 'connection_lost', 'content_invalid', 'body_changed',
                       'capacity_refused', 'transform_integrity_failed'})
_FAULTS = {
    'pass1_chunk': {'seq': int, 'offset': int},
    'before_pass2_begin': {'attempt_id': str},
    'after_pass1_end': {'record_count': int},
    'after_pass2_end': {'record_count': int},
    'pass2_stage_append': {'frame_index': int, 'flag': int},
    'pass2_scalar_staged': {'final': bool},
    'after_validation_before_finalize': {'records': int},
    'finalize_frame': {'frame_index': int},
    'parser_scratch_sorted': {'pass': int, 'merged': bool},
}


def _size(value, maximum):
    if type(value) is not int or not 0 <= value <= maximum:
        raise BadIPC()
    return value


class CaptureWorker:
    """Exactly one idle or busy child; calls serialized by the capture server."""

    def __init__(self, generation):
        self.generation = generation
        self.channel = None
        self.process = None

    def start(self):
        self.channel, endpoint = socket.socketpair()
        self.channel.settimeout(5)
        try:
            with endpoint:
                # Exec rather than fork-in-Python: no SQLite handles, cached
                # secrets, or credentials inherited through objects or env.
                self.process = subprocess.Popen(
                    [sys.executable, '-IB', '-m', 'zeta.telemetry.receiver._capture_child',
                     str(endpoint.fileno())],
                    pass_fds=(endpoint.fileno(),), env={}, cwd='/',
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            send(self.channel, ["generation", self.generation.hex()])
            if receive(self.channel) != (['ready'], b'', None):
                raise BadIPC()
            self.channel.settimeout(1)
        except BaseException:
            self.close()
            raise

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def close(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            self.process.kill()
            self.process.wait(timeout=2)
            self.process = None

    def transform(self, stream, ledger, owner, attempt, facts, check, hook, spill, *, admits_raw=None):
        assert self.channel is not None
        channel = self.channel
        files = {}
        send(channel, ['run', owner, attempt, facts.media_type, facts.wire_bytes,
                       hook is not None, spill], fd=stream.fileno())
        deadline = time.monotonic() + 30
        cancellation = None
        capacity_refused = False
        while True:
            try:
                check()
            except CaptureCancelledError as exc:
                if cancellation is None:
                    cancellation = exc
                    deadline = time.monotonic() + 1.5
            except CapacityRefused:
                if not capacity_refused:
                    capacity_refused = True
                    deadline = time.monotonic() + 1.5
            if not capacity_refused and admits_raw is not None and not admits_raw():
                capacity_refused = True
                deadline = time.monotonic() + 1.5
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BadIPC()
            if not select.select([channel], [], [], min(remaining, 0.05))[0]:
                continue
            msg, data, _ = receive(channel)
            op = msg[0]
            if type(op) is not str or (op != 'append' and data):
                raise BadIPC()
            args = msg[1:]
            if op == 'complete' and len(args) == 5:
                if cancellation is not None:
                    raise cancellation
                if capacity_refused or (admits_raw is not None and not admits_raw()):
                    return 'capacity_refused'
                digest, plain, packed, redacted_key, compressed_key = args
                redacted = _file(files, redacted_key, 'redacted')
                compressed = _file(files, compressed_key, 'compressed')
                if (type(digest) is not str or not re.fullmatch('[a-f0-9]{64}', digest)
                        or _size(plain, MAX_BYTES) != redacted.written
                        or _size(packed, MAX_BYTES) != compressed.written
                        or os.fstat(redacted.fd).st_size != plain or os.fstat(compressed.fd).st_size != packed
                        or len(files) != 2):
                    raise BadIPC()
                return FinalizedContent(digest, plain, packed, redacted, compressed)
            if op == 'failed' and len(args) == 1 and type(args[0]) is str and args[0] in _FAILURES:
                if cancellation is not None:
                    raise cancellation
                return args[0]
            if cancellation is not None:
                send(channel, ['cancel'])
                continue
            if capacity_refused or (admits_raw is not None and not admits_raw()):
                capacity_refused = True
                send(channel, ['capacity'])
                continue
            deadline = time.monotonic() + 30
            try:
                self._broker(op, args, data, files, ledger, owner, attempt, hook)
            except CapacityRefused:
                send(channel, ['capacity'])

    def _broker(self, op, args, data, files, ledger, owner, attempt, hook):
        channel = self.channel
        if op == 'create' and len(args) == 1 and type(args[0]) is str and args[0] in {"meta", "stage", "tx", "parser", "redacted", "compressed"}:
            if len(files) >= 256:
                raise CapacityRefused()
            file = ledger.create_file(args[0], owner, attempt)
            files[file.file_id] = file
            fd = ledger.read_only_fd(file)
            try:
                send(channel, ['ok', file.file_id], fd=fd)
            finally:
                os.close(fd)
            return
        if op == 'check' and not args:
            pass
        elif op == 'fault' and len(args) == 2 and hook is not None:
            point, info = args
            grammar = _FAULTS.get(point) if type(point) is str else None
            if (grammar is None or type(info) is not dict or info.keys() != grammar.keys()
                    or any(type(info[key]) is not kind for key, kind in grammar.items())
                    or ('attempt_id' in info and info['attempt_id'] != attempt)):
                raise BadIPC()
            try:
                hook(point, {**info, "worker_pid": self.process.pid} if point == "pass1_chunk" else info)
            except OSError:
                send(channel, ["integrity"])
                return
        elif op == 'append' and len(args) == 1 and data:
            file = _file(files, args[0])
            if file.kind == "meta":
                if len(data) % RECORD_BYTES or any(
                    kind not in _META_ARGS or arg not in _META_ARGS[kind] or step < -1
                    for kind, arg, _, _, step in RECORD_STRUCT.iter_unpack(data)
                ):
                    raise BadIPC()
            elif file.kind in _ENCRYPTED_WIDTH and len(data) != _ENCRYPTED_WIDTH[file.kind]:
                raise BadIPC()
            ledger.write(file, data)
        elif op == 'truncate' and len(args) == 2:
            file = _file(files, args[0], 'meta')
            ledger.truncate(file, _size(args[1], file.written))
        elif op == 'purge' and len(args) == 1:
            file = _file(files, args[0])
            ledger.purge_file(file)
            del files[file.file_id]
        else:
            raise BadIPC()
        send(channel, ['ok'])


def _file(files, key, kind=None):
    file = files.get(key) if type(key) is str else None
    if file is None or (kind is not None and file.kind != kind):
        raise BadIPC()
    return file
