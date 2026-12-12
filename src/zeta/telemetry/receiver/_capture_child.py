"""Descriptor-only implementation of the capture transform, not a SQLite client."""

import os
import select
import socket
import sys
import time
from types import SimpleNamespace

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from ..capture_client import (
    FrameType,
    ProtocolFrameError,
    decode_json_payload,
    recv_frame,
    send_json_frame,
    unpack_chunk_payload,
)
from ..encrypted_stage import CaptureCancelledError, TransformIntegrityError
from ..metadata import BodyChangedError
from ..spool import CapacityRefused, disable_core_dumps
from ..transform import ContentInvalidError, TwoPassTransformSession
from ._capture_ipc import BadIPC, receive, send
from ._capture_sandbox import restrict


class DescriptorSpools:
    def __init__(self, channel, stream, hook):
        self.channel = channel
        self.stream = stream
        self.phase = None
        self.next_progress = 0.0
        self.files = {}
        self.hook = self.fault if hook else None
        self.last_check = 0.0

    def _call(self, *message, data=b'', want_fd=False):
        send(self.channel, message, data=data)
        response, body, fd = receive(self.channel, allow_fd=want_fd)
        if response == ['capacity'] and fd is None and not body:
            raise CapacityRefused()
        if response == ['integrity'] and fd is None and not body:
            raise TransformIntegrityError()
        if response == ['cancel'] and fd is None and not body:
            raise CaptureCancelledError('cancelled')
        if body or response[0] != 'ok' or (fd is not None) != want_fd:
            if fd is not None:
                os.close(fd)
            raise BadIPC()
        return response[1:], fd

    def create_file(self, kind, owner, attempt):
        (key,), fd = self._call('create', kind, want_fd=True)
        file = self.files[key] = SimpleNamespace(file_id=key, fd=fd, written=0, reserved=0)
        return file

    def reserve(self, file, size):
        self._call('reserve', file.file_id, size)
        file.reserved += size

    def reserve_outputs(self, redacted, plain, compressed, packed):
        self._call('outputs', redacted.file_id, plain, compressed.file_id, packed)
        redacted.reserved += plain
        compressed.reserved += packed

    def write_reserved(self, file, data):
        if data:
            self._call('append', file.file_id, data=data)
            file.written += len(data)
            file.reserved = max(file.reserved, file.written)

    def truncate(self, file, length):
        self._call('truncate', file.file_id, length)
        file.written = file.reserved = length

    @staticmethod
    def close_fd(file):
        if file.fd >= 0:
            os.close(file.fd)
            file.fd = -1

    def purge_file(self, file):
        self.close_fd(file)
        self.files.pop(file.file_id, None)
        self._call('purge', file.file_id)

    def fault(self, point, fields):
        self._call('fault', point, fields)

    def finish_pass(self, phase):
        self.phase = phase
        self.next_progress = time.monotonic() + 2

    def check(self, *, force=False):
        now = time.monotonic()
        if self.phase is not None:
            # Between passes the client awaits a reply and cannot send a new
            # pass. Readability here means cancel, EOF, or out-of-order input.
            if select.select([self.stream], [], [], 0)[0]:
                raise CaptureCancelledError("cancelled")
            if now >= self.next_progress:
                send_json_frame(self.stream, FrameType.PROGRESS, {"phase": self.phase})
                self.next_progress = now + 2
        if force or now - self.last_check >= 0.05:
            self._call('check')
            self.last_check = now

    def close(self):
        for file in self.files.values():
            self.close_fd(file)


def _pass(stream, spools, begin, chunk, end, expected_size, start, feed, *, generation=None):
    kind, body = recv_frame(stream)
    if kind == FrameType.CANCEL:
        raise CaptureCancelledError('cancelled')
    if kind != begin:
        raise BodyChangedError()
    meta = decode_json_payload(body)
    reported = meta.get('generation')
    if set(meta) != {'generation'} or type(reported) is not int or (generation is not None and reported != generation):
        raise BodyChangedError()
    start()
    seq = offset = 0
    while True:
        spools.check(force=True)
        kind, body = recv_frame(stream)
        if kind == FrameType.CANCEL:
            raise CaptureCancelledError('cancelled')
        if kind == end:
            declaration = decode_json_payload(body)
            declared = declaration.get('total_wire_bytes')
            if set(declaration) != {'total_wire_bytes'} or type(declared) is not int or declared != offset or declared != expected_size:
                raise BodyChangedError()
            return reported
        if kind != chunk:
            raise BodyChangedError()
        actual_seq, actual_offset, data = unpack_chunk_payload(body)
        if actual_seq != seq or actual_offset != offset or not data or offset + len(data) > expected_size:
            raise BodyChangedError()
        spools.check(force=True)
        feed(data)
        if begin == FrameType.PASS1_BEGIN and spools.hook:
            spools.hook('pass1_chunk', {'seq': seq, 'offset': offset})
        seq += 1
        offset += len(data)


def _transform(channel, stream, generation, args):
    owner, attempt, media_type, wire_bytes, hook, spill = args
    spools = DescriptorSpools(channel, stream, hook)
    session = None
    try:
        session = TwoPassTransformSession(ledger=spools, owner_tag=tuple(owner), attempt_id=attempt,
                                          media_type=media_type, receiver_generation=generation,
                                          fault_hook=spools.hook, check_active=spools.check, force_tx_spill=spill)
        gen = _pass(stream, spools, FrameType.PASS1_BEGIN, FrameType.PASS1_CHUNK, FrameType.PASS1_END,
                    wire_bytes, session.begin_pass1, session.feed_pass1)
        spools.finish_pass("pass1")
        records = session.end_pass1(wire_bytes)
        spools.check(force=True)
        spools.phase = None
        send_json_frame(stream, FrameType.PASS1_READY, {'total_wire_bytes': wire_bytes, 'record_count': records})
        if spools.hook:
            spools.hook('before_pass2_begin', {'attempt_id': attempt})
        _pass(stream, spools, FrameType.PASS2_BEGIN, FrameType.PASS2_CHUNK, FrameType.PASS2_END,
              wire_bytes, session.begin_pass2, session.feed_pass2, generation=gen)
        spools.finish_pass("pass2")
        finalized = session.end_pass2(wire_bytes)
        return ['complete', finalized.redacted_hash, finalized.canonical_bytes, finalized.compressed_bytes,
                finalized.redacted_file.file_id, finalized.compressed_file.file_id]
    except (CaptureCancelledError, EOFError, OSError) as exc:
        return ['failed', 'cancelled' if isinstance(exc, CaptureCancelledError) else 'connection_lost']
    except ProtocolFrameError:
        return ['failed', 'body_changed']
    except BodyChangedError:
        return ['failed', 'body_changed']
    except CapacityRefused:
        return ['failed', 'capacity_refused']
    except TransformIntegrityError:
        return ['failed', 'transform_integrity_failed']
    except ContentInvalidError:
        return ['failed', 'content_invalid']
    finally:
        # Parent purges named files after child drops all descriptors. The
        # transform owns only its in-memory keys and descriptor references.
        del session
        spools.close()


def main():
    fd = int(sys.argv[1])
    with socket.socket(fileno=fd) as channel:
        bootstrap, data, received_fd = receive(channel)
        if len(bootstrap) != 2 or bootstrap[0] != "generation" or data or received_fd is not None:
            raise BadIPC()
        generation = bytes.fromhex(bootstrap[1])
        # Load the crypto backend and encodings before closing path access.
        AESGCM(bytes(32)).encrypt(bytes(12), b'', b'')
        ''.encode('idna')
        disable_core_dumps()
        restrict()
        send(channel, ['ready'])
        while True:
            request, data, stream_fd = receive(channel, allow_fd=True)
            if request[0] != 'run' or len(request) != 7 or data or stream_fd is None:
                raise BadIPC()
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM, 0, fileno=stream_fd) as stream:
                stream.settimeout(2)
                result = _transform(channel, stream, generation, request[1:])
            send(channel, result)


if __name__ == '__main__':
    try:
        main()
    except (EOFError, OSError, BadIPC):
        sys.exit(1)
