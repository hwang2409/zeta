"""Closed, bounded descriptor transport for the capture child (no pickle or paths)."""

import array
import json
import os
import socket
import struct
import time

_HEADER = struct.Struct('!II')
MAX_DATA = 128 * 1024
_MAX_HEADER = 2048
_FD_SIZE = array.array('i').itemsize


class BadIPC(Exception):
    pass


def send(sock, message, *, fd=None, data=b''):
    body = json.dumps(message, separators=(',', ':')).encode('ascii')
    if not 0 < len(body) <= _MAX_HEADER or len(data) > MAX_DATA:
        raise BadIPC()
    header = _HEADER.pack(len(body), len(data))
    if fd is not None:
        if sock.sendmsg([header[:1]], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [fd]))]) != 1:
            raise BadIPC()
        header = header[1:]
    sock.sendall(header + body)
    if data:
        sock.sendall(data)


def _read(sock, remaining, descriptors, deadline):
    parts = []
    while remaining:
        if deadline is not None:
            remaining_time = deadline - time.monotonic()
            if remaining_time <= 0:
                raise BadIPC()
            sock.settimeout(remaining_time)
        data, controls, flags, _ = sock.recvmsg(remaining, socket.CMSG_SPACE(_FD_SIZE))
        for level, kind, raw in controls:
            if (level, kind) != (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                raise BadIPC()
            found = array.array('i')
            found.frombytes(raw[:len(raw) // _FD_SIZE * _FD_SIZE])
            descriptors.extend(found)
            for fd in found:
                os.set_inheritable(fd, False)
        if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(descriptors) > 1:
            raise BadIPC()
        if not data:
            raise EOFError()
        parts.append(data)
        remaining -= len(data)
    return b''.join(parts)


def receive(sock, *, allow_fd=False):
    descriptors = []
    timeout = sock.gettimeout()
    deadline = time.monotonic() + timeout if timeout is not None else None
    try:
        length, count = _HEADER.unpack(_read(sock, _HEADER.size, descriptors, deadline))
        if not 0 < length <= _MAX_HEADER or count > MAX_DATA:
            raise BadIPC()
        message = json.loads(_read(sock, length, descriptors, deadline))
        data = _read(sock, count, descriptors, deadline)
        if not isinstance(message, list) or not message or (descriptors and not allow_fd):
            raise BadIPC()
        return message, data, descriptors.pop() if descriptors else None
    except (ValueError, RecursionError) as exc:
        raise BadIPC() from exc
    finally:
        sock.settimeout(timeout)
        for fd in descriptors:
            os.close(fd)
