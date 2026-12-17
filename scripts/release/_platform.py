"""Read load requirements from 64-bit little-endian ELF and Mach-O binaries.

These are target-file checks, not probes of the build host. In particular ELF
version definitions are not requirements, and ELF section headers are optional.
"""
from __future__ import annotations

import struct
from collections.abc import Iterator


class PlatformError(ValueError):
    pass


def _get(fmt: str, data: bytes, offset: int) -> tuple:
    if offset < 0 or offset + struct.calcsize(fmt) > len(data):
        raise PlatformError("truncated native binary")
    return struct.unpack_from(fmt, data, offset)


def _elf(data: bytes, arch: str, *, static: bool) -> Iterator[tuple[int, ...]]:
    if data[4:7] != b"\x02\x01\x01" or _get("<H", data, 18)[0] != {
        "aarch64": 183, "x86_64": 62,
    }[arch]:
        raise PlatformError("wrong ELF class, byte order or architecture")
    phoff, = _get("<Q", data, 32)
    entsize, count = _get("<HH", data, 54)
    if count == 0xFFFF or (count and entsize != 56):
        raise PlatformError("unsupported ELF program header table")
    loads = []
    dynamic = {}
    for i in range(count):
        kind, _, off, addr, _, size, _, _ = _get("<II6Q", data, phoff + i * entsize)
        if off + size > len(data):
            raise PlatformError("truncated ELF segment")
        if kind == 1:  # PT_LOAD
            loads.append((off, addr, size))
        elif kind == 2:  # PT_DYNAMIC
            for pos in range(off, off + size, 16):
                tag, val = _get("<qQ", data, pos)
                if tag == 0:
                    break
                dynamic[tag] = val
            else:
                raise PlatformError("unterminated ELF dynamic table")
        elif kind == 3:  # PT_INTERP
            if static:
                raise PlatformError("Linux uv must be static")
            if not data[off:off + size].rstrip(b"\0").endswith(
                {"aarch64": b"/ld-linux-aarch64.so.1", "x86_64": b"/ld-linux-x86-64.so.2"}[arch]
            ):
                raise PlatformError("expected a glibc interpreter")
    if static and 1 in dynamic:  # DT_NEEDED
        raise PlatformError("Linux uv must be static")

    def file_offset(address: int, size: int) -> int:
        for off, addr, length in loads:
            if addr <= address and address + size <= addr + length:
                return off + address - addr
        raise PlatformError("ELF dynamic reference outside load segments")

    # DT_VERNEED points to Elf64_Verneed and Elf64_Vernaux linked records.
    need, count = dynamic.get(0x6FFFFFFE), dynamic.get(0x6FFFFFFF, 0)
    if bool(need) != bool(count):
        raise PlatformError("incomplete ELF version needs")
    if not count:
        return
    if 5 not in dynamic or 10 not in dynamic:  # DT_STRTAB and DT_STRSZ
        raise PlatformError("missing ELF string table")
    strings = dynamic[10]
    start = file_offset(dynamic[5], strings)
    for i in range(count):
        version, aux_count, _, aux, next_need = _get("<HHIII", data, file_offset(need, 16))
        if version != 1 or not aux_count or aux < 16:
            raise PlatformError("invalid ELF version need")
        aux += need
        for j in range(aux_count):
            _, _, _, name, next_aux = _get("<IHHII", data, file_offset(aux, 16))
            end = data.find(b"\0", start + name, start + strings)
            if end == -1:
                raise PlatformError("invalid ELF version name")
            label = data[start + name:end]
            if label.startswith(b"GLIBC_"):
                parts = label.removeprefix(b"GLIBC_").split(b".")
                if len(parts) < 2 or not all(part.isdigit() for part in parts):
                    raise PlatformError(f"unrecognized glibc requirement {label!r}")
                yield tuple(map(int, parts))
            if (j + 1 < aux_count and next_aux < 16) or (j + 1 == aux_count and next_aux):
                raise PlatformError("invalid ELF auxiliary version chain")
            aux += next_aux
        if (i + 1 < count and next_need < 16) or (i + 1 == count and next_need):
            raise PlatformError("invalid ELF version chain")
        need += next_need


_MACH64 = b"\xcf\xfa\xed\xfe"
_FAT = {b"\xca\xfe\xba\xbe": (">", False), b"\xca\xfe\xba\xbf": (">", True),
        b"\xbe\xba\xfe\xca": ("<", False), b"\xbf\xba\xfe\xca": ("<", True)}
_MACH = {_MACH64, b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce", *_FAT}
_CPU = {"aarch64": 0x0100000C, "x86_64": 0x01000007}


def _mach(data: bytes, arch: str) -> Iterator[tuple[int, ...]]:
    if data[:4] in _FAT:
        endian, wide = _FAT[data[:4]]
        count, = _get(endian + "I", data, 4)
        found = set()
        for i in range(count):
            cpu, _, off, size, *_ = _get(
                endian + ("IIQQII" if wide else "IIIII"), data, 8 + i * (32 if wide else 20),
            )
            by_cpu = {value: name for name, value in _CPU.items()}
            if cpu not in by_cpu or off + size > len(data) or data[off:off + 4] != _MACH64:
                raise PlatformError("invalid universal Mach-O slice")
            found.add(cpu)
            # Check every bundled slice, not only the intended one.
            yield from _mach(data[off:off + size], by_cpu[cpu])
        if _CPU[arch] not in found:
            raise PlatformError("missing target Mach-O slice")
        return
    cpu, _, _, count, size = _get("<5I", data, 4)
    if data[:4] != _MACH64 or cpu != _CPU[arch] or 32 + size > len(data):
        raise PlatformError("wrong Mach-O format, architecture or header size")
    end = 32 + size
    pos = 32
    versions = []
    for _ in range(count):
        cmd, length = _get("<II", data, pos)
        if length < 8 or length % 4 or pos + length > end:
            raise PlatformError("invalid Mach-O load command")
        if cmd == 0x32:  # LC_BUILD_VERSION
            if length < 24:
                raise PlatformError("invalid LC_BUILD_VERSION")
            platform, minos = _get("<II", data, pos + 8)
            if platform != 1:
                raise PlatformError("not a macOS Mach-O binary")
            versions.append(minos)
        elif cmd == 0x24:  # LC_VERSION_MIN_MACOSX (older wheel toolchains)
            if length < 16:
                raise PlatformError("invalid LC_VERSION_MIN_MACOSX")
            versions.append(_get("<I", data, pos + 8)[0])
        pos += length
    if pos != end or not versions:
        raise PlatformError("missing or invalid Mach-O deployment target")
    for version in versions:
        yield version >> 16, (version >> 8) & 255, version & 255


def is_native(header: bytes) -> bool:
    return header[:4] in _MACH or header.startswith((b"\x7fELF", b"MZ"))


def check_native(
    data: bytes, platform: str, arch: str, floor: tuple[int, int], *, static: bool = False,
) -> bool:
    """Return whether the file is native; reject a wrong target or excess floor."""
    if data.startswith(b"\x7fELF") and platform == "linux":
        versions = _elf(data, arch, static=static)
    elif data[:4] in _MACH and platform == "macos":
        versions = _mach(data, arch)
    elif data.startswith((b"\x7fELF", b"MZ")) or data[:4] in _MACH:
        raise PlatformError("native binary for another platform")
    else:
        return False
    for version in versions:
        if version > (*floor, 0):
            actual = ".".join(map(str, version))
            ceiling = ".".join(map(str, floor))
            raise PlatformError(f"{platform} floor {actual} exceeds {ceiling}")
    return True
