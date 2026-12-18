#!/usr/bin/env python3
"""Build the local ZETA-517 release graph; never publish it.

Run with the project's locked development environment (pip and packaging) and
uv on PATH. The shell template and engine are inputs owned by installer phase 1b.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, build_opener

from packaging.requirements import Requirement
from packaging.tags import Tag, compatible_tags, cpython_tags, mac_platforms, parse_tag
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

if __package__:
    from ._platform import PlatformError, check_native, is_native
else:
    from _platform import PlatformError, check_native, is_native

ROOT = Path(__file__).resolve().parents[2]
CHECKED_CONFIG = Path("release/config.toml")
TUPLES = ("macos-aarch64", "macos-x86_64", "linux-aarch64-gnu", "linux-x86_64-gnu")
HASH = r"[0-9a-f]{64}"
INDEX_CAP = 1 << 20
BOOTSTRAP_CAPS = {"uv": 256 << 20, "engine": 1 << 20, "pbs": 512 << 20}
ENGINE = "bootstrap/zeta_install.py"
MANIFEST = "tuple-manifest.json"
LICENSE_REPORT = "unresolved-licenses.json"


class BuildError(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    name: str
    floor: tuple[int, int]
    pbs_triple: str
    uv_triple: str
    pbs_sha256: str
    uv_sha256: str

    @property
    def system(self):
        return self.name.split("-")[0]

    @property
    def arch(self):
        return self.name.split("-")[1]

    @property
    def floor_name(self):
        return "macos" if self.system == "macos" else "glibc"

    def platforms(self):
        if self.system == "macos":
            return list(mac_platforms(self.floor, "arm64" if self.arch == "aarch64" else self.arch))
        result = []
        aliases = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}
        for minor in range(self.floor[1], (16 if self.arch == "aarch64" else 4), -1):
            result.append(f"manylinux_2_{minor}_{self.arch}")
            if minor in aliases:
                result.append(f"{aliases[minor]}_{self.arch}")
        return result

    def markers(self, python):
        mac = self.system == "macos"
        return {
            "implementation_name": "cpython", "implementation_version": python,
            "os_name": "posix", "platform_machine": "arm64" if mac and self.arch == "aarch64" else self.arch,
            "platform_python_implementation": "CPython", "platform_release": "", "platform_version": "",
            "platform_system": "Darwin" if mac else "Linux", "python_full_version": python,
            "python_version": ".".join(python.split(".")[:2]), "sys_platform": "darwin" if mac else "linux",
            "extra": "",
        }


@dataclass(frozen=True)
class Config:
    public_base_url: str
    python_version: str
    pbs_release: str
    uv_version: str
    targets: tuple[Target, ...]
    sdists: dict[str, str]
    loopback: bool

    def pbs_name(self, target):
        return (f"cpython-{self.python_version}+{self.pbs_release}-{target.pbs_triple}"
                "-install_only_stripped.tar.gz")


def _git(*args, env=None):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], env=env)


def _read_config(path, env, *, publication_check=False):
    checked = ROOT / CHECKED_CONFIG
    # Resolve identity against this repo's tracked path, never against a copy
    # containing the same bytes (nor against another worktree's config).
    production = path.resolve() == checked and not checked.is_symlink()
    if publication_check and not production:
        raise BuildError("--publication-check requires the checked-in release/config.toml")
    if _git("status", "--porcelain=v1", "--untracked-files=all", env=env):
        raise BuildError("release build requires a clean worktree and index")
    commit = _git("rev-parse", "HEAD", env=env).decode().strip()
    pinned = _git("show", f"{commit}:{CHECKED_CONFIG}", env=env)
    if checked.read_bytes() != pinned:
        raise BuildError("release/config.toml differs from HEAD")
    raw = tomllib.loads((pinned if production else path.read_bytes()).decode())
    if set(raw) != {"public_base_url", "python_version", "pbs_release", "uv_version", "build_from_sdist", "tuples"}:
        raise BuildError("unexpected release config fields")
    url = raw["public_base_url"]
    # Keep one literal URL, safe to append paths to and free of credentials.
    parsed = urlsplit(url)
    if (not re.fullmatch(r"(?:https|http)://[a-zA-Z0-9.:-]+(?:/[a-zA-Z0-9_~.\-/]+)?", url)
            or not parsed.hostname or url.endswith("/")
            or any(part in {".", "..", ""} for part in parsed.path.split("/")[1:])):
        raise BuildError("invalid public_base_url")
    if production and parsed.scheme != "https":
        raise BuildError("checked-in public_base_url must use https")
    if not production and (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or not parsed.port):
        raise BuildError("alternate config requires http://127.0.0.1:<port>")
    if not production:
        local_facts = copy.deepcopy(raw)
        local_facts.pop("public_base_url")
        production_facts = tomllib.loads(pinned.decode())
        production_facts.pop("public_base_url")
        for tables in (local_facts["tuples"], production_facts["tuples"]):
            for row in tables.values():
                row.pop("pbs_sha256", None)
                row.pop("uv_sha256", None)
        if local_facts != production_facts:
            raise BuildError("alternate config may change only the URL and bootstrap digests")
    python, date, uv = (raw[key] for key in ("python_version", "pbs_release", "uv_version"))
    if not (re.fullmatch(r"3\.14\.\d+", python) and re.fullmatch(r"\d{8}", date)
            and re.fullmatch(r"\d+\.\d+\.\d+", uv)):
        raise BuildError("invalid Python, PBS or uv version")
    if set(raw["tuples"]) != set(TUPLES):
        raise BuildError("expected exactly the four supported tuples")
    targets = []
    for name in TUPLES:
        row = raw["tuples"][name]
        system, arch, *_ = name.split("-")
        mac = system == "macos"
        floor_key = "macos" if mac else "glibc"
        if set(row) != {floor_key, "pbs_triple", "uv_triple", "pbs_sha256", "uv_sha256"}:
            raise BuildError(f"invalid tuple fields: {name}")
        triple = f"{arch}-" + ("apple-darwin" if mac else "unknown-linux-gnu")
        if (row["pbs_triple"] != triple or row["uv_triple"] != triple.replace("-gnu", "-musl")
                or row[floor_key] != ("11.0" if mac else "2.28")
                or not all(re.fullmatch(HASH, row[key]) for key in ("pbs_sha256", "uv_sha256"))):
            raise BuildError(f"invalid tuple artifacts/floor: {name}")
        targets.append(Target(name, tuple(map(int, row[floor_key].split("."))), triple,
                              row["uv_triple"], row["pbs_sha256"], row["uv_sha256"]))
    if set(raw["build_from_sdist"]) != {"pyvips"}:
        raise BuildError("only pyvips may build from sdist")
    return commit, Config(url, python, date, uv, tuple(targets), raw["build_from_sdist"], not production)


def _json(record):
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _descriptor(path, name):
    return {"path": name, "type": "file", "size": path.stat().st_size, "sha256": _digest(path)}


def _export_pins(text, target, python):
    """Evaluate uv's universal markers for the target, not pip's build host."""
    pins = {}
    for line in text.replace("\\\n", "").splitlines():
        if not line.strip():
            continue
        requirement, *hashes = re.split(r"\s+--hash=sha256:", line.strip())
        req = Requirement(requirement)
        specs = list(req.specifier)
        if (req.url or req.extras or len(specs) != 1 or specs[0].operator != "=="
                or not hashes or not all(re.fullmatch(HASH, digest) for digest in hashes)):
            raise BuildError(f"not a lock-hashed exact pin: {requirement}")
        version = str(Version(specs[0].version))
        name = canonicalize_name(req.name)
        if req.marker and not req.marker.evaluate(target.markers(python)):
            continue
        if name in pins:
            raise BuildError(f"multiple active pins for {name} on {target.name}")
        pins[name] = (version, set(hashes))
    return pins


def _safe_path(name):
    if (not name or "\\" in name or any(ord(c) < 32 for c in name)
            or any(part in {"", ".", ".."} for part in name.split("/"))):
        raise BuildError(f"unsafe member path: {name!r}")
    return name


def _native(data, target, name, *, static=False):
    try:
        return check_native(data, target.system, target.arch, target.floor, static=static)
    except PlatformError as exc:
        raise BuildError(f"{target.name}: {name}: {exc}") from exc


def _is_license(path):
    leaf = PurePosixPath(path).name.lower()
    return re.fullmatch(r"(?:licen[cs]e|copying|notice|copyright|unlicense)(?:[-_.].*)?", leaf) is not None


class Licenses:
    def __init__(self, payload):
        self.payload = payload
        self.missing = []

    def collect(self, component, texts, checked, *, missing=(), primary=True):
        for name, data in texts.items():
            path = self.payload / "LICENSES" / component / _safe_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not texts or missing or not primary:
            self.missing.append({"component": component, "checked": sorted(set(checked) | set(missing))})


def _wheel(path, target, licenses, *, pure=False, sources=None):
    name, version, _, tags = parse_wheel_filename(path.name)
    allowed = set(cpython_tags((3, 14), ["cp314"], target.platforms()))
    allowed.update(compatible_tags((3, 14), "cp314", target.platforms()))
    if not tags & allowed or (pure and tags != {Tag("py3", "none", "any")}):
        raise BuildError(f"{target.name}: incompatible wheel tags: {path.name}")
    # Compressed tags may advertise more than one floor/architecture. Check
    # every applicable target tag, not merely the one pip selected.
    for tag in tags:
        if target.system == "macos":
            match = re.fullmatch(r"macosx_(\d+)_(\d+)_(.+)", tag.platform)
            relevant = match and (match[3] in {"universal", "universal2", "intel", "fat64"}
                                  or tag.platform.endswith("_" + ("arm64" if target.arch == "aarch64" else target.arch)))
            if relevant and (int(match[1]), int(match[2])) > target.floor:
                raise BuildError(f"{target.name}: wheel tag exceeds macOS floor: {tag}")
        else:
            match = re.fullmatch(r"manylinux_(\d+)_(\d+)_(.+)", tag.platform)
            if match and match[3] == target.arch and (int(match[1]), int(match[2])) > target.floor:
                raise BuildError(f"{target.name}: wheel tag exceeds glibc floor: {tag}")
    with zipfile.ZipFile(path) as wheel:
        files = {}
        seen = set()
        for info in wheel.infolist():
            member = _safe_path(info.filename.removesuffix("/"))
            mode = (info.external_attr >> 16) & 0o170000
            if member in seen or mode not in (0, 0o040000 if info.is_dir() else 0o100000):
                raise BuildError(f"invalid wheel member: {path.name}:{member}")
            seen.add(member)
            if not info.is_dir():
                files[member] = info
        metadata = [name for name in files if re.fullmatch(r"[^/]+\.dist-info/METADATA", name)]
        if len(metadata) != 1:
            raise BuildError(f"expected one dist-info/METADATA in {path.name}")
        metadata_path, = metadata
        dist = metadata_path.rsplit("/", 1)[0]
        parser = BytesParser(policy=policy.default)
        meta = parser.parsebytes(wheel.read(metadata_path))
        wheel_meta = parser.parsebytes(wheel.read(f"{dist}/WHEEL"))
        if (canonicalize_name(meta["Name"]) != name or Version(meta["Version"]) != version
                or set().union(*(parse_tag(tag) for tag in wheel_meta.get_all("Tag", []))) != tags
                or (pure and wheel_meta["Root-Is-Purelib"] != "true")):
            raise BuildError(f"inconsistent wheel metadata: {path.name}")
        declared = {_safe_path(str(field)) for field in meta.get_all("License-File", [])}
        locations = {f"{dist}/{prefix}{field}" for field in declared for prefix in ("licenses/", "")}
        texts = dict(sources or {})
        for member, info in files.items():
            with wheel.open(info) as stream:
                head = stream.read(4)
                if is_native(head):
                    if all(tag.platform == "any" for tag in tags):
                        raise BuildError(f"native file in pure wheel: {path.name}:{member}")
                    _native(head + stream.read(), target, f"{path.name}:{member}")
                elif member in locations or member.startswith(f"{dist}/licenses/") or _is_license(member):
                    data = head + stream.read()
                    if data.strip():
                        texts[f"wheel/{member}"] = data
        missing = {f"{path.name}:{dist}/{{licenses/,}}{field}" for field in declared
                   if not any(f"wheel/{dist}/{prefix}{field}" in texts for prefix in ("licenses/", ""))}
        # A vendored NOTICE inside zeta's package is not a license for zeta.
        primary = name != "zeta" or any(
            key.startswith(("source/", f"wheel/{dist}/")) and not PurePosixPath(key).name.lower().startswith("notice")
            for key in texts
        )
        licenses.collect(f"{name}-{version}", texts,
                         [f"{path.name}:{dist}/METADATA (License-File, License-Expression, License, Classifier)",
                          f"{path.name}: bundled license/notice files"] + (["source root"] if sources is not None else []),
                         missing=missing, primary=primary)
    return name, str(version)


def _download(url, path, expected, *, cap=None):
    # Do not read proxy settings or credentials from the operator's env.
    with build_opener(ProxyHandler({})).open(url, timeout=60) as response, path.open("xb") as stream:
        digest = hashlib.sha256()
        size = 0
        while chunk := response.read(1 << 20):
            size += len(chunk)
            if cap is not None and size > cap:
                raise BuildError(f"upstream asset exceeds size cap: {path.name}")
            digest.update(chunk)
            stream.write(chunk)
    if digest.hexdigest() != expected:
        raise BuildError(f"upstream sha256 mismatch: {path.name}")


def _bundle(path, component, *, target=None, executable=None, interpreter=None):
    """Inspect a verified upstream tar without extracting paths from it."""
    texts = {}
    program = None
    seen = set()
    found_interpreter = False
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = _safe_path(member.name.removeprefix("./"))
            if name in seen:
                raise BuildError(f"duplicate {component} member: {name}")
            seen.add(name)
            if not member.isfile():
                # The upstream PBS bundle uses symlinks internally. It remains
                # opaque in our outer tar; no upstream link is extracted here.
                continue
            with archive.extractfile(member) as stream:
                if name == executable:
                    program = stream.read()
                    if not _native(program, target, name, static=target.system == "linux"):
                        raise BuildError(f"uv is not a native executable: {name}")
                elif target and executable is None:
                    header = stream.read(4)
                    if header.startswith(b"MZ") and re.fullmatch(
                        r"python/lib/python3\.14/site-packages/pip/_vendor/distlib/[tw](?:32|64|64-arm)\.exe", name,
                    ):
                        continue  # pip data: Windows entry-point launchers, never loaded here
                    if is_native(header):
                        _native(header + stream.read(), target, name)
                        found_interpreter |= name == interpreter
                    elif _is_license(name):
                        data = header + stream.read()
                        if data.strip():
                            texts[name] = data
                elif _is_license(name):
                    data = stream.read()
                    if data.strip():
                        texts[name] = data
    if executable and program is None:
        raise BuildError(f"missing uv member: {executable}")
    if interpreter and not found_interpreter:
        raise BuildError(f"missing native PBS member: {interpreter}")
    return texts, program


def _run(env, source, *args):
    return subprocess.run(args, cwd=source, env=env, check=True, stdout=subprocess.PIPE).stdout.decode()


def _sdist_wheels(config, source, work, env):
    rows = tomllib.loads((source / "uv.lock").read_text())["package"]
    built = {}
    for name, version in config.sdists.items():
        candidates = [row for row in rows if row["name"] == name and row["version"] == version and "sdist" in row]
        if len(candidates) != 1:
            raise BuildError(f"expected one lock sdist for {name}=={version}")
        asset = candidates[0]["sdist"]
        digest = asset["hash"].removeprefix("sha256:")
        if not re.fullmatch(HASH, digest) or not asset["hash"].startswith("sha256:"):
            raise BuildError(f"missing lock sha256 for {name}=={version}")
        url = asset["url"]
        if urlsplit(url).scheme != "https":
            raise BuildError(f"expected https sdist URL: {name}")
        path = work / _safe_path(PurePosixPath(urlsplit(url).path).name)
        _download(url, path, digest)
        texts, _ = _bundle(path, name)
        dest = work / f"build-{name}"
        # Build pyvips in ABI mode even if the builder has native libvips headers.
        # The checked wheel must still be pure; no runtime dependency is built here.
        pkg_config = work / "empty-pkg-config"
        pkg_config.mkdir()
        _run(dict(env, PKG_CONFIG_LIBDIR=str(pkg_config)), source, "uv", "--no-config", "build", "--wheel",
             "--python", sys.executable, "--no-create-gitignore", "--out-dir", str(dest), str(path))
        wheels = list(dest.iterdir())
        if len(wheels) != 1 or wheels[0].name != f"{name}-{version}-py3-none-any.whl":
            raise BuildError(f"sdist did not produce exactly one pure wheel: {name}")
        built[name] = (wheels[0], digest, {f"sdist/{path}": data for path, data in texts.items()})
    return built


def _ustar_wheel_name(filename, target):
    """Keep the pinned wheel bytes, narrowing an overlong compressed tag if necessary."""
    if len(filename.encode()) <= 100:
        return filename
    _, _, _, tags = parse_wheel_filename(filename)
    prefix, *_ = filename[:-4].rsplit("-", 3)
    allowed = set(cpython_tags((3, 14), ["cp314"], target.platforms()))
    allowed.update(compatible_tags((3, 14), "cp314", target.platforms()))
    # This tag was already required to be in the wheel's verified WHEEL metadata.
    for tag in sorted(tags & allowed, key=lambda tag: (len(str(tag)), str(tag))):
        name = f"{prefix}-{tag}.whl"
        if len(name.encode()) <= 100:
            return name
    raise BuildError(f"no USTAR-compatible wheel basename: {filename}")


def _locked_wheels(config, target, source, payload, zeta, sdists, licenses, env):
    text = _run(env, source, "uv", "--no-config", "export", "--frozen", "--no-dev", "--no-emit-project",
                "--no-header", "--no-annotate", "--python", config.python_version)
    pins = _export_pins(text, target, config.python_version)
    wheels = payload / "wheels"
    wheels.mkdir()
    for name, (wheel, digest, _) in sdists.items():
        _, version, _, _ = parse_wheel_filename(wheel.name)
        if name not in pins or pins[name][0] != str(version) or digest not in pins[name][1]:
            raise BuildError(f"sdist is not in {target.name}'s exported lock: {name}")
    binary_pins = {name: pin for name, pin in pins.items() if name not in sdists}
    requirements = payload.parent / "binary-requirements.txt"
    requirements.write_text("".join(
        f"{name}=={version}" + "".join(f" --hash=sha256:{digest}" for digest in sorted(hashes)) + "\n"
        for name, (version, hashes) in sorted(binary_pins.items())
    ))
    if binary_pins:
        _run(env, source, sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "download",
             "--only-binary=:all:", "--python-version", "3.14", "--implementation", "cp", "--abi", "cp314",
             "--no-deps", "--require-hashes", "--dest", str(wheels), "-r", str(requirements),
             *(part for platform in target.platforms() for part in ("--platform", platform)))
    found = {}
    for path in sorted(wheels.iterdir()):
        name, version = _wheel(path, target, licenses)
        if name in found or name not in binary_pins or (version != binary_pins[name][0]
                                                       or _digest(path) not in binary_pins[name][1]):
            raise BuildError(f"unexpected, duplicate or unpinned wheel: {path.name}")
        found[name] = version
        shortened = wheels / _ustar_wheel_name(path.name, target)
        if shortened != path:
            if shortened.exists():
                raise BuildError(f"wheel basename collision: {shortened.name}")
            path.rename(shortened)
    if missing := binary_pins.keys() - found.keys():
        raise BuildError(f"missing wheels for {target.name}: {', '.join(sorted(missing))}")
    source_licenses = {f"source/{path.name}": path.read_bytes() for path in source.iterdir()
                       if path.is_file() and _is_license(path.name) and path.stat().st_size}
    for wheel, texts in [(zeta, source_licenses), *((p, t) for p, _, t in sdists.values())]:
        name, version = _wheel(wheel, target, licenses, pure=True, sources=texts)
        if name in found:
            raise BuildError(f"duplicate wheel for {name}")
        found[name] = version
        shutil.copyfile(wheel, wheels / wheel.name)
    (payload / "constraints.txt").write_text("".join(f"{n}=={v}\n" for n, v in sorted(found.items())))


def _bootstraps(config, target, source, payload, licenses):
    pbs = config.pbs_name(target)
    uv = f"uv-{target.uv_triple}"
    uv_url = f"https://github.com/astral-sh/uv/releases/download/{config.uv_version}/{uv}.tar.gz"
    pbs_url = ("https://github.com/astral-sh/python-build-standalone/releases/download/"
               f"{config.pbs_release}/{quote(pbs, safe='')}")
    if config.loopback:
        uv_url = f"{config.public_base_url}/{uv}.tar.gz"
        pbs_url = f"{config.public_base_url}/{quote(pbs, safe='')}"
    names = {"uv": "bootstrap/uv", "engine": ENGINE, "pbs": f"bootstrap/{config.pbs_release}/{pbs}"}
    paths = {key: payload / name for key, name in names.items()}
    paths["pbs"].parent.mkdir(parents=True)
    uv_archive = payload.parent / f"{uv}.tar.gz"
    _download(uv_url, uv_archive, target.uv_sha256, cap=BOOTSTRAP_CAPS["uv"])
    _download(pbs_url, paths["pbs"], target.pbs_sha256, cap=BOOTSTRAP_CAPS["pbs"])
    texts, program = _bundle(uv_archive, "uv", target=target, executable=f"{uv}/uv")
    paths["uv"].write_bytes(program)
    paths["uv"].chmod(0o755)
    licenses.collect(f"uv-{config.uv_version}", texts, [f"{uv_archive.name}: bundled license/notice files"])
    texts, _ = _bundle(paths["pbs"], "PBS/CPython", target=target, interpreter="python/bin/python3.14")
    cpython_license = "python/lib/python3.14/LICENSE.txt"
    licenses.collect(f"cpython-{config.python_version}", texts, [f"{pbs}:{cpython_license}"],
                     primary=cpython_license in texts)
    # CPython and pip texts don't by themselves resolve the PBS distribution.
    pbs_notices = {name: data for name, data in texts.items()
                   if name.startswith("python/licenses/") or name.count("/") <= 1}
    licenses.collect(f"pbs-{config.pbs_release}", pbs_notices,
                     [f"{pbs}: python/licenses/ and distribution-root notices"])
    shutil.copyfile(source / "install/zeta_install.py", paths["engine"])
    descriptors = {key: _descriptor(paths[key], name) for key, name in names.items()}
    for key, entry in descriptors.items():
        if not 0 < entry["size"] <= BOOTSTRAP_CAPS[key]:
            raise BuildError(f"invalid {key} bootstrap size")
    return descriptors


def _archive(out, payload, release_id, commit, target, bootstraps):
    files = {}
    dirs = set()
    for path in sorted(payload.rglob("*")):
        name = _safe_path(path.relative_to(payload).as_posix())
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise BuildError(f"non-file payload member: {name}")
        if path.is_file():
            files[name] = _descriptor(path, name)
            dirs.update(str(parent) for parent in PurePosixPath(name).parents if str(parent) != ".")
    for descriptor in bootstraps.values():
        if files[descriptor["path"]] != descriptor:
            raise BuildError("bootstrap member changed during build")
    manifest = {
        "release_id": release_id, "commit": commit, "tuple": target.name,
        "floors": {target.floor_name: ".".join(map(str, target.floor))},
        "members": [*files.values(), *({"path": name, "type": "dir"} for name in sorted(dirs))],
    }
    manifest_bytes = _json(manifest)
    (payload / MANIFEST).write_bytes(manifest_bytes)
    archive_path = out / f"zeta-{release_id}-{target.name}.tar.gz"
    with tarfile.open(archive_path, "x:gz", format=tarfile.USTAR_FORMAT) as archive:
        for name in [*sorted(dirs), MANIFEST, *files]:
            try:
                archive.add(payload / name, arcname=name, recursive=False)
            except ValueError as exc:
                raise BuildError(f"{target.name}: cannot encode USTAR member {name}: {exc}") from exc
    return {
        "tuple": target.name, "manifest_path": MANIFEST,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "archive_path": archive_path.name, "archive_sha256": _digest(archive_path),
        "archive_size": archive_path.stat().st_size, "bootstrap_members": bootstraps,
    }


def _installer(template, index, encoded):
    """The phase 1b template consumes this generated shell trust root.

    From the selected $tuple, select_release fills archive_{path,size,sha256},
    and {uv,engine,pbs}_{path,type,size,sha256}. write_release_index writes
    to stdout; the template owns exclusive materialization and verification.
    """
    marker = "@RELEASE_TRUST_ROOT@"
    if template.splitlines().count(marker) != 1 or template.count(marker) != 1 or not template.startswith("#!/bin/sh\n"):
        raise BuildError("install.sh.in needs one standalone release trust root marker")
    if not 0 < len(encoded) <= INDEX_CAP:
        raise BuildError("global index exceeds 1 MiB")
    delimiter = "ZETA_RELEASE_INDEX"
    while delimiter.encode() in encoded:
        delimiter += "_"
    assignments = {
        "public_base_url": index["public_base_url"], "release_id": index["release_id"],
        "index_sha256": hashlib.sha256(encoded).hexdigest(),
        "python_version": index["python_version"], "pbs_release": index["pbs_release"],
    }
    lines = [*(f"{key}={shlex.quote(value)}" for key, value in assignments.items()),
             "write_release_index() {",
             f"    while IFS= read -r release_line; do printf '%s\\n' \"$release_line\" || return; done <<'{delimiter}'",
             encoded.decode().removesuffix("\n"),
             delimiter, "}", "select_release() {", '    case "$tuple" in']
    for row in index["tuples"]:
        lines.append(f"        {row['tuple']})")
        fields = {key: row[key] for key in ("archive_path", "archive_size", "archive_sha256")}
        for key, entry in row["bootstrap_members"].items():
            fields.update({f"{key}_{field}": val for field, val in entry.items()})
        lines.extend(f"            {key}={shlex.quote(str(value))}" for key, value in fields.items())
        lines.append("            ;;")
    lines.extend(["        *) return 3 ;;", "    esac", "}"])
    return template.replace(marker, "\n".join(lines))


def _build_env(work):
    env = {"PATH": os.environ["PATH"], "HOME": str(work / "home"), "LANG": "C",
           "XDG_CACHE_HOME": str(work / "cache"), "TMPDIR": str(work / "tmp"),
           "PIP_CONFIG_FILE": os.devnull, "UV_NO_PYTHON_DOWNLOADS": "1", "GIT_CONFIG_NOSYSTEM": "1"}
    for key in ("HOME", "XDG_CACHE_HOME", "TMPDIR"):
        Path(env[key]).mkdir()
    return env


def build_release(*, out: Path, config_path: Path = Path("release/config.toml"), publication_check: bool = False):
    """Build all four tuples into an absent or empty local output directory.

    The default config is relative to the repository, not the caller's cwd.
    An explicit alternate config is for a loopback fixture, never publication.
    Only publication-policy failure leaves a complete artifact set behind.
    """
    out = out.resolve()
    if out == ROOT or ROOT in out.parents:
        raise BuildError("release output must be outside the source worktree")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise BuildError("release output must be absent or empty")
    if config_path == CHECKED_CONFIG:
        config_path = ROOT / CHECKED_CONFIG
    with tempfile.TemporaryDirectory(prefix="zeta-release-") as scratch:
        work = Path(scratch)
        env = _build_env(work)
        commit, config = _read_config(config_path, env, publication_check=publication_check)
        source = work / "source"
        snapshot = work / "source.tar"
        with snapshot.open("wb") as output:
            subprocess.run(["git", "-C", str(ROOT), "archive", commit], env=env, stdout=output, check=True)
        source.mkdir()
        with tarfile.open(snapshot) as archive:
            archive.extractall(source, filter="data")
        template_path = source / "install/install.sh.in"
        if not template_path.is_file() or not (source / "install/zeta_install.py").is_file():
            raise BuildError("installer inputs install/install.sh.in and install/zeta_install.py are required (phase 1b)")
        template = template_path.read_text()
        version = tomllib.loads((source / "pyproject.toml").read_text())["project"]["version"]
        release_id = f"{Version(version)}-g{commit[:12]}"
        zeta_dist = work / "dist"
        _run(env, source, "uv", "--no-config", "build", "--wheel", "--python", sys.executable,
             "--no-create-gitignore", "--out-dir", str(zeta_dist))
        zeta = zeta_dist / f"zeta-{version}-py3-none-any.whl"
        if set(zeta_dist.iterdir()) != {zeta}:
            raise BuildError("expected one pure zeta wheel matching the project version")
        sdists = _sdist_wheels(config, source, work, env)
        index = {"release_id": release_id, "public_base_url": config.public_base_url,
                 "python_version": config.python_version, "pbs_release": config.pbs_release, "tuples": []}
        unresolved = []
        artifacts = work / "artifacts"
        artifacts.mkdir()
        for target in config.targets:
            payload = work / target.name / "payload"
            payload.mkdir(parents=True)
            licenses = Licenses(payload)
            _locked_wheels(config, target, source, payload, zeta, sdists, licenses, env)
            members = _bootstraps(config, target, source, payload, licenses)
            report = sorted(licenses.missing, key=lambda entry: entry["component"])
            unresolved.extend(report)
            (payload / LICENSE_REPORT).write_bytes(_json(report))
            index["tuples"].append(_archive(artifacts, payload, release_id, commit, target, members))
            shutil.rmtree(payload.parent)
        encoded = _json(index)
        (artifacts / "release-index.json").write_bytes(encoded)
        installer = artifacts / "install.sh"
        installer.write_text(_installer(template, index, encoded), encoding="utf-8", newline="\n")
        installer.chmod(0o755)
        out.mkdir(parents=True, exist_ok=True)
        for path in sorted(artifacts.iterdir()):
            shutil.move(path, out / path.name)
        if publication_check and unresolved:
            components = ", ".join(sorted({entry["component"] for entry in unresolved}))
            raise BuildError(f"publication blocked by unresolved licenses: {components}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, default=CHECKED_CONFIG)
    parser.add_argument("--publication-check", action="store_true")
    args = parser.parse_args()
    try:
        build_release(**vars(args))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"release build: {exc}\n")


if __name__ == "__main__":
    main()
