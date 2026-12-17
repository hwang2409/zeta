from __future__ import annotations

import functools
import hashlib
import io
import json
import re
import shutil
import struct
import subprocess
import tarfile
import threading
import tomllib
import zipfile
from contextlib import contextmanager
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from scripts.release import build_release as release
from scripts.release._platform import PlatformError, check_native
from tests.support.http_servers import LoopbackHTTPServer
from tests.support.owned import hang_guard

ENGINE = b"# test-only engine; installer runtime belongs to phase 1b\n"
TEMPLATE = '''#!/bin/sh
set -eu
@RELEASE_TRUST_ROOT@
tuple=$1
select_release
printf '%s\\n' "$index_sha256" "$archive_path" "$archive_size" "$archive_sha256" \\
    "$uv_path" "$engine_path" "$pbs_path" >&2
write_release_index
'''


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def mach(arch, minimum=(11, 0), *, legacy=False):
    cpu = {"aarch64": 0x0100000C, "x86_64": 0x01000007}[arch]
    minos = minimum[0] << 16 | minimum[1] << 8
    command = (struct.pack("<4I", 0x24, 16, minos, 0) if legacy
               else struct.pack("<6I", 0x32, 24, 1, minos, 0, 0))
    return struct.pack("<8I", 0xFEEDFACF, cpu, 0, 2, 1, len(command), 0, 0) + command


def elf(arch, version=None, *, needed=False):
    # Emit a stripped ELF using program headers only. The string for a newer
    # GLIBC is deliberately present even when no symbol needs that version.
    base = 0x10000
    data = bytearray(512)
    data[:16] = b"\x7fELF\x02\x01\x01".ljust(16, b"\0")
    struct.pack_into("<HHI3QI6H", data, 16, 3, {"aarch64": 183, "x86_64": 62}[arch], 1,
                     0, 64, 0, 0, 64, 56, 2, 0, 0, 0)
    struct.pack_into("<II6Q", data, 64, 1, 0, 0, base, 0, 512, 512, 1)
    dyn = []
    if version:
        strings = b"\0GLIBC_" + version.encode() + b"\0GLIBC_9.99\0"
        data[416:416 + len(strings)] = strings
        dyn += [(5, base + 416), (10, len(strings)), (0x6FFFFFFE, base + 352), (0x6FFFFFFF, 1)]
        struct.pack_into("<HHIII", data, 352, 1, 1, 0, 16, 0)
        struct.pack_into("<IHHII", data, 368, 0, 0, 0, 1, 0)
    if needed:
        dyn.append((1, 0))
    dyn.append((0, 0))
    struct.pack_into("<II6Q", data, 120, 2, 0, 192, base + 192, 0, 16 * len(dyn), 16 * len(dyn), 1)
    for i, item in enumerate(dyn):
        struct.pack_into("<qQ", data, 192 + 16 * i, *item)
    return data


def write_tar(path, files):
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def wheel(directory, name, version, *, tag="py3-none-any", license_text=True, native=None):
    directory.mkdir(parents=True, exist_ok=True)
    dist = f"{name}-{version}"
    path = directory / f"{dist}-{tag}.whl"
    with zipfile.ZipFile(path, "w") as output:
        metadata = f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n"
        if license_text:
            metadata += "License-File: LICENSE\n"
            output.writestr(f"{dist}.dist-info/licenses/LICENSE", b"fixture license\n")
        if name == "zeta":
            output.writestr("zeta/vendor/NOTICE.txt", b"third party notice, not zeta's license\n")
        output.writestr(f"{dist}.dist-info/METADATA", metadata)
        output.writestr(f"{dist}.dist-info/WHEEL", f"Tag: {tag}\nRoot-Is-Purelib: true\n")
        if native:
            output.writestr(f"{name}/extension.so", native)
    return path


class _QuietHTTP(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextmanager
def generated_inputs(tmp_path, monkeypatch, *, template=TEMPLATE, engine=ENGINE, uv_program=None):
    """A synthetic source repo, real archive bytes/digests, and loopback assets."""
    root = (tmp_path / "fixture-repo").resolve()
    (root / "release").mkdir(parents=True)
    (root / "install").mkdir()
    (root / "install/install.sh.in").write_text(template)
    (root / "install/zeta_install.py").write_bytes(engine)
    (root / "pyproject.toml").write_text('[project]\nname="zeta"\nversion="0.1.0"\n')
    config_text = (release.ROOT / release.CHECKED_CONFIG).read_text()
    original = tomllib.loads(config_text)
    assets = tmp_path / "assets"
    assets.mkdir()
    for name, row in original["tuples"].items():
        system, arch, *_ = name.split("-")
        uv_name = f"uv-{row['uv_triple']}"
        uv = assets / f"{uv_name}.tar.gz"
        native = mach(arch) if system == "macos" else elf(arch)
        write_tar(uv, {f"{uv_name}/uv": native})
        pbs = assets / (f"cpython-{original['python_version']}+{original['pbs_release']}-"
                        f"{row['pbs_triple']}-install_only_stripped.tar.gz")
        write_tar(pbs, {"python/bin/python3.14": native, "python/lib/python3.14/LICENSE.txt": b"CPython test license"})
        config_text = config_text.replace(row["uv_sha256"], digest(uv.read_bytes()))
        config_text = config_text.replace(row["pbs_sha256"], digest(pbs.read_bytes()))
    sdist = assets / "pyvips-3.2.0.tar.gz"
    write_tar(sdist, {"pyvips-3.2.0/LICENSE": b"pyvips test license"})
    sdist_hash = digest(sdist.read_bytes())
    (root / "uv.lock").write_text(f'''[[package]]
name = "pyvips"
version = "3.2.0"
sdist = {{url = "https://unreachable.invalid/{sdist.name}", hash = "sha256:{sdist_hash}"}}
''')
    checked = root / release.CHECKED_CONFIG
    checked.write_text(config_text)
    for args in [("init", "-q"), ("add", "."), ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                                              "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")]:
        subprocess.run(["git", "-C", str(root), *args], check=True)
    monkeypatch.setattr(release, "ROOT", root)
    pins = tmp_path / "pins"
    all_wheels = [wheel(pins, "anyio", "1"), wheel(pins, "setproctitle", "2"), wheel(pins, "cffi", "3")]
    markers = ["", ' ; sys_platform == "linux"', ' ; platform_machine == "aarch64"']
    exported = "".join(f"{path.name.split('-')[0]}=={path.name.split('-')[1]}{marker} \\\n"
                       f"    --hash=sha256:{digest(path.read_bytes())}\n"
                       for path, marker in zip(all_wheels, markers, strict=True))
    exported += f"pyvips==3.2.0 --hash=sha256:{sdist_hash}\n"
    faults = set()

    def run(env, source, *args):
        assert Path(env["HOME"]).is_dir() and env["HOME"] != str(Path.home())
        assert Path(env["XDG_CACHE_HOME"]).is_dir()
        assert source != root and not (source / ".git").exists()  # immutable commit export
        if "export" in args:
            assert {"--frozen", "--no-dev", "--no-emit-project"} <= set(args)
            return exported
        if "build" in args:
            dest = Path(args[args.index("--out-dir") + 1])
            if args[-1].endswith(".tar.gz"):
                assert Path(args[-1]).read_bytes() == sdist.read_bytes()
                wheel(dest, "pyvips", "3.2.0", tag="py314-none-any" if "nonpure-sdist" in faults else "py3-none-any")
            else:
                wheel(dest, "zeta", "0.1.0", license_text=False)
        else:
            assert {"download", "--only-binary=:all:", "--platform", "--no-deps", "--require-hashes"} <= set(args)
            assert args[args.index("--abi") + 1] == "cp314"
            assert args[args.index("--python-version") + 1] == "3.14"
            dest = Path(args[args.index("--dest") + 1])
            requirements = Path(args[args.index("-r") + 1]).read_text()
            for path in all_wheels:
                name = path.name.split("-")[0]
                if f"{name}==" in requirements and not (name == "anyio" and "missing" in faults):
                    shutil.copyfile(path, dest / path.name)
            if "extra" in faults:
                wheel(dest, "extra", "1")
            if "sha" in faults:
                with (dest / all_wheels[0].name).open("ab") as output:
                    output.write(b"wrong bytes")
            if "sdist" in faults:
                shutil.copyfile(sdist, dest / sdist.name)
        return ""

    with LoopbackHTTPServer(("127.0.0.1", 0), functools.partial(_QuietHTTP, directory=assets)) as server:
        host, port = server.server_address
        local_base = f"http://{host}:{port}"
        local = tmp_path / "local.toml"
        local.write_text(config_text.replace(original["public_base_url"], local_base))
        download = release._download

        def upstream(url, path, expected, *, cap=None):
            req = urlsplit(url)
            if req.scheme == "https":
                # Qualify production config identity without fetching synthetic
                # assets from the real pinned upstream endpoints.
                assert req.hostname in {"unreachable.invalid", "github.com"}
                url = local_base + "/" + req.path.rsplit("/", 1)[-1]
            assert unquote(url).startswith(local_base + "/")
            return download(url, path, expected, cap=cap)

        # test-contract: seam keep the real hash verifier but serve upstream fixture bytes locally.
        monkeypatch.setattr(release, "_download", upstream)
        # test-contract: seam external uv/pip adapter; no public index or host build toolchain in this test.
        monkeypatch.setattr(release, "_run", run)
        if uv_program is not None:
            # test-contract: stand-in executable only after the fixture native inputs pass validation.
            # test-contract: seam preserve native validation before choosing the runnable adapter.
            validate_bundle = release._bundle

            def bundle(path, component, **kwargs):
                texts, program = validate_bundle(path, component, **kwargs)
                return texts, uv_program if component == "uv" else program

            monkeypatch.setattr(release, "_bundle", bundle)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield root, local, assets, faults
        finally:
            server.shutdown()
            thread.join(timeout=hang_guard(10))
            assert not thread.is_alive()


@pytest.fixture
def fixture_release(tmp_path, monkeypatch):
    with generated_inputs(tmp_path, monkeypatch) as inputs:
        yield inputs


def test_complete_authentication_graph_and_report(fixture_release, tmp_path):
    root, local, _, _ = fixture_release
    out = tmp_path / "out"
    release.build_release(out=out, config_path=local)
    encoded = (out / "release-index.json").read_bytes()
    index = json.loads(encoded)
    assert encoded == canonical(index)
    assert index["public_base_url"] == tomllib.loads(local.read_text())["public_base_url"]
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    assert index["release_id"] == f"0.1.0-g{commit[:12]}"
    assert {row["tuple"] for row in index["tuples"]} == {
        "macos-aarch64", "macos-x86_64", "linux-aarch64-gnu", "linux-x86_64-gnu",
    }
    assert len(index["tuples"]) == 4
    for row in index["tuples"]:
        result = subprocess.run(["/bin/sh", out / "install.sh", row["tuple"]], capture_output=True,
                                env={"PATH": "/nonexistent", "public_base_url": "https://ignored.invalid"}, check=True)
        assert result.stdout == encoded
        assert result.stderr.decode().splitlines() == [
            digest(encoded), row["archive_path"], str(row["archive_size"]), row["archive_sha256"],
            *(row["bootstrap_members"][key]["path"] for key in ("uv", "engine", "pbs")),
        ]
        archive_path = out / row["archive_path"]
        assert archive_path.name == f"zeta-{index['release_id']}-{row['tuple']}.tar.gz"
        assert len(archive_path.read_bytes()) == row["archive_size"]
        assert digest(archive_path.read_bytes()) == row["archive_sha256"]
        with tarfile.open(archive_path) as archive:
            manifest_path = row["manifest_path"]
            assert manifest_path == "tuple-manifest.json"
            manifest_bytes = archive.extractfile(manifest_path).read()
            assert digest(manifest_bytes) == row["manifest_sha256"]
            manifest = json.loads(manifest_bytes)
            assert manifest_bytes == canonical(manifest)
            assert (manifest["release_id"], manifest["tuple"], manifest["commit"]) == (
                index["release_id"], row["tuple"], commit,
            )
            linux = row["tuple"].startswith("linux")
            assert manifest["floors"] == ({"glibc": "2.28"} if linux else {"macos": "11.0"})
            table = {entry["path"]: entry for entry in manifest["members"]}
            assert len(table) == len(manifest["members"])
            assert manifest_path not in table and "release-index.json" not in table
            assert sorted(archive.getnames()) == sorted([manifest_path, *table])
            for name, entry in table.items():
                assert not name.startswith("/") and ".." not in name.split("/")
                info = archive.getmember(name)
                if info.isfile():
                    payload = archive.extractfile(info).read()
                    assert entry == {"path": name, "type": "file", "size": len(payload), "sha256": digest(payload)}
                else:
                    assert info.isdir() and entry == {"path": name, "type": "dir"}
                    assert any(path.startswith(name + "/") for path in table)
            triple = tomllib.loads(local.read_text())["tuples"][row["tuple"]]["pbs_triple"]
            fixed = {"uv": "bootstrap/uv", "engine": "bootstrap/zeta_install.py", "pbs":
                     f"bootstrap/20261124/cpython-3.14.10+20261124-{triple}-install_only_stripped.tar.gz"}
            assert row["bootstrap_members"] == {key: table[name] for key, name in fixed.items()}
            assert archive.extractfile(fixed["engine"]).read() == ENGINE
            constraints = archive.extractfile("constraints.txt").read().decode().splitlines()
            expected = ["anyio==1", "pyvips==3.2.0", "zeta==0.1.0"]
            if linux:
                expected.append("setproctitle==2")
            if row["tuple"] == "linux-aarch64-gnu":
                expected.append("cffi==3")
            assert constraints == sorted(expected)
            assert len([name for name in table if name.endswith(".whl")]) == len(expected)
            report_bytes = archive.extractfile("unresolved-licenses.json").read()
            report = json.loads(report_bytes)
            assert report_bytes == canonical(report)
            assert {entry["component"] for entry in report} == {"zeta-0.1.0", "uv-0.13.10", "pbs-20261124"}
            assert all(entry["checked"] for entry in report)
            assert archive.extractfile("LICENSES/zeta-0.1.0/wheel/zeta/vendor/NOTICE.txt").read().startswith(b"third party")


def test_publication_gate_only_accepts_clean_checked_in_config_and_leaves_artifacts(fixture_release, tmp_path):
    root, local, _, _ = fixture_release
    out = tmp_path / "out"
    checked = root / release.CHECKED_CONFIG
    copy = tmp_path / "copy.toml"
    copy.write_bytes(checked.read_bytes())
    for other in (local, copy):
        with pytest.raises(release.BuildError, match="requires the checked-in"):
            release.build_release(out=out, config_path=other, publication_check=True)
        assert not out.exists()
    alias = tmp_path / "same-file.toml"
    alias.symlink_to(checked)
    with pytest.raises(release.BuildError, match="publication blocked by unresolved licenses:.*zeta"):
        release.build_release(out=out, config_path=alias, publication_check=True)
    assert len(list(out.glob("*.tar.gz"))) == 4
    assert (out / "install.sh").is_file()
    index = json.loads((out / "release-index.json").read_bytes())
    assert index["public_base_url"] == tomllib.loads(checked.read_text())["public_base_url"]
    checked.write_bytes(checked.read_bytes() + b"\n# dirty\n")
    with pytest.raises(release.BuildError, match="clean worktree and index"):
        release.build_release(out=tmp_path / "dirty-out", publication_check=True)


@pytest.mark.parametrize(("fault", "message"), [
    ("missing", "missing wheels"), ("extra", "unexpected, duplicate or unpinned wheel"),
    ("sha", "unexpected, duplicate or unpinned wheel"), ("sdist", "wheel filename"),
    ("nonpure-sdist", "exactly one pure wheel"),
])
def test_refuses_unlocked_incomplete_or_nonpure_wheelhouse(fixture_release, tmp_path, fault, message):
    _, local, _, faults = fixture_release
    faults.add(fault)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=message):
        release.build_release(out=out, config_path=local)
    assert not out.exists()


def test_rejects_tampered_bootstrap_and_non_loopback_config(fixture_release, tmp_path):
    _, local, assets, _ = fixture_release
    original = local.read_text()
    local.write_text(re.sub(r"http://127\.0\.0\.1:\d+", "https://other.invalid", original))
    out = tmp_path / "out"
    with pytest.raises(release.BuildError, match="alternate config requires"):
        release.build_release(out=out, config_path=local)
    local.write_text(original)
    path = assets / "uv-aarch64-apple-darwin.tar.gz"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(release.BuildError, match="upstream sha256 mismatch"):
        release.build_release(out=out, config_path=local)
    assert not out.exists()


def test_binary_floor_checks_do_not_depend_on_build_host():
    assert check_native(elf("x86_64", "2.28"), "linux", "x86_64", (2, 28))
    with pytest.raises(PlatformError, match="floor 2.34 exceeds 2.28"):
        check_native(elf("aarch64", "2.34"), "linux", "aarch64", (2, 28))
    with pytest.raises(PlatformError, match="unrecognized glibc requirement"):
        check_native(elf("aarch64", "ABI_DT_RELR"), "linux", "aarch64", (2, 28))
    with pytest.raises(PlatformError, match="must be static"):
        check_native(elf("aarch64", needed=True), "linux", "aarch64", (2, 28), static=True)
    assert check_native(mach("aarch64"), "macos", "aarch64", (11, 0))
    assert check_native(mach("x86_64", (10, 15), legacy=True), "macos", "x86_64", (11, 0))
    first = mach("aarch64")
    second = mach("x86_64", (12, 0))
    fat = (struct.pack(">7I", 0xCAFEBABE, 2, 0x0100000C, 0, 48, len(first), 0)
           + struct.pack(">5I", 0x01000007, 0, 48 + len(first), len(second), 0) + first + second)
    with pytest.raises(PlatformError, match="floor 12.0.0 exceeds 11.0"):
        check_native(fat, "macos", "aarch64", (11, 0))
    with pytest.raises(PlatformError, match="architecture"):
        check_native(mach("x86_64"), "macos", "aarch64", (11, 0))


def test_wheel_tag_and_binary_floor_are_independent(tmp_path):
    target = release.Target("linux-x86_64-gnu", (2, 28), "", "", "", "")
    licenses = release.Licenses(tmp_path / "payload")
    mislabeled = wheel(tmp_path, "native", "1", tag="cp314-cp314-manylinux_2_28_x86_64",
                       native=elf("x86_64", "2.34"))
    with pytest.raises(release.BuildError, match="floor 2.34 exceeds 2.28"):
        release._wheel(mislabeled, target, licenses)
    wrong_tag = wheel(tmp_path, "native", "2", tag="cp314-cp314-manylinux_2_34_x86_64",
                      native=elf("x86_64", "2.28"))
    with pytest.raises(release.BuildError, match="incompatible wheel tags"):
        release._wheel(wrong_tag, target, licenses)
    disguised = wheel(tmp_path, "native", "3", native=elf("x86_64", "2.28"))
    with pytest.raises(release.BuildError, match="native file in pure wheel"):
        release._wheel(disguised, target, licenses, pure=True)
