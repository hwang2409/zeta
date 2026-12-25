"""Owner-only device Ed25519 key file, mesh/device.json config, and built-in signer."""

from __future__ import annotations

import base64
import fcntl
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .._unix_permissions import (
    PrivateDir,
    UnsafeDirectory,
    open_directory,
    open_file,
    private_dir,
    publish,
)
from ..authority import store as authority_store
from ..authority import wire as w
from ..relay.address import SLUG, valid_address
from ..storage_format import (
    ACCEPTED_KEY_SETS,
    StorageFeature,
    feature_enabled,
    verify,
)

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

DEVICE_KEY_FILENAME = "mesh-device-key"
DEVICE_CONFIG_FILENAME = "device.json"
MAX_DEVICE_KEY_BYTES = 256
MAX_DEVICE_CONFIG_BYTES = 4096
_DEVICE_CONFIG_KEYS = ACCEPTED_KEY_SETS["zeta.mesh_device.v1"]
_DEVICE_KEY_KEYS = frozenset({"version", "device_id", "current", "pending"})


class _UnsafeDeviceFile(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class DevicePublicKey:
    public_key: str
    key_id: str


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _seed_to_public(seed_b64: str) -> DevicePublicKey:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    seed = w.binary(seed_b64, 32)
    pub = Ed25519PrivateKey.from_private_bytes(seed).public_key().public_bytes_raw()
    return DevicePublicKey(public_key=_b64(pub), key_id=w.sha(pub))


def _seed_to_private(seed_b64: str) -> Ed25519PrivateKey:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    return Ed25519PrivateKey.from_private_bytes(w.binary(seed_b64, 32))


def device_key_path(home: Path) -> Path:
    return home / "secrets" / DEVICE_KEY_FILENAME


def device_config_path(home: Path) -> Path:
    return home / "mesh" / DEVICE_CONFIG_FILENAME


def _validate_device_id(value: object) -> str:
    w.require(type(value) is str and SLUG.fullmatch(value) is not None)
    return w.device(value)


def _validate_key_data(data: object) -> dict:
    w.require(type(data) is dict and data.keys() == _DEVICE_KEY_KEYS, "device_key_unavailable")
    w.require(w.integer(data["version"]) == 1, "device_key_unavailable")
    try:
        _validate_device_id(data["device_id"])
        w.binary(data["current"], 32)
        if data["pending"] is not None:
            w.binary(data["pending"], 32)
    except w.AuthorityRefusal:
        raise w.AuthorityRefusal("device_key_unavailable") from None
    return data


def _open_secrets_dir(home: Path, *, create: bool):
    directory = home / "secrets"
    if create:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return open_directory(directory, label="mesh device secrets", error=_UnsafeDeviceFile)


def _read_raw_key(secrets_fd: int) -> bytes | None:
    try:
        with open_file(
            secrets_fd,
            DEVICE_KEY_FILENAME,
            label=DEVICE_KEY_FILENAME,
            error=_UnsafeDeviceFile,
            owner_uid=os.geteuid(),
        ) as stream:
            info = os.fstat(stream.fileno())
            if info.st_size > MAX_DEVICE_KEY_BYTES:
                raise _UnsafeDeviceFile("device key too large")
            raw = stream.read(MAX_DEVICE_KEY_BYTES + 1)
            if len(raw) != info.st_size:
                raise _UnsafeDeviceFile("device key changed during read")
            current = os.stat(DEVICE_KEY_FILENAME, dir_fd=secrets_fd, follow_symlinks=False)
            if not os.path.samestat(info, current) or (
                info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            ) != (current.st_size, current.st_mtime_ns, current.st_ctime_ns):
                raise _UnsafeDeviceFile("device key changed during read")
            return raw
    except FileNotFoundError:
        return None


def _parse_key(raw: bytes) -> dict:
    try:
        data = w.decode(raw)
        w.require(w.canonical(data) == raw, "device_key_unavailable")
        return _validate_key_data(data)
    except w.AuthorityRefusal:
        raise w.AuthorityRefusal("device_key_unavailable") from None


def _create_key_exclusive(secrets_fd: int, encoded: bytes) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(DEVICE_KEY_FILENAME, flags, 0o600, dir_fd=secrets_fd)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(secrets_fd)
    except BaseException:
        try:
            os.unlink(DEVICE_KEY_FILENAME, dir_fd=secrets_fd)
        except OSError:
            pass
        raise


def ensure_device_key(home: Path, device_id: str, *, renew: bool = False) -> DevicePublicKey:
    """Load or create secrets/mesh-device-key; under renew, add or reuse pending."""
    _validate_device_id(device_id)
    w.require(type(renew) is bool)
    try:
        with _open_secrets_dir(home, create=True) as secrets_fd:
            fcntl.flock(secrets_fd, fcntl.LOCK_EX)
            raw = _read_raw_key(secrets_fd)
            if raw is None:
                seed_b64 = _b64(secrets.token_bytes(32))
                record = {"version": 1, "device_id": device_id, "current": seed_b64, "pending": None}
                encoded = w.canonical(record)
                w.require(len(encoded) <= MAX_DEVICE_KEY_BYTES, "device_key_unavailable")
                _create_key_exclusive(secrets_fd, encoded)
                return _seed_to_public(seed_b64)

            record = _parse_key(raw)
            w.require(record["device_id"] == device_id, "device_key_mismatch")
            if not renew:
                return _seed_to_public(record["current"])
            if record["pending"] is not None:
                return _seed_to_public(record["pending"])
            pending_b64 = _b64(secrets.token_bytes(32))
            updated = {**record, "pending": pending_b64}
            encoded = w.canonical(updated)
            w.require(len(encoded) <= MAX_DEVICE_KEY_BYTES, "device_key_unavailable")
            publish(secrets_fd, DEVICE_KEY_FILENAME, encoded)
            return _seed_to_public(pending_b64)
    except w.AuthorityRefusal:
        raise
    except (OSError, _UnsafeDeviceFile):
        raise w.AuthorityRefusal("device_key_unavailable") from None


def _load_key_record(home: Path) -> dict | None:
    try:
        with _open_secrets_dir(home, create=False) as secrets_fd:
            raw = _read_raw_key(secrets_fd)
    except FileNotFoundError:
        return None
    except (OSError, _UnsafeDeviceFile):
        raise w.AuthorityRefusal("device_key_unavailable") from None
    if raw is None:
        return None
    return _parse_key(raw)


def _find_matching_seed(record: dict, *, device_id: str, expected_key_id: str) -> str | None:
    if record["device_id"] != device_id:
        return None
    for slot in ("current", "pending"):
        seed_b64 = record[slot]
        if seed_b64 is not None and _seed_to_public(seed_b64).key_id == expected_key_id:
            return seed_b64
    return None


def verify_device_key_present(home: Path, device_id: str, expected_key_id: str) -> None:
    """Confirm secrets/mesh-device-key is safe and still holds expected_key_id."""
    _validate_device_id(device_id)
    w.digest(expected_key_id)
    record = _load_key_record(home)
    if record is None:
        raise w.AuthorityRefusal("device_key_missing")
    if _find_matching_seed(record, device_id=device_id, expected_key_id=expected_key_id) is None:
        raise w.AuthorityRefusal("device_key_missing")


def commit_pending_key(home: Path, device_id: str, expected_key_id: str) -> None:
    """Promote pending to current after mesh/device.json points to the renewed certificate."""
    _validate_device_id(device_id)
    w.digest(expected_key_id)
    try:
        with _open_secrets_dir(home, create=False) as secrets_fd:
            fcntl.flock(secrets_fd, fcntl.LOCK_EX)
            raw = _read_raw_key(secrets_fd)
            if raw is None:
                raise w.AuthorityRefusal("device_key_missing")
            record = _parse_key(raw)
            w.require(record["device_id"] == device_id, "device_key_mismatch")
            pending = record["pending"]
            if pending is None:
                return
            if _seed_to_public(pending).key_id != expected_key_id:
                return
            updated = {"version": 1, "device_id": device_id, "current": pending, "pending": None}
            encoded = w.canonical(updated)
            w.require(len(encoded) <= MAX_DEVICE_KEY_BYTES, "device_key_unavailable")
            publish(secrets_fd, DEVICE_KEY_FILENAME, encoded)
    except FileNotFoundError:
        raise w.AuthorityRefusal("device_key_missing") from None
    except w.AuthorityRefusal:
        raise
    except (OSError, _UnsafeDeviceFile):
        raise w.AuthorityRefusal("device_key_unavailable") from None


def validate_device_config(data: object) -> dict:
    w.require(type(data) is dict and data.keys() == _DEVICE_CONFIG_KEYS)
    w.require(w.integer(data["version"]) == 1)
    _validate_device_id(data["device_id"])
    w.project(data["project_id"])
    w.digest(data["certificate_id"])
    for field in ("status_recipient", "authority_address"):
        w.require(type(data[field]) is str and valid_address(data[field]))
    w.require(len(w.canonical(data)) <= MAX_DEVICE_CONFIG_BYTES, "object_too_large")
    return data


def _read_raw_device_config(mesh_fd: int) -> bytes | None:
    try:
        with open_file(
            mesh_fd,
            DEVICE_CONFIG_FILENAME,
            label=DEVICE_CONFIG_FILENAME,
            error=_UnsafeDeviceFile,
            owner_uid=os.geteuid(),
        ) as stream:
            info = os.fstat(stream.fileno())
            if info.st_size > MAX_DEVICE_CONFIG_BYTES:
                raise _UnsafeDeviceFile("device config too large")
            raw = stream.read(MAX_DEVICE_CONFIG_BYTES + 1)
            if len(raw) != info.st_size:
                raise _UnsafeDeviceFile("device config changed during read")
            current = os.stat(DEVICE_CONFIG_FILENAME, dir_fd=mesh_fd, follow_symlinks=False)
            if not os.path.samestat(info, current) or (
                info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            ) != (current.st_size, current.st_mtime_ns, current.st_ctime_ns):
                raise _UnsafeDeviceFile("device config changed during read")
            return raw
    except FileNotFoundError:
        return None


def read_device_config(home: Path, *, epoch: int | None = None) -> dict | None:
    """Read and validate mesh/device.json; return None if absent, unsafe, invalid, or disabled."""
    try:
        observed = verify(home).writer_epoch if epoch is None else epoch
        if not feature_enabled(observed, StorageFeature.MESH_DEVICE_CONFIG):
            return None
        directory = private_dir(home, create=False)
        if not isinstance(directory, PrivateDir):
            return None
        with directory, open_directory("mesh", label="mesh", error=_UnsafeDeviceFile, parent_fd=directory.fd) as mesh_fd:
            raw = _read_raw_device_config(mesh_fd)
        if raw is None:
            return None
        data = w.decode(raw)
        w.require(w.canonical(data) == raw)
        return validate_device_config(data)
    except (OSError, ValueError, UnsafeDirectory, _UnsafeDeviceFile):
        return None


def write_device_config(home: Path, config: dict) -> dict:
    """Atomically write validated mesh/device.json (0600, canonical JSON) at MESH_DEVICE_CONFIG."""
    w.require(feature_enabled(verify(home).writer_epoch, StorageFeature.MESH_DEVICE_CONFIG), "feature_disabled")
    validated = validate_device_config(config)
    encoded = w.canonical(validated)
    w.require(len(encoded) <= MAX_DEVICE_CONFIG_BYTES, "object_too_large")
    try:
        directory = private_dir(home, create=False)
        w.require(isinstance(directory, PrivateDir), "state_unavailable")
        with directory:
            try:
                os.mkdir("mesh", 0o700, dir_fd=directory.fd)
                os.fsync(directory.fd)
            except FileExistsError:
                pass
            with open_directory("mesh", label="mesh", error=_UnsafeDeviceFile, parent_fd=directory.fd) as mesh_fd:
                fcntl.flock(mesh_fd, fcntl.LOCK_EX)
                # Refuse an existing unsafe file rather than overwriting it silently.
                _read_raw_device_config(mesh_fd)
                publish(mesh_fd, DEVICE_CONFIG_FILENAME, encoded)
    except w.AuthorityRefusal:
        raise
    except (OSError, UnsafeDirectory, _UnsafeDeviceFile):
        raise w.AuthorityRefusal("state_unavailable") from None
    return validated


class FileDeviceSigner:
    """Built-in device signer backed by secrets/mesh-device-key.

    Selects the seed (current or pending) whose public key id matches the
    certificate bound by mesh/device.json. Never exposes seed bytes in repr or errors.
    """

    def __init__(self, home: Path, *, device_id: str, key_id: str):
        self._home = home.absolute()
        self._device_id = _validate_device_id(device_id)
        self._key_id = w.digest(key_id)

    @property
    def key_id(self) -> str:
        return self._key_id

    def healthy(self) -> bool:
        try:
            record = _load_key_record(self._home)
            if record is None:
                return False
            return _find_matching_seed(record, device_id=self._device_id, expected_key_id=self._key_id) is not None
        except (OSError, w.AuthorityRefusal):
            return False

    def sign(self, message: bytes) -> bytes:
        record = _load_key_record(self._home)
        if record is None:
            raise w.AuthorityRefusal("device_key_missing")
        seed_b64 = _find_matching_seed(record, device_id=self._device_id, expected_key_id=self._key_id)
        if seed_b64 is None:
            raise w.AuthorityRefusal("device_key_missing")
        return _seed_to_private(seed_b64).sign(message)


def configured_device_signer(home: Path, epoch: int) -> tuple[dict | None, FileDeviceSigner | None]:
    """Load mesh/device.json and resolve the matching FileDeviceSigner for its installed cert."""
    config = read_device_config(home, epoch=epoch)
    if config is None:
        return None, None
    try:
        with authority_store.locked(home, epoch) as tx:
            state = tx.read()
        if state is None:
            return config, None
        cert = next((row for row in state["certificates"] if row["certificate_id"] == config["certificate_id"]), None)
        if cert is None or cert["status"] != "active":
            return config, None
        subject_key_id = cert["tbs"]["subject_key_id"]
        signer = FileDeviceSigner(home, device_id=config["device_id"], key_id=subject_key_id)
        if not signer.healthy():
            return config, None
        return config, signer
    except (OSError, ValueError):
        return config, None
