"""Crash ordering and fail-closed checks for the local session identity."""

import os
import stat

import pytest

from zeta import session_incarnation as identity
from zeta import storage_format as storage
from zeta.core.session import SessionManager


@pytest.mark.platform
def test_native_create_and_resume_share_one_root_owner(tmp_path):
    storage.advance(tmp_path, expected_epoch=0)
    manager = SessionManager(tmp_path)
    opened = manager.create(provider="ollama", model="fake", cwd=tmp_path, auto_project=False)
    sid = opened.metadata.session_id
    opened.store.close()
    owner = identity.current_owner(tmp_path, sid)
    assert owner is not None
    resumed = manager.open(sid)
    try:
        assert identity.current_owner(tmp_path, sid) == owner
    finally:
        resumed.store.close()


@pytest.mark.platform
@pytest.mark.parametrize("point", ["before_create", "after_sidecar_sync", "before_manifest", "after_manifest"])
def test_incarnation_advance_crash_and_retry(tmp_path, monkeypatch, point):
    before_incarnation = storage.FEATURE_EPOCHS[storage.StorageFeature.SESSION_INCARNATION] - 1
    target = storage.WRITER_EPOCH
    storage.advance(tmp_path, expected_epoch=0, target_epoch=before_incarnation)
    roots = [tmp_path / "sessions" / name for name in ("a", "b")]
    for root in roots:
        root.mkdir(parents=True)
    syncs = set()
    fsync = os.fsync
    publish = storage._publish_manifest
    create = identity._create

    def sync(fd):
        info = os.fstat(fd)
        syncs.add((info.st_dev, info.st_ino))
        fsync(fd)

    def crash_create(directory):
        if point != "before_create":
            create(directory)
        raise RuntimeError("simulated crash")

    def crash_manifest(home, epoch):
        for root in roots:
            for path in (root, root / identity.SIDECAR):
                info = path.stat()
                assert (info.st_dev, info.st_ino) in syncs
        if point == "after_manifest":
            publish(home, epoch)
        raise RuntimeError("simulated crash")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", sync)
        if point in {"before_create", "after_sidecar_sync"}:
            # test-contract: durability simulate a crash while publishing a sidecar
            patch.setattr(identity, "_create", crash_create)
        else:
            # test-contract: durability simulate a crash at the manifest commit point
            patch.setattr(storage, "_publish_manifest", crash_manifest)
        with pytest.raises(RuntimeError, match="simulated crash"):
            storage.advance(tmp_path, expected_epoch=before_incarnation)
    previous = [identity.current_owner(tmp_path, root.name) for root in roots]
    with storage.open_reader(tmp_path) as epoch:
        # test-contract: durability manifest visibility at the simulated crash point
        assert epoch == (target if point == "after_manifest" else before_incarnation)
    storage.advance(tmp_path, expected_epoch=before_incarnation)
    with storage.open_reader(tmp_path) as epoch:
        assert epoch == target
    for before, root in zip(previous, roots, strict=True):
        owner = identity.current_owner(tmp_path, root.name)
        assert owner is not None
        # test-contract: durability exact sidecar permissions are part of the stored shape
        assert stat.S_IMODE((root / identity.SIDECAR).stat().st_mode) == 0o600
        if before is not None:
            assert owner == before


@pytest.mark.platform
def test_active_writer_refuses_advance_without_mutating_roots(tmp_path):
    storage.advance(tmp_path, expected_epoch=0, target_epoch=18)
    root = tmp_path / "sessions" / "native"
    root.mkdir(parents=True)
    manifest = tmp_path / "storage-format.json"
    original = manifest.read_bytes()
    with storage.open_writer(tmp_path):
        with pytest.raises(storage.StorageFormatError, match="active writers"):
            storage.advance(tmp_path, expected_epoch=18)
        assert not list(root.iterdir())
        assert manifest.read_bytes() == original


@pytest.mark.platform
@pytest.mark.parametrize("shape", ["malformed", "public", "symlink", "fifo"])
def test_unsafe_sidecar_fails_closed_without_advancing(tmp_path, shape):
    storage.advance(tmp_path, expected_epoch=0, target_epoch=18)
    root = tmp_path / "sessions" / "session"
    root.mkdir(parents=True)
    sidecar = root / identity.SIDECAR
    if shape == "symlink":
        sidecar.symlink_to(tmp_path / "absent")
    elif shape == "fifo":
        os.mkfifo(sidecar, 0o600)
    else:
        sidecar.write_text(("a" if shape == "malformed" else "a" * 32) + "\n")
        sidecar.chmod(0o600 if shape == "malformed" else 0o644)
    assert identity.current_owner(tmp_path, "session") is None
    with pytest.raises(storage.StorageFormatError, match="cannot migrate"):
        storage.advance(tmp_path, expected_epoch=18)
    with storage.open_reader(tmp_path) as epoch:
        assert epoch == 18


@pytest.mark.platform
@pytest.mark.parametrize("epoch", [15, 18, 19])
def test_new_session_gets_sidecar_only_at_incarnation_epoch(tmp_path, epoch):
    from zeta.telemetry.recorder import ObservationRecorder

    storage.advance(tmp_path, expected_epoch=0, target_epoch=epoch)
    opened = SessionManager(tmp_path).create(provider="ollama", model="fake", cwd=tmp_path, auto_project=False)
    sid = opened.metadata.session_id
    opened.store.close()
    enabled = epoch >= 19
    assert (tmp_path / "sessions" / sid / identity.SIDECAR).exists() is enabled, f"epoch {epoch} sidecar"
    assert (ObservationRecorder.capture(tmp_path, sid) is not None) is enabled
