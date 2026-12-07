import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from zeta.acp.config import ACPAgentConfig, ACPConfigError, load_acp_config


def test_load_acp_config_returns_immutable_enabled_agents(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    (tmp_path / "acp.json").write_text(
        """{"agents": {
            "external-1": {"command": "/path with spaces/agent", "args": ["x y", ""]},
            "agy": {"command": "custom-agent", "args": [], "enabled": true},
            "disabled": {"command": "agent", "args": [], "enabled": false}
        }}""",
        encoding="utf-8",
    )

    agents = load_acp_config()

    assert agents == {
        "external-1": ACPAgentConfig("/path with spaces/agent", ("x y", "")),
        "agy": ACPAgentConfig("custom-agent", ()),
    }
    assert list(agents) == ["agy", "external-1"]
    with pytest.raises(TypeError):
        agents["other"] = agents["agy"]
    with pytest.raises(FrozenInstanceError):
        agents["agy"].args = ("changed",)


@pytest.mark.parametrize(
    "text",
    [
        "[",
        "[]",
        "{}",
        '{"agents": []}',
        '{"agents": {}, "agents": {}}',
    ],
)
def test_load_acp_config_rejects_malformed_root(text, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    (tmp_path / "acp.json").write_text(text, encoding="utf-8")

    with pytest.raises(ACPConfigError):
        load_acp_config()


@pytest.mark.parametrize(
    ("name", "entry"),
    [
        ("", '{"command": "agent", "args": []}'),
        ("bad name", '{"command": "agent", "args": []}'),
        ("../agent", '{"command": "agent", "args": []}'),
        ("bad", "[]"),
        ("bad", '{"args": []}'),
        ("bad", '{"command": "agent"}'),
        ("bad", '{"command": " ", "args": []}'),
        ("bad", '{"command": ["agent"], "args": []}'),
        ("bad", '{"command": "agent", "args": "acp"}'),
        ("bad", '{"command": "agent", "args": [1]}'),
        ("bad", '{"command": "agent", "args": ["\\u0000"]}'),
        ("bad", '{"command": "agent", "args": [], "enabled": 1}'),
        ("bad", '{"command": "agent", "args": [], "enabled": false, "env": {}}'),
    ],
)
def test_load_acp_config_rejects_entire_file_for_an_invalid_entry(
    name, entry, tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    (tmp_path / "acp.json").write_text(
        f'{{"agents": {{"valid": {{"command": "agent", "args": []}}, "{name}": {entry}}}}}',
        encoding="utf-8",
    )

    with pytest.raises(ACPConfigError):
        load_acp_config()


@pytest.mark.parametrize("field", ["oauth", "token", "auth", "model", "endpoint", "transport"])
def test_load_acp_config_rejects_extra_fields_even_for_agy(field, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    (tmp_path / "acp.json").write_text(
        f'{{"agents": {{"agy": {{"command": "agy", "args": ["acp"], "{field}": "fake"}}}}}}',
        encoding="utf-8",
    )

    with pytest.raises(ACPConfigError) as error:
        load_acp_config()
    assert str(error.value) == "acp.json agent fields must be command, args, and optional enabled"
    assert error.value.__suppress_context__


def test_load_acp_config_rejects_extra_root_fields_without_echoing_them(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ZETA_HOME", str(tmp_path))
    (tmp_path / "acp.json").write_text('{"agents": {}, "private-field": "fake"}', encoding="utf-8")

    with pytest.raises(ACPConfigError) as error:
        load_acp_config()
    assert str(error.value) == "acp.json must contain only an agents object"
    assert error.value.__suppress_context__


_PROFILE = {"command": "agent", "args": []}


@pytest.mark.parametrize(
    ("profiles", "pad_to", "diagnostic"),
    [
        pytest.param({"valid": _PROFILE}, 65_537, "Invalid ACP config", id="file-bytes"),
        pytest.param(
            {f"disabled-{i}": {**_PROFILE, "enabled": False} for i in range(32)},
            None, "Invalid ACP config", id="profile-count",
        ),
        pytest.param(
            {"n" * 65: _PROFILE}, None, "invalid agent identifier in acp.json", id="name-length",
        ),
        pytest.param(
            {"overlong": {**_PROFILE, "command": "é" * 4097}},
            None, "acp.json agent command must be a non-empty executable string", id="command-length",
        ),
        pytest.param(
            {"overlong": {**_PROFILE, "args": [""] * 33}},
            None, "acp.json agent args must be an array of argument strings", id="arg-count",
        ),
        pytest.param(
            {"overlong": {**_PROFILE, "args": ["é" * 4097]}},
            None, "acp.json agent args must be an array of argument strings", id="arg-length",
        ),
        pytest.param(
            {"VaLiD": {**_PROFILE, "enabled": False}},
            None, "Invalid ACP config", id="enabled-disabled-case-alias",
        ),
    ],
)
def test_load_acp_config_rejects_overflow_or_case_alias(profiles, pad_to, diagnostic, tmp_path):
    data = json.dumps({"agents": {"valid": _PROFILE, **profiles}}, ensure_ascii=False).encode()
    (tmp_path / "acp.json").write_bytes(data.ljust(pad_to, b" ") if pad_to else data)

    with pytest.raises(ACPConfigError) as error:
        load_acp_config(tmp_path)
    assert str(error.value) == diagnostic


def test_load_acp_config_accepts_inclusive_limits(tmp_path):
    name = "N" * 64
    command = "é" * 4096
    args = ["é" * 4096, *[""] * 31]
    agents = {
        name: {"command": command, "args": args},
        **{f"disabled-{i}": {**_PROFILE, "enabled": False} for i in range(31)},
    }
    data = json.dumps({"agents": agents}, ensure_ascii=False).encode()
    (tmp_path / "acp.json").write_bytes(data.ljust(65_536, b" "))

    assert load_acp_config(tmp_path) == {name: ACPAgentConfig(command, tuple(args))}


def test_load_acp_config_ignores_project_config_and_config_path_override(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "project"
    config = project / ".zeta" / "acp.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"agents": {"project": {"command": "agent", "args": []}}}', encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.setenv("ZETA_ACP_CONFIG", str(config))

    assert not load_acp_config()
    (home / "acp.json").write_text('{"agents": {"home": {"command": "agent", "args": []}}}', encoding="utf-8")
    assert set(load_acp_config()) == {"home"}
