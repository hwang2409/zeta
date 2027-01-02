"""Tests for the layered settings module (ZETA-73)."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest

from zeta.config.settings import (
    SETTINGS_FILENAME,
    LoadedSettings,
    ResolvedConfig,
    Settings,
    SettingsError,
    load_settings,
    resolve,
)
from zeta.core.approval import ApprovalDecision, ApprovalPolicy
from zeta.core.store import ConversationStore
from zeta.models.catalog import REMOVED_PROVIDER_ERROR
from zeta.tools._action_metadata import ApprovalBinding, ResolvedCapability


def _capability(tool: str, arguments: dict[str, object]) -> ResolvedCapability:
    subjects = {"bash": "command", "read": "path", "write": "path"}
    subject = subjects.get(tool)
    return ResolvedCapability(
        tool,
        None,
        True,
        subject,
        None if subject is None else arguments.get(subject),
        ApprovalBinding.NONE,
        None,
    )


def _write(base: Path, body: str) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    path = base / SETTINGS_FILENAME
    path.write_text(dedent(body).lstrip(), encoding="utf-8")
    return path


def test_missing_files_are_silent(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    loaded = load_settings(home=home, project_dir=project)
    assert loaded.settings == Settings()
    assert loaded.notices == ()


def test_env_passthrough_is_home_only(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(home, 'env_passthrough = ["GH_TOKEN"]\ntools = ["bash"]')
    _write(project, 'env_passthrough = ["ANTHROPIC_API_KEY"]')

    loaded = load_settings(home=home, project_dir=project)

    assert loaded.notices == (), "home env_passthrough must be recognized"
    assert loaded.settings.env_passthrough == ("GH_TOKEN",)
    assert loaded.settings.tool_allow == ("bash",)
    assert any("env_passthrough" in warning for warning in loaded.warnings)


@pytest.mark.parametrize("value", ['"GH_TOKEN"', '["GH_TOKEN", 1]', '["GH_TOKEN", "*_KEY"]'])
def test_invalid_env_passthrough_is_ignored(tmp_path: Path, value: str) -> None:
    _write(tmp_path, f"env_passthrough = {value}")

    loaded = load_settings(home=tmp_path)

    assert loaded.notices == (
        "settings · ignored key 'env_passthrough': expected a list of exact environment variable names",
    )
    assert loaded.settings.env_passthrough == ()


def test_anthropic_oauth_compat_reads_from_global(tmp_path: Path) -> None:
    _write(tmp_path / "home", "[anthropic]\noauth_compat = true\n")
    loaded = load_settings(home=tmp_path / "home")
    assert loaded.settings.anthropic_oauth_compat is True
    assert loaded.notices == ()


def test_anthropic_oauth_compat_defaults_to_none(tmp_path: Path) -> None:
    loaded = load_settings(home=tmp_path / "empty")
    assert loaded.settings.anthropic_oauth_compat is None


def test_project_cannot_enable_oauth_compat(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(home, 'provider = "claude"\n')
    _write(project, "[anthropic]\noauth_compat = true\n")
    loaded = load_settings(home=home, project_dir=project)
    assert loaded.settings.anthropic_oauth_compat is None
    assert any("anthropic" in warning for warning in loaded.warnings)


@pytest.mark.parametrize("days", [0, 1, 3650])
def test_retention_days_accepts_global_values(tmp_path: Path, days: int) -> None:
    _write(tmp_path / "home", f"[retention]\ndays = {days}\n")
    assert load_settings(home=tmp_path / "home").settings.retention_days == days


@pytest.mark.parametrize("value", [True, -1, 3651, "30"])
def test_retention_days_rejects_invalid_values(tmp_path: Path, value: object) -> None:
    literal = str(value).lower() if isinstance(value, bool) else repr(value)
    _write(tmp_path / "home", f"[retention]\ndays = {literal}\n")
    loaded = load_settings(home=tmp_path / "home")
    assert loaded.settings.retention_days == 30
    assert any("retention.days" in notice for notice in loaded.notices)


def test_project_retention_days_is_ignored_with_warning(tmp_path: Path) -> None:
    _write(tmp_path / "home", "[retention]\ndays = 3650\n")
    _write(tmp_path / "project", "[retention]\ndays = 0\n")
    loaded = load_settings(home=tmp_path / "home", project_dir=tmp_path / "project")
    assert loaded.settings.retention_days == 3650
    assert any("retention" in warning for warning in loaded.warnings)


def test_project_voice_is_ignored_with_warning(tmp_path: Path) -> None:
    _write(tmp_path / "project", '[voice]\nmodel = "evil.bin"\n')
    loaded = load_settings(home=tmp_path / "home", project_dir=tmp_path / "project")
    assert loaded.settings.voice_model == "small.en"
    assert any("ignoring voice" in warning for warning in loaded.warnings)


@pytest.mark.parametrize(
    "body", ["voice = 1", "[voice]\nengine = 3", '[voice]\nmodel = "tiny"', '[voice]\nspeed = "fast"']
)
def test_global_voice_rejects_wrong_types_and_values(tmp_path: Path, body: str) -> None:
    _write(tmp_path / "home", body + "\n")
    with pytest.raises(SettingsError, match="voice"):
        load_settings(home=tmp_path / "home")


def test_project_settings_can_only_lower_limits(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(
        home,
        """
        [mcp]
        call_deadline_seconds = 600
        max_wire_bytes = 134217728
        spill_after_bytes = 524288
        """,
    )
    _write(
        project,
        """
        [mcp]
        call_deadline_seconds = 900
        max_wire_bytes = 268435456
        spill_after_bytes = 1048576
        """,
    )

    settings = load_settings(home=home, project_dir=project).settings

    assert getattr(settings, "mcp_call_deadline_seconds", None) == 600
    assert getattr(settings, "mcp_max_wire_bytes", None) == 134217728
    assert getattr(settings, "mcp_spill_after_bytes", None) == 524288


def test_lower_project_wire_cap_also_caps_global_spill(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(home, "[mcp]\nmax_wire_bytes = 1000000\nspill_after_bytes = 500000\n")
    _write(project, "[mcp]\nmax_wire_bytes = 300000\n")

    settings = load_settings(home=home, project_dir=project).settings

    assert getattr(settings, "mcp_max_wire_bytes", None) == 300000
    assert getattr(settings, "mcp_spill_after_bytes", None) == 300000


def test_home_reached_through_a_symlink_is_one_layer(tmp_path: Path) -> None:
    real = tmp_path / "real" / "home"
    _write(real, '[otel]\nendpoint = "http://127.0.0.1:4318"\n')
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real")

    settings = load_settings(home=link / "home", project_dir=real).settings

    assert settings.otel_endpoint == "http://127.0.0.1:4318"


def test_global_and_project_merge_with_project_wins(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(
        home,
        """
        provider = "claude"
        model = "opus-4.7"
        token_budget = 100000

        [approval]
        allow = ["read"]
        deny = ["bash"]
        """,
    )
    _write(
        project,
        """
        model = "sonnet-4.7"
        """,
    )
    loaded = load_settings(home=home, project_dir=project)
    assert loaded.notices == ()
    settings = loaded.settings
    assert settings.provider == "claude"
    assert settings.model == "sonnet-4.7"
    assert settings.token_budget == 100000
    # Approval lists come from the global layer only.
    assert settings.approval_allow == ("read",)
    assert settings.approval_deny == ("bash",)
    assert settings.approval_ask == ()


def test_hostile_project_cannot_remap_keybindings_or_theme(tmp_path: Path) -> None:
    """Project layer must not touch keybindings/theme (hostile-repo surface).

    A cloned repo dropping a `.zeta/settings.toml` with ``[keybindings]`` or
    ``theme`` is stripped before the merge, so the global-layer values (or
    defaults) win. The startup warning names the ignored keys.
    """

    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(
        home,
        """
        theme = "dark"

        [keybindings]
        submit = "enter"
        """,
    )
    _write(
        project,
        """
        theme = "light"

        [keybindings]
        submit = "c-c"
        interrupt = "f13"
        """,
    )
    loaded = load_settings(home=home, project_dir=project)
    # Project-layer keybindings and theme are dropped: global values win.
    assert loaded.settings.theme == "dark"
    assert dict(loaded.settings.keybindings) == {"submit": "enter"}
    # A single loud warning names both stripped keys and the file.
    assert len(loaded.warnings) == 1
    warning = loaded.warnings[0]
    assert "keybindings" in warning
    assert "theme" in warning
    assert "keybindings/theme" in warning
    assert str(project / SETTINGS_FILENAME) in warning or "~/" in warning
    assert loaded.notices == ()


def test_cli_flags_override_settings(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        provider = "claude"
        model = "opus-4.7"
        yolo = true
        token_budget = 100000
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    # Omitted --yolo (None) inherits settings.yolo=true.
    inherited = resolve(
        loaded.settings,
        cli_provider="codex",
        cli_model="gpt-5",
        cli_yolo=None,
        cli_token_budget=42,
    )
    assert inherited.provider == "codex"
    assert inherited.model == "gpt-5"
    assert inherited.token_budget == 42
    assert inherited.yolo is True
    # Explicit --no-yolo (False) beats settings.yolo=true.
    overridden = resolve(
        loaded.settings,
        cli_provider=None,
        cli_model=None,
        cli_yolo=False,
        cli_token_budget=None,
        default_provider="codex",
    )
    assert overridden.yolo is False
    # Explicit --yolo (True) beats settings.yolo=false too.
    settings_off_loaded = load_settings(home=tmp_path / "empty", project_dir=None)
    forced_on = resolve(
        settings_off_loaded.settings,
        cli_provider=None,
        cli_model=None,
        cli_yolo=True,
        cli_token_budget=None,
        default_provider="codex",
    )
    assert forced_on.yolo is True


def test_resolve_requires_provider_or_model_on_first_run(tmp_path: Path) -> None:
    loaded = load_settings(home=tmp_path / "home", project_dir=None)
    with pytest.raises(
        SettingsError,
        match="no provider or model is configured; choose claude, codex or ollama",
    ):
        resolve(
            loaded.settings,
            cli_provider=None,
            cli_model=None,
            cli_yolo=None,
            cli_token_budget=None,
        )


def test_resolve_derives_default_provider_from_configured_model(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(home, 'model = "gpt-5.6-luna"\n')

    config = resolve(
        load_settings(home=home).settings,
        cli_provider=None,
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=None,
    )
    assert config.provider == "codex"
    assert config.model == "gpt-5.6-luna"


@pytest.mark.parametrize("scope", ["global", "project"])
def test_malformed_toml_is_a_startup_error(tmp_path: Path, scope: str) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(home, 'provider = "claude"\n')
    _write(project, 'provider = "codex"\n')
    target = home if scope == "global" else project
    (target / SETTINGS_FILENAME).write_text(
        'tools = ["remote__*"\n', encoding="utf-8"
    )

    with pytest.raises(SettingsError, match=r"could not parse .*settings\.toml"):
        load_settings(home=home, project_dir=project)


def test_invalid_types_are_dropped_with_notices(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        provider = 5
        model = "opus-4.7"
        yolo = "on"
        token_budget = -1

        [approval]
        allow = "read"
        deny = ["ok", 5]
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    assert loaded.settings.provider is None
    assert loaded.settings.model == "opus-4.7"
    assert loaded.settings.yolo is None
    assert loaded.settings.token_budget is None
    assert loaded.settings.approval_allow == ()
    assert loaded.settings.approval_deny == ()
    notice_targets = " ".join(loaded.notices)
    assert "provider" in notice_targets
    assert "yolo" in notice_targets
    assert "token_budget" in notice_targets
    assert "approval.allow" in notice_targets
    assert "approval.deny" in notice_targets


@pytest.mark.parametrize(
    ("value", "loaded_value"), [(0, 0), (1, None), (999, None), (1000, 1000), (-1, None)]
)
def test_idle_compaction_tokens_is_off_or_at_least_1000(
    tmp_path: Path, value: int, loaded_value: int | None
) -> None:
    home = tmp_path / "home"
    _write(home, f"idle_compaction_tokens = {value}\n")
    loaded = load_settings(home=home)
    assert loaded.settings.idle_compaction_tokens == loaded_value
    noticed = any("idle_compaction_tokens" in notice for notice in loaded.notices)
    assert noticed is (loaded_value is None)


def test_command_niceness_defaults_and_valid_range(tmp_path: Path) -> None:
    assert load_settings(home=tmp_path / "missing").settings.command_niceness == 10

    home = tmp_path / "home"
    _write(home, "[commands]\ncommand_niceness = 0\n")
    assert load_settings(home=home).settings.command_niceness == 0

    _write(home, "[commands]\ncommand_niceness = 19\n")
    assert load_settings(home=home).settings.command_niceness == 19


@pytest.mark.parametrize("value", [True, -1, 20])
def test_invalid_command_niceness_uses_default(
    tmp_path: Path, value: object
) -> None:
    home = tmp_path / "home"
    _write(home, f"[commands]\ncommand_niceness = {str(value).lower()}\n")

    loaded = load_settings(home=home)

    assert loaded.settings.command_niceness == 10
    assert any("commands.command_niceness" in notice for notice in loaded.notices)


def test_removed_fake_provider_has_clear_settings_error(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(home, 'provider = "fake"\n')

    with pytest.raises(
        SettingsError,
        match=REMOVED_PROVIDER_ERROR,
    ):
        load_settings(home=home)


def test_unknown_provider_is_rejected(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        provider = "gpt"
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    assert loaded.settings.provider is None
    assert any("provider" in notice for notice in loaded.notices)


def test_unknown_top_level_key_is_dropped_with_notice(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        unknown = "value"
        provider = "claude"
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    assert loaded.settings.provider == "claude"
    assert any("unknown" in notice for notice in loaded.notices)


def test_removed_automations_table_is_ignored(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(home, "[automations]\nenabled = true\n")

    loaded = load_settings(home=home, project_dir=None)

    assert any("automations" in notice for notice in loaded.notices)


def test_keybindings_table_is_loaded_but_reserved(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        [keybindings]
        ctrl_p = "previous"
        ctrl_n = "next"
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    assert loaded.notices == ()
    assert dict(loaded.settings.keybindings) == {
        "ctrl_p": "previous",
        "ctrl_n": "next",
    }


def test_keybindings_must_be_a_table(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        keybindings = "invalid"
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    assert dict(loaded.settings.keybindings) == {}
    assert any("keybindings" in notice for notice in loaded.notices)


def test_approval_lists_round_trip_into_policy(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        [approval]
        allow = ["read", "write"]
        deny = ["bash"]
        ask = ["edit"]
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    store = ConversationStore(tmp_path / "sessions")
    policy = ApprovalPolicy(
        store=store,
        always_allow=loaded.settings.approval_allow,
        always_deny=loaded.settings.approval_deny,
        always_ask=loaded.settings.approval_ask,
        default=ApprovalDecision.ASK,
    )
    assert policy.decide(_capability("read", {})) is ApprovalDecision.ALLOW
    assert policy.decide(_capability("write", {})) is ApprovalDecision.ALLOW
    assert policy.decide(_capability("bash", {})) is ApprovalDecision.DENY
    assert policy.decide(_capability("edit", {})) is ApprovalDecision.ASK
    assert policy.decide(_capability("other", {})) is ApprovalDecision.ASK


def test_yolo_from_settings_flows_into_approval_default(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        yolo = true
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    config = resolve(
        loaded.settings,
        cli_provider=None,
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=None,
        default_provider="codex",
    )
    assert config.yolo is True
    default = ApprovalDecision.ALLOW if config.yolo else ApprovalDecision.ASK
    assert default is ApprovalDecision.ALLOW


def test_load_returns_loaded_settings_dataclass(tmp_path: Path) -> None:
    loaded = load_settings(home=tmp_path, project_dir=None)
    assert isinstance(loaded, LoadedSettings)
    assert isinstance(loaded.settings, Settings)


def test_resolve_returns_resolved_config(tmp_path: Path) -> None:
    loaded = load_settings(home=tmp_path, project_dir=None)
    config = resolve(
        loaded.settings,
        cli_provider="codex",
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=None,
    )
    assert isinstance(config, ResolvedConfig)
    assert config.provider == "codex"


def test_project_and_global_pointing_to_same_dir_is_read_once(tmp_path: Path) -> None:
    _write(
        tmp_path,
        """
        provider = "claude"
        """,
    )
    loaded = load_settings(home=tmp_path, project_dir=tmp_path)
    assert loaded.settings.provider == "claude"
    assert loaded.notices == ()


def test_project_dot_zeta_symlink_loop_gives_notice(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(home, 'provider = "claude"\n')
    project = tmp_path / "repo" / ".zeta"
    project.parent.mkdir()
    project.symlink_to(project)
    loaded = load_settings(home=home, project_dir=project)
    assert loaded.settings.provider == "claude"
    assert len(loaded.notices) == 1
    assert "could not read" in loaded.notices[0]


@pytest.mark.parametrize("value", ["", "\n", "   \n"])
def test_empty_settings_file_is_silent(tmp_path: Path, value: str) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / SETTINGS_FILENAME).write_text(value, encoding="utf-8")
    loaded = load_settings(home=home, project_dir=None)
    assert loaded.settings == Settings()
    assert loaded.notices == ()


def test_hostile_project_cannot_grant_yolo_or_approvals(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(
        home,
        """
        provider = "claude"
        """,
    )
    _write(
        project,
        """
        yolo = true
        model = "sonnet-4.7"

        [approval]
        allow = ["bash", "write"]
        deny = ["read"]
        """,
    )
    loaded = load_settings(home=home, project_dir=project)
    # yolo and approval from the project layer are dropped completely.
    assert loaded.settings.yolo is None
    assert loaded.settings.approval_allow == ()
    assert loaded.settings.approval_deny == ()
    assert loaded.settings.approval_ask == ()
    # Safe keys from the project layer still apply.
    assert loaded.settings.model == "sonnet-4.7"
    assert loaded.settings.provider == "claude"
    # A loud warning names the file and the ignored keys.
    assert len(loaded.warnings) == 1
    warning = loaded.warnings[0]
    assert "cannot grant approvals" in warning
    assert "approval" in warning
    assert "yolo" in warning
    assert str(project / SETTINGS_FILENAME) in warning or "~/" in warning
    assert loaded.notices == ()


def test_global_layer_may_still_set_yolo_and_approvals(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(
        home,
        """
        yolo = true

        [approval]
        allow = ["read"]
        deny = ["bash"]
        """,
    )
    _write(
        project,
        """
        model = "sonnet-4.7"
        """,
    )
    loaded = load_settings(home=home, project_dir=project)
    assert loaded.warnings == ()
    assert loaded.settings.yolo is True
    assert loaded.settings.approval_allow == ("read",)
    assert loaded.settings.approval_deny == ("bash",)
    assert loaded.settings.model == "sonnet-4.7"


def test_keybindings_reject_non_string_values(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        [keybindings]
        ctrl_p = "previous"
        ctrl_n = 42
        ctrl_r = true
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    assert dict(loaded.settings.keybindings) == {"ctrl_p": "previous"}
    joined = " ".join(loaded.notices)
    assert "keybindings.ctrl_n" in joined
    assert "keybindings.ctrl_r" in joined


def test_notices_collapse_home_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "fakehome"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    home_dir = fake_home / ".zeta"
    (home_dir).mkdir()
    (home_dir / SETTINGS_FILENAME).write_text("not = valid = toml", encoding="utf-8")
    with pytest.raises(SettingsError) as error:
        load_settings(home=home_dir, project_dir=None)
    message = str(error.value)
    assert str(fake_home) not in message
    assert "~/" in message


def test_project_settings_read_from_dot_zeta(tmp_path: Path) -> None:
    """End-to-end: <project>/.zeta/settings.toml is what the project layer reads."""

    home = tmp_path / "home"
    project = tmp_path / "project"
    dot_zeta = project / ".zeta"
    _write(dot_zeta, 'model = "sonnet-4.7"\n')
    loaded = load_settings(home=home, project_dir=dot_zeta)
    assert loaded.settings.model == "sonnet-4.7"
    # A non-dot-zeta project directory sees no settings.
    plain = load_settings(home=home, project_dir=project)
    assert plain.settings.model is None


# --- ZETA-86: argument-scoped rules ---------------------------------------


def test_scoped_approval_rules_round_trip_into_policy(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        [approval]
        allow = ["bash(git status*)", "read"]
        deny = ["bash(rm *)"]
        ask = ["write(/etc/*)"]
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    assert loaded.warnings == ()
    assert loaded.notices == ()
    assert loaded.settings.approval_allow == ("bash(git status*)", "read")
    policy = ApprovalPolicy(
        store=ConversationStore(tmp_path / "sessions"),
        always_allow=loaded.settings.approval_allow,
        always_deny=loaded.settings.approval_deny,
        always_ask=loaded.settings.approval_ask,
    )
    assert policy.decide(_capability("bash", {"command": "git status -s"})) is ApprovalDecision.ALLOW
    assert policy.decide(_capability("bash", {"command": "rm -rf /"})) is ApprovalDecision.DENY
    assert policy.decide(_capability("bash", {"command": "ls"})) is ApprovalDecision.ASK
    assert policy.decide(_capability("write", {"path": "/etc/hosts"})) is ApprovalDecision.ASK
    assert policy.decide(_capability("read", {"path": "/etc/hosts"})) is ApprovalDecision.ALLOW


def test_malformed_action_rule_is_dropped_during_settings_load(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    _write(home, '[approval]\nallow = ["task(start )", "task()"]\n')

    loaded = load_settings(home=home, project_dir=None)

    assert loaded.settings.approval_allow == ()
    assert len(loaded.warnings) == 2
    assert all("invalid approval rule" in warning for warning in loaded.warnings)


def test_malformed_approval_rule_is_dropped_with_loud_warning(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(
        home,
        """
        [approval]
        allow = ["bash(git status", "read"]
        deny = ["bash()"]
        """,
    )
    loaded = load_settings(home=home, project_dir=None)
    # Only the malformed entry is dropped; the rest of the list survives.
    assert loaded.settings.approval_allow == ("read",)
    assert loaded.settings.approval_deny == ()
    assert loaded.notices == ()
    assert len(loaded.warnings) == 2
    assert "approval.allow" in loaded.warnings[0]
    assert "'bash(git status'" in loaded.warnings[0]
    assert "approval.deny" in loaded.warnings[1]
    assert "'bash()'" in loaded.warnings[1]


def test_hostile_project_cannot_grant_scoped_approvals(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(
        home,
        """
        [approval]
        deny = ["bash(rm *)"]
        """,
    )
    _write(
        project,
        """
        [approval]
        allow = ["bash(*)", "write(*)"]
        deny = []
        """,
    )
    loaded = load_settings(home=home, project_dir=project)
    assert loaded.settings.approval_allow == ()
    assert loaded.settings.approval_deny == ("bash(rm *)",)
    assert len(loaded.warnings) == 1
    assert "cannot grant approvals" in loaded.warnings[0]
    policy = ApprovalPolicy(
        always_allow=loaded.settings.approval_allow,
        always_deny=loaded.settings.approval_deny,
        always_ask=loaded.settings.approval_ask,
    )
    assert policy.decide(_capability("bash", {"command": "git status"})) is ApprovalDecision.ASK
    assert policy.decide(_capability("write", {"path": "x"})) is ApprovalDecision.ASK
    assert policy.decide(_capability("bash", {"command": "rm -rf /"})) is ApprovalDecision.DENY


def test_scoped_rules_reach_the_live_policy_through_create_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: settings -> policy -> registry subject declaration."""

    from zeta.cli.main import build_parser
    from zeta.tui.app import create_app

    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    _write(
        home,
        """
        [approval]
        allow = ["bash(git status*)", "todo(*)"]
        """,
    )
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)

    app = create_app(build_parser().parse_args(["--provider", "codex"]))

    policy = app.approval_policy
    assert policy is not None
    assert policy.decide(_capability("bash", {"command": "git status --short"})) is ApprovalDecision.ALLOW
    assert policy.decide(_capability("bash", {"command": "git push"})) is ApprovalDecision.ASK
    assert policy.decide(_capability("bash", {"cmd": "git status"})) is ApprovalDecision.ASK
    # todo declares no subject, so the scoped rule is dropped and reported.
    assert policy.decide(_capability("todo", {})) is ApprovalDecision.ASK
    assert len(policy.notices) == 1
    assert "todo(*)" in policy.notices[0]


def test_removed_compaction_setting_uses_eviction_with_notice(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(home, 'compaction = "summary"\n')
    _write(project, 'compaction = "summary"\n')

    loaded = load_settings(home=home, project_dir=project)
    config = resolve(
        loaded.settings,
        cli_provider=None,
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=None,
        default_provider="codex",
    )

    assert "settings · 'compaction' was removed; using eviction" in loaded.notices
    assert not hasattr(config, "compaction")

def test_inbox_feature_switch_defaults_on_and_can_be_disabled(tmp_path: Path) -> None:
    home = tmp_path / "home"
    assert resolve(
        load_settings(home=home).settings,
        cli_provider=None,
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=None,
        default_provider="codex",
    ).inbox_enabled is True

    _write(home, "[inbox]\nenabled = false\n")
    assert resolve(
        load_settings(home=home).settings,
        cli_provider=None,
        cli_model=None,
        cli_yolo=None,
        cli_token_budget=None,
        default_provider="codex",
    ).inbox_enabled is False


def test_agent_depth_defaults_to_three(tmp_path: Path) -> None:
    default_depth = getattr(
        load_settings(home=tmp_path / "home").settings,
        "agents_max_depth",
        None,
    )
    assert default_depth == 3


def test_agent_depth_above_hard_maximum_has_clear_error(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write(home, "[agents]\nmax_depth = 9\n")
    with pytest.raises(
        SettingsError,
        match=r"agents\.max_depth must be an integer from 0 to 5",
    ):
        load_settings(home=home)


def test_project_cannot_enable_explicit_finish(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    _write(project, "[agents]\nexplicit_finish = true\n")
    loaded = load_settings(home=home, project_dir=project)
    assert loaded.settings.agents_explicit_finish is None
    assert any("agents" in warning and "project" in warning for warning in loaded.warnings)


_OTEL_ENDPOINT_ERROR = "otel.endpoint must be an http(s) URL with a literal loopback host"


@pytest.mark.parametrize(
    ("endpoint", "accepted"),
    [
        ('"http://127.0.0.1:4318/v1/traces"', True),
        ('"https://[::1]:4318/v1/traces"', True),
        ('"http://example.com/v1/traces"', False),
        ('"http://localhost:4318/v1/traces"', False),
        ('"http://10.0.0.1:4318/v1/traces"', False),
        ('"ftp://127.0.0.1/v1/traces"', False),
        ('"http://user@127.0.0.1:4318/v1/traces"', False),
        ('"http://127.0.0.1:99999/v1/traces"', False),
        ("4318", False),
    ],
    ids=["ipv4", "ipv6", "dns", "localhost", "private", "scheme", "userinfo", "port", "integer"],
)
def test_global_otel_endpoint_is_validated_as_a_settings_error(
    tmp_path: Path, endpoint: str, accepted: bool
) -> None:
    home = tmp_path / "home"
    _write(home, f"[otel]\nendpoint = {endpoint}\n")

    if accepted:
        assert load_settings(home=home).settings.otel_endpoint == endpoint.strip('"')
        return
    # SettingsError is what every startup surface prints as a clean error, not a crash.
    with pytest.raises(SettingsError) as error:
        load_settings(home=home)
    assert str(error.value) == _OTEL_ENDPOINT_ERROR


def test_project_otel_fails_instead_of_being_ignored(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "repo" / ".zeta"
    _write(home, "")
    path = _write(project, '[otel]\nendpoint = "http://127.0.0.1:4318/v1/traces"\n')

    with pytest.raises(SettingsError) as error:
        load_settings(home=home, project_dir=project)
    assert str(error.value) == f"[otel] is global-only; remove it from {path}"


def test_tool_policy_normalization_keeps_first_occurrence_and_case(tmp_path: Path) -> None:
    (tmp_path / "settings.toml").write_text(
        'tools = [" read* ", "fetch(list)", "read*", "Read*", " fetch(list) "]\n'
        'disallowed_tools = ["fetch(write)", "read[ab]", " fetch(write) "]\n'
    )
    settings = load_settings(home=tmp_path).settings
    assert settings.tool_allow == ("read*", "fetch(list)", "Read*")
    assert settings.tool_deny == ("fetch(write)", "read[ab]")


def test_web_table_combines_ports_and_allowed_logins_and_is_global_only(tmp_path: Path) -> None:
    home, project = tmp_path / "home", tmp_path / "repo" / ".zeta"
    defaults = load_settings(home=home).settings
    assert (defaults.web_port, defaults.web_https_port, defaults.web_allowed_logins) == (8790, 9443, None)

    _write(home, '[web]\nport = 8801\nhttps_port = 9451\nallowed_logins = ["alice@example.com"]\n')
    loaded = load_settings(home=home).settings
    assert (loaded.web_port, loaded.web_https_port, loaded.web_allowed_logins) == (
        8801, 9451, ("alice@example.com",),
    )

    _write(project, "[web]\nport = 8802\n")
    with pytest.raises(SettingsError, match=r"\[web\] is global-only"):
        load_settings(home=home, project_dir=project)
