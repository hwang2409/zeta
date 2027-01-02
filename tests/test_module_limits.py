import ast
from pathlib import Path

ROOT = Path(__file__).parents[1] / "src" / "zeta"
# the codex stream parser is a legitimate provider module at this size; bumped
# to 1250 for the ZETA-74 stall-watchdog wiring on top of the existing parser,
# and to 1255 for viewed-session history wiring in the existing TUI modules.
# Bumped to 1277 for the persistent detached writer merged in PR #676.
# Bumped for slash-command tasks in the submission pipeline (its message types
# moved to submission/messages.py to offset most of it).
# Bumped on 2026-11-12 to 1288 for the one-publication-owner seam in
# server/approval_lifecycle.py (_publish_end extracted from _finish_record and
# the _settlement_for_end helper that gives the runtime routes one owner).
# Bumped to 1508 for the bounded-payload row index and derived history sidecar.
# 1510 for the peer-lost signal in server/connections.py (ZETA-619 resume_candidates).
# 1512 for home_read_scope_v1 and state_sessions_query_v1 in server/protocol.py (ZETA-659).
# 1515 for session_close_v1 errors and feature in server/protocol.py (ZETA-659).
# 1516 for account_add_v1, account_default_v1, home_settings_model_v1, home_settings_rules_v1 in server/protocol.py (ZETA-659).
# 1518 for session_takeover_v1 and holder_unreachable in server/protocol.py (ZETA-659).
MAX_FILE_LINES = 1518
# Built-in todo state and tool modules keep their layer-specific boundaries.
# Bumped on 2026-08-27 for the dedicated TUI agent-card seam and again on
# 2026-09-06 for the ZETA-77 external tool discovery seam.
# Bumped on 2026-09-10 for the ZETA-103 fd-anchored session-file safety seam,
# on 2026-10-09 for the stdlib-only migration-plan seam shipped over SSH, and
# on 2026-11-03 for the explicit child-lifecycle seam, and on 2026-11-06 for
# the stored-format gate shared by every persistent writer, and on 2026-11-09
# for the child-history observer store seam, and on 2026-11-12 to 24 for the
# core/store delivery-fold seam (_delivery_fold.py owns the notification /
# prompt / receipt relations as one immutable fold; p08b-2), and to 25 for the
# server/session_visibility.py owner (one rule for session reads and resume).
# The ZETA-111 schema generator lives in its own server/protocol_schema/ package.
# 26 for server/handlers/resources/: one module per negotiated feature family, and
# openai_account_import_v1 (ZETA-1) joined session_compact (ZETA-602).
# 27 for resume_candidates_v1 (ZETA-619): the first-screen resume choice in serve.
# 28 when durable roles (ZETA-629) server/role_hosting.py met the web client server/web.py;
# role_hosting stays in server/ so the session-controller structure test keeps guarding its retire call.
MAX_FILES_PER_DIRECTORY = 28


def test_module_limits() -> None:
    oversized = [
        f"{path.relative_to(ROOT)}: {len(path.read_text(encoding='utf-8').splitlines())} lines"
        for path in ROOT.rglob("*.py")
        if "__pycache__" not in path.parts
        and len(path.read_text(encoding="utf-8").splitlines()) > MAX_FILE_LINES
    ]
    crowded = []
    for directory in (ROOT, *[path for path in ROOT.rglob("*") if path.is_dir()]):
        if "__pycache__" in directory.parts:
            continue
        count = sum(
            1
            for path in directory.glob("*.py")
            if "__pycache__" not in path.parts
        )
        if count > MAX_FILES_PER_DIRECTORY:
            crowded.append(f"{directory.relative_to(ROOT)}: {count} files")
    assert not oversized and not crowded, "\n".join(oversized + crowded)


def test_notification_wake_ownership_is_typed() -> None:
    notifications = (ROOT / "agent" / "notifications.py").read_text(encoding="utf-8")
    assert "def start_notification_wake" not in notifications
    pipeline = ast.parse(
        (ROOT / "submission" / "pipeline.py").read_text(encoding="utf-8")
    )
    wake = next(
        node
        for node in ast.walk(pipeline)
        if isinstance(node, ast.FunctionDef)
        and node.name == "start_notification_wake"
    )
    assert [argument.arg for argument in wake.args.args] == ["self"]
    assert isinstance(wake.returns, ast.Constant)
    assert wake.returns.value is None
