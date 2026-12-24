"""Bounded wire request shared by child and orchestrator worktree callers."""

from . import NAME

MAX_WORKTREE_NAME_BYTES = 255
MAX_BRANCH_BYTES = 1024


def canonical_wire_worktree(value: object) -> dict[str, str]:
    if type(value) is not dict:
        raise ValueError("worktree must be an object with name, base, and optional branch")
    keys = value.keys()
    if not ({"name", "base"} <= keys <= {"name", "base", "branch"}):
        raise ValueError("worktree must be an object with name, base, and optional branch")
    name = value["name"]
    base = value["base"]
    branch = value.get("branch", name)
    if not all(type(item) is str and item.strip() for item in (name, base, branch)):
        raise ValueError("worktree name, base, and branch must be nonempty strings")
    try:
        name_bytes = name.encode("utf-8")
        base_bytes = base.encode("utf-8")
        branch_bytes = branch.encode("utf-8")
    except UnicodeError:
        raise ValueError("worktree fields must be strict UTF-8") from None
    if len(name_bytes) > MAX_WORKTREE_NAME_BYTES or not NAME.fullmatch(name):
        raise ValueError(f"bad worktree name {name!r}")
    if len(base_bytes) > MAX_BRANCH_BYTES or "\x00" in base or base != base.strip():
        raise ValueError(f"bad worktree base {base!r}")
    if len(branch_bytes) > MAX_BRANCH_BYTES or "\x00" in branch or branch != branch.strip():
        raise ValueError(f"bad worktree branch {branch!r}")
    return {"name": name, "base": base, "branch": branch}
