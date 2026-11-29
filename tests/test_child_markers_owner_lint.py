"""Only ``ChildMarkers`` writes a store's child-marker map, and every memory-only write has a merge rule.

Three lost updates came from code that replaced or changed the map outside one owner
(#1664 install, a same-field drop at install, ``update_agent_child_turns`` lost at the next
spawn). The fix for any finding is the same: write markers through ``ChildMarkers``.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).parents[1] / "src" / "zeta"
OWNER = Path("core") / "store" / "_session_state.py"
MAP_NAMES = {"_agent_children", "_dirty_agent_children"}
MUTATORS = {"pop", "popitem", "update", "clear", "setdefault", "add", "discard", "remove", "__setitem__", "__delitem__"}
FIX = "write markers through ChildMarkers (src/zeta/core/store/_session_state.py)"

# Every ChildMarkers method that changes the map, with how the other copy learns of it.
OWNER_WRITERS = {
    "__init__": ("init", "empty map"),
    "_set": ("primitive", "journals the key on a durable writer"),
    "put": ("published", "the caller publishes under the same append lock"),
    "delete": ("published", "the caller publishes under the same append lock"),
    "take_publish": ("publish", "takes the dirty keys for _write_session_state"),
    "publish_failed": ("publish", "restores the state the file still holds"),
    "reconcile_stored": ("merge", "reload: the file decides keys; _join keeps memory-only values"),
    "install": ("merge", "per key _join of a durable writer's changes"),
    "note_turns": ("memory-only", "turns_used, merged as max by _join on reload and install"),
}
# Store code allowed to call a memory-only ChildMarkers write, with the field and its merge rule.
MEMORY_ONLY_CALLERS = {
    ("note_turns", "update_agent_child_turns"): "turns_used: max on reload and install",
}


def _map_attribute(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and node.attr in MAP_NAMES


def _owner_escapes(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether the owner is used other than ``<x>._child_markers.<method>(...)`` or its construction."""

    if isinstance(node, ast.Constant):
        return node.value == "_child_markers"
    if not (isinstance(node, ast.Attribute) and node.attr == "_child_markers"):
        return False
    parent = parents.get(node)
    if isinstance(node.ctx, ast.Store):
        return not (
            isinstance(parent, ast.Assign)
            and isinstance(parent.value, ast.Call)
            and isinstance(parent.value.func, ast.Name)
            and parent.value.func.id == "ChildMarkers"
        )
    if isinstance(parent, ast.Attribute) and parent.value is node:
        call = parents.get(parent)
        return not (isinstance(call, ast.Call) and call.func is parent)
    return True


def _outside_owner(tree: ast.AST, where: str) -> list[str]:
    found: list[str] = []
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def flag(node: ast.AST, what: str) -> None:
        found.append(f"{where}:{node.lineno}: {what}; {FIX}")

    for node in ast.walk(tree):
        if _owner_escapes(node, parents):
            flag(node, "the ChildMarkers owner escapes (alias, argument, getattr, or bound method); "
                 "call its methods on <store>._child_markers directly so the lint sees each write")
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if _map_attribute(node) or (isinstance(node, ast.Subscript) and _map_attribute(node.value)):
                flag(node, "direct write to the child-marker map")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in MUTATORS and _map_attribute(func.value):
                flag(node, f"mutating call .{func.attr}() on the child-marker map")
            elif (
                isinstance(func, ast.Name)
                and func.id in {"setattr", "delattr"}
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in MAP_NAMES
            ):
                flag(node, f"{func.id}() of the child-marker map")
        elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            for item in node.elts:
                if isinstance(item, ast.Constant) and item.value in MAP_NAMES:
                    flag(item, "the child-marker map in a field list (a whole-map patch or install)")
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "_child_markers"
        ):
            flag(node, f"private ChildMarkers state ._child_markers.{node.attr}")
    return found


def _owner_methods(tree: ast.AST, where: str) -> list[str]:
    found: list[str] = []
    for cls in ast.walk(tree):
        if not (isinstance(cls, ast.ClassDef) and cls.name == "ChildMarkers"):
            continue
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            writes = any(
                (isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del))
                 and (_map_attribute(node) or (isinstance(node, ast.Subscript) and _map_attribute(node.value))))
                or (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and ((node.func.attr in MUTATORS and _map_attribute(node.func.value))
                         or node.func.attr == "_set"))
                for node in ast.walk(method)
            )
            if writes and method.name not in OWNER_WRITERS:
                found.append(
                    f"{where}:{method.lineno}: ChildMarkers.{method.name} writes the map without a rule; "
                    "add it to OWNER_WRITERS with how the other copy merges it (published, or a _join rule)"
                )
    return found


def _store_callers(tree: ast.AST, where: str) -> list[str]:
    found: list[str] = []
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = [node for node in ast.walk(function) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
        publishes = any(call.func.attr == "_write_session_state" for call in calls)
        for call in calls:
            receiver = call.func.value
            if not (isinstance(receiver, ast.Attribute) and receiver.attr == "_child_markers"):
                continue
            name = call.func.attr
            kind = OWNER_WRITERS.get(name, ("read", ""))[0]
            if kind == "published" and not publishes:
                found.append(
                    f"{where}:{call.lineno}: {function.name} calls ChildMarkers.{name} without "
                    "_write_session_state; publish in the same function"
                )
            elif kind == "publish" and function.name != "_write_session_state":
                found.append(f"{where}:{call.lineno}: ChildMarkers.{name} outside _write_session_state")
            elif kind == "memory-only" and (name, function.name) not in MEMORY_ONLY_CALLERS:
                found.append(
                    f"{where}:{call.lineno}: {function.name} is a new memory-only writer (ChildMarkers.{name}); "
                    "publish instead, or add it to MEMORY_ONLY_CALLERS with its field and merge rule"
                )
    return found


def child_marker_violations(root: Path = SRC) -> list[str]:
    found: list[str] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        tree = ast.parse(path.read_text(), str(path))
        if relative == OWNER:
            found += _owner_methods(tree, str(relative))
            # The rest of the owner's module is store code like any other.
            tree = ast.Module(
                body=[node for node in tree.body if not (isinstance(node, ast.ClassDef) and node.name == "ChildMarkers")],
                type_ignores=[],
            )
        found += _outside_owner(tree, str(relative))
        found += _store_callers(tree, str(relative))
    return found


def test_only_child_markers_writes_the_child_marker_map() -> None:
    assert child_marker_violations() == []


def test_the_lint_flags_each_kind_of_writer(tmp_path) -> None:
    (tmp_path / "core" / "store").mkdir(parents=True)
    (tmp_path / "core" / "store" / "_session_state.py").write_text(
        "class ChildMarkers:\n"
        "    def note_turns(self, key, turns):\n        self._set(key, {})\n"
        "    def bump(self, key):\n        self._agent_children[key] = {}\n"
        "class Mixin:\n"
        "    def leak(self):\n        self._agent_children = {}\n"
    )
    (tmp_path / "store.py").write_text(
        "FIELDS = ('_agent_counter', '_agent_children')\n"
        "class Store:\n"
        "    def load(self, state):\n        self._agent_children = state\n"
        "    def finish(self, key):\n        self._agent_children.pop(key)\n        del self._agent_children[key]\n"
        "    def install(self, value):\n        setattr(self, '_agent_children', value)\n"
        "    def register(self, key, marker):\n        self._child_markers.put(key, marker)\n"
        "    def tick(self, key):\n        self._child_markers.note_turns(key, 1)\n"
        "    def peek(self):\n        return self._child_markers._agent_children\n"
        "    def alias(self, key):\n        m = self._child_markers\n        m.put(key, {})\n"
        "    def helper(self, key):\n        bump(self._child_markers, key)\n"
        "    def dynamic(self, key):\n        getattr(self, '_child_markers').note_turns(key, 1)\n"
        "    def bound(self, key):\n        put = self._child_markers.put\n"
        "    def build(self):\n        self._child_markers = ChildMarkers()\n"
        "    def reads(self, key):\n        return self._child_markers.get(key)\n"
    )
    lines = {line.split(": ", 1)[0]: line for line in child_marker_violations(tmp_path)}
    assert sorted(lines) == sorted(
        [
            "core/store/_session_state.py:4",
            "core/store/_session_state.py:8",
            "store.py:1",
            "store.py:4",
            "store.py:6",
            "store.py:7",
            "store.py:9",
            "store.py:11",
            "store.py:13",
            "store.py:15",
            "store.py:17",
            "store.py:20",
            "store.py:22",
            "store.py:24",
        ]
    ), lines
    assert "bump writes the map without a rule" in lines["core/store/_session_state.py:4"]
    assert "new memory-only writer" in lines["store.py:13"]
    assert FIX in lines["store.py:4"]
    assert all("owner escapes" in lines[f"store.py:{line}"] for line in (17, 20, 22, 24))
