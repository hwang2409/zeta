"""The one serve projection of resident budget ceilings: null on the wire, max limit in storage.

A client that negotiates ``resident_budget_ceiling_v1`` sends and receives
``null`` for "no ceiling". Every other client keeps the pre-feature shapes and
never receives the stored max-limit value in a resident field.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from ..core.session_tree_budget import NO_CEILING

FEATURE = "resident_budget_ceiling_v1"
_RESIDENT_FEATURE = "resident_health_v1"
_BUDGET = "session_tree_budget"
_WINDOW = "session_tree_budget_window"


def canonical_create_params(features: Collection[str], params: dict[str, Any]) -> dict[str, Any]:
    """Map null ceilings of a resident create body to the stored max limit, before any identity digest."""
    window = params.get(_WINDOW)
    budget = params.get(_BUDGET)
    if FEATURE not in features or type(window) is not dict or "assignment_limit" not in window:
        return params
    canonical = dict(params)
    canonical[_WINDOW] = _canonical_window(window)
    if type(budget) is dict:
        canonical[_BUDGET] = {key: NO_CEILING if value is None else value for key, value in budget.items()}
    return canonical


def canonical_set_budget(budget: Mapping[str, Any]) -> dict[str, Any]:
    """Map null ceilings of a ``session_tree_budget_set`` resident body to the stored max limit."""
    limits = budget["limits"]
    return {
        "limits": {key: NO_CEILING if value is None else value for key, value in limits.items()}
        if type(limits) is dict else limits,
        "window": _canonical_window(budget["window"]),
    }


def _canonical_window(window: Any) -> Any:
    if type(window) is not dict or window.get("assignment_limit", 0) is not None:
        return window
    return {**window, "assignment_limit": NO_CEILING}


def _reads_assignments(features: Collection[str]) -> bool:
    """The ceiling feature requires resident health, so either one lets a client read ``assignments``."""
    return _RESIDENT_FEATURE in features or FEATURE in features


def _assignments(value: Mapping[str, Any], features: Collection[str]) -> dict[str, Any] | None:
    if value["limit"] != NO_CEILING:
        return dict(value)
    if FEATURE not in features:
        return None
    return {**value, "limit": None, "remaining": None}


def window(value: Mapping[str, Any], features: Collection[str]) -> dict[str, Any]:
    """A budget window that may carry ``assignments``, shaped for one client."""
    shaped = {key: item for key, item in value.items() if key != "assignments"}
    if "assignments" in value and _reads_assignments(features):
        assignments = _assignments(value["assignments"], features)
        if assignments is not None:
            shaped["assignments"] = assignments
    return shaped


def committed(value: Mapping[str, Any], features: Collection[str]) -> dict[str, Any]:
    """A set result or config-changed event; ``assignments`` only for ceiling-aware clients."""
    shaped = dict(value)
    if shaped.get(_WINDOW) is not None:
        shaped[_WINDOW] = window(shaped[_WINDOW], features if FEATURE in features else ())
    return shaped


def conflict_window(policy: Mapping[str, Any], assignment_limit: int | None, features: Collection[str]) -> dict:
    """A window-conflict policy, naming the current resident assignment limit when this client can read it."""
    if assignment_limit is None or not _reads_assignments(features):
        return dict(policy)
    if assignment_limit == NO_CEILING:
        return {**policy, "assignment_limit": None} if FEATURE in features else dict(policy)
    return {**policy, "assignment_limit": assignment_limit}


def health(value: Mapping[str, Any], features: Collection[str]) -> dict[str, Any] | None:
    """A resident health snapshot for one client; None when it cannot be shown without the feature."""
    shaped = dict(value)
    deferred = shaped.pop("deferred_assignments", 0)
    assignments = dict(shaped["assignments"])
    tokens = dict(shaped["tokens"])
    uncapped = assignments["limit"] == NO_CEILING or tokens["limit"] == NO_CEILING
    if FEATURE not in features:
        return None if uncapped else shaped
    for row in (assignments, tokens):
        if row["limit"] == NO_CEILING:
            row["limit"] = row["remaining"] = None
    return {**shaped, "assignments": assignments, "tokens": tokens, "deferred_assignments": deferred}
