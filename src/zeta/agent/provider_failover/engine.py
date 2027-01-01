"""Deciding, the pure step of continuous child failover (ZETA-630).

A held or refused child asks the machine-wide pool for the next account: first
the current model on its other accounts, then the rest of its model class from
there. ``plan`` names the pool queries for one cause; ``decide`` turns the pool's
answer into a ``Move`` (same model, other account), a ``Switch`` (another model),
or ``Exhausted`` (no account for any model). Nothing here reads a file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from ...accounts.pool import Choice
from ...accounts.registry import AccountId

# an account this child left less than this long ago is not a target (no A -> B -> A flapping)
FLAP_GUARD_SECONDS = 600.0
type Cause = Literal["usage_limit", "account_limit", "login_required", "model_unavailable"]
CAUSES: frozenset[str] = frozenset({"usage_limit", "account_limit", "login_required", "model_unavailable"})


@dataclass(frozen=True, slots=True)
class Move:
    account: AccountId
    model: str


@dataclass(frozen=True, slots=True)
class Switch:
    account: AccountId
    model: str


@dataclass(frozen=True, slots=True)
class Exhausted:
    models: tuple[str, ...]


type Step = Move | Switch | Exhausted


@dataclass(frozen=True, slots=True)
class Query:
    """One ``AccountPool.choose`` call: models in order, accounts to skip."""

    models: tuple[str, ...]
    exclude: frozenset[AccountId]


def class_walk(class_models: Sequence[str] | None, current: str) -> tuple[str, ...]:
    """The current model, then the class from there (wrapping); only it when not a class member."""
    if not class_models or current not in class_models:
        return (current,)
    index = list(class_models).index(current)
    return (*class_models[index:], *class_models[:index])


def plan(
    cause: Cause, walk: Sequence[str], held: AccountId | None, left: Mapping[AccountId, float], now: float,
    *, exclude_held: bool = True,
) -> tuple[Query, ...]:
    """The pool queries for one Deciding pass, in order; the first answer wins.

    A limit or a refused login blocks the held account for every model. A model
    refusal blocks only that model there: the held account may still serve the
    next class model.
    """
    recent = frozenset(account for account, at in left.items() if now - at < FLAP_GUARD_SECONDS)
    blocked = recent | ({held} if held is not None and exclude_held else set())
    if cause != "model_unavailable":
        return (Query(tuple(walk), blocked),)
    current, rest = tuple(walk[:1]), tuple(walk[1:])
    return tuple(query for query in (Query(current, blocked), Query(rest, recent)) if query.models)


def decide(current_model: str, choice: Choice | None, walk: Sequence[str]) -> Step:
    if choice is None:
        return Exhausted(tuple(walk))
    if choice.model == current_model:
        return Move(choice.account, choice.model)
    return Switch(choice.account, choice.model)
