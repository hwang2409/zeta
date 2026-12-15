"""Closed scalar values shared by effects and lifecycle facts."""

from enum import StrEnum
from typing import Literal

ChildRefusalClass = Literal[
    "invalid_prompt", "invalid_description", "model_policy", "plan_mode",
    "invalid_max_turns", "directory_prepare", "invalid_background",
    "nesting_limit", "external_harness_selection", "backend_resolution",
    "held_backend", "mcp_setup",
]


class ResumeBranch(StrEnum):
    DEFAULT = 'default'
    EXPLICIT = 'explicit'
    CONSERVATIVE = 'conservative'
    ADOPTED = 'adopted'


class ResumeNotice(StrEnum):
    REPO_INSTRUCTIONS_IGNORED = 'repo_instructions_ignored'
    PROJECT_INSTRUCTIONS_CHANGED = 'project_instructions_changed'
    PROJECT_INSTRUCTIONS_REMOVED = 'project_instructions_removed'
    LEGACY_SKILL_INDEX = 'legacy_skill_index'
    IDENTITY_SEED_FAILED = 'identity_seed_failed'
    INSTRUCTION_BUDGET = 'instruction_budget'
    MEMORY_BUDGET = 'memory_budget'
    MEMORY_UNAVAILABLE = 'memory_unavailable'
    OTHER = 'other'
