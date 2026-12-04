"""Deterministic provider-input calibration for context estimates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .core.store._rows import ContextCalibrationRecord

_ALPHA = 0.5
_MIN_RATIO = 1.0
_MAX_RATIO = 2.0


@dataclass(frozen=True, slots=True)
class ProviderContextBudgets:
    """Provider-space limits derived from one exact request measurement."""

    trigger: int
    normal_target: int
    emergency_target: int


class ContextCalibration:
    """Smooth exact provider-request measurements into bounded context budgets."""

    def __init__(
        self,
        records: Sequence[ContextCalibrationRecord],
        *,
        provider_limit: int,
        safety_margin: float,
        normal_target_ratio: float,
        emergency_target_ratio: float,
    ) -> None:
        self._provider_limit = provider_limit
        self._safety_margin = safety_margin
        self._normal_target_ratio = normal_target_ratio
        self._emergency_target_ratio = emergency_target_ratio
        self._provider_budgets = self._compute_provider_budgets()
        self.ratio = 1.0
        self.has_measurement = False
        self.provider_token_total: int | None = None
        for record in records:
            if record.ratio is not None:
                self.ratio = min(_MAX_RATIO, max(_MIN_RATIO, record.ratio))
                self.has_measurement = True
            elif record.estimate is not None and record.actual is not None:
                self._observe(record.estimate, record.actual)

    def _compute_provider_budgets(self) -> ProviderContextBudgets:
        return ProviderContextBudgets(
            trigger=max(
                1, int(self._provider_limit * (1 - self._safety_margin))
            ),
            normal_target=max(
                1, int(self._provider_limit * self._normal_target_ratio)
            ),
            emergency_target=max(
                1, int(self._provider_limit * self._emergency_target_ratio)
            ),
        )

    @staticmethod
    def provider_input_tokens(usage: Mapping[str, Any]) -> int | None:
        total = 0
        found = False
        first = (
            usage["input_tokens"]
            if "input_tokens" in usage
            else usage.get("prompt_tokens")
        )
        if type(first) is int and first >= 0:
            total += first
            found = True
        cache_read = usage.get("cache_read_input_tokens")
        if type(cache_read) is int and cache_read >= 0:
            total += cache_read
            found = True
        cache_create = usage.get("cache_creation_input_tokens")
        if type(cache_create) is int and cache_create >= 0:
            total += cache_create
            found = True
        return total if found else None

    def calibrate(
        self,
        estimated_prompt_tokens: int,
        provider_prompt_tokens: int,
    ) -> ProviderContextBudgets:
        """Record one exact request pair and return all provider-space budgets."""

        self._observe(estimated_prompt_tokens, provider_prompt_tokens)
        self.provider_token_total = provider_prompt_tokens
        return self._provider_budgets

    @property
    def provider_budgets(self) -> ProviderContextBudgets:
        return self._provider_budgets

    def _observe(self, estimated: int, actual: int) -> None:
        if actual <= 0 or estimated <= 0:
            return
        observed = min(_MAX_RATIO, max(_MIN_RATIO, actual / estimated))
        self.ratio = (
            observed
            if not self.has_measurement
            else _ALPHA * observed + (1 - _ALPHA) * self.ratio
        )
        self.has_measurement = True

    def calibrated_tokens(self, estimated: int) -> int:
        calibrated = math.ceil(estimated * self.ratio)
        if self.provider_token_total is None:
            return calibrated
        return max(calibrated, self.provider_token_total)

    def estimator_budget(self, provider_budget: int) -> int:
        return max(1, math.floor(provider_budget / self.ratio))

    def update_provider_limit(self, provider_limit: int) -> None:
        """Change the current model limit without discarding measured calibration."""

        if provider_limit <= 0:
            raise ValueError("provider limit must be positive")
        self._provider_limit = provider_limit
        self._provider_budgets = self._compute_provider_budgets()
        self.provider_token_total = None

    def reset_provider_total(self) -> None:
        self.provider_token_total = None

    def completion_metadata(
        self, usage: Mapping[str, Any], estimated: int | None
    ) -> dict[str, Any]:
        persisted_usage = {
            key: value
            for key in (
                "input_tokens",
                "prompt_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
                "output_tokens",
                "reasoning_output_tokens",
            )
            if type(value := usage.get(key)) is int and value >= 0
        }
        metadata: dict[str, Any] = {"context_calibration_ratio": self.ratio}
        if persisted_usage:
            metadata["provider_usage"] = persisted_usage
        if estimated is not None:
            metadata["context_estimate_tokens"] = estimated
        return metadata
