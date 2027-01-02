"""Deterministic provider-input calibration for context estimates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .core.store._rows import ContextCalibrationRecord
from .protocol.usage import PERSISTED_USAGE_KEYS

_ALPHA = 0.5
_MIN_RATIO = 0.3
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
        self.ratio = 1.0
        self.has_measurement = False
        self.provider_token_total: int | None = None
        # the provider the ratio was measured on; None until bound or when the
        # newest record predates stored providers
        self.provider: str | None = None
        for record in records:
            if record.ratio is not None:
                self.ratio = min(_MAX_RATIO, max(_MIN_RATIO, record.ratio))
                self.has_measurement = True
                self.provider = record.provider
            elif record.estimate is not None and record.actual is not None:
                self._observe(record.estimate, record.actual)
                self.provider = record.provider

    def calibrate(
        self,
        estimated_prompt_tokens: int,
        provider_prompt_tokens: int,
    ) -> ProviderContextBudgets:
        """Record one exact request pair and return all provider-space budgets."""

        self._observe(estimated_prompt_tokens, provider_prompt_tokens)
        self.provider_token_total = provider_prompt_tokens
        return self.provider_budgets

    def calibrate_overflow(
        self,
        estimated_prompt_tokens: int,
        provider_prompt_tokens: int | None,
    ) -> ProviderContextBudgets:
        """Tighten calibration immediately after a provider context overflow."""

        if provider_prompt_tokens and provider_prompt_tokens > 0:
            if estimated_prompt_tokens > 0:
                observed = min(
                    _MAX_RATIO,
                    max(_MIN_RATIO, provider_prompt_tokens / estimated_prompt_tokens),
                )
                self.ratio = max(self.ratio, observed)
                self.has_measurement = True
            self.provider_token_total = provider_prompt_tokens
        elif self.ratio < 1.0:
            self.ratio = 1.0
            self.has_measurement = True
        return self.provider_budgets

    @property
    def provider_budgets(self) -> ProviderContextBudgets:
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
        self.provider_token_total = None

    def bind_provider(self, provider: object) -> None:
        """Bind the calibration to the provider that will serve the next request.

        A ratio measured on another provider (or on an unknown one, when below
        1.0) does not transfer: it is lifted to at least 1.0 and marked
        unmeasured, so the first observation on this provider replaces it.
        """

        if not isinstance(provider, str) or not provider:
            return
        if provider != self.provider and (
            self.provider is not None or self.ratio < 1.0
        ):
            self.ratio = max(self.ratio, 1.0)
            self.has_measurement = False
            self.provider_token_total = None
        self.provider = provider

    def reset_provider_total(self) -> None:
        self.provider_token_total = None

    def completion_metadata(
        self, usage: Mapping[str, Any], estimated: int | None
    ) -> dict[str, Any]:
        persisted_usage = {
            key: value
            for key in PERSISTED_USAGE_KEYS
            if type(value := usage.get(key)) is int and value >= 0
        }
        metadata: dict[str, Any] = {"context_calibration_ratio": self.ratio}
        if self.provider is not None:
            metadata["context_calibration_provider"] = self.provider
        if persisted_usage:
            metadata["provider_usage"] = persisted_usage
        if estimated is not None:
            metadata["context_estimate_tokens"] = estimated
        return metadata
