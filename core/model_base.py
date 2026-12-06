"""Unified interface for all CES Pro codon-substitution models.

Every implemented model exposes the same public API:

``build_rate_matrix()``
    Instantaneous 61 x 61 generator Q.
``calculate_transition_matrix(t)``
    P(t) = exp(Q t).
``estimate_parameters(tree, sequences, ...)``
    Maximum-likelihood fitting with diagnostics.
``simulate_evolution(sequence, time, ...)``
    Gillespie or matrix-based simulation.
``get_model_description()``
    Machine-readable mathematical and biological documentation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any, Sequence

import numpy as np
from scipy.linalg import expm

from .codon_space import CodonSpace
from .rate_matrix import (
    NORMALIZATION_LABELS,
    NormalizationMethod,
    assemble_rate_matrix,
    expected_event_rate,
    expected_nucleotide_rate,
    normalize_rate_matrix,
    validate_rate_matrix,
)


class CodonModel(ABC):
    """Abstract base class shared by GY94, MG94 and CES-MNV."""

    name: str = "abstract"
    full_name: str = "Abstract codon model"
    implemented: bool = True
    citations: tuple[dict[str, Any], ...] = ()
    model_type: str = "codon"

    def __init__(
        self,
        space: CodonSpace | None = None,
        frequencies: Sequence[float] | None = None,
        normalization: NormalizationMethod = "events",
    ) -> None:
        self.space = space or CodonSpace.from_table(1)
        if normalization not in NORMALIZATION_LABELS:
            raise ValueError(f"未知标准化方法 {normalization!r}。")
        self.normalization = normalization
        if frequencies is None:
            self._frequencies = self.space.uniform_frequencies()
        else:
            self._frequencies = self.space.validate_frequencies(frequencies)
        self._matrix_cache: dict[tuple[bool, str], tuple[np.ndarray, dict[str, np.ndarray], float]] = {}
        self._transition_cache: OrderedDict[tuple[float, bool], np.ndarray] = OrderedDict()

    # ------------------------------------------------------------------
    # Frequencies and parameters
    # ------------------------------------------------------------------
    @property
    def frequencies(self) -> np.ndarray:
        return self._frequencies.copy()

    @property
    def stationary_frequencies(self) -> np.ndarray:
        """Stationary distribution assumed at the root of a phylogenetic tree."""
        return self._frequencies.copy()

    @property
    def n_states(self) -> int:
        return self.space.n_states

    @property
    def free_parameter_names(self) -> tuple[str, ...]:
        return ()

    @property
    def n_free_parameters(self) -> int:
        return len(self.free_parameter_names)

    def parameter_dict(self) -> dict[str, float]:
        return {}

    def _constructor_kwargs(self) -> dict[str, Any]:
        return {
            "space": self.space,
            "frequencies": self.frequencies,
            "normalization": self.normalization,
        }

    def clone(self, **overrides: Any) -> "CodonModel":
        kwargs = self._constructor_kwargs()
        kwargs.update(overrides)
        return type(self)(**kwargs)  # type: ignore[call-arg]

    def clear_cache(self) -> None:
        self._matrix_cache.clear()
        self._transition_cache.clear()

    # ------------------------------------------------------------------
    # Matrix construction
    # ------------------------------------------------------------------
    @abstractmethod
    def _build_components_raw(self) -> dict[str, np.ndarray]:
        """Return unnormalised off-diagonal Q1/Q2/Q3 components (diag zero)."""

    def _normalisation_divisor(self, total_q: np.ndarray) -> float:
        pi = self.stationary_frequencies
        if self.normalization == "none":
            return 1.0
        if self.normalization == "events":
            value = expected_event_rate(total_q, pi)
        else:
            value = expected_nucleotide_rate(total_q, self.space, pi)
        if not np.isfinite(value) or value <= 1e-15:
            raise ValueError("模型总替换速率不大于零，无法标准化。")
        return float(value)

    def _build_cached(
        self,
        normalize: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
        key = (bool(normalize), self.normalization if normalize else "none")
        if key in self._matrix_cache:
            q, components, divisor = self._matrix_cache[key]
            return q.copy(), {k: v.copy() for k, v in components.items()}, divisor

        raw_components = {
            key_: assemble_rate_matrix(value) for key_, value in self._build_components_raw().items()
        }
        total_off = sum(
            np.where(np.eye(self.n_states, dtype=bool), 0.0, value)
            for value in raw_components.values()
        )
        total_raw = assemble_rate_matrix(total_off)
        divisor = self._normalisation_divisor(total_raw) if normalize else 1.0
        components = {
            key_: assemble_rate_matrix(value / divisor)
            for key_, value in raw_components.items()
        }
        q = assemble_rate_matrix(total_raw / divisor)
        validate_rate_matrix(q, atol=1e-8)
        self._matrix_cache[key] = (q, components, divisor)
        return q.copy(), {k: v.copy() for k, v in components.items()}, divisor

    def build_rate_matrix(self, normalize: bool = True) -> np.ndarray:
        """Return Q, by default scaled to one expected substitution per time."""
        q, _, _ = self._build_cached(normalize)
        return q

    def component_matrices(self, normalize: bool = True) -> dict[str, np.ndarray]:
        """Return Q1/Q2/Q3 components whose sum is Q."""
        _, components, _ = self._build_cached(normalize)
        return components

    def expected_rates(self, normalize: bool = True) -> dict[str, float]:
        """Expected event and nucleotide rates under the stationary law."""
        q = self.build_rate_matrix(normalize)
        pi = self.stationary_frequencies
        return {
            "events_per_time": expected_event_rate(q, pi),
            "nucleotide_changes_per_time": expected_nucleotide_rate(q, self.space, pi),
        }

    def component_expected_events(self, normalize: bool = True) -> dict[str, float]:
        """Stationary expected number of direct Qh events per unit time."""
        components = self.component_matrices(normalize)
        pi = self.stationary_frequencies
        return {name: expected_event_rate(comp, pi) for name, comp in components.items()}

    def component_expected_nucleotides(self, normalize: bool = True) -> dict[str, float]:
        components = self.component_matrices(normalize)
        pi = self.stationary_frequencies
        return {
            name: expected_nucleotide_rate(comp, self.space, pi)
            for name, comp in components.items()
        }

    def calculate_transition_matrix(
        self,
        t: float,
        normalize: bool = True,
    ) -> np.ndarray:
        """Compute P(t)=exp(Qt) with numerical hygiene."""
        t = float(t)
        if not np.isfinite(t) or t < 0:
            raise ValueError("演化时间 t 必须为有限非负数。")
        key = (t, bool(normalize))
        if key in self._transition_cache:
            self._transition_cache.move_to_end(key)
            return self._transition_cache[key].copy()

        q = self.build_rate_matrix(normalize)
        p = expm(q * t)
        if np.min(p) < -1e-8:
            raise ValueError(f"矩阵指数出现显著负概率 ({np.min(p):.3e})。")
        p = np.clip(p, 0.0, None)
        row_sums = p.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0):
            raise ValueError("转移概率矩阵存在零行。")
        p = p / row_sums
        self._transition_cache[key] = p.copy()
        while len(self._transition_cache) > 48:
            self._transition_cache.popitem(last=False)
        return p

    # ------------------------------------------------------------------
    # User-facing operations
    # ------------------------------------------------------------------
    def estimate_parameters(
        self,
        tree: Any,
        sequences: Any,
        **kwargs: Any,
    ) -> Any:
        """Fit free model parameters to a codon alignment on a fixed tree."""
        from .parameter_estimation import fit_codon_model

        return fit_codon_model(self, tree, sequences, **kwargs)

    def simulate_evolution(
        self,
        sequence: str | Sequence[str],
        time: float,
        rng: np.random.Generator | None = None,
        method: str = "gillespie",
        **kwargs: Any,
    ) -> Any:
        """Simulate sequence evolution under this model."""
        from .evolution_simulator import simulate_sequence

        return simulate_sequence(
            model=self,
            sequence=sequence,
            time=time,
            rng=rng,
            method=method,
            **kwargs,
        )

    def get_model_description(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "full_name": self.full_name,
            "implemented": self.implemented,
            "model_type": self.model_type,
            "n_states": self.n_states,
            "state_space": "有义密码子（默认 61 个；终止密码子不作为状态）",
            "normalization": self.normalization,
            "normalization_label": NORMALIZATION_LABELS[self.normalization],
            "free_parameters": list(self.free_parameter_names),
            "parameters": self.parameter_dict(),
            "stationary_frequencies": "经验或参数化密码子频率",
            "assumptions": [
                "时间齐次、连续时间马尔可夫过程",
                "位点独立且演化参数相同（除非另建位点异质性扩展）",
                "分支长度单位为期望替换数/密码子（events 标准化时）",
                "终止密码子被排除在状态空间之外",
            ],
            "limitations": [
                "总体速率尺度与枝长不可同时识别；模型内部将总速率标准化。",
                "r2/r3 是模型中的相对同时替换倾向，不应直接解释为自然界的绝对突变率。",
                "祖先状态是概率重建，不等于已观察到的真实历史事件。",
            ],
            "citations": list(self.citations),
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n_states={self.n_states}, normalization={self.normalization!r})"
