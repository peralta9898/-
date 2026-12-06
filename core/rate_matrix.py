"""Shared rate-matrix algebra for codon models."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from .codon_space import CodonSpace
from .genetic_code import BASES
from .mutation_classifier import is_transition

NormalizationMethod = Literal["events", "nucleotides", "none"]

NORMALIZATION_LABELS = {
    "events": "单位时间期望替换事件数",
    "nucleotides": "单位时间期望核苷酸替换数",
    "none": "不标准化（原始速率）",
}


@dataclass(frozen=True)
class PairAnnotations:
    """Vectorised annotations for every ordered codon pair."""

    distance: np.ndarray
    n_transitions: np.ndarray
    n_transversions: np.ndarray
    synonymous: np.ndarray
    positions: tuple[tuple[int, ...], ...]

    def mask(self, distance: int) -> np.ndarray:
        return self.distance == distance


@lru_cache(maxsize=8)
def _pair_annotations_for_table(table_id: int) -> PairAnnotations:
    space = CodonSpace.from_table(table_id)
    n = space.n_states
    distance = np.zeros((n, n), dtype=int)
    n_ts = np.zeros((n, n), dtype=int)
    n_tv = np.zeros((n, n), dtype=int)
    synonymous = np.zeros((n, n), dtype=bool)
    positions: list[tuple[int, ...]] = [(0,) * 0 for _ in range(n * n)]
    for i, a in enumerate(space.codons):
        aa_a = space.code.codon_to_amino_acid(a)
        for j, b in enumerate(space.codons):
            if i == j:
                continue
            diffs = tuple(k for k, (x, y) in enumerate(zip(a, b)) if x != y)
            distance[i, j] = len(diffs)
            positions[i * n + j] = diffs
            ts = sum(is_transition(a[k], b[k]) for k in diffs)
            n_ts[i, j] = ts
            n_tv[i, j] = len(diffs) - ts
            synonymous[i, j] = aa_a == space.code.codon_to_amino_acid(b)
    return PairAnnotations(distance, n_ts, n_tv, synonymous, tuple(positions))


def pair_annotations(space: CodonSpace) -> PairAnnotations:
    """Return cached pair annotations for a codon space's NCBI table."""
    return _pair_annotations_for_table(int(space.code.table_id))


def off_diagonal_exchangeability(
    space: CodonSpace,
    kappa: float,
    omega: float,
    nucleotide_exchangeability: np.ndarray | None = None,
) -> np.ndarray:
    """Symmetric exchangeability factor for every codon pair.

    ``X_ij = kappa^(#transitions) * omega^(nonsynonymous) * B_ij`` for
    i != j, where B is an optional symmetric 4 x 4 nucleotide
    exchangeability matrix.  The factor is symmetric, so multiplying by
    target-codon frequencies yields a reversible Q matrix.
    """
    if kappa <= 0 or not np.isfinite(kappa):
        raise ValueError("kappa 必须为有限正数。")
    if omega < 0 or not np.isfinite(omega):
        raise ValueError("omega 必须为有限非负数。")
    ann = pair_annotations(space)
    x = np.power(kappa, ann.n_transitions.astype(float))
    x = x * np.power(omega, ann.synonymous.astype(float))
    if nucleotide_exchangeability is not None:
        b = np.asarray(nucleotide_exchangeability, dtype=float)
        if b.shape != (4, 4):
            raise ValueError("nucleotide_exchangeability 必须为 4 x 4。")
        if not np.allclose(b, b.T, rtol=1e-9, atol=1e-12):
            raise ValueError("nucleotide_exchangeability 必须对称以保持可逆性。")
        if np.any(b <= 0) or not np.all(np.isfinite(b)):
            raise ValueError("nucleotide_exchangeability 必须为有限正数。")
        base_idx = {base: k for k, base in enumerate(BASES)}
        for i, a in enumerate(space.codons):
            for j, c in enumerate(space.codons):
                if i == j:
                    continue
                factor = 1.0
                for k, (xbase, ybase) in enumerate(zip(a, c)):
                    if xbase != ybase:
                        factor *= b[base_idx[xbase], base_idx[ybase]]
                x[i, j] *= factor
    np.fill_diagonal(x, 0.0)
    return x


def assemble_rate_matrix(
    off_diagonal: np.ndarray,
) -> np.ndarray:
    """Set diagonal entries so each row sums to zero."""
    q = np.asarray(off_diagonal, dtype=float).copy()
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError("速率矩阵必须为方阵。")
    if not np.all(np.isfinite(q)):
        raise ValueError("速率矩阵包含非有限值。")
    # Treat the input as an off-diagonal rate matrix.  This lets callers pass
    # a complete Q when summing/reassembling components.
    np.fill_diagonal(q, 0.0)
    if np.any(q < -1e-14):
        raise ValueError("速率矩阵的非对角元素不得为负。")
    q = np.clip(q, 0.0, None)
    np.fill_diagonal(q, -q.sum(axis=1))
    return q


def expected_event_rate(q: np.ndarray, pi: np.ndarray) -> float:
    pi = np.asarray(pi, dtype=float)
    off = np.asarray(q, dtype=float).copy()
    np.fill_diagonal(off, 0.0)
    return float(np.dot(pi, off.sum(axis=1)))


def expected_nucleotide_rate(q: np.ndarray, space: CodonSpace, pi: np.ndarray) -> float:
    ann = pair_annotations(space)
    pi = np.asarray(pi, dtype=float)
    off = np.asarray(q, dtype=float).copy()
    np.fill_diagonal(off, 0.0)
    return float(np.dot(pi, (off * ann.distance).sum(axis=1)))


def normalize_rate_matrix(
    q: np.ndarray,
    space: CodonSpace,
    pi: np.ndarray,
    method: NormalizationMethod = "events",
) -> tuple[np.ndarray, float]:
    """Normalise Q to one expected event or nucleotide change per unit time.

    Returns ``(Q_scaled, denominator)``.  With ``method='none'`` the original
    matrix is returned with denominator 1.
    """
    if method == "none":
        return np.asarray(q, dtype=float).copy(), 1.0
    if method == "events":
        denominator = expected_event_rate(q, pi)
    elif method == "nucleotides":
        denominator = expected_nucleotide_rate(q, space, pi)
    else:
        raise ValueError(f"未知标准化方法 {method!r}。")
    if not np.isfinite(denominator) or denominator <= 1e-15:
        raise ValueError("速率矩阵的期望替换率不大于零，无法标准化。")
    return np.asarray(q, dtype=float) / denominator, float(denominator)


def validate_rate_matrix(q: np.ndarray, atol: float = 1e-9) -> None:
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ValueError("Q 必须为方阵。")
    if not np.all(np.isfinite(q)):
        raise ValueError("Q 包含 NaN 或无穷值。")
    off = q.copy()
    np.fill_diagonal(off, 0.0)
    if np.any(off < -atol):
        raise ValueError("Q 的非对角元素为负。")
    if not np.allclose(q.sum(axis=1), 0.0, atol=atol):
        raise ValueError("Q 的每一行之和必须为零。")
    if np.any(np.diag(q) > atol):
        raise ValueError("Q 的对角线元素必须非正。")
