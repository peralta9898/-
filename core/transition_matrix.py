"""Matrix-based evolution and exact expected direct-event counts."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import expm
from scipy.stats import chisquare

from .gillespie import GillespieSimulator
from .model_base import CodonModel


def state_distribution(model: CodonModel, start_codon: str, time: float) -> np.ndarray:
    idx = model.space.index(start_codon)
    return model.calculate_transition_matrix(time)[idx].copy()


def sample_codon(
    model: CodonModel,
    start_codon: str,
    time: float,
    rng: np.random.Generator,
) -> str:
    dist = state_distribution(model, start_codon, time)
    idx = int(rng.choice(model.n_states, p=dist))
    return model.space.codon(idx)


def sample_sequence(
    model: CodonModel,
    sequence: str | Sequence[str],
    time: float,
    rng: np.random.Generator | int | None = None,
) -> tuple[list[str], np.ndarray]:
    """Sample each site independently from its row of P(t)."""
    from .gillespie import parse_codon_sequence

    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    codons = parse_codon_sequence(sequence, model.space)
    p = model.calculate_transition_matrix(time)
    final: list[str] = []
    probs: list[np.ndarray] = []
    for codon in codons:
        idx = model.space.index(codon)
        probs.append(p[idx].copy())
        final.append(model.space.codon(int(rng.choice(model.n_states, p=p[idx]))))
    return final, np.asarray(probs)


def expected_direct_event_counts(
    model: CodonModel,
    start_codon: str,
    time: float,
) -> dict[str, float]:
    """Exact expected counts of direct Q1/Q2/Q3 jumps over [0, t].

    For each component h, x_h(t) = integral_0^t exp(Qs) v_h ds, where
    v_h(i) is the total rate of direct h-jumps out of state i.  A block
    matrix exponential evaluates this without path sampling.
    """
    t = float(time)
    if t < 0 or not np.isfinite(t):
        raise ValueError("演化时间必须为有限非负数。")
    start = model.space.index(start_codon)
    if t == 0:
        return {"Q1": 0.0, "Q2": 0.0, "Q3": 0.0, "total": 0.0}
    q = model.build_rate_matrix(normalize=True)
    components = model.component_matrices(normalize=True)
    n = model.n_states
    out: dict[str, float] = {}
    for level in ("Q1", "Q2", "Q3"):
        comp = components.get(level)
        if comp is None:
            out[level] = 0.0
            continue
        off = comp.copy()
        np.fill_diagonal(off, 0.0)
        v = off.sum(axis=1)
        block = np.zeros((n + 1, n + 1), dtype=float)
        block[:n, :n] = q
        block[:n, n] = v
        exp_block = expm(block * t)
        out[level] = float(max(0.0, exp_block[start, n]))
    out["total"] = float(out["Q1"] + out["Q2"] + out["Q3"])
    return out


def expected_sequence_event_counts(
    model: CodonModel,
    codons: Sequence[str],
    time: float,
) -> dict[str, float]:
    totals = {"Q1": 0.0, "Q2": 0.0, "Q3": 0.0, "total": 0.0}
    for codon in codons:
        counts = expected_direct_event_counts(model, codon, time)
        for key in totals:
            totals[key] += counts[key]
    return totals


def gillespie_vs_matrix(
    model: CodonModel,
    start_codon: str,
    time: float,
    n_replicates: int = 2000,
    rng: np.random.Generator | int | None = None,
) -> dict[str, object]:
    """Compare empirical Gillespie frequencies with P(t) for one codon."""
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    n_replicates = int(n_replicates)
    if n_replicates < 10:
        raise ValueError("n_replicates 至少为 10。")
    theoretical = state_distribution(model, start_codon, time)
    simulator = GillespieSimulator(model, rng=rng)
    counts = np.zeros(model.n_states, dtype=int)
    for _ in range(n_replicates):
        trajectory = simulator.simulate_codon(start_codon, time)
        counts[model.space.index(trajectory.final_codon)] += 1
    empirical = counts / n_replicates
    tv = 0.5 * float(np.abs(empirical - theoretical).sum())
    max_abs = float(np.max(np.abs(empirical - theoretical)))
    active = theoretical > 0
    expected = theoretical[active] * n_replicates
    chi2_stat = None
    p_value = None
    if expected.size >= 2 and np.all(expected >= 5) and np.sum(counts[active]) > 0:
        try:
            test = chisquare(counts[active], f_exp=expected)
            chi2_stat = float(test.statistic)
            p_value = float(test.pvalue)
        except ValueError:
            pass
    return {
        "start_codon": start_codon,
        "time": float(time),
        "n_replicates": n_replicates,
        "theoretical": theoretical,
        "empirical": empirical,
        "counts": counts,
        "tv_distance": tv,
        "max_abs_deviation": max_abs,
        "chi2_statistic": chi2_stat,
        "chi2_p_value": p_value,
        "chi2_note": (
            "卡方检验仅在所有有效状态期望频数 >= 5 时计算。"
            if p_value is not None
            else "由于期望频数过低或状态过多，未使用卡方渐近检验；请参考总变差距离。"
        ),
    }
