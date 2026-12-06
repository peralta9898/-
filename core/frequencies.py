"""Codon and nucleotide equilibrium-frequency estimators.

Three schemes are supported:

* ``empirical``: observed sense-codon frequencies.
* ``f1x4``: one nucleotide-frequency vector shared by all three positions.
* ``f3x4``: one nucleotide-frequency vector per codon position.
* ``uniform``: equal frequencies over sense codons.

For F1x4/F3x4, codon frequencies are products of position-specific
nucleotide frequencies, with stop codons removed and the remaining sense
codons renormalised.  This is the standard F1x4/F3x4 convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import numpy as np

from .codon_space import CodonSpace
from .genetic_code import BASES, GeneticCode, get_genetic_code, normalize_codon

FrequencyMode = Literal["empirical", "f1x4", "f3x4", "uniform", "custom"]


@dataclass(frozen=True)
class FrequencyResult:
    mode: str
    codon_frequencies: np.ndarray
    nucleotide_frequencies: np.ndarray | None = None  # (3, 4) or (4,)
    n_codons: int = 0
    pseudocount: float = 0.0

    @property
    def description(self) -> str:
        if self.mode == "empirical":
            return "经验密码子频率（来自当前数据）"
        if self.mode == "f1x4":
            return "F1x4：三个密码子位置共享一个核苷酸频率向量"
        if self.mode == "f3x4":
            return "F3x4：三个密码子位置分别估计核苷酸频率"
        if self.mode == "uniform":
            return "均匀密码子频率（仅用于演示或先验敏感性分析）"
        return "自定义密码子频率"


def _as_codons(codons_or_sequences: Iterable[str]) -> list[str]:
    """Accept either a stream of codons or codon-concatenated strings."""
    out: list[str] = []
    for item in codons_or_sequences:
        text = normalize_codon(item)
        if len(text) == 3:
            out.append(text)
        elif len(text) % 3 == 0:
            out.extend(text[i:i + 3] for i in range(0, len(text), 3))
        else:
            raise ValueError(f"无法解释长度为 {len(text)} 的密码子片段。")
    return out


def empirical_codon_frequencies(
    codons_or_sequences: Iterable[str],
    code: GeneticCode | None = None,
    pseudocount: float = 0.0,
) -> np.ndarray:
    code = code or get_genetic_code(1)
    if pseudocount < 0:
        raise ValueError("pseudocount 不得为负。")
    counts = {c: pseudocount for c in code.sense_codons}
    used = 0
    for codon in _as_codons(codons_or_sequences):
        if codon in counts:
            counts[codon] += 1.0
            used += 1
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("没有可用的有义密码子，无法估计密码子频率。")
    return np.asarray([counts[c] / total for c in code.sense_codons], dtype=float)


def positional_nucleotide_frequencies(
    codons_or_sequences: Iterable[str],
    code: GeneticCode | None = None,
    pseudocount: float = 0.0,
) -> np.ndarray:
    """Estimate a 3 x 4 array of nucleotide frequencies."""
    code = code or get_genetic_code(1)
    if pseudocount < 0:
        raise ValueError("pseudocount 不得为负。")
    counts = np.full((3, 4), float(pseudocount), dtype=float)
    base_index = {b: i for i, b in enumerate(BASES)}
    n_sense = 0
    for codon in _as_codons(codons_or_sequences):
        if codon not in code.forward_table:
            continue
        n_sense += 1
        for pos, base in enumerate(codon):
            counts[pos, base_index[base]] += 1.0
    if n_sense == 0:
        raise ValueError("没有可用的有义密码子，无法估计核苷酸频率。")
    totals = counts.sum(axis=1, keepdims=True)
    return counts / totals


def f1x4_nucleotide_frequencies(
    codons_or_sequences: Iterable[str],
    code: GeneticCode | None = None,
    pseudocount: float = 0.0,
) -> np.ndarray:
    """Return a single 4-vector, repeated conceptually across all positions."""
    pos = positional_nucleotide_frequencies(codons_or_sequences, code, pseudocount)
    # Pool over positions rather than average three rounded vectors.
    pooled = pos.sum(axis=0)
    return pooled / pooled.sum()


def codon_frequencies_from_positional(
    code: GeneticCode,
    positional: np.ndarray,
) -> np.ndarray:
    """Product codon frequencies for F1x4/F3x4, stops excluded and renormalised."""
    positional = np.asarray(positional, dtype=float)
    if positional.ndim == 1:
        if positional.shape != (4,):
            raise ValueError("核苷酸频率向量应为长度 4。")
        positional = np.tile(positional, (3, 1))
    if positional.shape != (3, 4):
        raise ValueError("核苷酸频率应为 3 x 4 或长度 4。")
    if np.any(positional < 0) or not np.all(np.isfinite(positional)):
        raise ValueError("核苷酸频率非法。")
    positional = positional / positional.sum(axis=1, keepdims=True)
    base_index = {b: i for i, b in enumerate(BASES)}
    freqs = []
    for codon in code.sense_codons:
        product = 1.0
        for pos, base in enumerate(codon):
            product *= positional[pos, base_index[base]]
        freqs.append(product)
    freqs = np.asarray(freqs, dtype=float)
    total = freqs.sum()
    if total <= 0:
        raise ValueError("F3x4 频率在去终止密码子后全部为零。")
    return freqs / total


def build_frequencies(
    codons_or_sequences: Iterable[str],
    mode: FrequencyMode = "empirical",
    code: GeneticCode | None = None,
    space: CodonSpace | None = None,
    pseudocount: float = 0.0,
    custom: Sequence[float] | None = None,
) -> FrequencyResult:
    """Build codon and nucleotide equilibrium frequencies under one scheme."""
    code = code or (space.code if space else get_genetic_code(1))
    space = space or CodonSpace(code)
    codons = list(_as_codons(codons_or_sequences))

    if mode == "uniform":
        codon_freq = space.uniform_frequencies()
        return FrequencyResult(mode, codon_freq, None, len(codons), pseudocount)
    if mode == "custom":
        if custom is None:
            raise ValueError("custom 模式需要提供 custom 频率。")
        codon_freq = space.validate_frequencies(custom)
        return FrequencyResult(mode, codon_freq, None, len(codons), pseudocount)
    if mode == "empirical":
        codon_freq = empirical_codon_frequencies(codons, code, pseudocount)
        return FrequencyResult(mode, codon_freq, None, len(codons), pseudocount)
    if mode == "f1x4":
        nuc = f1x4_nucleotide_frequencies(codons, code, pseudocount)
        codon_freq = codon_frequencies_from_positional(code, nuc)
        return FrequencyResult(mode, codon_freq, np.tile(nuc, (3, 1)), len(codons), pseudocount)
    if mode == "f3x4":
        nuc = positional_nucleotide_frequencies(codons, code, pseudocount)
        codon_freq = codon_frequencies_from_positional(code, nuc)
        return FrequencyResult(mode, codon_freq, nuc, len(codons), pseudocount)
    raise ValueError(f"未知频率模式 {mode!r}。可选: empirical, f1x4, f3x4, uniform, custom。")


def frequency_diagnostics(freq: np.ndarray) -> dict[str, float | int]:
    freq = np.asarray(freq, dtype=float)
    nz = freq[freq > 0]
    return {
        "n_states": int(freq.size),
        "n_zero_frequencies": int(np.sum(freq <= 0)),
        "min_positive": float(nz.min()) if nz.size else 0.0,
        "max": float(freq.max()) if freq.size else 0.0,
        "effective_number_of_codons": float(np.exp(-np.sum(nz * np.log(nz)))) if nz.size else 0.0,
    }
