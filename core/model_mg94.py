"""Muse-Gaut 1994 codon model (MG94).

MG94 is implemented with the target-nucleotide-frequency formulation:
for a single-base change at codon position k,

    q_ij = pi_{j_k}^{(k)} * kappa^(transition) * omega^(nonsynonymous),

where pi^{(k)} is the equilibrium frequency of the *target* nucleotide at
position k.  The implied codon equilibrium is

    pi_ij... = product_k pi^{(k)}_{base_k} / Z,

with stop codons excluded.  This is the key difference from GY94, which
uses the full target-codon frequency pi_j and can encode arbitrary codon
usage.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .codon_space import CodonSpace
from .frequencies import codon_frequencies_from_positional
from .genetic_code import BASES
from .model_base import CodonModel
from .rate_matrix import assemble_rate_matrix, off_diagonal_exchangeability, pair_annotations

MG94_CITATION = {
    "authors": "Muse SV, Gaut BS",
    "year": 1994,
    "title": "A likelihood approach for comparing synonymous and nonsynonymous nucleotide substitution rates, with application to the chloroplast genome",
    "journal": "Molecular Biology and Evolution",
    "volume": "11(5):715-724",
    "doi": "10.1093/oxfordjournals.molbev.a040152",
}


class MG94Model(CodonModel):
    name = "MG94"
    full_name = "Muse-Gaut 1994 codon model"
    citations = (MG94_CITATION,)

    def __init__(
        self,
        space: CodonSpace | None = None,
        kappa: float = 2.0,
        omega: float = 0.5,
        nucleotide_frequencies: np.ndarray | None = None,
        frequencies: Sequence[float] | None = None,
        normalization: str = "events",
    ) -> None:
        space = space or CodonSpace.from_table(1)
        if not np.isfinite(kappa) or kappa <= 0:
            raise ValueError("kappa 必须为有限正数。")
        if not np.isfinite(omega) or omega <= 0:
            raise ValueError("omega 必须为有限正数。")
        if nucleotide_frequencies is None:
            if frequencies is None:
                nuc = np.full((3, 4), 0.25, dtype=float)
            else:
                nuc = _marginal_nucleotide_frequencies(
                    space, space.validate_frequencies(frequencies)
                )
        else:
            nuc = np.asarray(nucleotide_frequencies, dtype=float)
            if nuc.ndim == 1:
                nuc = np.tile(nuc.reshape(4), (3, 1))
            if nuc.shape != (3, 4):
                raise ValueError("nucleotide_frequencies 应为 3 x 4 或长度 4。")
            if np.any(nuc < 0) or not np.all(np.isfinite(nuc)):
                raise ValueError("nucleotide_frequencies 包含非法值。")
            row_sums = nuc.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0):
                raise ValueError("每个密码子位置的核苷酸频率之和必须为正。")
            nuc = nuc / row_sums
        self.nucleotide_frequencies = nuc
        codon_freq = codon_frequencies_from_positional(space.code, nuc)
        super().__init__(space=space, frequencies=codon_freq, normalization=normalization)  # type: ignore[arg-type]
        self.kappa = float(kappa)
        self.omega = float(omega)
        # Base frequencies are now the product equilibrium; keep them explicit.
        self._frequencies = codon_freq

    @property
    def free_parameter_names(self) -> tuple[str, ...]:
        return ("kappa", "omega")

    def parameter_dict(self) -> dict[str, float]:
        return {"kappa": self.kappa, "omega": self.omega}

    def _constructor_kwargs(self) -> dict[str, Any]:
        return {
            "space": self.space,
            "kappa": self.kappa,
            "omega": self.omega,
            "nucleotide_frequencies": self.nucleotide_frequencies.copy(),
            "normalization": self.normalization,
        }

    def _build_components_raw(self) -> dict[str, np.ndarray]:
        ann = pair_annotations(self.space)
        n = self.space.n_states
        off = np.zeros((n, n), dtype=float)
        x = off_diagonal_exchangeability(self.space, self.kappa, self.omega)
        base_index = {b: i for i, b in enumerate(BASES)}
        for i, source in enumerate(self.space.codons):
            for j, target in enumerate(self.space.codons):
                if ann.distance[i, j] != 1:
                    continue
                pos = int(ann.positions[i * n + j][0])
                target_base = target[pos]
                off[i, j] = self.nucleotide_frequencies[pos, base_index[target_base]] * x[i, j]
        return {"Q1": off}

    def get_model_description(self) -> dict[str, Any]:
        desc = super().get_model_description()
        desc.update({
            "short_equation": "q_ij = pi_(j_k)^(k) * kappa^(transition) * omega^(nonsynonymous), d(i,j)=1",
            "parameters_explained": {
                "kappa": "转换/颠换相对速率比。",
                "omega": "非同义/同义相对速率比。",
                "pi_(j_k)^(k)": "第 k 个密码子位置上目标核苷酸的平衡频率。",
            },
            "equilibrium": "密码子平衡频率为三个位置核苷酸频率的乘积，终止密码子剔除后重新归一化。",
            "difference_from_gy94": "MG94 用位置特异的靶核苷酸频率；GY94 用完整的靶密码子频率。",
            "biological_question": "以更简约的核苷酸突变过程描述密码子演化，适合核苷酸组成偏差明显的数据。",
            "identifiability": "kappa、omega 与 3x4 核苷酸频率共同决定平衡频率；固定频率时通常可估。",
            "implemented": True,
        })
        return desc


def _marginal_nucleotide_frequencies(space: CodonSpace, codon_freq: np.ndarray) -> np.ndarray:
    """Per-position marginals implied by supplied codon frequencies."""
    out = np.zeros((3, 4), dtype=float)
    base_index = {b: i for i, b in enumerate(BASES)}
    for i, codon in enumerate(space.codons):
        for pos, base in enumerate(codon):
            out[pos, base_index[base]] += codon_freq[i]
    out = out / out.sum(axis=1, keepdims=True)
    return out
