"""Goldman-Yang 1994 codon substitution model."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .codon_space import CodonSpace
from .model_base import CodonModel
from .rate_matrix import assemble_rate_matrix, off_diagonal_exchangeability, pair_annotations

GY94_CITATION = {
    "authors": "Goldman N, Yang Z",
    "year": 1994,
    "title": "A codon-based model of nucleotide substitution for protein-coding DNA sequences",
    "journal": "Molecular Biology and Evolution",
    "volume": "11(5):725-736",
    "doi": "10.1093/oxfordjournals.molbev.a040153",
}


class GY94Model(CodonModel):
    """GY94: q_ij = pi_j * kappa^ts * omega^nonsyn for one-base changes.

    Only instantaneous single-nucleotide codon changes are permitted.
    Multiple-base differences can still arise as successive one-base jumps
    after matrix exponentiation.
    """

    name = "GY94"
    full_name = "Goldman-Yang 1994 codon model"
    citations = (GY94_CITATION,)

    def __init__(
        self,
        space: CodonSpace | None = None,
        kappa: float = 2.0,
        omega: float = 0.5,
        frequencies: Sequence[float] | None = None,
        normalization: str = "events",
    ) -> None:
        super().__init__(space=space, frequencies=frequencies, normalization=normalization)  # type: ignore[arg-type]
        if not np.isfinite(kappa) or kappa <= 0:
            raise ValueError("kappa 必须为有限正数。")
        if not np.isfinite(omega) or omega <= 0:
            raise ValueError("omega 必须为有限正数（极大似然边界可用很小的正值近似 0）。")
        self.kappa = float(kappa)
        self.omega = float(omega)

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
            "frequencies": self.frequencies,
            "normalization": self.normalization,
        }

    def _build_components_raw(self) -> dict[str, np.ndarray]:
        ann = pair_annotations(self.space)
        x = off_diagonal_exchangeability(self.space, self.kappa, self.omega)
        off = self._frequencies[None, :] * x * ann.mask(1)
        return {"Q1": off}

    def get_model_description(self) -> dict[str, Any]:
        desc = super().get_model_description()
        desc.update({
            "short_equation": "q_ij = pi_j * kappa^(transition) * omega^(nonsynonymous), d(i,j)=1",
            "parameters_explained": {
                "kappa": "转换/颠换相对速率比；kappa>1 表示转换偏好。",
                "omega": "非同义/同义相对速率比；omega<1 表示纯化选择信号，omega>1 表示正选择信号。",
                "pi_j": "目标密码子 j 的平衡频率（本实现中固定为输入频率）。",
            },
            "biological_question": "检测蛋白编码序列中转换偏好与选择压力，同时只允许逐步单碱基替换。",
            "identifiability": "固定密码子频率时，kappa 与 omega 通常可估；总体速率被标准化，不能与枝长同时识别。",
            "implemented": True,
        })
        return desc
