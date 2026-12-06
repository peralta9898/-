"""Convenience factory for models, frequency schemes and comparison sets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .codon_space import CodonSpace
from .frequencies import FrequencyMode, FrequencyResult, build_frequencies
from .genetic_code import GeneticCode, get_genetic_code
from .model_base import CodonModel
from .model_gy94 import GY94Model
from .model_mg94 import MG94Model
from .model_mnv import CESMNVModel


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    family: str
    levels: tuple[int, ...]
    description: str
    frequency_mode: str = "empirical"


MODEL_SPECS: dict[str, ModelSpec] = {
    "A": ModelSpec(
        "A", "Model A：仅单碱基 (CES-Q1)", "CES-MNV", (1,),
        "只允许 Q1 直接事件；双/三碱基差异只能通过连续单碱基事件产生。", "empirical",
    ),
    "B": ModelSpec(
        "B", "Model B：单碱基 + 双碱基 (CES-Q12)", "CES-MNV", (1, 2),
        "在 Q1 基础上加入 Q2 直接双碱基跳跃。", "empirical",
    ),
    "C": ModelSpec(
        "C", "Model C：单碱基 + 双碱基 + 三碱基 (CES-MNV)", "CES-MNV", (1, 2, 3),
        "完整 CES-MNV，包含 Q1/Q2/Q3 三类直接事件。", "empirical",
    ),
    "D": ModelSpec(
        "D", "Model D：经典 GY94", "GY94", (1,),
        "Goldman-Yang 1994，仅单碱基直接替换，使用完整密码子频率。", "empirical",
    ),
    "E": ModelSpec(
        "E", "Model E：经典 MG94", "MG94", (1,),
        "Muse-Gaut 1994，靶核苷酸频率参数化与乘积平衡频率。", "f3x4",
    ),
}


def _codon_stream(alignment_or_codons: Any) -> list[str]:
    """Extract a flat stream of sense codons from common inputs."""
    if alignment_or_codons is None:
        raise ValueError("必须提供密码子比对或密码子列表以估计频率。")
    if hasattr(alignment_or_codons, "codons"):
        return [str(c) for c in np.asarray(alignment_or_codons.codons).ravel() if str(c) != "---"]
    if isinstance(alignment_or_codons, str):
        text = alignment_or_codons
        return [text[i:i + 3] for i in range(0, len(text) - 2, 3)]
    if isinstance(alignment_or_codons, dict):
        out: list[str] = []
        for value in alignment_or_codons.values():
            text = "".join(str(value).split())
            out.extend(text[i:i + 3] for i in range(0, len(text) - 2, 3))
        return out
    out = []
    for item in alignment_or_codons:
        text = "".join(str(item).split())
        if len(text) == 3:
            out.append(text)
        else:
            out.extend(text[i:i + 3] for i in range(0, len(text) - 2, 3))
    return out


def build_frequency_result(
    alignment_or_codons: Any,
    mode: FrequencyMode = "empirical",
    table_id: int = 1,
    pseudocount: float = 0.0,
    custom: Sequence[float] | None = None,
) -> FrequencyResult:
    code = get_genetic_code(table_id)
    space = CodonSpace(code)
    codons = _codon_stream(alignment_or_codons)
    return build_frequencies(codons, mode=mode, code=code, space=space, pseudocount=pseudocount, custom=custom)


def _mg_nucleotide_frequencies(freq_result: FrequencyResult, space: CodonSpace) -> np.ndarray:
    if freq_result.nucleotide_frequencies is not None:
        nuc = np.asarray(freq_result.nucleotide_frequencies, dtype=float)
        if nuc.ndim == 2 and nuc.shape == (3, 4):
            return nuc
    # Derive per-position marginals from codon frequencies for empirical or
    # uniform modes.  MG94 then uses those marginals to define its product
    # equilibrium, which is the defining constraint of the model.
    from .model_mg94 import _marginal_nucleotide_frequencies

    return _marginal_nucleotide_frequencies(space, freq_result.codon_frequencies)


def make_model(
    family: str,
    alignment_or_codons: Any,
    *,
    table_id: int = 1,
    kappa: float = 2.0,
    omega: float = 0.5,
    r2: float | None = None,
    r3: float | None = None,
    frequency_mode: str | None = None,
    normalization: str = "events",
    pseudocount: float = 0.0,
    custom_frequencies: Sequence[float] | None = None,
    nucleotide_exchangeability: np.ndarray | None = None,
) -> CodonModel:
    """Build a model with frequencies estimated from the supplied data."""
    key = family.upper() if isinstance(family, str) else str(family)
    if key in MODEL_SPECS:
        spec = MODEL_SPECS[key]
        family = spec.family
        if r2 is None and spec.family == "CES-MNV":
            r2 = 0.05 if 2 in spec.levels else 0.0
        if r3 is None and spec.family == "CES-MNV":
            r3 = 0.002 if 3 in spec.levels else 0.0
        mode = frequency_mode or spec.frequency_mode
    else:
        mode = frequency_mode or ("f3x4" if family.upper() == "MG94" else "empirical")

    if r2 is None:
        r2 = 0.05
    if r3 is None:
        r3 = 0.002
    code: GeneticCode = get_genetic_code(table_id)
    space = CodonSpace(code)
    freq = build_frequency_result(
        alignment_or_codons,
        mode=mode,  # type: ignore[arg-type]
        table_id=table_id,
        pseudocount=pseudocount,
        custom=custom_frequencies,
    )
    upper = str(family).upper()
    if upper == "GY94":
        return GY94Model(
            space=space, kappa=kappa, omega=omega,
            frequencies=freq.codon_frequencies, normalization=normalization,
        )
    if upper == "MG94":
        return MG94Model(
            space=space, kappa=kappa, omega=omega,
            nucleotide_frequencies=_mg_nucleotide_frequencies(freq, space),
            normalization=normalization,
        )
    if upper in ("CES", "CES-MNV", "CES_MNV", "MNV"):
        return CESMNVModel(
            space=space, kappa=kappa, omega=omega, r1=1.0, r2=r2, r3=r3,
            frequencies=freq.codon_frequencies,
            normalization=normalization,
            nucleotide_exchangeability=nucleotide_exchangeability,
        )
    raise ValueError(f"未知模型族 {family!r}。支持: CES-MNV, GY94, MG94，或 A-E 预设。")


def make_comparison_models(
    alignment_or_codons: Any,
    *,
    table_id: int = 1,
    kappa: float = 2.0,
    omega: float = 0.5,
    normalization: str = "events",
    pseudocount: float = 0.0,
    keys: Sequence[str] = ("A", "B", "C", "D", "E"),
) -> dict[str, CodonModel]:
    models = {}
    for key in keys:
        spec = MODEL_SPECS.get(str(key).upper())
        if spec is None:
            raise ValueError(f"未知模型预设 {key!r}。")
        models[spec.key] = make_model(
            spec.key,
            alignment_or_codons,
            table_id=table_id,
            kappa=kappa,
            omega=omega,
            normalization=normalization,
            pseudocount=pseudocount,
        )
    return models


def model_parameter_count(
    model: CodonModel,
    *,
    count_frequencies: bool = True,
) -> int:
    """Parameter count for information criteria.

    With ``count_frequencies=True`` the frequency parameters estimated from
    the data before fitting are counted.  For GY94/CES empirical codon
    frequencies this is n_states-1; for MG94 it is 3*(4-1)=9 because the
    equilibrium is a product of three position-specific nucleotide vectors.
    """
    k = model.n_free_parameters
    if count_frequencies:
        if isinstance(model, MG94Model):
            k += 9
        else:
            k += model.n_states - 1
    return int(k)
