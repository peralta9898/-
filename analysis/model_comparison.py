"""Model comparison with AIC/BIC and boundary-aware likelihood-ratio tests.

``n`` in BIC requires an explicit decision.  CES Pro defaults to the number
of codon columns because the likelihood is a product over alignment sites
conditional on the tree.  Codon columns are not statistically independent
draws from a single distribution when a phylogeny is present, so BIC is a
heuristic here and the choice of n is always recorded and reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2

from core.model_base import CodonModel
from core.model_factory import MODEL_SPECS, make_model, model_parameter_count
from core.parameter_estimation import ParameterEstimate, fit_codon_model
from core.tree import TreeNode

from .sequence_analysis import CodonAlignment

FREE_PARAMETERS: dict[str, tuple[str, ...]] = {
    "A": ("kappa", "omega"),
    "B": ("kappa", "omega", "r2_over_r1"),
    "C": ("kappa", "omega", "r2_over_r1", "r3_over_r1"),
    "D": ("kappa", "omega"),
    "E": ("kappa", "omega"),
}


@dataclass
class ModelFitRecord:
    key: str
    label: str
    model_name: str
    estimate: ParameterEstimate
    k_substitution: int
    k_frequency: int
    n_obs: int
    log_likelihood: float
    aic: float
    bic: float
    aicc: float | None
    delta_aic: float = 0.0
    delta_bic: float = 0.0
    akaike_weight: float = 0.0
    bic_weight: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def k_total(self) -> int:
        return self.k_substitution + self.k_frequency

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "model_name": self.model_name,
            "k_substitution": self.k_substitution,
            "k_frequency": self.k_frequency,
            "k_total": self.k_total,
            "n_obs": self.n_obs,
            "log_likelihood": self.log_likelihood,
            "AIC": self.aic,
            "BIC": self.bic,
            "AICc": self.aicc,
            "delta_AIC": self.delta_aic,
            "delta_BIC": self.delta_bic,
            "Akaike_weight": self.akaike_weight,
            "BIC_weight": self.bic_weight,
            "convergence": self.estimate.convergence,
            "identifiable": self.estimate.identifiable,
            "identifiability_status": self.estimate.identifiability_status,
            "parameters": dict(self.estimate.parameters),
            "standard_errors": dict(self.estimate.standard_errors),
            "boundary_parameters": list(self.estimate.boundary_parameters),
            "notes": list(self.notes),
        }


@dataclass
class ModelComparisonResult:
    records: dict[str, ModelFitRecord]
    table: pd.DataFrame
    n_obs: int
    n_obs_definition: str
    count_frequencies: bool
    lrt: dict[str, dict[str, float | int | str]] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)
    alignment_summary: dict[str, Any] = field(default_factory=dict)

    def best(self, criterion: str = "BIC") -> ModelFitRecord:
        key = "bic" if criterion.upper() == "BIC" else "aic"
        return min(self.records.values(), key=lambda r: getattr(r, key))

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_obs": self.n_obs,
            "n_obs_definition": self.n_obs_definition,
            "count_frequencies": self.count_frequencies,
            "records": {k: v.to_dict() for k, v in self.records.items()},
            "lrt": self.lrt,
            "caveats": list(self.caveats),
            "alignment_summary": self.alignment_summary,
            "table": self.table.to_dict(orient="records"),
        }


def _n_obs(alignment: CodonAlignment, definition: str) -> int:
    if definition == "sites":
        return alignment.n_sites
    if definition == "patterns":
        return int(alignment.site_patterns()[1].size)
    if definition == "taxa_x_sites":
        return alignment.n_taxa * alignment.n_sites
    raise ValueError("n_obs_definition 必须为 sites、patterns 或 taxa_x_sites。")


def information_criteria(log_likelihood: float, k: int, n: int) -> dict[str, float | None]:
    aic = 2.0 * k - 2.0 * log_likelihood
    bic = k * np.log(n) - 2.0 * log_likelihood if n > 0 else float("nan")
    aicc = aic + (2.0 * k * (k + 1) / (n - k - 1)) if n > k + 1 else None
    return {"AIC": float(aic), "BIC": float(bic), "AICc": float(aicc) if aicc is not None else None}


def information_weights(values: Mapping[str, float]) -> dict[str, float]:
    finite = {k: float(v) for k, v in values.items() if np.isfinite(v)}
    if not finite:
        return {k: float("nan") for k in values}
    minimum = min(finite.values())
    rel = {k: np.exp(-0.5 * (v - minimum)) for k, v in finite.items()}
    total = sum(rel.values())
    return {k: (rel.get(k, 0.0) / total if total else float("nan")) for k in values}


def boundary_lrt_p_value(statistic: float, n_boundary_parameters: int = 1) -> float:
    """p-value under the chi-bar-square mixture for boundary parameters.

    For q parameters tested at a boundary, the null distribution is
    sum_{j=0}^q C(q,j) 2^-q chi2_j.  For positive statistics the point mass
    at zero does not contribute.
    """
    if statistic <= 0:
        return 1.0
    q = int(n_boundary_parameters)
    if q < 1:
        return float(chi2.sf(statistic, 1))
    p = 0.0
    for j in range(1, q + 1):
        weight = float(_comb(q, j) / (2 ** q))
        p += weight * float(chi2.sf(statistic, j))
    return min(1.0, max(0.0, p))


def _comb(n: int, k: int) -> int:
    from math import comb

    return comb(n, k)


def nested_likelihood_ratio_test(
    reduced_log_likelihood: float,
    full_log_likelihood: float,
    *,
    n_boundary_parameters: int = 1,
    df: int | None = None,
) -> dict[str, float | int | str]:
    stat = 2.0 * (full_log_likelihood - reduced_log_likelihood)
    stat = max(0.0, float(stat))
    if df is None:
        df = n_boundary_parameters
    p = boundary_lrt_p_value(stat, n_boundary_parameters) if n_boundary_parameters > 0 else float(chi2.sf(stat, df))
    return {
        "LR_statistic": stat,
        "df": int(df),
        "boundary_parameters": int(n_boundary_parameters),
        "p_value": float(p),
        "null_distribution": (
            f"chi-bar-square mixture (q={n_boundary_parameters})"
            if n_boundary_parameters > 0
            else f"chi2({df})"
        ),
        "note": "r=0 位于参数空间边界，未使用普通卡方近似。" if n_boundary_parameters else "",
    }


def fit_model_set(
    alignment: CodonAlignment,
    tree: TreeNode,
    *,
    keys: Sequence[str] = ("A", "B", "C", "D", "E"),
    n_starts: int = 3,
    seed: int = 2026,
    maxiter: int = 400,
    count_frequencies: bool = True,
    n_obs_definition: str = "sites",
    estimate_standard_errors: bool = True,
    pseudocount: float = 0.0,
    progress_callback: Any | None = None,
) -> ModelComparisonResult:
    """Fit a user-selected set of nested/classical models to one alignment."""
    n_obs = _n_obs(alignment, n_obs_definition)
    records: dict[str, ModelFitRecord] = {}
    for key in keys:
        key = str(key).upper()
        if key not in MODEL_SPECS:
            raise ValueError(f"未知模型 {key!r}。")
        spec = MODEL_SPECS[key]
        if progress_callback:
            progress_callback(key, spec.label)
        model = make_model(
            key, alignment, table_id=alignment.space.code.table_id,
            kappa=2.0, omega=0.5, normalization="events", pseudocount=pseudocount,
        )
        estimate = fit_codon_model(
            model, tree, alignment,
            free_parameters=FREE_PARAMETERS[key],
            n_starts=n_starts, seed=seed, maxiter=maxiter,
            estimate_standard_errors=estimate_standard_errors,
        )
        k_sub = len(FREE_PARAMETERS[key])
        k_freq = model_parameter_count(model, count_frequencies=True) - model.n_free_parameters if count_frequencies else 0
        k_total = k_sub + k_freq
        ic = information_criteria(estimate.log_likelihood, k_total, n_obs)
        notes = []
        if key == "A":
            notes.append("Model A 与 Model D 在相同密码子频率下数学上等价，可作为实现一致性对照。")
        if key == "B":
            notes.append("相对于 A，r2/r1 位于参数边界 0，应使用边界混合卡方或参数自助检验。")
        if key == "C":
            notes.append("相对于 B，r3/r1 位于参数边界 0，应使用边界混合卡方或参数自助检验。")
        if estimate.boundary_parameters:
            notes.append("边界参数：" + ", ".join(estimate.boundary_parameters) + "；Wald 标准误不适用。")
        if not estimate.identifiable:
            notes.append("参数估计未被判为可识别/稳定，不能把点估计当作精确值。")
        records[key] = ModelFitRecord(
            key=key,
            label=spec.label,
            model_name=model.name,
            estimate=estimate,
            k_substitution=k_sub,
            k_frequency=int(k_freq),
            n_obs=n_obs,
            log_likelihood=float(estimate.log_likelihood),
            aic=float(ic["AIC"]),
            bic=float(ic["BIC"]),
            aicc=ic["AICc"],
            notes=notes,
        )

    aic_values = {k: r.aic for k, r in records.items()}
    bic_values = {k: r.bic for k, r in records.items()}
    aic_weights = information_weights(aic_values)
    bic_weights = information_weights(bic_values)
    best_aic = min(aic_values.values())
    best_bic = min(bic_values.values())
    for key, record in records.items():
        record.delta_aic = float(record.aic - best_aic)
        record.delta_bic = float(record.bic - best_bic)
        record.akaike_weight = float(aic_weights[key])
        record.bic_weight = float(bic_weights[key])

    lrt: dict[str, dict[str, float | int | str]] = {}
    if "A" in records and "B" in records:
        lrt["A_vs_B"] = nested_likelihood_ratio_test(
            records["A"].log_likelihood, records["B"].log_likelihood,
            n_boundary_parameters=1, df=1,
        )
    if "B" in records and "C" in records:
        lrt["B_vs_C"] = nested_likelihood_ratio_test(
            records["B"].log_likelihood, records["C"].log_likelihood,
            n_boundary_parameters=1, df=1,
        )
    if "A" in records and "C" in records:
        lrt["A_vs_C"] = nested_likelihood_ratio_test(
            records["A"].log_likelihood, records["C"].log_likelihood,
            n_boundary_parameters=2, df=2,
        )

    caveats = [
        "AIC/BIC 仅比较在同一数据、同一树、同一标准化方式下拟合的模型。",
        f"BIC 的 n 定义为 {n_obs_definition} = {n_obs}；系统发生数据中密码子位点并非独立样本，BIC 只能作为启发式证据。",
        "分支长度固定为用户提供的树；本比较不重新估计枝长，也不比较不同拓扑的似然。",
        "r2=0、r3=0 位于参数空间边界，嵌套检验使用 chi-bar-square 混合分布，而非普通卡方。",
        "参数可识别性受数据量、树长、密码子频率和多位点差异数量影响；报告必须保留边界诊断。",
        "不同频率参数化（经验密码子频率 vs MG94 的乘积频率）意味着 AIC/BIC 的复杂度惩罚不同。",
    ]
    table = comparison_dataframe(records)
    return ModelComparisonResult(
        records=records,
        table=table,
        n_obs=n_obs,
        n_obs_definition=n_obs_definition,
        count_frequencies=count_frequencies,
        lrt=lrt,
        caveats=caveats,
        alignment_summary={
            "n_taxa": alignment.n_taxa,
            "n_sites": alignment.n_sites,
            "n_patterns": int(alignment.site_patterns()[1].size),
            "source": alignment.source,
            "data_type": "synthetic" if alignment.is_synthetic else "real/user",
        },
    )


def comparison_dataframe(records: Mapping[str, ModelFitRecord]) -> pd.DataFrame:
    rows = []
    for key, r in records.items():
        rows.append({
            "Model": key,
            "模型": r.label,
            "lnL": r.log_likelihood,
            "k_sub": r.k_substitution,
            "k_freq": r.k_frequency,
            "k_total": r.k_total,
            "n": r.n_obs,
            "AIC": r.aic,
            "BIC": r.bic,
            "AICc": r.aicc,
            "ΔAIC": r.delta_aic,
            "ΔBIC": r.delta_bic,
            "Akaike权重": r.akaike_weight,
            "BIC权重": r.bic_weight,
            "收敛": r.estimate.convergence,
            "可识别": r.estimate.identifiable,
            "识别状态": r.estimate.identifiability_status,
            "κ": r.estimate.parameters.get("kappa"),
            "ω": r.estimate.parameters.get("omega"),
            "r2/r1": r.estimate.parameters.get("r2_over_r1"),
            "r3/r1": r.estimate.parameters.get("r3_over_r1"),
        })
    return pd.DataFrame(rows)
