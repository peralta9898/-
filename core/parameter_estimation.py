"""Maximum-likelihood parameter estimation with explicit diagnostics.

The implementation fits substitution parameters on a fixed user-supplied
tree.  Codon (or nucleotide) equilibrium frequencies are held fixed at the
values supplied by the model; they are not re-estimated here.  Overall rate
is normalised, so kappa, omega and relative r2/r1, r3/r1 are identifiable
only relative to branch lengths and each other.

Uncertainty is reported only when a numerical Hessian is well-behaved.  For
parameters at a boundary (notably r2=0 or r3=0), ordinary Wald standard
errors are not interpreted as valid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Mapping

import numpy as np
from scipy.optimize import minimize

from .likelihood import TreeLikelihood, coerce_alignment
from .model_base import CodonModel
from .model_gy94 import GY94Model
from .model_mg94 import MG94Model
from .model_mnv import CESMNVModel
from .tree import TreeNode, ensure_tree


@dataclass
class ParameterEstimate:
    model_name: str
    parameters: dict[str, float]
    log_likelihood: float
    n_parameters: int
    convergence: bool
    message: str
    optimizer: str = "L-BFGS-B"
    n_starts: int = 1
    start_values: list[dict[str, float]] = field(default_factory=list)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    standard_errors: dict[str, float | None] = field(default_factory=dict)
    ci95: dict[str, tuple[float, float] | None] = field(default_factory=dict)
    correlation: dict[str, dict[str, float]] = field(default_factory=dict)
    boundary_parameters: list[str] = field(default_factory=list)
    identifiable: bool = False
    identifiability_status: str = "not_evaluated"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    data_summary: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    hessian: np.ndarray | None = None
    covariance: np.ndarray | None = None
    fitted_model: CodonModel | None = field(default=None, repr=False)

    def to_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        out = {
            "model_name": self.model_name,
            "parameters": dict(self.parameters),
            "log_likelihood": float(self.log_likelihood),
            "n_parameters": int(self.n_parameters),
            "convergence": bool(self.convergence),
            "message": self.message,
            "optimizer": self.optimizer,
            "n_starts": int(self.n_starts),
            "start_values": [dict(v) for v in self.start_values],
            "bounds": {k: list(v) for k, v in self.bounds.items()},
            "standard_errors": dict(self.standard_errors),
            "ci95": {k: (list(v) if v is not None else None) for k, v in self.ci95.items()},
            "correlation": {k: dict(v) for k, v in self.correlation.items()},
            "boundary_parameters": list(self.boundary_parameters),
            "identifiable": bool(self.identifiable),
            "identifiability_status": self.identifiability_status,
            "diagnostics": _jsonable(self.diagnostics),
            "data_summary": _jsonable(self.data_summary),
            "elapsed_seconds": float(self.elapsed_seconds),
        }
        if include_arrays:
            out["hessian"] = self.hessian.tolist() if self.hessian is not None else None
            out["covariance"] = self.covariance.tolist() if self.covariance is not None else None
        return out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "kappa": (0.01, 100.0),
    "omega": (1e-5, 100.0),
    "r2_over_r1": (0.0, 50.0),
    "r3_over_r1": (0.0, 50.0),
}


def _initial_values(model: CodonModel) -> dict[str, float]:
    if isinstance(model, CESMNVModel):
        r1 = model.r1 if model.r1 > 0 else 1.0
        return {
            "kappa": model.kappa,
            "omega": model.omega,
            "r2_over_r1": model.r2 / r1,
            "r3_over_r1": model.r3 / r1,
        }
    if isinstance(model, (GY94Model, MG94Model)):
        return {"kappa": model.kappa, "omega": model.omega}
    return {name: float(getattr(model, name)) for name in model.free_parameter_names}


def _model_with_values(model: CodonModel, values: Mapping[str, float]) -> CodonModel:
    if isinstance(model, CESMNVModel):
        return model.clone(
            kappa=float(values["kappa"]),
            omega=float(values["omega"]),
            r1=1.0,
            r2=float(values["r2_over_r1"]),
            r3=float(values["r3_over_r1"]),
        )
    if isinstance(model, (GY94Model, MG94Model)):
        return model.clone(kappa=float(values["kappa"]), omega=float(values["omega"]))
    return model  # pragma: no cover


def _build_bounds(names: tuple[str, ...], overrides: Mapping[str, tuple[float, float]] | None) -> list[tuple[float, float]]:
    out = []
    for name in names:
        if overrides and name in overrides:
            lo, hi = overrides[name]
        else:
            lo, hi = DEFAULT_BOUNDS.get(name, (0.0, 1000.0))
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f"参数 {name} 的边界非法: {(lo, hi)}。")
        out.append((float(lo), float(hi)))
    return out


def _numerical_hessian(func: Callable[[np.ndarray], float], x: np.ndarray) -> np.ndarray:
    """Central finite-difference Hessian of a scalar function."""
    k = x.size
    h = np.maximum(1e-4, np.abs(x) * 1e-4)
    hessian = np.zeros((k, k), dtype=float)
    f0 = func(x)
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = h[i]
        fp = func(x + ei)
        fm = func(x - ei)
        hessian[i, i] = (fp - 2.0 * f0 + fm) / (h[i] ** 2)
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = h[j]
            fpp = func(x + ei + ej)
            fpm = func(x + ei - ej)
            fmp = func(x - ei + ej)
            fmm = func(x - ei - ej)
            value = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
            hessian[i, j] = value
            hessian[j, i] = value
    return hessian


def _observed_difference_counts(alignment, space) -> dict[str, int]:
    states = alignment.states
    counts = {"compared_sites": 0, "observed_h1": 0, "observed_h2": 0, "observed_h3": 0}
    codons = space.codons
    for i in range(states.shape[0]):
        for j in range(i + 1, states.shape[0]):
            for site in range(states.shape[1]):
                a, b = int(states[i, site]), int(states[j, site])
                if a < 0 or b < 0:
                    continue
                counts["compared_sites"] += 1
                if a == b:
                    continue
                h = sum(x != y for x, y in zip(codons[a], codons[b]))
                counts[f"observed_h{h}"] += 1
    return counts


def fit_codon_model(
    model: CodonModel,
    tree: TreeNode | str,
    sequences: Any,
    *,
    free_parameters: tuple[str, ...] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    n_starts: int = 3,
    seed: int = 2026,
    maxiter: int = 400,
    estimate_standard_errors: bool = True,
) -> ParameterEstimate:
    """Fit free parameters of ``model`` by maximum likelihood.

    The model's frequencies must already be set appropriately for the data.
    A convenience is provided when the model uses uniform frequencies and
    the caller has not made a deliberate frequency choice: pass a model
    built with :func:`core.model_factory.make_model`.
    """
    started = perf_counter()
    tree = ensure_tree(tree)
    alignment = coerce_alignment(sequences, model, tree)
    name_set = tuple(free_parameters) if free_parameters is not None else tuple(model.free_parameter_names)
    if not name_set:
        raise ValueError("该模型没有可估计的自由参数。")
    initial = _initial_values(model)
    for name in name_set:
        if name not in initial:
            raise ValueError(f"未知自由参数 {name!r}。支持: {list(initial)}")
    bound_list = _build_bounds(name_set, bounds)
    rng = np.random.default_rng(seed)

    cache: dict[tuple[float, ...], TreeLikelihood] = {}

    def evaluate(x: np.ndarray, cache_it: bool = False) -> float:
        clipped = np.asarray(x, dtype=float)
        key = tuple(np.round(clipped, 10))
        if cache_it and key in cache:
            return cache[key].log_likelihood
        values = {name: float(clipped[i]) for i, name in enumerate(name_set)}
        try:
            fitted = _model_with_values(model, {**initial, **values})
            likelihood = TreeLikelihood(tree, alignment, fitted)
        except Exception:
            return -1e100
        if cache_it:
            cache[key] = likelihood
        return float(likelihood.log_likelihood)

    starts = [_initial_values_for_fit(model, name_set, bound_list)]
    for _ in range(max(0, n_starts - 1)):
        starts.append(_random_start(name_set, bound_list, rng))

    best_x: np.ndarray | None = None
    best_f = -np.inf
    best_result = None
    start_records = []
    for x0 in starts:
        start_records.append({name: float(x0[i]) for i, name in enumerate(name_set)})
        result = minimize(
            lambda x: -evaluate(x),
            x0,
            method="L-BFGS-B",
            bounds=bound_list,
            options={"maxiter": maxiter, "ftol": 1e-11, "gtol": 1e-7, "maxls": 40},
        )
        f = -float(result.fun)
        if np.isfinite(f) and f > best_f:
            best_f = f
            best_x = np.asarray(result.x, dtype=float)
            best_result = result
    if best_x is None or best_result is None:
        raise RuntimeError("所有多起点优化均失败；请检查数据、树和模型频率。")

    values = {name: float(best_x[i]) for i, name in enumerate(name_set)}
    fitted_model = _model_with_values(model, {**initial, **values})
    final_likelihood = TreeLikelihood(tree, alignment, fitted_model)
    log_l = final_likelihood.log_likelihood

    boundary = []
    for i, name in enumerate(name_set):
        lo, hi = bound_list[i]
        if abs(best_x[i] - lo) <= 1e-5 * max(1.0, abs(lo)) or abs(best_x[i] - hi) <= 1e-6 * max(1.0, abs(hi)):
            boundary.append(name)

    standard_errors: dict[str, float | None] = {name: None for name in name_set}
    ci95: dict[str, tuple[float, float] | None] = {name: None for name in name_set}
    corr: dict[str, dict[str, float]] = {name: {} for name in name_set}
    hessian = None
    covariance = None
    hessian_ok = False
    if estimate_standard_errors and not boundary:
        try:
            hessian = _numerical_hessian(lambda x: evaluate(x, cache_it=True), best_x)
            if np.all(np.isfinite(hessian)):
                neg_hessian = -hessian
                eigvals = np.linalg.eigvalsh(neg_hessian)
                if np.min(eigvals) > 1e-10:
                    covariance = np.linalg.inv(neg_hessian)
                    se = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
                    if np.all(np.isfinite(se)):
                        hessian_ok = True
                        for i, name in enumerate(name_set):
                            standard_errors[name] = float(se[i])
                            ci95[name] = (
                                float(best_x[i] - 1.959964 * se[i]),
                                float(best_x[i] + 1.959964 * se[i]),
                            )
                        std = np.sqrt(np.clip(np.diag(covariance), 1e-300, None))
                        corr_matrix = covariance / np.outer(std, std)
                        for i, a in enumerate(name_set):
                            corr[a] = {b: float(corr_matrix[i, j]) for j, b in enumerate(name_set)}
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            pass

    diff_counts = _observed_difference_counts(alignment, model.space)
    ident_notes: list[str] = []
    if boundary:
        ident_notes.append(
            "以下参数落在边界，Wald 标准误不适用：" + ", ".join(boundary)
        )
    if any(name.startswith("r") for name in name_set):
        if diff_counts["observed_h2"] == 0:
            ident_notes.append("数据中没有观察到双碱基差异，r2/r1 很可能不可识别。")
        if diff_counts["observed_h3"] == 0:
            ident_notes.append("数据中没有观察到三碱基差异，r3/r1 很可能不可识别。")
    if not hessian_ok and not boundary:
        ident_notes.append("数值 Hessian 非正定或奇异，无法可靠计算标准误。")
    unstable = False
    for name, se in standard_errors.items():
        if se is not None and abs(values[name]) > 1e-12 and se / abs(values[name]) > 2.0:
            unstable = True
            ident_notes.append(f"{name} 的相对标准误大于 200%，估计不稳定。")
    identifiable = bool(best_result.success and hessian_ok and not boundary and not unstable)
    if not estimate_standard_errors:
        status = "not_evaluated"
        ident_notes.append("未请求标准误；可识别性仅依据收敛、边界和观测差异做了初步检查，未进行 Hessian 评估。")
    elif boundary:
        status = "boundary"
    elif hessian_ok and not unstable:
        status = "supported"
    elif not hessian_ok:
        status = "numerically_unstable"
    else:
        status = "imprecise"
    if not identifiable:
        ident_notes.append("不能把本结果视为精确的参数估计；请报告边界/不稳定性，并考虑更多数据或参数自助。")

    diagnostics = {
        "notes": ident_notes,
        "hessian_positive_definite": bool(hessian_ok),
        "hessian_condition_number": (
            float(np.linalg.cond(-hessian)) if hessian is not None and hessian_ok else None
        ),
        "difference_counts": diff_counts,
        "n_site_patterns": int(final_likelihood.evaluate().n_patterns),
        "n_sites": int(alignment.n_sites),
        "n_taxa": int(alignment.n_taxa),
        "branch_lengths_fixed": True,
        "frequencies_fixed": True,
    }
    data_summary = {
        "n_taxa": alignment.n_taxa,
        "n_sites": alignment.n_sites,
        "n_patterns": final_likelihood.evaluate().n_patterns,
        "source": alignment.source,
        "observed_h2_differences": diff_counts["observed_h2"],
        "observed_h3_differences": diff_counts["observed_h3"],
    }
    return ParameterEstimate(
        model_name=model.name,
        parameters=values,
        log_likelihood=float(log_l),
        n_parameters=len(name_set),
        convergence=bool(best_result.success),
        message=str(best_result.message),
        n_starts=n_starts,
        start_values=start_records,
        bounds={name: bound_list[i] for i, name in enumerate(name_set)},
        standard_errors=standard_errors,
        ci95=ci95,
        correlation=corr,
        boundary_parameters=boundary,
        identifiable=identifiable,
        identifiability_status=status,
        diagnostics=diagnostics,
        data_summary=data_summary,
        elapsed_seconds=perf_counter() - started,
        hessian=hessian,
        covariance=covariance,
        fitted_model=fitted_model,
    )


def _initial_values_for_fit(
    model: CodonModel,
    names: tuple[str, ...],
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    initial = _initial_values(model)
    out = []
    for i, name in enumerate(names):
        lo, hi = bounds[i]
        value = float(initial.get(name, (lo + hi) / 2))
        out.append(float(np.clip(value, lo + 1e-8 * max(1.0, abs(lo)), hi - 1e-8 * max(1.0, abs(hi)))))
    return np.asarray(out, dtype=float)


def _random_start(
    names: tuple[str, ...],
    bounds: list[tuple[float, float]],
    rng: np.random.Generator,
) -> np.ndarray:
    out = []
    for name, (lo, hi) in zip(names, bounds):
        if name == "kappa":
            out.append(float(np.exp(rng.uniform(np.log(0.3), np.log(10.0)))))
        elif name == "omega":
            out.append(float(np.exp(rng.uniform(np.log(0.02), np.log(3.0)))))
        elif name in ("r2_over_r1", "r3_over_r1"):
            out.append(float(rng.uniform(0.0, min(1.0, hi))))
        else:
            out.append(float(rng.uniform(lo, hi)))
    return np.clip(np.asarray(out), [b[0] for b in bounds], [b[1] for b in bounds])
