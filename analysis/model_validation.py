"""Simulation-based validation, recovery, residuals and predictive checks."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2

from core.evolution_simulator import simulate_tree
from core.likelihood import TreeLikelihood, coerce_alignment
from core.model_base import CodonModel
from core.model_factory import make_model
from core.parameter_estimation import fit_codon_model
from core.transition_matrix import gillespie_vs_matrix
from core.tree import TreeNode, distance_matrix_from_tree, tree_summary
from .model_comparison import FREE_PARAMETERS, information_criteria
from .sequence_analysis import CodonAlignment


def theoretical_vs_simulated(
    model: CodonModel,
    start_codon: str,
    time: float,
    *,
    n_replicates: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    result = gillespie_vs_matrix(
        model, start_codon, time, n_replicates=n_replicates, rng=seed,
    )
    result["caveat"] = (
        "Gillespie 与矩阵概率的一致性检验使用的是同一模型的合成模拟，"
        "不构成对真实物种进化历史的证据。"
    )
    return result


def parameter_recovery(
    model: CodonModel,
    tree: TreeNode,
    root_sequence: str,
    *,
    n_replicates: int = 5,
    n_starts: int = 1,
    seed: int = 2026,
    free_parameters: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fit data simulated under known parameters and report bias/coverage."""
    rng = np.random.default_rng(seed)
    rows = []
    for replicate in range(int(n_replicates)):
        simulated = simulate_tree(
            tree, root_sequence, model, rng=rng,
        )
        sequences = simulated.leaf_sequences
        fit = fit_codon_model(
            model.clone(),
            tree,
            sequences,
            free_parameters=tuple(free_parameters) if free_parameters else None,
            n_starts=n_starts,
            seed=int(rng.integers(0, 2**31 - 1)),
            estimate_standard_errors=False,
        )
        truth = model.parameter_dict()
        for name, value in fit.parameters.items():
            if name.endswith("_over_r1") and name in truth:
                true_value = truth[name]
            elif name in truth:
                true_value = truth[name]
            else:
                true_value = np.nan
            rows.append({
                "replicate": replicate + 1,
                "parameter": name,
                "truth": true_value,
                "estimate": value,
                "error": value - true_value,
                "convergence": fit.convergence,
                "identifiable": fit.identifiable,
                "boundary": name in fit.boundary_parameters,
            })
    df = pd.DataFrame(rows)
    summary_rows = []
    if not df.empty:
        for name, group in df.groupby("parameter"):
            errors = group["error"].to_numpy(dtype=float)
            summary_rows.append({
                "parameter": name,
                "truth": float(group["truth"].iloc[0]),
                "mean_estimate": float(group["estimate"].mean()),
                "bias": float(np.mean(errors)),
                "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "sd_estimate": float(group["estimate"].std(ddof=1)) if len(group) > 1 else 0.0,
                "n_converged": int(group["convergence"].sum()),
                "n_identifiable": int(group["identifiable"].sum()),
                "n_replicates": int(len(group)),
            })
    return {
        "details": df,
        "summary": pd.DataFrame(summary_rows),
        "caveat": (
            "参数恢复实验只说明在当前树、序列长度和模型下估计器的行为；"
            "合成数据结果不能作为真实物种进化的证据。"
        ),
        "n_replicates": int(n_replicates),
    }


def heldout_predictive_comparison(
    alignment: CodonAlignment,
    tree: TreeNode,
    *,
    keys: Sequence[str] = ("A", "B", "C", "D", "E"),
    train_fraction: float = 0.7,
    seed: int = 2026,
    n_starts: int = 1,
    pseudocount: float = 0.5,
) -> dict[str, Any]:
    """Fit on a site subset and evaluate held-out site log-likelihood.

    A small default pseudocount prevents zero-frequency codons in the training
    split from making held-out sites impossible and producing a misleading
    prediction score.
    """
    if not 0.2 <= train_fraction <= 0.9:
        raise ValueError("train_fraction 应在 0.2 到 0.9 之间。")
    rng = np.random.default_rng(seed)
    n_sites = alignment.n_sites
    n_train = max(2, int(round(n_sites * train_fraction)))
    perm = rng.permutation(n_sites)
    train_idx = sorted(perm[:n_train].tolist())
    test_idx = sorted(perm[n_train:].tolist())
    if not test_idx:
        raise ValueError("训练集过大，没有留出测试位点。")
    train = alignment.subset_sites(train_idx)
    test = alignment.subset_sites(test_idx)
    rows = []
    for key in keys:
        key = str(key).upper()
        if key not in FREE_PARAMETERS:
            raise ValueError(f"未知模型 {key!r}。")
        model = make_model(
            key, train, table_id=alignment.space.code.table_id,
            pseudocount=pseudocount,
        )
        fit = fit_codon_model(
            model, tree, train,
            free_parameters=FREE_PARAMETERS[key],
            n_starts=n_starts, seed=seed, estimate_standard_errors=False,
        )
        fitted_model = fit.fitted_model or model
        test_ll = TreeLikelihood(tree, coerce_alignment(test, fitted_model, tree), fitted_model)
        test_logl = test_ll.log_likelihood
        k = len(FREE_PARAMETERS[key]) + (
            (model.n_states - 1) if key in ("A", "B", "C", "D") else 9
        )
        ic = information_criteria(test_logl, k, len(test_idx))
        rows.append({
            "model": key,
            "train_lnL": fit.log_likelihood,
            "test_lnL": test_logl,
            "test_lnL_per_site": test_logl / max(1, len(test_idx)),
            "test_AIC": ic["AIC"],
            "test_BIC": ic["BIC"],
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "convergence": fit.convergence,
        })
    return {
        "table": pd.DataFrame(rows),
        "train_sites": train_idx,
        "test_sites": test_idx,
        "caveat": (
            "留出位点并非独立复制；同一棵树和共享祖先仍导致位点间相关，"
            "留出预测分数应作为相对比较而非绝对泛化误差。"
        ),
    }


def residual_analysis(
    model: CodonModel,
    tree: TreeNode,
    alignment: CodonAlignment,
) -> dict[str, Any]:
    """Approximate observed vs expected pairwise Hamming-distance residuals.

    Expected class probabilities for a leaf pair at patristic distance t are
    pi_i P_ij(t), ignoring the correlation induced by their shared root.
    This is a diagnostic, not an exact posterior predictive check.
    """
    names, distances = distance_matrix_from_tree(tree)
    ordered = coerce_alignment(alignment, model, tree)
    n_sites = ordered.n_sites
    expected = {"h1": 0.0, "h2": 0.0, "h3": 0.0}
    observed = {"h1": 0, "h2": 0, "h3": 0}
    from core.rate_matrix import pair_annotations

    ann = pair_annotations(model.space)
    pi = model.stationary_frequencies
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = ordered.states[i], ordered.states[j]
            valid = (a >= 0) & (b >= 0)
            for site in np.where(valid)[0]:
                x, y = int(a[site]), int(b[site])
                if x == y:
                    continue
                h = sum(c1 != c2 for c1, c2 in zip(model.space.codon(x), model.space.codon(y)))
                if 1 <= h <= 3:
                    observed[f"h{h}"] += 1
            t = float(distances[i][j])
            p = model.calculate_transition_matrix(t)
            dist_h = np.zeros(4, dtype=float)
            for x in range(model.n_states):
                for y in range(model.n_states):
                    h = int(ann.distance[x, y])
                    if 1 <= h <= 3:
                        dist_h[h] += pi[x] * p[x, y]
            for h in (1, 2, 3):
                expected[f"h{h}"] += n_sites * dist_h[h]
    rows = []
    for h in (1, 2, 3):
        obs = observed[f"h{h}"]
        exp = expected[f"h{h}"]
        rows.append({
            "distance": f"h{h}",
            "observed": int(obs),
            "expected": float(exp),
            "pearson_residual": float((obs - exp) / np.sqrt(exp)) if exp > 0 else np.nan,
        })
    df = pd.DataFrame(rows)
    total_obs = int(df["observed"].sum())
    total_exp = float(df["expected"].sum())
    statistic = None
    p_value = None
    if total_exp > 0 and np.all(df["expected"] >= 5):
        statistic = float(np.sum((df["observed"] - df["expected"]) ** 2 / df["expected"]))
        p_value = float(chi2.sf(statistic, df=2))
    return {
        "table": df,
        "chi2_statistic": statistic,
        "chi2_p_value": p_value,
        "total_observed_differences": total_obs,
        "total_expected_differences": total_exp,
        "caveat": (
            "近似残差：期望值忽略了叶对之间共享祖先导致的相关性；"
            "不应把 p 值解释为独立的严格拟合检验。"
        ),
    }


def bootstrap_parameter_stability(
    model: CodonModel,
    tree: TreeNode,
    alignment: CodonAlignment,
    *,
    n_replicates: int = 20,
    n_starts: int = 1,
    seed: int = 2026,
    free_parameters: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Site-resampling bootstrap of substitution parameters."""
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(int(n_replicates)):
        positions = rng.integers(0, alignment.n_sites, size=alignment.n_sites).tolist()
        replicate = alignment.subset_sites(positions)
        try:
            fit = fit_codon_model(
                model.clone(), tree, replicate,
                free_parameters=tuple(free_parameters) if free_parameters else None,
                n_starts=n_starts, seed=int(rng.integers(0, 2**31 - 1)),
                estimate_standard_errors=False,
            )
            for name, value in fit.parameters.items():
                rows.append({
                    "replicate": rep + 1,
                    "parameter": name,
                    "estimate": value,
                    "convergence": fit.convergence,
                    "identifiable": fit.identifiable,
                    "boundary": name in fit.boundary_parameters,
                })
        except Exception as exc:  # pragma: no cover - defensive
            rows.append({
                "replicate": rep + 1,
                "parameter": "FAILED",
                "estimate": np.nan,
                "convergence": False,
                "identifiable": False,
                "boundary": False,
                "error": str(exc),
            })
    df = pd.DataFrame(rows)
    summary_rows = []
    if not df.empty:
        for name, group in df[df["parameter"] != "FAILED"].groupby("parameter"):
            vals = group["estimate"].to_numpy(dtype=float)
            summary_rows.append({
                "parameter": name,
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "p2.5": float(np.percentile(vals, 2.5)),
                "p97.5": float(np.percentile(vals, 97.5)),
                "n_success": int(len(vals)),
                "n_boundary": int(group["boundary"].sum()),
            })
    return {
        "details": df,
        "summary": pd.DataFrame(summary_rows),
        "caveat": "位点重采样 bootstrap 不能修复模型结构错误或树拓扑错误。",
        "n_replicates": int(n_replicates),
    }


def simulation_design_summary(
    model: CodonModel,
    tree: TreeNode,
    root_sequence: str,
) -> dict[str, Any]:
    return {
        "model": model.name,
        "normalization": model.normalization,
        "tree": tree_summary(tree),
        "root_length": len(root_sequence) // 3,
        "simulation_is_synthetic": True,
        "note": "所有模拟序列和事件均为合成数据，不是真实物种历史。",
    }
