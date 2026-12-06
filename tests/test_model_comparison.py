from __future__ import annotations

import numpy as np
import pytest

from analysis.model_comparison import (
    boundary_lrt_p_value,
    fit_model_set,
    information_criteria,
    information_weights,
    nested_likelihood_ratio_test,
)
from analysis.model_validation import (
    bootstrap_parameter_stability,
    heldout_predictive_comparison,
    parameter_recovery,
    residual_analysis,
    theoretical_vs_simulated,
)
from core.model_factory import make_model


def test_information_criteria_formula():
    ll = -100.0
    k = 5
    n = 50
    values = information_criteria(ll, k, n)
    assert values["AIC"] == pytest.approx(2 * k - 2 * ll)
    assert values["BIC"] == pytest.approx(k * np.log(n) - 2 * ll)


def test_information_weights_sum_to_one():
    weights = information_weights({"A": 100, "B": 110, "C": 130})
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["A"] > weights["B"] > weights["C"]


def test_boundary_lrt_p_values():
    p1 = boundary_lrt_p_value(4.0, 1)
    p2 = boundary_lrt_p_value(4.0, 2)
    assert 0 < p1 < 1
    assert 0 < p2 < 1
    assert boundary_lrt_p_value(0.0, 1) == 1.0


def test_nested_lrt_result():
    result = nested_likelihood_ratio_test(-100.0, -95.0, n_boundary_parameters=1)
    assert result["LR_statistic"] == pytest.approx(10.0)
    assert result["boundary_parameters"] == 1
    assert "chi-bar-square" in result["null_distribution"]


def test_model_comparison_runs(demo_alignment, demo_tree):
    comparison = fit_model_set(
        demo_alignment, demo_tree, keys=("A", "B", "D"),
        n_starts=1, estimate_standard_errors=False, maxiter=160,
    )
    assert set(comparison.records) == {"A", "B", "D"}
    assert len(comparison.table) == 3
    assert comparison.n_obs == demo_alignment.n_sites
    assert comparison.records["B"].log_likelihood >= comparison.records["A"].log_likelihood - 1e-8
    assert comparison.records["A"].log_likelihood == pytest.approx(
        comparison.records["D"].log_likelihood, abs=1e-7
    )
    assert "A_vs_B" in comparison.lrt
    assert comparison.best("BIC").key in {"A", "B", "D"}


def test_frequency_count_changes_k(demo_alignment, demo_tree):
    with_freq = fit_model_set(
        demo_alignment, demo_tree, keys=("D",), n_starts=1,
        estimate_standard_errors=False, count_frequencies=True, maxiter=20,
    )
    without_freq = fit_model_set(
        demo_alignment, demo_tree, keys=("D",), n_starts=1,
        estimate_standard_errors=False, count_frequencies=False, maxiter=20,
    )
    assert with_freq.records["D"].k_total == without_freq.records["D"].k_total + 60


def test_theoretical_vs_simulated(demo_alignment):
    model = make_model("C", demo_alignment)
    result = theoretical_vs_simulated(model, "AAA", 0.2, n_replicates=300, seed=2)
    assert result["tv_distance"] >= 0
    assert "caveat" in result


def test_residual_analysis(demo_alignment, demo_tree):
    model = make_model("C", demo_alignment)
    result = residual_analysis(model, demo_tree, demo_alignment)
    assert len(result["table"]) == 3
    assert result["total_observed_differences"] >= 0
    assert "caveat" in result


def test_heldout_predictive_comparison(small_alignment, small_tree):
    result = heldout_predictive_comparison(
        small_alignment, small_tree, keys=("A", "B"),
        n_starts=1, seed=5, pseudocount=0.5,
    )
    table = result["table"]
    assert set(table["model"]) == {"A", "B"}
    assert (table["n_train"] > 0).all()
    assert (table["n_test"] > 0).all()
    assert np.all(np.isfinite(table["test_lnL"]))


def test_bootstrap_parameter_stability(small_alignment, small_tree):
    model = make_model("B", small_alignment)
    result = bootstrap_parameter_stability(
        model, small_tree, small_alignment,
        n_replicates=2, n_starts=1, seed=6,
        free_parameters=("kappa", "omega", "r2_over_r1"),
    )
    assert result["n_replicates"] == 2
    assert not result["summary"].empty
    assert "caveat" in result


def test_parameter_recovery_smoke(demo_alignment, demo_tree):
    model = make_model("C", demo_alignment)
    root = "".join(demo_alignment.codons[0, :20])
    result = parameter_recovery(
        model, demo_tree, root, n_replicates=1, n_starts=1, seed=3,
        free_parameters=("kappa", "omega"),
    )
    assert "details" in result and "summary" in result
    assert result["n_replicates"] == 1
    assert "caveat" in result
