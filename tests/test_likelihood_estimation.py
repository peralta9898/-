from __future__ import annotations

import numpy as np
import pytest

from core.likelihood import TreeLikelihood, coerce_alignment
from core.model_factory import make_model
from core.model_gy94 import GY94Model
from core.parameter_estimation import fit_codon_model
from core.tree import from_newick


def test_likelihood_is_finite_and_patterns_sum(small_alignment, small_tree):
    model = GY94Model()
    data = coerce_alignment(small_alignment, model, small_tree)
    likelihood = TreeLikelihood(small_tree, data, model)
    result = likelihood.evaluate()
    assert np.isfinite(result.log_likelihood)
    assert result.n_sites == 12
    assert result.pattern_counts.sum() == 12
    assert np.all(np.isfinite(result.site_log_likelihoods))


def test_log_likelihood_changes_with_model_parameters(small_alignment, small_tree):
    data = coerce_alignment(small_alignment, GY94Model(), small_tree)
    low = TreeLikelihood(small_tree, data, GY94Model(kappa=1.0, omega=0.1)).log_likelihood
    high = TreeLikelihood(small_tree, data, GY94Model(kappa=3.0, omega=0.8)).log_likelihood
    assert low != high


def test_gy94_fit(small_alignment, small_tree):
    model = GY94Model()
    estimate = fit_codon_model(
        model, small_tree, small_alignment,
        n_starts=1, estimate_standard_errors=False, maxiter=80,
    )
    assert np.isfinite(estimate.log_likelihood)
    assert "kappa" in estimate.parameters and "omega" in estimate.parameters
    assert estimate.n_parameters == 2
    assert estimate.identifiability_status in {"not_evaluated", "supported", "boundary", "imprecise", "numerically_unstable"}
    assert estimate.data_summary["n_sites"] == 12


def test_fit_with_standard_errors_status(small_alignment, small_tree):
    estimate = fit_codon_model(
        GY94Model(), small_tree, small_alignment,
        n_starts=1, estimate_standard_errors=True, maxiter=100,
    )
    assert estimate.standard_errors["kappa"] is None or estimate.standard_errors["kappa"] > 0
    assert estimate.identifiability_status in {"supported", "imprecise", "numerically_unstable", "boundary"}
    assert estimate.elapsed_seconds >= 0


def test_ces_fit_on_demo_detects_relative_rates(demo_alignment, demo_tree):
    model = make_model("C", demo_alignment)
    estimate = fit_codon_model(
        model, demo_tree, demo_alignment,
        free_parameters=("kappa", "omega", "r2_over_r1", "r3_over_r1"),
        n_starts=1, estimate_standard_errors=False, maxiter=160,
    )
    assert np.isfinite(estimate.log_likelihood)
    assert estimate.parameters["r2_over_r1"] >= 0
    assert estimate.parameters["r3_over_r1"] >= 0
    assert estimate.diagnostics["difference_counts"]["observed_h2"] > 0


def test_boundary_parameter_status(small_tree):
    from analysis.sequence_analysis import SequenceRecord, validate_codon_alignment

    records = [
        SequenceRecord("A", "AAA" * 12),
        SequenceRecord("B", "AAA" * 12),
        SequenceRecord("C", "AAA" * 12),
    ]
    alignment = validate_codon_alignment(records, source="constant synthetic")
    model = make_model("C", alignment, frequency_mode="uniform")
    estimate = fit_codon_model(
        model, small_tree, alignment,
        free_parameters=("kappa", "omega", "r2_over_r1"),
        n_starts=1, estimate_standard_errors=True, maxiter=60,
    )
    assert estimate.parameters["r2_over_r1"] >= 0
    if "r2_over_r1" in estimate.boundary_parameters:
        assert estimate.standard_errors["r2_over_r1"] is None
        assert estimate.identifiability_status == "boundary"
    else:
        assert estimate.identifiability_status in {"supported", "imprecise", "numerically_unstable"}
