from __future__ import annotations

import numpy as np
import pytest

from core.model_gy94 import GY94Model
from core.model_mg94 import MG94Model
from core.model_mnv import CESMNVModel
from core.rate_matrix import (
    expected_event_rate,
    expected_nucleotide_rate,
    pair_annotations,
)
from core.transition_matrix import expected_direct_event_counts


def test_rate_matrix_shape_and_row_sums(uniform_model):
    q = uniform_model.build_rate_matrix()
    assert q.shape == (61, 61)
    assert np.allclose(q.sum(axis=1), 0.0, atol=1e-9)
    assert np.all(np.diag(q) <= 1e-12)
    off = q.copy()
    np.fill_diagonal(off, 0.0)
    assert np.all(off >= -1e-12)


def test_components_sum_to_total(uniform_model):
    q = uniform_model.build_rate_matrix()
    components = uniform_model.component_matrices()
    assert set(components) == {"Q1", "Q2", "Q3"}
    assert np.allclose(sum(components.values()), q, atol=1e-10)


def test_event_normalisation_is_one(uniform_model):
    q = uniform_model.build_rate_matrix(normalize=True)
    assert expected_event_rate(q, uniform_model.stationary_frequencies) == pytest.approx(1.0, rel=1e-8)


def test_nucleotide_normalisation_is_one(space):
    model = CESMNVModel(
        space=space, r2=0.2, r3=0.01,
        frequencies=np.full(space.n_states, 1 / space.n_states),
        normalization="nucleotides",
    )
    q = model.build_rate_matrix()
    assert expected_nucleotide_rate(q, space, model.stationary_frequencies) == pytest.approx(1.0, rel=1e-8)


def test_transition_matrix_is_stochastic(uniform_model):
    p0 = uniform_model.calculate_transition_matrix(0.0)
    assert np.allclose(p0, np.eye(61), atol=1e-12)
    p = uniform_model.calculate_transition_matrix(0.4)
    assert p.shape == (61, 61)
    assert np.all(p >= -1e-12)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-9)
    assert not np.any(np.isnan(p))


def test_zero_time_is_identity(uniform_model):
    assert np.array_equal(uniform_model.calculate_transition_matrix(0), np.eye(61))


def test_q1_only_has_no_direct_multi_base_rates(space):
    model = CESMNVModel(
        space=space, r1=1.0, r2=0.0, r3=0.0,
        frequencies=np.full(space.n_states, 1 / space.n_states),
    )
    q = model.build_rate_matrix()
    ann = pair_annotations(space)
    assert np.allclose(q[ann.distance == 2], 0.0)
    assert np.allclose(q[ann.distance == 3], 0.0)


def test_q1_only_matrix_exponential_permits_multistep_changes(space):
    model = GY94Model(
        space=space, kappa=2, omega=0.5,
        frequencies=np.full(space.n_states, 1 / space.n_states),
    )
    i, j = space.index("AAA"), space.index("GGG")
    assert pair_annotations(space).distance[i, j] == 3
    assert model.build_rate_matrix()[i, j] == 0.0
    p = model.calculate_transition_matrix(1.0)
    assert p[i, j] > 0.0
    assert p[i, j] < 1.0


def test_q2_only_events_are_hamming_two(space):
    model = CESMNVModel(
        space=space, r1=0.0, r2=1.0, r3=0.0,
        frequencies=np.full(space.n_states, 1 / space.n_states),
    )
    q = model.build_rate_matrix()
    ann = pair_annotations(space)
    assert np.allclose(q[ann.distance == 1], 0.0)
    assert np.any(q[ann.distance == 2] > 0)
    assert np.allclose(q[ann.distance == 3], 0.0)
    counts = expected_direct_event_counts(model, "AAA", 0.5)
    assert counts["Q1"] == pytest.approx(0.0)
    assert counts["Q2"] > 0


def test_q3_only_events_are_hamming_three(space):
    model = CESMNVModel(
        space=space, r1=0.0, r2=0.0, r3=1.0,
        frequencies=np.full(space.n_states, 1 / space.n_states),
    )
    q = model.build_rate_matrix()
    ann = pair_annotations(space)
    assert np.allclose(q[ann.distance == 1], 0.0)
    assert np.allclose(q[ann.distance == 2], 0.0)
    assert np.any(q[ann.distance == 3] > 0)


def test_reversibility_of_models(space):
    rng = np.random.default_rng(1)
    freq = rng.dirichlet(np.ones(space.n_states))
    models = [
        GY94Model(space=space, frequencies=freq),
        CESMNVModel(space=space, frequencies=freq),
        MG94Model(space=space, nucleotide_frequencies=np.full((3, 4), 0.25)),
    ]
    for model in models:
        q = model.build_rate_matrix()
        pi = model.stationary_frequencies
        detail_balance = pi[:, None] * q
        assert np.allclose(detail_balance, detail_balance.T, atol=1e-9)


def test_mg94_product_equilibrium(space):
    nuc = np.array([
        [0.3, 0.2, 0.2, 0.3],
        [0.1, 0.4, 0.4, 0.1],
        [0.25, 0.25, 0.25, 0.25],
    ])
    model = MG94Model(space=space, nucleotide_frequencies=nuc)
    expected = np.array([
        np.prod([nuc[pos][{b: i for i, b in enumerate("ACGT")}[base]] for pos, base in enumerate(codon)])
        for codon in space.codons
    ])
    expected /= expected.sum()
    assert np.allclose(model.stationary_frequencies, expected)
    q = model.build_rate_matrix()
    ann = pair_annotations(space)
    assert np.allclose(q[ann.distance > 1], 0.0)


def test_invalid_parameters_rejected(space):
    with pytest.raises(ValueError):
        GY94Model(space=space, kappa=0)
    with pytest.raises(ValueError):
        GY94Model(space=space, omega=0)
    with pytest.raises(ValueError):
        CESMNVModel(space=space, r1=0, r2=0, r3=0)
