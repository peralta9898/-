from __future__ import annotations

import numpy as np

from core.evolution_simulator import simulate_sequence, simulate_tree
from core.gillespie import GillespieSimulator
from core.model_mnv import CESMNVModel
from core.transition_matrix import expected_direct_event_counts, gillespie_vs_matrix
from core.tree import from_newick


def _selective_model(space, level: int) -> CESMNVModel:
    return CESMNVModel(
        space=space,
        r1=1.0 if level == 1 else 0.0,
        r2=1.0 if level == 2 else 0.0,
        r3=1.0 if level == 3 else 0.0,
        frequencies=np.full(space.n_states, 1 / space.n_states),
    )


def test_gillespie_reproducibility(space):
    model = _selective_model(space, 1)
    first = GillespieSimulator(model, rng=42).simulate_codon("AAA", 1.5)
    second = GillespieSimulator(model, rng=42).simulate_codon("AAA", 1.5)
    assert first.final_codon == second.final_codon
    assert [(e.time, e.to_codon) for e in first.events] == [(e.time, e.to_codon) for e in second.events]


def test_q1_only_simulation_has_only_q1_events(space):
    model = _selective_model(space, 1)
    trajectory = GillespieSimulator(model, rng=7).simulate_codon("AAA", 3.0)
    assert trajectory.n_events > 0
    assert all(e.event_level == "Q1" for e in trajectory.events)
    assert all(e.hamming_distance == 1 for e in trajectory.events)


def test_q2_only_simulation_has_only_q2_events(space):
    model = _selective_model(space, 2)
    trajectory = GillespieSimulator(model, rng=7).simulate_codon("AAA", 4.0)
    assert trajectory.n_events > 0
    assert all(e.event_level == "Q2" for e in trajectory.events)
    assert all(e.hamming_distance == 2 for e in trajectory.events)
    assert all(e.time <= 4.0 for e in trajectory.events)


def test_q3_only_simulation_has_only_q3_events(space):
    model = _selective_model(space, 3)
    trajectory = GillespieSimulator(model, rng=7).simulate_codon("AAA", 5.0)
    assert trajectory.n_events > 0
    assert all(e.event_level == "Q3" for e in trajectory.events)
    assert all(e.hamming_distance == 3 for e in trajectory.events)


def test_matrix_sampling_and_final_length(uniform_model):
    result = simulate_sequence(
        uniform_model, "AAA" * 10, 0.5, rng=12, method="matrix",
    )
    assert len(result.final_codons) == 10
    assert len(result.final_sequence) == 30
    assert result.method == "matrix"
    assert result.n_events == 0


def test_gillespie_and_matrix_probability_agree(uniform_model):
    comparison = gillespie_vs_matrix(
        uniform_model, "AAA", 0.15, n_replicates=1500, rng=11,
    )
    assert comparison["tv_distance"] < 0.15
    assert comparison["max_abs_deviation"] < 0.15
    assert abs(comparison["theoretical"].sum() - 1) < 1e-9


def test_expected_direct_event_counts(uniform_model):
    counts = expected_direct_event_counts(uniform_model, "AAA", 0.5)
    assert counts["Q1"] > 0
    assert counts["Q2"] > 0
    assert counts["Q3"] > 0
    assert counts["total"] > 0
    assert abs(counts["total"] - sum(counts[k] for k in ("Q1", "Q2", "Q3"))) < 1e-12


def test_tree_simulation(uniform_model):
    tree = from_newick("((A:0.1,B:0.15):0.2,C:0.25);")
    result = simulate_tree(tree, "AAA" * 12, uniform_model, rng=3)
    assert set(result.leaf_sequences) == {"A", "B", "C"}
    assert all(len(seq) == 36 for seq in result.leaf_sequences.values())
    assert len(result.branch_stats) == 4
    assert result.synthetic
    assert result.seed == 3
    assert all("not" not in seq for seq in result.leaf_sequences.values())
    for event in result.events:
        assert event["branch"] in {"A", "B", "C", "Node2", "Node1"} or event["branch"]
        assert event["event_level"] in {"Q1", "Q2", "Q3"}
        assert event["absolute_time"] >= event["time"]


def test_expected_event_count_matches_simulation(space):
    model = _selective_model(space, 1)
    expected = expected_direct_event_counts(model, "AAA", 1.0)["total"]
    simulator = GillespieSimulator(model, rng=123)
    observed = np.mean([
        len(simulator.simulate_codon("AAA", 1.0).events)
        for _ in range(1200)
    ])
    assert abs(observed - expected) < 4 * np.sqrt(expected / 1200) + 0.05


def test_invalid_sequence_rejected(uniform_model):
    try:
        simulate_sequence(uniform_model, "TAA", 1.0, rng=1)
    except ValueError as exc:
        assert "终止密码子" in str(exc)
    else:
        raise AssertionError("expected a ValueError for a stop codon")
