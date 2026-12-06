from __future__ import annotations

from core.mutation_classifier import (
    classify_substitution,
    count_substitution_classes,
    hamming_distance,
)


def test_hamming_distance():
    assert hamming_distance("AAA", "AAA") == 0
    assert hamming_distance("AAA", "AAG") == 1
    assert hamming_distance("AAA", "AGC") == 2
    assert hamming_distance("AAA", "GCG") == 3


def test_single_base_transition_synonymous():
    sub = classify_substitution("AAA", "AAG")
    assert sub.distance == 1
    assert sub.event_level == "Q1"
    assert sub.positions == (3,)
    assert sub.n_transitions == 1
    assert sub.n_transversions == 0
    assert sub.synonymous  # Lys -> Lys
    assert sub.change_type_zh == "转换"


def test_single_base_transversion_nonsynonymous():
    sub = classify_substitution("AAA", "AAC")
    assert sub.distance == 1
    assert sub.n_transitions == 0
    assert sub.n_transversions == 1
    assert not sub.synonymous  # Lys -> Asn
    assert sub.change_type_zh == "颠换"


def test_double_and_triple_direct_classes():
    double = classify_substitution("AAA", "AGG")
    assert double.distance == 2
    assert double.event_level == "Q2"
    assert double.positions == (2, 3)
    triple = classify_substitution("AAA", "GCG")
    assert triple.distance == 3
    assert triple.event_level == "Q3"
    assert triple.positions == (1, 2, 3)
    assert triple.is_direct_multi_base


def test_q1_q2_q3_partition_all_pairs(space):
    counts = count_substitution_classes(space.codons, space.code)
    assert counts["Q1"] + counts["Q2"] + counts["Q3"] == 61 * 60
    assert counts["synonymous"] + counts["nonsynonymous"] == 61 * 60
    assert counts["Q1"] > 0 and counts["Q2"] > 0 and counts["Q3"] > 0


def test_identity_is_not_a_substitution():
    sub = classify_substitution("AAA", "AAA")
    assert sub.distance == 0
    assert sub.event_level == "Q0"
    assert sub.change_type == "identity"
    assert sub.positions == ()
