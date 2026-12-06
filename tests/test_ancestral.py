from __future__ import annotations

import numpy as np

from core.ancestral_reconstruction import reconstruct_ancestral_states
from core.model_gy94 import GY94Model


def test_posteriors_sum_to_one(small_alignment, small_tree):
    model = GY94Model()
    reconstruction = reconstruct_ancestral_states(small_tree, model, small_alignment)
    assert reconstruction.nodes
    for node in reconstruction.nodes.values():
        assert np.allclose(node.probabilities.sum(axis=1), 1.0, atol=1e-9)
        assert np.all(node.probabilities >= 0)
        assert len(node.map_codons) == reconstruction.n_sites
        assert np.all((node.confidence >= 0) & (node.confidence <= 1))


def test_map_state_matches_argmax(small_alignment, small_tree):
    reconstruction = reconstruct_ancestral_states(small_tree, GY94Model(), small_alignment)
    for node in reconstruction.nodes.values():
        expected = np.argmax(node.probabilities, axis=1)
        assert np.array_equal(expected, node.map_states)


def test_full_posterior_not_only_map(small_alignment, small_tree):
    reconstruction = reconstruct_ancestral_states(small_tree, GY94Model(), small_alignment)
    node = next(iter(reconstruction.nodes.values()))
    assert node.probabilities.shape[1] == 61
    assert np.count_nonzero(node.probabilities[0] > 1e-12) > 1
    assert reconstruction.site_table


def test_constant_alignment_has_high_confidence(small_tree):
    from analysis.sequence_analysis import SequenceRecord, validate_codon_alignment

    records = [
        SequenceRecord("A", "AAA" * 10),
        SequenceRecord("B", "AAA" * 10),
        SequenceRecord("C", "AAA" * 10),
    ]
    alignment = validate_codon_alignment(records)
    reconstruction = reconstruct_ancestral_states(small_tree, GY94Model(), alignment)
    assert reconstruction.mean_confidence > 0.9
    assert all("AAA" in node.sequence for node in reconstruction.nodes.values())


def test_missing_codon_handled(small_tree):
    from analysis.sequence_analysis import SequenceRecord, validate_codon_alignment

    records = [
        SequenceRecord("A", "AAA" * 4 + "---" + "AAG" * 4),
        SequenceRecord("B", "AAA" * 4 + "AAA" + "AAG" * 4),
        SequenceRecord("C", "AAG" * 9),
    ]
    alignment = validate_codon_alignment(records)
    assert alignment.report.ok
    reconstruction = reconstruct_ancestral_states(small_tree, GY94Model(), alignment)
    assert reconstruction.n_sites == 9
    assert all(np.allclose(n.probabilities.sum(axis=1), 1.0) for n in reconstruction.nodes.values())
