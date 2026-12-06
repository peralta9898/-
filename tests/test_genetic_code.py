from __future__ import annotations

import pytest

from core.genetic_code import CODONS, get_genetic_code, list_genetic_codes


def test_all_64_codons_enumerated():
    assert len(CODONS) == 64
    assert len(set(CODONS)) == 64
    assert "AAA" in CODONS and "TTT" in CODONS and "GGG" in CODONS


def test_standard_code_61_sense_and_three_stops(space):
    assert space.n_states == 61
    assert set(space.stop_codons) == {"TAA", "TAG", "TGA"}
    assert len(space.codons) == 61
    assert all(c not in space.codons for c in space.stop_codons)


def test_translation_accuracy():
    code = get_genetic_code(1)
    assert code.translate("ATGGCTTAA") == "MA*"
    assert code.codon_to_amino_acid("TGG") == "W"
    assert code.codon_to_amino_acid("ATG") == "M"
    assert code.codon_to_amino_acid("TAA") == "*"
    assert code.is_start("ATG")
    assert code.is_stop("TGA")


def test_alternative_ncbi_table():
    vertebrate_mito = get_genetic_code(2)
    assert 2 in {row["id"] for row in list_genetic_codes()}
    assert "TGA" in vertebrate_mito.sense_codons
    assert vertebrate_mito.codon_to_amino_acid("TGA") == "W"
    assert "AGA" in vertebrate_mito.stop_codons
    assert "TGA" not in vertebrate_mito.stop_codons


def test_stop_codons_cannot_be_state_indices(space):
    with pytest.raises(ValueError, match="终止密码子"):
        space.index("TAA")
    with pytest.raises(ValueError):
        space.index("NNN")


def test_unknown_table_raises():
    with pytest.raises(ValueError):
        get_genetic_code(9999)
