from __future__ import annotations

from io import StringIO

import pytest

from analysis.sequence_analysis import (
    SequenceRecord,
    read_sequences,
    validate_codon_alignment,
)


def test_fasta_parsing(tmp_path):
    path = tmp_path / "data.fasta"
    path.write_text(
        ">A synthetic demo\nATGAAA\n>B synthetic demo\nATGAAG\n",
        encoding="utf-8",
    )
    records = read_sequences(path)
    assert [r.name for r in records] == ["A", "B"]
    assert records[0].sequence == "ATGAAA"
    alignment = validate_codon_alignment(records, source=str(path))
    assert alignment.report.ok
    assert alignment.n_sites == 2
    assert alignment.is_synthetic


def test_phylip_and_nexus_parsing(tmp_path):
    phy = tmp_path / "data.phy"
    phy.write_text("2 6\nA  ATGAAA\nB  ATGAAG\n", encoding="utf-8")
    records = read_sequences(phy)
    assert len(records) == 2
    nex = tmp_path / "data.nex"
    nex.write_text(
        "#NEXUS\nBEGIN DATA;\nDIMENSIONS NTAX=2 NCHAR=6;\nFORMAT DATATYPE=DNA MISSING=? GAP=-;\n"
        "MATRIX\nA ATGAAA\nB ATGAAG\n;\nEND;\n",
        encoding="utf-8",
    )
    records = read_sequences(nex)
    assert [r.name for r in records] == ["A", "B"]


def test_csv_parsing():
    records = read_sequences(StringIO("name,sequence\nA,ATGAAA\nB,ATGAAG\n"), format="csv")
    assert [r.name for r in records] == ["A", "B"]
    assert records[1].sequence == "ATGAAG"


def test_unequal_lengths_rejected():
    records = [SequenceRecord("A", "ATGAAA"), SequenceRecord("B", "ATG")]
    alignment = validate_codon_alignment(records)
    assert not alignment.report.ok
    assert any("长度不一致" in e for e in alignment.report.errors)


def test_incomplete_reading_frame_rejected():
    records = [SequenceRecord("A", "ATGAA"), SequenceRecord("B", "ATGAA")]
    alignment = validate_codon_alignment(records)
    assert not alignment.report.ok
    assert any("3 的倍数" in e for e in alignment.report.errors)


def test_illegal_nucleotide_rejected():
    records = [SequenceRecord("A", "ATGAAX"), SequenceRecord("B", "ATGAAA")]
    alignment = validate_codon_alignment(records)
    assert not alignment.report.ok
    assert any("非法核苷酸" in e for e in alignment.report.errors)


def test_internal_stop_rejected():
    records = [SequenceRecord("A", "ATGTAATTT"), SequenceRecord("B", "ATGAAATTT")]
    alignment = validate_codon_alignment(records)
    assert not alignment.report.ok
    assert any("终止密码子" in e for e in alignment.report.errors)


def test_terminal_stop_is_removed_or_marked_missing():
    records = [
        SequenceRecord("A", "AAA" * 4 + "TAA"),
        SequenceRecord("B", "AAA" * 4 + "TAA"),
        SequenceRecord("C", "AAA" * 4 + "TAA"),
    ]
    alignment = validate_codon_alignment(records, allow_terminal_stop=True)
    assert alignment.report.ok
    assert alignment.n_sites == 4
    assert alignment.report.terminal_stop_removed == 3
    assert alignment.nucleotide_length == 12


def test_incomplete_gap_breaks_frame():
    records = [SequenceRecord("A", "AA-AAA"), SequenceRecord("B", "AAAAAA")]
    alignment = validate_codon_alignment(records)
    assert not alignment.report.ok
    assert any("缺口" in e for e in alignment.report.errors)


def test_complete_codon_gap_becomes_missing():
    records = [SequenceRecord("A", "AAA---AAG"), SequenceRecord("B", "AAAAAAAAG")]
    alignment = validate_codon_alignment(records)
    assert alignment.report.ok
    assert alignment.state_matrix[0, 1] == -1
    assert alignment.codons[0, 1] == "---"


def test_reading_frame_detection():
    # All TAA codons in frame 0; another frame has fewer stops.
    records = [SequenceRecord("A", "TAA" * 10), SequenceRecord("B", "TAA" * 10)]
    alignment = validate_codon_alignment(records, check_reading_frame=True)
    assert not alignment.report.ok
    assert any("阅读框" in e for e in alignment.report.errors)


def test_stop_is_not_part_of_state_space(space):
    records = [SequenceRecord("A", "AAA" * 3), SequenceRecord("B", "AAA" * 3)]
    alignment = validate_codon_alignment(records)
    assert alignment.state_matrix.max() < space.n_states
    assert alignment.state_matrix.min() >= 0
