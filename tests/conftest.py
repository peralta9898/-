from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.sequence_analysis import SequenceRecord, load_codon_alignment, validate_codon_alignment
from core.codon_space import CodonSpace
from core.model_mnv import CESMNVModel
from core.tree import from_newick, read_newick

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.fixture(scope="session")
def space() -> CodonSpace:
    return CodonSpace.from_table(1)


@pytest.fixture(scope="session")
def demo_alignment():
    return load_codon_alignment(DATA / "demo_sequences.fasta")


@pytest.fixture(scope="session")
def demo_tree():
    return read_newick(DATA / "demo_tree.nwk")


@pytest.fixture()
def small_tree():
    return from_newick("((A:0.12,B:0.15):0.20,C:0.25);")


@pytest.fixture()
def small_alignment():
    records = [
        SequenceRecord("A", "AAA" * 4 + "AAG" * 4 + "TTT" * 4),
        SequenceRecord("B", "AAA" * 4 + "AAC" * 4 + "TTC" * 4),
        SequenceRecord("C", "AAG" * 4 + "AAC" * 4 + "TTT" * 4),
    ]
    alignment = validate_codon_alignment(records, source="pytest synthetic")
    assert alignment.report.ok
    return alignment


@pytest.fixture()
def small_sequences() -> dict[str, str]:
    return {
        "A": "AAA" * 8 + "AAG" * 8 + "TTT" * 4,
        "B": "AAA" * 8 + "AAC" * 8 + "TTC" * 4,
        "C": "AAG" * 8 + "AAC" * 8 + "TTT" * 4,
    }


@pytest.fixture()
def uniform_model(space) -> CESMNVModel:
    return CESMNVModel(
        space=space, kappa=2.0, omega=0.5, r1=1.0, r2=0.2, r3=0.02,
        frequencies=np.full(space.n_states, 1.0 / space.n_states),
        normalization="events",
    )
