"""Classification of codon replacement events.

A ``Qh`` label always means a *direct* event in which h nucleotide positions
change simultaneously in one Markov jump.  A difference of h=3 between two
sequences is not, by itself, evidence that a direct triple event happened:
it may also be the product of two or three successive single-base jumps.
CES Pro keeps these two concepts separate in every table and model.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

from .genetic_code import GeneticCode, get_genetic_code, normalize_codon, validate_codon

TRANSITION_PAIRS = frozenset({frozenset("AG"), frozenset("CT")})


def is_transition(from_base: str, to_base: str) -> bool:
    return frozenset((from_base, to_base)) in TRANSITION_PAIRS


def hamming_distance(codon_a: str, codon_b: str) -> int:
    a, b = validate_codon(codon_a), validate_codon(codon_b)
    return sum(x != y for x, y in zip(a, b))


def differing_positions(codon_a: str, codon_b: str) -> tuple[int, ...]:
    """Return zero-based positions at which two codons differ."""
    a, b = validate_codon(codon_a), validate_codon(codon_b)
    return tuple(i for i, (x, y) in enumerate(zip(a, b)) if x != y)


@dataclass(frozen=True)
class NucleotideChange:
    position: int  # 1-based biological position
    from_base: str
    to_base: str
    transition: bool

    @property
    def change_type(self) -> str:
        return "transition" if self.transition else "transversion"

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["change_type"] = self.change_type
        return data


@dataclass(frozen=True)
class SubstitutionClass:
    """Full scientific annotation of one codon-to-codon replacement."""

    from_codon: str
    to_codon: str
    distance: int
    positions: tuple[int, ...]  # 1-based
    changes: tuple[NucleotideChange, ...]
    amino_acid_from: str
    amino_acid_to: str
    synonymous: bool

    @property
    def event_level(self) -> str:
        return f"Q{self.distance}" if self.distance else "Q0"

    @property
    def n_transitions(self) -> int:
        return sum(c.transition for c in self.changes)

    @property
    def n_transversions(self) -> int:
        return sum(not c.transition for c in self.changes)

    @property
    def is_direct_multi_base(self) -> bool:
        return self.distance > 1

    @property
    def is_single_base(self) -> bool:
        return self.distance == 1

    @property
    def change_type(self) -> str:
        if self.distance == 0:
            return "identity"
        if self.distance == 1:
            return "transition" if self.n_transitions else "transversion"
        if self.n_transversions == 0:
            return "multi_transition"
        if self.n_transitions == 0:
            return "multi_transversion"
        return "mixed"

    @property
    def change_type_zh(self) -> str:
        return {
            "identity": "相同",
            "transition": "转换",
            "transversion": "颠换",
            "multi_transition": "多碱基转换",
            "multi_transversion": "多碱基颠换",
            "mixed": "混合型多碱基替换",
        }[self.change_type]

    @property
    def selection_class(self) -> str:
        return "synonymous" if self.synonymous else "nonsynonymous"

    @property
    def selection_class_zh(self) -> str:
        return "同义" if self.synonymous else "非同义"

    def to_dict(self) -> dict[str, object]:
        return {
            "from_codon": self.from_codon,
            "to_codon": self.to_codon,
            "distance": self.distance,
            "event_level": self.event_level,
            "positions_1based": list(self.positions),
            "n_transitions": self.n_transitions,
            "n_transversions": self.n_transversions,
            "synonymous": self.synonymous,
            "selection_class": self.selection_class,
            "change_type": self.change_type,
            "aa_from": self.amino_acid_from,
            "aa_to": self.amino_acid_to,
            "changes": [c.to_dict() for c in self.changes],
            "direct_multi_base": self.is_direct_multi_base,
        }


def classify_substitution(
    codon_a: str,
    codon_b: str,
    code: GeneticCode | None = None,
) -> SubstitutionClass:
    """Classify a codon replacement by distance, positions, and selection."""
    code = code or get_genetic_code(1)
    a, b = validate_codon(codon_a), validate_codon(codon_b)
    positions = differing_positions(a, b)
    changes = tuple(
        NucleotideChange(
            position=pos + 1,
            from_base=a[pos],
            to_base=b[pos],
            transition=is_transition(a[pos], b[pos]),
        )
        for pos in positions
    )
    aa_a = code.codon_to_amino_acid(a)
    aa_b = code.codon_to_amino_acid(b)
    return SubstitutionClass(
        from_codon=a,
        to_codon=b,
        distance=len(positions),
        positions=tuple(p + 1 for p in positions),
        changes=changes,
        amino_acid_from=aa_a,
        amino_acid_to=aa_b,
        synonymous=aa_a == aa_b,
    )


def classify_all_pairs(
    codons: Iterable[str] | None = None,
    code: GeneticCode | None = None,
    include_identity: bool = False,
) -> list[SubstitutionClass]:
    """Classify all ordered pairs among ``codons`` (sense codons by default)."""
    code = code or get_genetic_code(1)
    states = tuple(codons) if codons is not None else code.sense_codons
    out: list[SubstitutionClass] = []
    for a in states:
        for b in states:
            if not include_identity and a == b:
                continue
            out.append(classify_substitution(a, b, code))
    return out


def count_substitution_classes(
    codons: Iterable[str] | None = None,
    code: GeneticCode | None = None,
) -> dict[str, int]:
    """Count ordered pairs in each direct-event class."""
    out = {"Q1": 0, "Q2": 0, "Q3": 0, "synonymous": 0, "nonsynonymous": 0}
    for sub in classify_all_pairs(codons, code):
        out[sub.event_level] += 1
        out["synonymous" if sub.synonymous else "nonsynonymous"] += 1
    return out
