"""The finite codon state space used by all CES Pro models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .genetic_code import (
    BASES,
    CODONS,
    GeneticCode,
    get_genetic_code,
    normalize_codon,
    validate_codon,
)


@dataclass(frozen=True)
class CodonSpace:
    """Sense-codon state space (61 states for the standard code).

    The ordering is fixed by the genetic code's ``sense_codons`` tuple, which
    follows the lexical A/C/G/T enumeration of all 64 codons with stops
    removed.  Rate matrices and sequences must always use this ordering.
    """

    code: GeneticCode

    @classmethod
    def from_table(cls, table_id: int = 1) -> "CodonSpace":
        return cls(get_genetic_code(table_id))

    @property
    def codons(self) -> tuple[str, ...]:
        return self.code.sense_codons

    @property
    def n_states(self) -> int:
        return len(self.code.sense_codons)

    @property
    def stop_codons(self) -> tuple[str, ...]:
        return self.code.stop_codons

    def index(self, codon: str) -> int:
        codon = normalize_codon(codon)
        try:
            return self._index_map[codon]
        except KeyError as exc:
            if codon in self.code.stop_codons:
                raise ValueError(f"{codon} 是终止密码子，不在 {self.n_states} 个有义状态中。") from exc
            raise ValueError(f"未知密码子 {codon!r}。") from exc

    @property
    def _index_map(self) -> dict[str, int]:
        # Built on each access is negligible for 61 states but avoids mutable
        # state on a frozen dataclass.
        return {c: i for i, c in enumerate(self.code.sense_codons)}

    @property
    def index_map(self) -> dict[str, int]:
        return self._index_map

    def codon(self, index: int) -> str:
        return self.code.sense_codons[int(index)]

    def encode(self, codons: Iterable[str]) -> np.ndarray:
        return np.asarray([self.index(c) for c in codons], dtype=int)

    def decode(self, states: Sequence[int]) -> list[str]:
        return [self.codon(int(i)) for i in states]

    def amino_acid(self, codon_or_index: str | int) -> str:
        codon = self.codon(codon_or_index) if isinstance(codon_or_index, (int, np.integer)) else codon_or_index
        return self.code.codon_to_amino_acid(codon)

    def hamming_distance(self, codon_a: str, codon_b: str) -> int:
        a, b = validate_codon(codon_a), validate_codon(codon_b)
        return sum(x != y for x, y in zip(a, b))

    def differing_positions(self, codon_a: str, codon_b: str) -> tuple[int, ...]:
        a, b = validate_codon(codon_a), validate_codon(codon_b)
        return tuple(i for i, (x, y) in enumerate(zip(a, b)) if x != y)

    def is_synonymous(self, codon_a: str, codon_b: str) -> bool:
        return self.code.codon_to_amino_acid(codon_a) == self.code.codon_to_amino_acid(codon_b)

    def neighbors(self, codon: str, distance: int = 1) -> list[str]:
        codon = validate_codon(codon)
        if distance not in (1, 2, 3):
            raise ValueError("distance 必须为 1、2 或 3。")
        out: list[str] = []
        for candidate in self.codons:
            if sum(a != b for a, b in zip(codon, candidate)) == distance:
                out.append(candidate)
        return out

    def pair_metadata(self) -> list[dict[str, object]]:
        """Describe every ordered codon pair (i, j), including i == j."""
        rows: list[dict[str, object]] = []
        for i, source in enumerate(self.codons):
            aa_from = self.code.codon_to_amino_acid(source)
            for j, target in enumerate(self.codons):
                if i == j:
                    continue
                positions = self.differing_positions(source, target)
                changes = [
                    {
                        "position": pos + 1,
                        "from": source[pos],
                        "to": target[pos],
                        "transition": _is_transition(source[pos], target[pos]),
                    }
                    for pos in positions
                ]
                rows.append({
                    "i": i,
                    "j": j,
                    "from": source,
                    "to": target,
                    "distance": len(positions),
                    "positions": positions,
                    "changes": changes,
                    "n_transitions": sum(c["transition"] for c in changes),
                    "n_transversions": sum(not c["transition"] for c in changes),
                    "synonymous": aa_from == self.code.codon_to_amino_acid(target),
                    "aa_from": aa_from,
                    "aa_to": self.code.codon_to_amino_acid(target),
                })
        return rows

    def validate_frequencies(self, frequencies: Sequence[float]) -> np.ndarray:
        freq = np.asarray(frequencies, dtype=float).reshape(-1)
        if freq.size != self.n_states:
            raise ValueError(f"密码子频率长度应为 {self.n_states}，实际为 {freq.size}。")
        if not np.all(np.isfinite(freq)):
            raise ValueError("密码子频率包含 NaN 或无穷值。")
        if np.any(freq < -1e-12):
            raise ValueError("密码子频率不得为负。")
        freq = np.clip(freq, 0.0, None)
        total = freq.sum()
        if total <= 0:
            raise ValueError("密码子频率之和必须为正。")
        return freq / total

    def uniform_frequencies(self) -> np.ndarray:
        return np.full(self.n_states, 1.0 / self.n_states)

    def available_bases(self) -> str:
        return BASES

    def all_codons_count(self) -> int:
        return len(CODONS)


def _is_transition(base_a: str, base_b: str) -> bool:
    return frozenset((base_a, base_b)) in (frozenset("AG"), frozenset("CT"))
