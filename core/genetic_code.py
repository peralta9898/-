"""NCBI genetic codes and the 64-codon state universe.

CES Pro treats a codon as a three-letter DNA state.  By default the three
standard stop codons (TAA, TAG, TGA) are removed, leaving 61 sense states.
The module uses Biopython's official NCBI table collection when available and
falls back to the standard table for environments without Biopython.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Iterable, Mapping

BASES = "ACGT"
CODONS: tuple[str, ...] = tuple(a + b + c for a in BASES for b in BASES for c in BASES)
STANDARD_STOPS: tuple[str, ...] = ("TAA", "TAG", "TGA")
STANDARD_STARTS: tuple[str, ...] = ("ATG", "CTG", "TTG")

# Used only if Biopython is unavailable.  The canonical NCBI table 1.
_STANDARD_FORWARD: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AA_NAMES: dict[str, str] = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
    "*": "Stop",
}

AA_NAMES_ZH: dict[str, str] = {
    "A": "丙氨酸", "R": "精氨酸", "N": "天冬酰胺", "D": "天冬氨酸",
    "C": "半胱氨酸", "Q": "谷氨酰胺", "E": "谷氨酸", "G": "甘氨酸",
    "H": "组氨酸", "I": "异亮氨酸", "L": "亮氨酸", "K": "赖氨酸",
    "M": "甲硫氨酸", "F": "苯丙氨酸", "P": "脯氨酸", "S": "丝氨酸",
    "T": "苏氨酸", "W": "色氨酸", "Y": "酪氨酸", "V": "缬氨酸",
    "*": "终止",
}


def normalize_codon(codon: str) -> str:
    """Upper-case a codon and translate RNA U to DNA T."""
    return str(codon).strip().upper().replace("U", "T")


def validate_codon(codon: str) -> str:
    codon = normalize_codon(codon)
    if len(codon) != 3 or any(base not in BASES for base in codon):
        raise ValueError(f"非法密码子 {codon!r}: 必须是三个 A/C/G/T 字符。")
    return codon


@dataclass(frozen=True)
class GeneticCode:
    """Immutable description of one NCBI genetic code table."""

    table_id: int
    name: str
    sense_codons: tuple[str, ...]
    stop_codons: tuple[str, ...]
    start_codons: tuple[str, ...]
    forward_table: Mapping[str, str]

    @property
    def all_codons(self) -> tuple[str, ...]:
        return CODONS

    @property
    def amino_acids(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.forward_table.values())))

    def codon_to_amino_acid(self, codon: str) -> str:
        codon = normalize_codon(codon)
        if codon in self.stop_codons:
            return "*"
        try:
            return self.forward_table[codon]
        except KeyError as exc:
            raise ValueError(f"密码子 {codon!r} 不在此遗传密码表中。") from exc

    def is_sense(self, codon: str) -> bool:
        return normalize_codon(codon) in self.forward_table

    def is_stop(self, codon: str) -> bool:
        return normalize_codon(codon) in self.stop_codons

    def is_start(self, codon: str) -> bool:
        return normalize_codon(codon) in self.start_codons

    def translate(self, sequence: str, stop_symbol: str = "*") -> str:
        """Translate a nucleotide sequence in frame 0.

        Incomplete trailing bases are ignored.  Ambiguous codons become ``X``
        unless they are a recognised stop codon.
        """
        seq = str(sequence).upper().replace("U", "T")
        amino = []
        for pos in range(0, len(seq) - 2, 3):
            codon = seq[pos:pos + 3]
            if codon in self.stop_codons:
                amino.append(stop_symbol)
            elif codon in self.forward_table:
                amino.append(self.forward_table[codon])
            else:
                amino.append("X")
        return "".join(amino)

    def codon_table(self) -> list[dict[str, object]]:
        rows = []
        for codon in CODONS:
            aa = self.codon_to_amino_acid(codon)
            rows.append({
                "codon": codon,
                "amino_acid": aa,
                "amino_acid_name": AA_NAMES.get(aa, "Unknown"),
                "amino_acid_name_zh": AA_NAMES_ZH.get(aa, "未知"),
                "is_stop": codon in self.stop_codons,
                "is_start": codon in self.start_codons,
            })
        return rows


def _fallback_code(table_id: int) -> GeneticCode:
    if table_id != 1:
        raise ValueError(
            "未安装 Biopython，仅内置 NCBI 标准遗传密码表 (table_id=1)。"
            "请安装 biopython 以使用其他 NCBI 遗传密码表。"
        )
    fwd = {k: v for k, v in _STANDARD_FORWARD.items() if v != "*"}
    return GeneticCode(
        table_id=1,
        name="Standard",
        sense_codons=tuple(c for c in CODONS if c not in STANDARD_STOPS),
        stop_codons=STANDARD_STOPS,
        start_codons=STANDARD_STARTS,
        forward_table=MappingProxyType(fwd),
    )


@lru_cache(maxsize=32)
def get_genetic_code(table_id: int = 1) -> GeneticCode:
    """Return a cached :class:`GeneticCode` for an NCBI table id."""
    table_id = int(table_id)
    try:
        from Bio.Data import CodonTable
    except ImportError:
        return _fallback_code(table_id)

    try:
        table = CodonTable.unambiguous_dna_by_id[table_id]
    except KeyError as exc:
        valid = ", ".join(str(k) for k in sorted(CodonTable.unambiguous_dna_by_id))
        raise ValueError(f"未知 NCBI 遗传密码表 {table_id}。可用表: {valid}") from exc

    stop = tuple(c.replace("U", "T") for c in table.stop_codons)
    sense = tuple(c for c in CODONS if c not in stop)
    starts = tuple(c.replace("U", "T") for c in table.start_codons)
    fwd = {
        c.replace("U", "T"): aa
        for c, aa in table.forward_table.items()
    }
    return GeneticCode(
        table_id=table_id,
        name=table.names[0],
        sense_codons=sense,
        stop_codons=stop,
        start_codons=starts,
        forward_table=MappingProxyType(fwd),
    )


def list_genetic_codes() -> list[dict[str, object]]:
    """List all available NCBI tables (id, name, stop codons)."""
    try:
        from Bio.Data import CodonTable
    except ImportError:
        code = get_genetic_code(1)
        return [{"id": 1, "name": code.name, "stops": list(code.stop_codons), "n_sense": len(code.sense_codons)}]

    rows = []
    for table_id, table in sorted(CodonTable.unambiguous_dna_by_id.items()):
        stops = tuple(c.replace("U", "T") for c in table.stop_codons)
        rows.append({
            "id": int(table_id),
            "name": table.names[0],
            "stops": list(stops),
            "n_sense": 64 - len(stops),
        })
    return rows


def codon_frequencies(codons: Iterable[str], code: GeneticCode | None = None) -> dict[str, float]:
    """Count and normalise sense-codon frequencies in a sequence."""
    code = code or get_genetic_code(1)
    counts = {c: 0 for c in code.sense_codons}
    total = 0
    for codon in codons:
        codon = normalize_codon(codon)
        if codon in counts:
            counts[codon] += 1
            total += 1
    if total == 0:
        raise ValueError("密码子频率计算失败：没有可用的有义密码子。")
    return {c: n / total for c, n in counts.items()}
