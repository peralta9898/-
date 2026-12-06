"""Sequence import, CDS validation and codon-alignment handling.

The importer deliberately separates *reading* sequences from *accepting a
codon alignment*.  A nucleotide alignment is not automatically a codon
alignment: sequences must have equal length, length divisible by three,
frame-consistent gaps, valid nucleotides and no internal stop codons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Iterable, TextIO

import numpy as np

from core.codon_space import CodonSpace
from core.genetic_code import GeneticCode, get_genetic_code, normalize_codon

try:
    from Bio import SeqIO
except ImportError:  # pragma: no cover
    SeqIO = None  # type: ignore[assignment]

ALLOWED_NUCLEOTIDES = set("ACGTN-?")
VALID_FORMATS = ("fasta", "phylip", "nexus", "csv")


@dataclass
class SequenceRecord:
    name: str
    sequence: str
    description: str = ""

    def __post_init__(self) -> None:
        self.sequence = "".join(str(self.sequence).split()).upper().replace("U", "T").replace("?", "N")


@dataclass
class ValidationReport:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_taxa: int = 0
    alignment_length: int = 0
    n_codon_sites: int = 0
    n_gap_codons: int = 0
    n_missing_codons: int = 0
    n_sense_codons: int = 0
    stop_codons: list[str] = field(default_factory=list)
    terminal_stop_removed: int = 0
    reading_frame_used: int = 0
    frame_stop_fractions: dict[str, float] = field(default_factory=dict)
    is_synthetic: bool = False

    def add_error(self, message: str) -> None:
        self.ok = False
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "n_taxa": self.n_taxa,
            "alignment_length": self.alignment_length,
            "n_codon_sites": self.n_codon_sites,
            "n_gap_codons": self.n_gap_codons,
            "n_missing_codons": self.n_missing_codons,
            "n_sense_codons": self.n_sense_codons,
            "stop_codons": list(self.stop_codons),
            "terminal_stop_removed": self.terminal_stop_removed,
            "reading_frame_used": self.reading_frame_used,
            "frame_stop_fractions": dict(self.frame_stop_fractions),
            "is_synthetic": self.is_synthetic,
        }


@dataclass
class CodonAlignment:
    records: list[SequenceRecord]
    codons: np.ndarray  # object array: n_taxa x n_sites, strings or '---'
    state_matrix: np.ndarray  # int matrix, -1 = missing
    space: CodonSpace
    report: ValidationReport
    source: str = "user input"

    @property
    def names(self) -> list[str]:
        return [r.name for r in self.records]

    @property
    def n_taxa(self) -> int:
        return len(self.records)

    @property
    def n_sites(self) -> int:
        return int(self.codons.shape[1])

    @property
    def nucleotide_length(self) -> int:
        return 3 * self.n_sites

    @property
    def is_synthetic(self) -> bool:
        return bool(self.report.is_synthetic)

    @property
    def provenance(self) -> str:
        return "内置演示数据" if self.is_synthetic else f"用户/外部数据: {self.source}"

    def sequence_dict(self) -> dict[str, str]:
        return {r.name: r.sequence for r in self.records}

    def codon_dict(self) -> dict[str, list[str]]:
        return {name: list(self.codons[i]) for i, name in enumerate(self.names)}

    def nucleotide_alignment(self) -> dict[str, str]:
        return self.sequence_dict()

    def numeric_sequences(self) -> dict[str, np.ndarray]:
        return {name: self.state_matrix[i].copy() for i, name in enumerate(self.names)}

    def site_patterns(self) -> tuple[np.ndarray, np.ndarray]:
        """Collapse columns into unique patterns and return (patterns, counts)."""
        patterns: dict[tuple[int, ...], int] = {}
        for site in range(self.n_sites):
            key = tuple(int(v) for v in self.state_matrix[:, site])
            patterns[key] = patterns.get(key, 0) + 1
        keys = list(patterns)
        matrix = np.asarray(keys, dtype=int).reshape(len(keys), self.n_taxa)
        counts = np.asarray([patterns[k] for k in keys], dtype=int)
        return matrix, counts

    def subset_sites(self, positions: Iterable[int]) -> "CodonAlignment":
        positions = list(positions)
        codons = self.codons[:, positions]
        state = self.state_matrix[:, positions]
        records = [
            SequenceRecord(r.name, "".join(str(c) for c in codons[i]), r.description)
            for i, r in enumerate(self.records)
        ]
        report = ValidationReport(**{**self.report.__dict__})
        report.n_codon_sites = len(positions)
        report.alignment_length = 3 * len(positions)
        report.n_gap_codons = int(np.sum(codons == "---"))
        report.n_missing_codons = int(np.sum(state < 0))
        report.n_sense_codons = int(np.sum(state >= 0))
        return CodonAlignment(records, codons, state, self.space, report, self.source)

    def to_fasta(self) -> str:
        lines = []
        provenance = "synthetic" if self.is_synthetic else "user_data"
        for record in self.records:
            lines.append(f">{record.name} {provenance} {record.description}".rstrip())
            seq = record.sequence
            for i in range(0, len(seq), 70):
                lines.append(seq[i:i + 70])
        return "\n".join(lines) + "\n"

    def write_fasta(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_fasta(), encoding="utf-8")
        return path

    def to_phylip(self, relaxed: bool = True) -> str:
        names = self.names
        width = max(len(n) for n in names) + 2 if not relaxed else 0
        lines = [f"{self.n_taxa} {self.nucleotide_length}"]
        for i, record in enumerate(self.records):
            if relaxed:
                lines.append(f"{record.name}  {record.sequence}")
            else:
                lines.append(f"{record.name:<{width}}{record.sequence}")
        return "\n".join(lines) + "\n"

    def write_phylip(self, path: str | Path, relaxed: bool = True) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_phylip(relaxed=relaxed), encoding="utf-8")
        return path

    def summary(self) -> dict[str, object]:
        return {
            "n_taxa": self.n_taxa,
            "n_codon_sites": self.n_sites,
            "nucleotide_length": self.nucleotide_length,
            "provenance": self.provenance,
            **self.report.to_dict(),
        }


def read_sequences(
    source: str | Path | TextIO,
    format: str | None = None,
    source_name: str | None = None,
) -> list[SequenceRecord]:
    """Read FASTA, PHYLIP, NEXUS or CSV sequences."""
    if hasattr(source, "read"):
        text = source.read()
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        fmt = _normalise_format(format)
        if fmt is None:
            raise ValueError("从文件对象读取时必须显式指定 format。")
        return _read_text(text, fmt)
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"序列文件不存在: {path}")
    fmt = _normalise_format(format) or _detect_format(path)
    text = path.read_text(encoding="utf-8-sig")
    return _read_text(text, fmt)


def _normalise_format(format: str | None) -> str | None:
    if format is None:
        return None
    fmt = format.strip().lower()
    aliases = {"fa": "fasta", "fna": "fasta", "phy": "phylip", "nex": "nexus", "tsv": "csv"}
    fmt = aliases.get(fmt, fmt)
    if fmt not in VALID_FORMATS:
        raise ValueError(f"不支持的序列格式 {format!r}。可选: {', '.join(VALID_FORMATS)}")
    return fmt


def _detect_format(path: Path) -> str:
    suffix = path.suffix.lower()
    mapping = {
        ".fa": "fasta", ".fasta": "fasta", ".fna": "fasta", ".fas": "fasta",
        ".phy": "phylip", ".phylip": "phylip", ".nex": "nexus", ".nexus": "nexus",
        ".csv": "csv", ".tsv": "csv",
    }
    if suffix not in mapping:
        raise ValueError(f"无法从扩展名 {suffix!r} 判断格式，请显式指定 format。")
    return mapping[suffix]


def _read_text(text: str, fmt: str) -> list[SequenceRecord]:
    if fmt == "csv":
        return _read_csv(text)
    if SeqIO is None:
        raise ImportError("读取 FASTA/PHYLIP/NEXUS 需要 Biopython。")
    try:
        records = list(SeqIO.parse(StringIO(text), fmt))
    except Exception as exc:
        raise ValueError(f"{fmt} 解析失败: {exc}") from exc
    if not records:
        raise ValueError(f"{fmt} 文件中没有序列。")
    out = []
    seen = set()
    for record in records:
        name = str(record.id).strip()
        if not name:
            raise ValueError("序列缺少名称。")
        if name in seen:
            raise ValueError(f"重复的序列名称: {name}")
        seen.add(name)
        out.append(SequenceRecord(name, str(record.seq), str(record.description)))
    return out


def _read_csv(text: str) -> list[SequenceRecord]:
    import pandas as pd

    try:
        df = pd.read_csv(StringIO(text), keep_default_na=False)
    except Exception as exc:
        raise ValueError(f"CSV 解析失败: {exc}") from exc
    if df.empty:
        raise ValueError("CSV 文件为空。")
    lower = {str(c).strip().lower(): c for c in df.columns}
    name_col = next((lower[k] for k in ("name", "id", "taxon", "species", "名称") if k in lower), None)
    seq_col = next((lower[k] for k in ("sequence", "seq", "cds", "序列") if k in lower), None)
    if name_col is None or seq_col is None:
        if df.shape[1] < 2:
            raise ValueError("CSV 至少需要两列：序列名称与序列。")
        name_col, seq_col = df.columns[0], df.columns[1]
    out = []
    for _, row in df.iterrows():
        name = str(row[name_col]).strip()
        sequence = str(row[seq_col]).strip()
        if not name or name.lower() == "nan":
            raise ValueError("CSV 中存在空序列名称。")
        if not sequence or sequence.lower() == "nan":
            raise ValueError(f"序列 {name} 为空。")
        out.append(SequenceRecord(name, sequence))
    if not out:
        raise ValueError("CSV 中没有有效序列。")
    return out


def validate_codon_alignment(
    records: list[SequenceRecord],
    code: GeneticCode | None = None,
    allow_terminal_stop: bool = True,
    source: str = "user input",
    check_reading_frame: bool = True,
) -> CodonAlignment:
    """Validate nucleotide records and convert them to a codon alignment."""
    code = code or get_genetic_code(1)
    space = CodonSpace(code)
    report = ValidationReport(n_taxa=len(records))
    source_lower = source.lower()
    report.is_synthetic = any(
        token in " ".join(r.description.lower() for r in records) or token in source_lower
        for token in ("synthetic", "simulated", "合成", "模拟")
    )

    if len(records) < 2:
        report.add_error("至少需要两条序列才能构建密码子比对。")
    names = [r.name for r in records]
    if len(set(names)) != len(names):
        report.add_error("序列名称必须唯一。")
    if not records:
        report.add_error("没有可分析的序列。")
        return CodonAlignment(records, np.empty((0, 0), dtype=object), np.empty((0, 0), dtype=int), space, report, source)

    lengths = {len(r.sequence) for r in records}
    if len(lengths) != 1:
        report.add_error(
            "序列长度不一致，这不是一个已比对的多序列文件。请先进行密码子水平比对。"
        )
        report.alignment_length = max(lengths)
        return CodonAlignment(records, np.empty((len(records), 0), dtype=object), np.empty((len(records), 0), dtype=int), space, report, source)

    length = len(records[0].sequence)
    report.alignment_length = length
    if length == 0:
        report.add_error("比对长度为 0。")
    if length % 3 != 0:
        report.add_error(f"比对长度为 {length}，不是 3 的倍数；无法按密码子阅读框切分。")

    illegal: dict[str, set[str]] = {}
    for record in records:
        bad = set(record.sequence) - ALLOWED_NUCLEOTIDES
        if bad:
            illegal[record.name] = bad
    if illegal:
        rendered = "; ".join(f"{k}: {''.join(sorted(v))}" for k, v in illegal.items())
        report.add_error(f"存在非法核苷酸字符（仅允许 A/C/G/T/N/？/-）：{rendered}")

    if report.errors:
        return CodonAlignment(records, np.empty((len(records), 0), dtype=object), np.empty((len(records), 0), dtype=int), space, report, source)

    if check_reading_frame:
        fractions = {}
        for record in records:
            clean = record.sequence.replace("-", "N")
            frame_counts = []
            for frame in range(3):
                codons = [clean[i:i + 3] for i in range(frame, len(clean) - 2, 3)]
                usable = [c for c in codons if "N" not in c]
                if not usable:
                    frame_counts.append(0.0)
                    continue
                stops = sum(c in code.stop_codons for c in usable[:-1])  # ignore terminal
                frame_counts.append(stops / max(1, len(usable) - 1))
            fractions[record.name] = frame_counts
        mean_frames = np.mean([v for v in fractions.values()], axis=0)
        report.frame_stop_fractions = {
            f"frame_{i}": float(mean_frames[i]) for i in range(3)
        }
        if mean_frames[0] > 0.05 and min(mean_frames[1], mean_frames[2]) < mean_frames[0] - 0.03:
            report.add_error(
                "按第 1 个碱基起始（frame 0）翻译时出现大量内部终止密码子，"
                "而其他阅读框明显更少。请检查序列方向与阅读框；不能把普通核苷酸比对当作密码子比对。"
            )
            return CodonAlignment(records, np.empty((len(records), 0), dtype=object), np.empty((len(records), 0), dtype=int), space, report, source)

    n_sites = length // 3
    codon_array = np.empty((len(records), n_sites), dtype=object)
    state_matrix = np.full((len(records), n_sites), -1, dtype=int)
    stop_records: list[str] = []
    for i, record in enumerate(records):
        for site in range(n_sites):
            raw = record.sequence[site * 3:(site + 1) * 3]
            if set(raw) <= {"-", "?"}:
                codon = "---"
            elif any(ch in "N?" for ch in raw) or "-" in raw:
                # Any ambiguous or gapped base makes the whole codon missing.
                if "-" in raw and not raw.count("-") == 3:
                    report.add_error(
                        f"序列 {record.name} 的第 {site + 1} 个密码子含不完整缺口 {raw!r}；"
                        "这破坏了密码子阅读框。"
                    )
                    codon = "---"
                else:
                    codon = "---"
            else:
                codon = normalize_codon(raw)
                if codon in code.stop_codons:
                    stop_records.append(f"{record.name}:{site + 1}:{codon}")
                    if site == n_sites - 1 and allow_terminal_stop:
                        original_stop = codon
                        codon = "---"
                        report.terminal_stop_removed += 1
                        report.add_warning(
                            f"检测到末端终止密码子 {record.name} {original_stop} (site {site + 1})，"
                            "已作为缺失数据处理。"
                        )
                    else:
                        report.add_error(
                            f"序列 {record.name} 在第 {site + 1} 个密码子出现终止密码子 {codon}；"
                            "终止密码子不在有义状态空间中。"
                        )
                elif codon not in code.forward_table:
                    report.add_error(f"序列 {record.name} 密码子 {codon} 无法翻译。")
                    codon = "---"
            codon_array[i, site] = codon
            if codon in code.forward_table:
                state_matrix[i, site] = space.index(codon)
                report.n_sense_codons += 1
            elif codon == "---":
                report.n_gap_codons += 1
                report.n_missing_codons += 1

    # If a terminal column is a stop codon in every sequence, remove the whole
    # final codon column so it does not influence site counts.
    if report.terminal_stop_removed and n_sites > 1:
        last_stops = [r.sequence[-3:] for r in records]
        if all(c in code.stop_codons for c in last_stops):
            codon_array = codon_array[:, :-1]
            state_matrix = state_matrix[:, :-1]
            report.n_codon_sites = n_sites - 1
            report.add_warning("所有序列的最后一个密码子均为终止密码子，已整体移除以避免零信息列。")
            n_sites -= 1

    report.n_codon_sites = n_sites
    report.stop_codons = stop_records
    if report.n_sense_codons == 0:
        report.add_error("比对中没有任何可用的有义密码子。")
    if n_sites > 0 and report.n_missing_codons / (len(records) * n_sites) > 0.5:
        report.add_warning("超过 50% 的密码子为缺口或缺失，估计结果可能不稳定。")

    return CodonAlignment(records, codon_array, state_matrix, space, report, source)


def load_codon_alignment(
    path: str | Path,
    format: str | None = None,
    table_id: int = 1,
    allow_terminal_stop: bool = True,
    check_reading_frame: bool = True,
) -> CodonAlignment:
    """Read and validate a codon alignment in one call."""
    code = get_genetic_code(table_id)
    records = read_sequences(path, format=format)
    alignment = validate_codon_alignment(
        records,
        code=code,
        allow_terminal_stop=allow_terminal_stop,
        source=str(path),
        check_reading_frame=check_reading_frame,
    )
    if not alignment.report.ok:
        raise ValueError("密码子比对校验失败：\n- " + "\n- ".join(alignment.report.errors))
    return alignment


def alignment_from_string(text: str, format: str = "fasta", table_id: int = 1) -> CodonAlignment:
    records = read_sequences(StringIO(text), format=format)
    alignment = validate_codon_alignment(records, get_genetic_code(table_id), source="uploaded text")
    if not alignment.report.ok:
        raise ValueError("密码子比对校验失败：\n- " + "\n- ".join(alignment.report.errors))
    return alignment
