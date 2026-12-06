"""Descriptive codon usage and observed-difference statistics."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from core.genetic_code import AA_NAMES, AA_NAMES_ZH, GeneticCode, get_genetic_code
from core.mutation_classifier import classify_substitution
from .sequence_analysis import CodonAlignment


def codon_usage_counts(alignment: CodonAlignment) -> dict[str, int]:
    counts = Counter()
    for codon in np.asarray(alignment.codons).ravel():
        codon = str(codon)
        if codon in alignment.space.code.forward_table:
            counts[codon] += 1
    return {codon: counts.get(codon, 0) for codon in alignment.space.codons}


def codon_usage_table(
    alignment: CodonAlignment,
    code: GeneticCode | None = None,
) -> pd.DataFrame:
    code = code or alignment.space.code
    counts = codon_usage_counts(alignment)
    total = sum(counts.values())
    family_counts: dict[str, int] = {}
    for codon, count in counts.items():
        aa = code.codon_to_amino_acid(codon)
        family_counts[aa] = family_counts.get(aa, 0) + count
    family_sizes: dict[str, int] = {}
    for codon in alignment.space.codons:
        aa = code.codon_to_amino_acid(codon)
        family_sizes[aa] = family_sizes.get(aa, 0) + 1
    rows = []
    for codon in alignment.space.codons:
        aa = code.codon_to_amino_acid(codon)
        count = counts[codon]
        freq = count / total if total else 0.0
        family_mean = family_counts[aa] / family_sizes[aa] if family_sizes[aa] and total else 0.0
        rscu = count / family_mean if family_mean > 0 else 1.0
        rows.append({
            "codon": codon,
            "amino_acid": aa,
            "amino_acid_name": AA_NAMES.get(aa, "Unknown"),
            "amino_acid_name_zh": AA_NAMES_ZH.get(aa, "未知"),
            "count": count,
            "frequency": freq,
            "family_size": family_sizes[aa],
            "RSCU": rscu,
            "is_start": code.is_start(codon),
            "is_stop": False,
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["amino_acid", "codon"]).reset_index(drop=True)


def per_taxon_usage(alignment: CodonAlignment) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(alignment.names):
        codons = [str(c) for c in alignment.codons[i] if str(c) in alignment.space.index_map]
        total = len(codons)
        gc3 = sum(c[2] in "GC" for c in codons) / total if total else float("nan")
        gc = sum(base in "GC" for c in codons for base in c) / (3 * total) if total else float("nan")
        rows.append({
            "taxon": name,
            "sense_codons": total,
            "GC3": gc3,
            "GC": gc,
            "missing": alignment.n_sites - total,
        })
    return pd.DataFrame(rows)


def pairwise_identity_matrix(alignment: CodonAlignment) -> pd.DataFrame:
    names = alignment.names
    matrix = np.eye(len(names), dtype=float)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = alignment.state_matrix[i], alignment.state_matrix[j]
            valid = (a >= 0) & (b >= 0)
            identity = float(np.mean(a[valid] == b[valid])) if np.any(valid) else float("nan")
            matrix[i, j] = matrix[j, i] = identity
    return pd.DataFrame(matrix, index=names, columns=names)


def observed_pairwise_changes(
    alignment: CodonAlignment,
    max_site_rows: int = 10_000,
) -> dict[str, Any]:
    """Classify observed pairwise differences (not inferred direct events)."""
    counts = {
        "compared_codon_pairs": 0,
        "identical": 0,
        "differences": 0,
        "Q1": 0, "Q2": 0, "Q3": 0,
        "synonymous": 0, "nonsynonymous": 0,
        "transitions": 0, "transversions": 0,
    }
    changes: Counter[tuple[str, str]] = Counter()
    site_rows: list[dict[str, Any]] = []
    names = alignment.names
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            for site in range(alignment.n_sites):
                a_idx, b_idx = int(alignment.state_matrix[i, site]), int(alignment.state_matrix[j, site])
                if a_idx < 0 or b_idx < 0:
                    continue
                counts["compared_codon_pairs"] += 1
                if a_idx == b_idx:
                    counts["identical"] += 1
                    continue
                a = alignment.space.codon(a_idx)
                b = alignment.space.codon(b_idx)
                klass = classify_substitution(a, b, alignment.space.code)
                counts["differences"] += 1
                counts[klass.event_level] += 1
                counts["synonymous" if klass.synonymous else "nonsynonymous"] += 1
                counts["transitions"] += klass.n_transitions
                counts["transversions"] += klass.n_transversions
                changes[(a, b)] += 1
                if len(site_rows) < max_site_rows:
                    site_rows.append({
                        "taxon_1": names[i],
                        "taxon_2": names[j],
                        "site": site + 1,
                        "codon_1": a,
                        "codon_2": b,
                        "hamming_distance": klass.distance,
                        "positions_1based": ",".join(str(p) for p in klass.positions),
                        "change_type": klass.change_type_zh,
                        "selection": klass.selection_class_zh,
                        "aa_from": klass.amino_acid_from,
                        "aa_to": klass.amino_acid_to,
                    })
    change_rows = [
        {"from_codon": a, "to_codon": b, "count": n}
        for (a, b), n in changes.most_common()
    ]
    return {
        "counts": counts,
        "changes": pd.DataFrame(change_rows),
        "site_rows": pd.DataFrame(site_rows),
        "caveat": "这些是序列间观察到的密码子差异，不等同于系统发生历史上的直接替换事件。",
    }


def site_variability(alignment: CodonAlignment) -> pd.DataFrame:
    rows = []
    for site in range(alignment.n_sites):
        col = alignment.state_matrix[:, site]
        observed = col[col >= 0]
        if observed.size == 0:
            rows.append({"site": site + 1, "n_observed": 0, "n_distinct": 0, "variable": False, "major_codon": "---", "major_frequency": np.nan})
            continue
        values, counts = np.unique(observed, return_counts=True)
        order = np.argsort(counts)[::-1]
        rows.append({
            "site": site + 1,
            "n_observed": int(observed.size),
            "n_distinct": int(values.size),
            "variable": bool(values.size > 1),
            "major_codon": alignment.space.codon(int(values[order[0]])),
            "major_frequency": float(counts[order[0]] / observed.size),
        })
    return pd.DataFrame(rows)


def effective_number_of_codons(alignment: CodonAlignment) -> float:
    """Average within-family effective codon number, ``1 / sum(p_i^2)``.

    This is a transparent descriptive summary, not Wright's finite-sample
    corrected Nc; it is labelled as such in reports.
    """
    code = alignment.space.code
    usage = codon_usage_counts(alignment)
    families: dict[str, list[int]] = {}
    for codon in alignment.space.codons:
        families.setdefault(code.codon_to_amino_acid(codon), []).append(usage[codon])
    nc_values = []
    for counts in families.values():
        total = sum(counts)
        if total <= 0:
            continue
        p = np.asarray(counts, dtype=float) / total
        nc_values.append(float(1.0 / np.sum(p ** 2)))
    return float(np.mean(nc_values)) if nc_values else float("nan")


def summary(alignment: CodonAlignment) -> dict[str, Any]:
    changes = observed_pairwise_changes(alignment)["counts"]
    return {
        "n_taxa": alignment.n_taxa,
        "n_sites": alignment.n_sites,
        "sense_codons": int(np.sum(alignment.state_matrix >= 0)),
        "missing_codons": int(np.sum(alignment.state_matrix < 0)),
        "variable_sites": int(site_variability(alignment)["variable"].sum()),
        "ENC": effective_number_of_codons(alignment),
        "pairwise_differences": changes["differences"],
        "observed_Q1": changes["Q1"],
        "observed_Q2": changes["Q2"],
        "observed_Q3": changes["Q3"],
        "observed_synonymous": changes["synonymous"],
        "observed_nonsynonymous": changes["nonsynonymous"],
        "data_type": "synthetic" if alignment.is_synthetic else "real/user",
    }
