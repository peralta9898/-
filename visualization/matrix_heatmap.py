"""Interactive 61 x 61 codon rate-matrix heatmaps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.model_base import CodonModel
from core.mutation_classifier import classify_substitution
from core.rate_matrix import pair_annotations
from .theme import apply_layout, theme


def _hover_payload(model: CodonModel, i: int, j: int) -> tuple[str, ...]:
    from_codon = model.space.codon(i)
    to_codon = model.space.codon(j)
    klass = classify_substitution(from_codon, to_codon, model.space.code)
    return (
        from_codon,
        to_codon,
        f"Q{klass.distance}" if klass.distance else "对角",
        klass.change_type_zh,
        klass.selection_class_zh,
        ",".join(str(p) for p in klass.positions) if klass.positions else "-",
        f"{klass.amino_acid_from}→{klass.amino_acid_to}",
    )


def rate_matrix_figure(
    matrix: np.ndarray,
    model: CodonModel,
    *,
    title: str = "密码子速率矩阵",
    dark: bool = False,
    log_scale: bool = True,
    row_codons: list[str] | None = None,
    col_codons: list[str] | None = None,
    height: int = 760,
) -> go.Figure:
    """Heatmap with rich hover metadata and log10(1+rate) scaling."""
    matrix = np.asarray(matrix, dtype=float)
    rows = row_codons or list(model.space.codons)
    cols = col_codons or list(model.space.codons)
    row_idx = [model.space.index(c) for c in rows]
    col_idx = [model.space.index(c) for c in cols]
    sub = matrix[np.ix_(row_idx, col_idx)]
    off = sub.copy()
    diag_mask = np.array([[r == c for c in col_idx] for r in row_idx])
    off[diag_mask] = np.nan
    if log_scale:
        z = np.log10(np.clip(off, 0.0, None) + 1e-10)
        colorbar_title = "log10(速率 + 1e-10)"
    else:
        z = off
        colorbar_title = "速率"
    custom = np.empty((len(rows), len(cols), 7), dtype=object)
    for a, i in enumerate(row_idx):
        for b, j in enumerate(col_idx):
            custom[a, b] = _hover_payload(model, i, j)
    fig = go.Figure(go.Heatmap(
        z=z,
        x=cols,
        y=rows,
        customdata=custom,
        colorscale="Turbo" if not dark else "Viridis",
        colorbar={"title": colorbar_title, "thickness": 14},
        hovertemplate=(
            "<b>%{customdata[0]} → %{customdata[1]}</b><br>"
            "类别: %{customdata[2]} / %{customdata[3]}<br>"
            "选择: %{customdata[4]}；氨基酸: %{customdata[6]}<br>"
            "改变位置: %{customdata[5]}<br>"
            "矩阵值: %{z:.5g}<extra></extra>"
        ),
        xgap=0.2,
        ygap=0.2,
    ))
    apply_layout(
        fig, dark, title=title, height=height,
        margin={"l": 60, "r": 30, "t": 56, "b": 60}, showlegend=False,
    )
    fig.update_xaxes(title="目标密码子", tickfont={"size": 9}, tickangle=-90)
    fig.update_yaxes(title="起始密码子", tickfont={"size": 9}, autorange="reversed")
    fig.update_layout(yaxis={"scaleanchor": "x", "scaleratio": 1})
    return fig


def component_figure(
    model: CodonModel,
    level: str,
    *,
    dark: bool = False,
    log_scale: bool = True,
    row_codons: list[str] | None = None,
    col_codons: list[str] | None = None,
) -> go.Figure:
    components = model.component_matrices()
    if level not in components:
        raise ValueError(f"模型没有 {level} 组件。")
    return rate_matrix_figure(
        components[level], model, title=f"{level} 瞬时速率矩阵",
        dark=dark, log_scale=log_scale, row_codons=row_codons, col_codons=col_codons,
    )


def matrix_long_dataframe(
    matrix: np.ndarray,
    model: CodonModel,
    *,
    source_codons: list[str] | None = None,
    target_codons: list[str] | None = None,
) -> pd.DataFrame:
    matrix = np.asarray(matrix, dtype=float)
    rows = source_codons or list(model.space.codons)
    cols = target_codons or list(model.space.codons)
    records: list[dict[str, Any]] = []
    ann = pair_annotations(model.space)
    for a in rows:
        i = model.space.index(a)
        for b in cols:
            j = model.space.index(b)
            klass = classify_substitution(a, b, model.space.code)
            records.append({
                "from_codon": a,
                "to_codon": b,
                "rate": float(matrix[i, j]),
                "distance": int(ann.distance[i, j]),
                "event_level": f"Q{ann.distance[i, j]}" if i != j else "Q0",
                "n_transitions": int(ann.n_transitions[i, j]),
                "n_transversions": int(ann.n_transversions[i, j]),
                "synonymous": bool(ann.synonymous[i, j]) if i != j else True,
                "positions_1based": ",".join(str(p) for p in klass.positions),
                "aa_from": klass.amino_acid_from,
                "aa_to": klass.amino_acid_to,
            })
    return pd.DataFrame(records)


def matrix_summary(model: CodonModel, matrix: np.ndarray) -> dict[str, Any]:
    components = model.component_matrices()
    shares = {}
    total = sum(components.values())
    for level, comp in components.items():
        off = comp.copy()
        np.fill_diagonal(off, 0.0)
        total_off = total.copy()
        np.fill_diagonal(total_off, 0.0)
        shares[level] = float(off.sum() / total_off.sum()) if total_off.sum() > 0 else 0.0
    return {
        "n_states": model.n_states,
        "n_nonzero": int(np.count_nonzero(matrix)),
        "min_offdiag": float(np.min(matrix[matrix > 0])) if np.any(matrix > 0) else 0.0,
        "max_offdiag": float(np.max(matrix)) if matrix.size else 0.0,
        "component_rate_shares": shares,
        "normalization": model.normalization,
    }
