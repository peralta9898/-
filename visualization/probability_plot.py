"""Probability and direct-event visualisations."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import plotly.graph_objects as go

from core.model_base import CodonModel
from core.mutation_classifier import classify_substitution
from core.transition_matrix import expected_direct_event_counts, state_distribution
from .theme import PALETTE, apply_layout


def target_probability_bar(
    model: CodonModel,
    start_codon: str,
    time: float,
    *,
    top_n: int = 25,
    dark: bool = False,
) -> go.Figure:
    dist = state_distribution(model, start_codon, time)
    order = np.argsort(dist)[::-1]
    selected = [i for i in order if dist[i] > 1e-12][:top_n]
    codons = [model.space.codon(int(i)) for i in selected]
    probs = [float(dist[i]) for i in selected]
    colors = []
    for codon in codons:
        klass = classify_substitution(start_codon, codon, model.space.code)
        colors.append(PALETTE[1] if klass.synonymous else PALETTE[7])
    fig = go.Figure(go.Bar(
        x=codons, y=probs, marker_color=colors,
        customdata=[
            classify_substitution(start_codon, c, model.space.code).change_type_zh for c in codons
        ],
        hovertemplate="%{x}: %{y:.4%}<br>%{customdata}<extra></extra>",
    ))
    apply_layout(
        fig, dark,
        title=f"{start_codon} 在 t={time:g} 时的主要目标密码子概率",
        height=440, showlegend=False,
    )
    fig.update_xaxes(title="目标密码子", tickangle=-60)
    fig.update_yaxes(title="概率", tickformat=".1%")
    return fig


def probability_curve(
    model: CodonModel,
    start_codon: str,
    target_codons: Sequence[str],
    times: Sequence[float],
    *,
    dark: bool = False,
) -> go.Figure:
    p_list = [model.calculate_transition_matrix(float(t)) for t in times]
    start = model.space.index(start_codon)
    fig = go.Figure()
    for k, target in enumerate(target_codons):
        j = model.space.index(target)
        y = [float(p[start, j]) for p in p_list]
        fig.add_trace(go.Scatter(
            x=list(times), y=y, mode="lines",
            name=f"{start_codon}→{target}",
            line={"width": 2.4, "color": PALETTE[k % len(PALETTE)]},
            hovertemplate=f"{start_codon}→{target}: %{{y:.4%}} (t=%{{x:g}})<extra></extra>",
        ))
    apply_layout(fig, dark, title=f"{start_codon} 的目标密码子概率随演化时间变化", height=460)
    fig.update_xaxes(title="演化时间 t（标准化速率单位）")
    fig.update_yaxes(title="转移概率", tickformat=".1%")
    return fig


def event_count_figure(
    model: CodonModel,
    start_codon: str,
    time: float,
    *,
    dark: bool = False,
) -> go.Figure:
    counts = expected_direct_event_counts(model, start_codon, time)
    labels = ["Q1 单碱基", "Q2 双碱基", "Q3 三碱基"]
    values = [counts["Q1"], counts["Q2"], counts["Q3"]]
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=[PALETTE[0], PALETTE[3], PALETTE[6]],
        text=[f"{v:.3f}" for v in values], textposition="outside",
        hovertemplate="%{x}: 期望 %{y:.4f} 次直接事件<extra></extra>",
    ))
    apply_layout(
        fig, dark,
        title=f"{start_codon} 在 [0, {time:g}] 内各层级的期望直接事件数",
        height=380, showlegend=False,
    )
    fig.update_yaxes(title="期望事件数（精确矩阵积分）")
    return fig


def grouped_probability_figure(
    model: CodonModel,
    start_codon: str,
    time: float,
    *,
    dark: bool = False,
) -> go.Figure:
    dist = state_distribution(model, start_codon, time)
    groups = {
        "同义": 0.0, "非同义": 0.0,
        "Q1": 0.0, "Q2": 0.0, "Q3": 0.0,
        "转换": 0.0, "颠换": 0.0,
    }
    for j, prob in enumerate(dist):
        if prob <= 1e-15:
            continue
        codon = model.space.codon(j)
        klass = classify_substitution(start_codon, codon, model.space.code)
        if klass.distance == 0:
            groups["同义"] += float(prob)  # identity is treated separately below
            continue
        groups["同义" if klass.synonymous else "非同义"] += float(prob)
        groups[klass.event_level] += float(prob)
        groups["转换"] += float(prob) * klass.n_transitions / max(1, klass.distance)
        groups["颠换"] += float(prob) * klass.n_transversions / max(1, klass.distance)
    # Remove identity from the synonymous category for a cleaner event summary.
    identity_prob = float(dist[model.space.index(start_codon)])
    groups["同义"] -= identity_prob
    identity_groups = {
        "身份概率": identity_prob,
        "同义变化": groups["同义"],
        "非同义变化": groups["非同义"],
        "任意变化": 1.0 - identity_prob,
        "Q1 直接事件": groups["Q1"],
        "Q2 直接事件": groups["Q2"],
        "Q3 直接事件": groups["Q3"],
        "转换贡献": groups["转换"],
        "颠换贡献": groups["颠换"],
    }
    fig = go.Figure(go.Bar(
        x=list(identity_groups), y=list(identity_groups.values()),
        marker_color=PALETTE[:len(identity_groups)],
        hovertemplate="%{x}: %{y:.4%}<extra></extra>",
    ))
    apply_layout(
        fig, dark,
        title=f"{start_codon} 在 t={time:g} 的结局概率分解",
        height=430, showlegend=False,
    )
    fig.update_xaxes(tickangle=-35)
    fig.update_yaxes(title="概率", tickformat=".1%")
    return fig


def gillespie_vs_matrix_figure(
    comparison: dict[str, object],
    model: CodonModel,
    *,
    dark: bool = False,
) -> go.Figure:
    theoretical = np.asarray(comparison["theoretical"], dtype=float)
    empirical = np.asarray(comparison["empirical"], dtype=float)
    active = np.where(theoretical > 1e-12)[0]
    labels = [model.space.codon(int(i)) for i in active]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=theoretical[active], name="矩阵概率 P(t)",
        marker_color=PALETTE[0], opacity=0.7,
    ))
    fig.add_trace(go.Scatter(
        x=labels, y=empirical[active], mode="markers", name="Gillespie 频率",
        marker={"color": PALETTE[7], "size": 7},
    ))
    apply_layout(
        fig, dark,
        title=f"Gillespie vs 矩阵概率（n={comparison['n_replicates']}，TV={comparison['tv_distance']:.4f}）",
        height=450,
    )
    fig.update_xaxes(title="最终密码子", tickangle=-60)
    fig.update_yaxes(title="概率", tickformat=".1%")
    return fig


def probability_matrix_figure(
    model: CodonModel,
    time: float,
    *,
    start_codon: str | None = None,
    top_states: int = 60,
    dark: bool = False,
) -> go.Figure:
    p = model.calculate_transition_matrix(time)
    if start_codon is not None:
        p = p[[model.space.index(start_codon)]]
        ylabels = [start_codon]
    else:
        # Show rows with the largest expected change, plus all columns.
        rows = np.argsort(-np.sum(1.0 - p, axis=1))[:top_states]
        p = p[rows]
        ylabels = [model.space.codon(int(i)) for i in rows]
    fig = go.Figure(go.Heatmap(
        z=p,
        x=list(model.space.codons),
        y=ylabels,
        colorscale="Blues" if not dark else "Viridis",
        colorbar={"title": "P(t)"},
        hovertemplate="起始 %{y} → 目标 %{x}<br>概率 %{z:.4%}<extra></extra>",
    ))
    apply_layout(fig, dark, title=f"t={time:g} 的转移概率矩阵", height=700, showlegend=False)
    fig.update_xaxes(title="目标密码子", tickangle=-90, tickfont={"size": 9})
    fig.update_yaxes(title="起始密码子", tickfont={"size": 9})
    return fig
