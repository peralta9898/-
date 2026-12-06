"""Model-comparison diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from analysis.model_comparison import ModelComparisonResult
from .theme import PALETTE, apply_layout


def information_criteria_figure(
    comparison: ModelComparisonResult,
    *,
    dark: bool = False,
) -> go.Figure:
    records = list(comparison.records.values())
    labels = [f"{r.key}: {r.model_name}" for r in records]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="AIC", x=labels, y=[r.aic for r in records],
        marker_color=PALETTE[0],
        hovertemplate="%{x}<br>AIC=%{y:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="BIC", x=labels, y=[r.bic for r in records],
        marker_color=PALETTE[3],
        hovertemplate="%{x}<br>BIC=%{y:.2f}<extra></extra>",
    ))
    apply_layout(fig, dark, title="AIC / BIC 模型比较（越低越好）", height=470)
    fig.update_xaxes(tickangle=-25)
    fig.update_yaxes(title="信息准则值")
    return fig


def delta_ic_figure(comparison: ModelComparisonResult, *, dark: bool = False) -> go.Figure:
    records = list(comparison.records.values())
    labels = [f"{r.key}: {r.model_name}" for r in records]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=[r.delta_aic for r in records], name="ΔAIC",
        marker_color=PALETTE[1],
        hovertemplate="%{x}<br>ΔAIC=%{y:.2f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=labels, y=[r.delta_bic for r in records], name="ΔBIC",
        marker_color=PALETTE[7],
        hovertemplate="%{x}<br>ΔBIC=%{y:.2f}<extra></extra>",
    ))
    apply_layout(fig, dark, title="相对最佳模型的 ΔAIC / ΔBIC", height=440)
    fig.update_xaxes(tickangle=-25)
    fig.update_yaxes(title="Δ（越低越好）")
    return fig


def parameter_forest_figure(
    comparison: ModelComparisonResult,
    *,
    dark: bool = False,
) -> go.Figure:
    fig = go.Figure()
    colors = {"kappa": PALETTE[0], "omega": PALETTE[7], "r2_over_r1": PALETTE[1], "r3_over_r1": PALETTE[6]}
    for idx, record in enumerate(comparison.records.values()):
        names = list(record.estimate.parameters)
        values = np.asarray([record.estimate.parameters[n] for n in names])
        errors = [record.estimate.standard_errors.get(n) for n in names]
        y = [f"{record.key}:{n}" for n in names]
        for i, (name, value) in enumerate(zip(names, values)):
            se = errors[i]
            if se is not None:
                fig.add_trace(go.Scatter(
                    x=[value], y=[y[i]], mode="markers",
                    error_x={"type": "data", "array": [1.96 * se]},
                    marker={"color": colors.get(name, PALETTE[0]), "size": 9},
                    name=name, showlegend=(idx == 0),
                    hovertemplate=f"{record.key} {name}<br>估计=%{{x:.4f}}<br>95% CI=±{1.96 * se:.4f}<extra></extra>",
                ))
            else:
                fig.add_trace(go.Scatter(
                    x=[value], y=[y[i]], mode="markers",
                    marker={"color": colors.get(name, PALETTE[0]), "size": 9, "symbol": "x"},
                    name=name, showlegend=False,
                    hovertemplate=f"{record.key} {name}<br>估计=%{{x:.4f}}（无标准误/边界）<extra></extra>",
                ))
    apply_layout(fig, dark, title="参数点估计与 95% Wald 置信区间（仅适用时）", height=500)
    fig.update_xaxes(title="参数值（rates 为标准化后的相对值）")
    return fig


def weight_figure(comparison: ModelComparisonResult, *, dark: bool = False) -> go.Figure:
    records = list(comparison.records.values())
    labels = [f"{r.key}: {r.model_name}" for r in records]
    fig = go.Figure(go.Bar(
        x=labels, y=[r.bic_weight for r in records],
        marker_color=PALETTE[6],
        text=[f"{r.bic_weight:.1%}" for r in records], textposition="outside",
        hovertemplate="%{x}<br>BIC 权重=%{y:.2%}<extra></extra>",
    ))
    apply_layout(fig, dark, title="BIC 模型权重（给定候选集）", height=400, showlegend=False)
    fig.update_xaxes(tickangle=-25)
    fig.update_yaxes(title="权重", tickformat=".0%")
    return fig
