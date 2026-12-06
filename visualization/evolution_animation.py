"""Animated sequence evolution and event timelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

from core.evolution_simulator import SequenceSimulationResult
from .theme import PALETTE, apply_layout, theme


def event_timeline_figure(
    events: list[dict[str, Any]],
    *,
    dark: bool = False,
    max_events: int = 400,
) -> go.Figure:
    if not events:
        fig = go.Figure()
        fig.add_annotation(text="该时间范围内没有替换事件", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        return apply_layout(fig, dark, height=300, showlegend=False)
    selected = events[:max_events]
    levels = ["Q1", "Q2", "Q3"]
    colors = {"Q1": PALETTE[0], "Q2": PALETTE[3], "Q3": PALETTE[6]}
    fig = go.Figure()
    for level in levels:
        subset = [e for e in selected if e.get("event_level") == level]
        if not subset:
            continue
        fig.add_trace(go.Scatter(
            x=[float(e["time"]) for e in subset],
            y=[int(e["site"]) for e in subset],
            mode="markers",
            name=f"{level} 直接事件",
            marker={"color": colors[level], "size": 8, "symbol": "circle"},
            customdata=[
                [e.get("from_codon"), e.get("to_codon"), e.get("change_type"), e.get("synonymous")]
                for e in subset
            ],
            hovertemplate=(
                "时间 %{x:.4g}<br>位点 %{y}<br>"
                "%{customdata[0]}→%{customdata[1]}<br>"
                "%{customdata[2]}；同义=%{customdata[3]}<extra></extra>"
            ),
        ))
    apply_layout(fig, dark, title="替换事件时间线（按位点）", height=430)
    fig.update_xaxes(title="分支内演化时间")
    fig.update_yaxes(title="密码子位点")
    return fig


def sequence_animation_figure(
    result: SequenceSimulationResult,
    *,
    dark: bool = False,
    max_frames: int = 180,
) -> go.Figure:
    """Animated track of codon state changes across a sequence.

    Each frame corresponds to an event time.  The heatmap encodes the current
    state index; hover text shows the actual codon.  This is an exact replay
    of the simulated event history, not a smoothed interpolation.
    """
    if not result.events:
        fig = go.Figure(go.Heatmap(
            z=[list(range(len(result.start_codons)))],
            x=[str(i + 1) for i in range(len(result.start_codons))],
            y=["序列"],
            colorscale="Blues",
            hovertemplate="位点 %{x}<br>%{z}<extra></extra>",
        ))
        return apply_layout(fig, dark, title="无事件：序列保持不变", height=260, showlegend=False)

    state_to_index = {codon: i for i, codon in enumerate(result.start_codons)}
    current = list(result.start_codons)
    event_times = sorted(set(float(e.time) for e in result.events))
    if len(event_times) > max_frames:
        indices = np.linspace(0, len(event_times) - 1, max_frames).astype(int)
        event_times = [event_times[i] for i in indices]
    frames = []
    hover_frames = []
    # Plotly expects numeric z.  Use the codon state's index in the model's
    # canonical state order via the change history itself.
    unique_codons = {c: i for i, c in enumerate(sorted(set(result.start_codons + result.final_codons)))}
    # Include all codons seen in events.
    for event in result.events:
        unique_codons.setdefault(event.from_codon, len(unique_codons))
        unique_codons.setdefault(event.to_codon, len(unique_codons))
    current_index = 0
    events_by_time: dict[float, list[Any]] = {}
    for event in result.events:
        events_by_time.setdefault(float(event.time), []).append(event)
    for t in event_times:
        for event in events_by_time.get(t, []):
            if 0 <= event.site < len(current):
                current[event.site] = event.to_codon
        z = [[unique_codons[c] for c in current]]
        hover = [[c for c in current]]
        frames.append(go.Frame(
            data=[go.Heatmap(z=z, customdata=hover)],
            name=f"{t:.5g}",
        ))
        hover_frames.append(hover)
        current_index += 1
    # Base state before first event.
    initial = [[unique_codons[c] for c in result.start_codons]]
    fig = go.Figure(
        data=[go.Heatmap(
            z=initial,
            x=[str(i + 1) for i in range(len(result.start_codons))],
            y=["序列"],
            customdata=[[c for c in result.start_codons]],
            colorscale="Turbo",
            zmin=0, zmax=max(1, len(unique_codons) - 1),
            colorbar={"title": "密码子状态编码", "thickness": 12},
            hovertemplate="位点 %{x}<br>密码子 %{customdata}<extra></extra>",
        )],
        frames=frames,
    )
    steps = [
        {"method": "animate", "label": frame.name, "args": [[frame.name], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}]}
        for frame in frames
    ]
    fig.update_layout(
        updatemenus=[{
            "type": "buttons", "showactive": False,
            "buttons": [
                {"label": "▶ 播放", "method": "animate", "args": [None, {"frame": {"duration": 250, "redraw": True}, "fromcurrent": True}]},
                {"label": "⏸ 暂停", "method": "animate", "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]},
            ],
        }],
        sliders=[{
            "active": 0, "currentvalue": {"prefix": "时间: "},
            "steps": steps,
        }],
    )
    apply_layout(
        fig, dark, title="序列演化回放（每个事件帧）", height=330,
        showlegend=False, margin={"l": 50, "r": 30, "t": 70, "b": 100},
    )
    fig.update_xaxes(title="密码子位点", showticklabels=False)
    fig.update_yaxes(showticklabels=False, title="")
    return fig


def final_state_figure(result: SequenceSimulationResult, *, dark: bool = False) -> go.Figure:
    labels = ["起始", "结束"]
    changes = sum(a != b for a, b in zip(result.start_codons, result.final_codons))
    fig = go.Figure(go.Bar(
        x=labels, y=[0, changes],
        marker_color=[theme(dark)["muted"], PALETTE[1]],
        text=[0, changes], textposition="outside",
        hovertemplate="%{x}: %{y} 个位点发生改变<extra></extra>",
    ))
    apply_layout(fig, dark, title="发生变化的密码子位点数", height=300, showlegend=False)
    fig.update_yaxes(title="变化位点数")
    return fig
