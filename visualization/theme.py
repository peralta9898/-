"""Shared Plotly layout and colour helpers (light/dark aware)."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

PALETTE = [
    "#5B8FF9", "#61DDAA", "#65789B", "#F6BD16", "#7262FD",
    "#78D3F8", "#9661BC", "#F6903D", "#008685", "#F08BB4",
]

DARK = {
    "paper": "#0E1726",
    "plot": "#111C2E",
    "text": "#DCE7F5",
    "muted": "#8FA3BF",
    "grid": "rgba(143,163,191,0.16)",
    "accent": "#61DDAA",
}

LIGHT = {
    "paper": "#FFFFFF",
    "plot": "#F7F9FC",
    "text": "#172033",
    "muted": "#5C6B82",
    "grid": "rgba(92,107,130,0.16)",
    "accent": "#2563EB",
}


def theme(dark: bool = False) -> dict[str, str]:
    return DARK if dark else LIGHT


def apply_layout(
    fig: go.Figure,
    dark: bool = False,
    *,
    title: str | None = None,
    height: int = 520,
    showlegend: bool = True,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    t = theme(dark)
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        # Transparent paper/plot lets the native Streamlit theme show through.
        # Plotly SVG text is recoloured from CSS `currentColor` (see inject_css).
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Microsoft YaHei, Noto Sans CJK SC, Arial", "size": 13},
        colorway=PALETTE,
        title={"text": title or "", "x": 0.02, "xanchor": "left", "font": {"size": 18}},
        height=height,
        margin=margin or {"l": 60, "r": 30, "t": 56, "b": 60},
        showlegend=showlegend,
        hoverlabel={"font": {"family": "Microsoft YaHei, Arial"}},
    )
    fig.update_xaxes(gridcolor=t["grid"], zerolinecolor=t["grid"])
    fig.update_yaxes(gridcolor=t["grid"], zerolinecolor=t["grid"])
    return fig


def empty_figure(message: str, dark: bool = False) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False, font={"size": 16, "color": theme(dark)["muted"]},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return apply_layout(fig, dark, height=300, showlegend=False)
