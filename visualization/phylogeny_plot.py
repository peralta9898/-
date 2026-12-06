"""Rectangular phylogram and ancestral-confidence plots."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from core.ancestral_reconstruction import AncestralReconstruction
from core.tree import TreeNode
from .theme import PALETTE, apply_layout, theme


def tree_figure(
    tree: TreeNode,
    *,
    dark: bool = False,
    show_support: bool = True,
    height: int = 520,
    title: str = "系统发生树",
) -> go.Figure:
    leaves = tree.leaves()
    y: dict[str, float] = {leaf.name: float(i) for i, leaf in enumerate(leaves)}

    def assign_y(node: TreeNode) -> float:
        if node.is_leaf:
            return y[node.name]
        value = float(np.mean([assign_y(child) for child in node.children]))
        y[node.name] = value
        return value

    assign_y(tree)
    x: dict[str, float] = {tree.name: 0.0}

    def assign_x(node: TreeNode) -> None:
        for child in node.children:
            x[child.name] = x[node.name] + float(child.length)
            assign_x(child)

    assign_x(tree)
    fig = go.Figure()
    for parent in tree.preorder():
        if not parent.children:
            continue
        child_ys = [y[c.name] for c in parent.children]
        fig.add_trace(go.Scatter(
            x=[x[parent.name], x[parent.name]],
            y=[min(child_ys), max(child_ys)],
            mode="lines", line={"color": theme(dark)["muted"], "width": 1.6},
            hoverinfo="skip", showlegend=False,
        ))
        for child in parent.children:
            fig.add_trace(go.Scatter(
                x=[x[parent.name], x[child.name]],
                y=[y[child.name], y[child.name]],
                mode="lines", line={"color": PALETTE[0], "width": 2},
                hovertemplate=(
                    f"{parent.name or 'root'} → {child.name}<br>"
                    f"branch length={child.length:.5g}<extra></extra>"
                ),
                showlegend=False,
            ))
    # Node points and support labels.
    node_x, node_y, node_text, node_hover = [], [], [], []
    for node in tree.internal_nodes():
        node_x.append(x[node.name])
        node_y.append(y[node.name])
        if show_support and node.support is not None:
            support = node.support * 100 if 0 < node.support <= 1 else node.support
            node_text.append(f"{support:.0f}")
        else:
            node_text.append("")
        node_hover.append(f"{node.name}<br>height={x[node.name]:.5g}")
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=node_text, textposition="top center",
        textfont={"size": 10, "color": theme(dark)["accent"]},
        marker={"size": 6, "color": theme(dark)["accent"]},
        hovertemplate="%{customdata}<extra></extra>", customdata=node_hover,
        showlegend=False,
    ))
    # Leaf labels just to the right of terminal branches.
    max_x = max(x.values()) if x else 0.0
    for leaf in leaves:
        fig.add_annotation(
            x=max_x, y=y[leaf.name], xref="x", yref="y",
            text=leaf.name, showarrow=False, xanchor="left",
            font={"size": 12, "color": theme(dark)["text"]},
        )
    apply_layout(fig, dark, title=title, height=height, showlegend=False)
    fig.update_xaxes(title="分支长度（模型标准化时间单位）", range=[-0.02 * max(1, max_x), max_x * 1.35 + 0.001])
    fig.update_yaxes(showticklabels=False, title="")
    fig.update_layout(margin={"l": 30, "r": 40, "t": 56, "b": 60})
    return fig


def ancestral_confidence_figure(
    reconstruction: AncestralReconstruction,
    *,
    dark: bool = False,
    max_sites: int = 120,
    height: int = 430,
) -> go.Figure:
    nodes = list(reconstruction.nodes.values())
    if not nodes:
        return go.Figure()
    n_sites = min(reconstruction.n_sites, max_sites)
    z = np.vstack([node.confidence[:n_sites] for node in nodes])
    hover = np.empty((len(nodes), n_sites), dtype=object)
    for i, node in enumerate(nodes):
        for site in range(n_sites):
            hover[i, site] = f"MAP {node.map_codons[site]}<br>P={node.confidence[site]:.3f}"
    fig = go.Figure(go.Heatmap(
        z=z,
        x=[str(i + 1) for i in range(n_sites)],
        y=[node.name for node in nodes],
        zmin=0, zmax=1,
        colorscale="RdYlGn",
        colorbar={"title": "后验概率"},
        customdata=hover,
        hovertemplate="节点 %{y}，位点 %{x}<br>%{customdata}<extra></extra>",
    ))
    apply_layout(
        fig, dark, title="祖先密码子 MAP 后验概率（越接近 1 越确定）",
        height=height, showlegend=False,
    )
    fig.update_xaxes(title="密码子位点")
    fig.update_yaxes(title="内部节点")
    return fig


def support_bar_figure(tree: TreeNode, *, dark: bool = False) -> go.Figure:
    rows = [(n.name, n.support) for n in tree.internal_nodes() if n.support is not None]
    fig = go.Figure(go.Bar(
        x=[r[0] for r in rows], y=[r[1] for r in rows],
        marker_color=PALETTE[1],
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ))
    apply_layout(fig, dark, title="内部节点支持率", height=350, showlegend=False)
    fig.update_yaxes(title="支持率 (%)", range=[0, 105])
    return fig
