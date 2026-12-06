"""Page 1 — research workbench."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from visualization.theme import PALETTE, apply_layout
from .common import (
    all_codons,
    callout,
    current_model,
    data_provenance,
    frequency_quality,
    load_demo_alignment,
    load_demo_tree,
    metric_card,
    model_levels,
    model_status_label,
    page_header,
    safe_float,
    section_title,
)


SCIENTIFIC_QUESTIONS = [
    ("Q1", "单碱基替换规律", "密码子演化中单碱基替换的方向、转换/颠换偏好与同义约束是什么？"),
    ("Q2", "双碱基同时替换", "双碱基直接事件是否具有独立于连续单碱基事件的统计信号？"),
    ("Q3", "三碱基同时替换", "三碱基直接事件能否在真实数据中被可靠识别，而非被过度解释？"),
    ("Q4", "模型对树的影响", "引入多核苷酸替换后，系统发生树的拓扑与支持率是否改变？"),
    ("Q5", "真实数据推断", "如何从同源 CDS 估计参数并重建祖先密码子，同时量化不确定性？"),
]


def _component_figure(model) -> go.Figure:
    shares = model.component_expected_events()
    labels = ["Q1 单碱基", "Q2 双碱基", "Q3 三碱基"]
    values = [shares.get("Q1", 0), shares.get("Q2", 0), shares.get("Q3", 0)]
    dark = st.session_state.dark
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=[PALETTE[0], PALETTE[3], PALETTE[6]],
        text=[f"{v:.1%}" for v in values], textposition="outside",
        hovertemplate="%{x}<br>%{y:.2%}<extra></extra>",
    ))
    apply_layout(fig, dark, title="标准化后各层级的期望事件份额", height=330, showlegend=False,
                 margin={"l": 40, "r": 20, "t": 46, "b": 40})
    fig.update_yaxes(tickformat=".0%", title="事件份额")
    return fig


def render() -> None:
    alignment = st.session_state.alignment
    if alignment is None:
        page_header("CES PRO / WORKBENCH", "科研工作台", "载入或生成密码子比对后开始分析。")
        callout("当前没有数据。请在“多物种进化分析”页上传数据，或载入内置演示数据。", "info")
        if st.button("载入演示数据", type="primary"):
            st.session_state.alignment = load_demo_alignment()
            st.session_state.alignment_records = list(st.session_state.alignment.records)
            st.session_state.tree = load_demo_tree()
            st.session_state.source_label = "内置演示数据"
            st.rerun()
        return

    model = current_model()
    levels = model_levels(model)
    synthetic = alignment.is_synthetic
    page_header(
        "CES PRO / RESEARCH WORKBENCH",
        "密码子演化科研工作台",
        "以连续时间马尔可夫模型为核心，统一分析单碱基、双碱基与三碱基直接替换，"
        "并在同一数据框架下比较经典密码子模型与 CES-MNV。",
        badges=[
            f"{alignment.n_taxa} taxa × {alignment.n_sites} codons",
            model_status_label(model),
        ],
    )

    cols = st.columns(5)
    with cols[0]:
        metric_card("当前模型", model.name, f"标准化：{model.normalization}")
    with cols[1]:
        metric_card("启用层级", " + ".join(levels), "Q2/Q3 为直接同时替换")
    with cols[2]:
        metric_card("状态空间", f"{model.n_states} 个", "有义密码子；终止密码子排除")
    with cols[3]:
        metric_card("密码子位点", f"{alignment.n_sites}", f"{alignment.n_taxa} 条序列")
    with cols[4]:
        metric_card("数据来源", "内置演示" if synthetic else "用户/外部", data_provenance(alignment))

    left, right = st.columns([1.45, 1])
    with left:
        section_title("五个科学问题", "本平台的功能组织围绕以下问题，而不是技术模块堆叠。")
        for tag, title, text in SCIENTIFIC_QUESTIONS:
            st.markdown(
                f'<div class="ces-question"><b>{tag}</b> · <b>{title}</b><br>'
                f'<span class="ces-muted">{text}</span></div>',
                unsafe_allow_html=True,
            )
    with right:
        section_title("模型快照")
        st.plotly_chart(_component_figure(model), width="stretch", config={"displayModeBar": False})
        rates = model.expected_rates()
        c1, c2 = st.columns(2)
        with c1:
            st.metric("期望事件/时间", safe_float(rates["events_per_time"], 4))
        with c2:
            st.metric("期望核苷酸替换/时间", safe_float(rates["nucleotide_changes_per_time"], 4))
        fq = frequency_quality(alignment)
        st.caption(
            f"频率方案：{fq['frequency_mode']} · 有效密码子数 {safe_float(fq['effective_number_of_codons'], 3)} · "
            f"零频率状态 {fq['n_zero_frequencies']}"
        )

    section_title("当前分析任务", "工作台会记录当前选定的任务；页面之间共享数据与模型设置。")
    task_options = [
        "科研工作台", "密码子矩阵实验室", "多模型实验室", "进化模拟实验室",
        "概率演化分析", "多物种进化分析", "模型比较", "科研报告中心",
    ]
    current = st.session_state.get("current_task", "科研工作台")
    if current not in task_options:
        current = "科研工作台"
    selected = st.selectbox("当前任务", task_options, index=task_options.index(current))
    st.session_state.current_task = selected

    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    with c1:
        if st.button("重新载入演示数据", width="stretch"):
            st.session_state.alignment = load_demo_alignment()
            st.session_state.alignment_records = list(st.session_state.alignment.records)
            st.session_state.tree = load_demo_tree()
            st.session_state.source_label = "内置演示数据"
            st.session_state.comparison = None
            st.session_state.simulation = None
            st.session_state.ancestral = None
            st.rerun()
    with c2:
        st.metric("树叶节点", len(st.session_state.tree.leaf_names()) if st.session_state.tree else "未载入")
    with c3:
        st.markdown(
            '<div class="ces-callout">推荐路径：矩阵实验室检查 Q 结构 → 概率页验证 P(t) 与事件层级 → '
            '多物种页拟合/重建 → 模型比较页检验 Q2/Q3 的增量解释力。</div>',
            unsafe_allow_html=True,
        )

    with st.expander("模型与参数的数学含义（简版）", expanded=False):
        st.markdown(
            r"""
**CES-MNV**：$Q = r_1Q_1 + r_2Q_2 + r_3Q_3$。对于汉明距离为 $h$ 的密码子对，
$q_{ij}^{(h)} = r_h\,\pi_j\,\kappa^{t_{ij}}\,\omega^{n_{ij}}$（可附加对称核苷酸交换性因子）。
$t_{ij}$ 为转换数，$n_{ij}\in\{0,1\}$ 表示是否非同义。

- **r1/r2/r3**：不同直接事件层级的相对速率；代码固定 r1=1，整体尺度被标准化。
- **κ**：转换/颠换相对速率。
- **ω**：非同义/同义相对速率。
- **π**：目标密码子平衡频率。

Q2/Q3 是“一次跳跃同时改变 2/3 个位置”，不等同于连续两次/三次 Q1 跳跃。
"""
        )
        st.caption("总体速率由标准化确定；r2/r3 表示各替换层级的相对速率。")
