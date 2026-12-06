"""Page 5 — probability evolution analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.mutation_classifier import classify_substitution
from core.transition_matrix import expected_direct_event_counts, state_distribution
from visualization.probability_plot import (
    event_count_figure,
    grouped_probability_figure,
    probability_curve,
    probability_matrix_figure,
    target_probability_bar,
)
from .common import (
    PLOTLY_CONFIG,
    all_codons,
    callout,
    current_model,
    dataframe_download,
    metric_card,
    page_header,
    section_title,
)


def render() -> None:
    alignment = st.session_state.alignment
    if alignment is None:
        page_header("CES PRO / PROBABILITY", "概率演化分析", "请先载入密码子数据。")
        return
    page_header(
        "CES PRO / PROBABILITY",
        "概率演化分析",
        "从 P(t)=exp(Qt) 直接计算指定时间后的密码子概率分布，并区分直接事件与多步连续事件的贡献。",
        badges=["P(t)=exp(Qt)", "精确矩阵积分", "概率不是速率"],
    )
    model = current_model()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        start = st.selectbox("起始密码子", all_codons(alignment), index=0)
    with c2:
        time = st.slider("演化时间 t", min_value=0.0, max_value=5.0, value=0.5, step=0.01)
    with c3:
        max_time = st.slider("曲线最大时间", min_value=0.2, max_value=8.0, value=3.0, step=0.1)
    with c4:
        top_n = st.slider("显示目标数", min_value=5, max_value=30, value=12, step=1)

    dist = state_distribution(model, start, float(time))
    order = np.argsort(dist)[::-1]
    active = [int(i) for i in order if dist[i] > 1e-12]
    default_targets = [model.space.codon(i) for i in active[:min(6, len(active))]]
    targets = st.multiselect(
        "概率曲线的目标密码子", options=all_codons(alignment),
        default=default_targets, max_selections=15,
    )
    times = np.linspace(0.0, float(max_time), 80)
    if targets:
        st.plotly_chart(
            probability_curve(model, start, targets, times.tolist(), dark=st.session_state.dark),
            width="stretch", config=PLOTLY_CONFIG,
        )

    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.plotly_chart(
            target_probability_bar(
                model, start, float(time), top_n=int(top_n), dark=st.session_state.dark,
            ),
            width="stretch", config=PLOTLY_CONFIG,
        )
    with c2:
        st.plotly_chart(
            grouped_probability_figure(model, start, float(time), dark=st.session_state.dark),
            width="stretch", config=PLOTLY_CONFIG,
        )

    section_title("结局概率结构")
    rows = []
    for j, prob in enumerate(dist):
        if prob <= 1e-15:
            continue
        codon = model.space.codon(j)
        klass = classify_substitution(start, codon, model.space.code)
        rows.append({
            "目标密码子": codon,
            "概率": float(prob),
            "直接层级": klass.event_level,
            "同义/非同义": klass.selection_class_zh,
            "改变位置": ",".join(str(p) for p in klass.positions) or "-",
            "转换数": klass.n_transitions,
            "颠换数": klass.n_transversions,
        })
    df = pd.DataFrame(rows).sort_values("概率", ascending=False)
    st.dataframe(
        df.style.format({"概率": "{:.4%}"}),
        width="stretch", hide_index=True, height=360,
    )
    dataframe_download(df, "下载概率表 CSV", "ces_probability.csv", "prob_csv")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("身份概率", f"{dist[model.space.index(start)]:.2%}", "保持起始密码子")
    with c2:
        syn = sum(p for j, p in enumerate(dist) if model.space.codon(j) != start and classify_substitution(start, model.space.codon(j), model.space.code).synonymous)
        metric_card("同义变化", f"{syn:.2%}", "排除身份")
    with c3:
        nonsyn = 1.0 - float(dist[model.space.index(start)]) - syn
        metric_card("非同义变化", f"{nonsyn:.2%}", "排除身份")
    with c4:
        metric_card("任意变化", f"{1.0 - dist[model.space.index(start)]:.2%}", "所有其他密码子")

    section_title("直接事件层级", "Q2/Q3 表示一次跳跃同时改变两个/三个位置；连续 Q1 跳跃也会造成多位点差异。")
    counts = expected_direct_event_counts(model, start, float(time))
    st.plotly_chart(
        event_count_figure(model, start, float(time), dark=st.session_state.dark),
        width="stretch", config=PLOTLY_CONFIG,
    )
    st.dataframe(pd.DataFrame([counts]), width="stretch", hide_index=True)

    with st.expander("完整转移概率矩阵（选定起始密码子）", expanded=False):
        st.plotly_chart(
            probability_matrix_figure(
                model, float(time), start_codon=start, dark=st.session_state.dark,
            ),
            width="stretch", config=PLOTLY_CONFIG,
        )
    with st.expander("为什么概率矩阵不能直接给出直接事件数？", expanded=False):
        st.markdown(
            "P(t) 只描述经过时间 t 后处于各状态的概率。它混合了所有可能的跳跃路径，"
            "包括 0 次、1 次和多次替换。要计算 Q2/Q3 直接事件的期望次数，"
            "需要对 $e^{Qs}Q_h$ 在 $[0,t]$ 上积分；CES Pro 使用增广矩阵指数完成该积分。"
        )
