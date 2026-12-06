"""Page 2 — codon matrix laboratory."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.mutation_classifier import classify_substitution
from visualization.matrix_heatmap import matrix_long_dataframe, matrix_summary, rate_matrix_figure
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


def _filtered_matrix(matrix: np.ndarray, model, rows: list[str], cols: list[str],
                     syn_filter: str, distance_filter: str) -> np.ndarray:
    sub = np.asarray(matrix, dtype=float)[np.ix_(
        [model.space.index(c) for c in rows],
        [model.space.index(c) for c in cols],
    )].copy()
    for a, first in enumerate(rows):
        for b, second in enumerate(cols):
            klass = classify_substitution(first, second, model.space.code)
            if syn_filter == "同义" and not klass.synonymous:
                sub[a, b] = np.nan
            elif syn_filter == "非同义" and klass.synonymous:
                sub[a, b] = np.nan
            if distance_filter != "全部":
                if distance_filter.startswith("Q") and klass.event_level != distance_filter:
                    sub[a, b] = np.nan
    return sub


def render() -> None:
    alignment = st.session_state.alignment
    if alignment is None:
        page_header("CES PRO / MATRIX LAB", "密码子矩阵实验室", "请先载入密码子数据。")
        return
    page_header(
        "CES PRO / MATRIX LAB",
        "密码子矩阵实验室",
        "检查 Q1、Q2、Q3 与 Q_total 的结构：每一行是一个起始密码子，每一列是目标密码子。"
        "悬停可查看改变位置、转换/颠换、同义/非同义与直接事件层级。",
        badges=[
            f"{alignment.space.n_states} × {alignment.space.n_states}",
            "直接事件 vs 多步连续事件", "CSV 导出",
        ],
    )
    model = current_model()
    section_title("矩阵控制与筛选")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        level = st.selectbox("矩阵组件", ["Q_total", "Q1", "Q2", "Q3"], index=0)
    with c2:
        start_filter = st.selectbox("起始密码子", ["全部"] + all_codons(alignment), index=0)
    with c3:
        target_filter = st.selectbox("目标密码子查询", ["全部"] + all_codons(alignment), index=0)
    with c4:
        syn_filter = st.selectbox("同义/非同义", ["全部", "同义", "非同义"])
    with c5:
        dist_filter = st.selectbox("汉明距离", ["全部", "Q1", "Q2", "Q3"])

    rows = all_codons(alignment) if start_filter == "全部" else [start_filter]
    cols = all_codons(alignment) if target_filter == "全部" else [target_filter]
    if level == "Q_total":
        matrix = model.build_rate_matrix()
        title = "Q_total 瞬时替换速率矩阵"
    else:
        components = model.component_matrices()
        if level not in components:
            matrix = np.zeros((model.n_states, model.n_states))
            title = f"{level}（该模型未定义此组件）"
        else:
            matrix = components[level]
            title = f"{level} 直接替换速率矩阵"
    display_matrix = _filtered_matrix(matrix, model, rows, cols, syn_filter, dist_filter)
    if np.all(np.isnan(display_matrix)):
        callout("当前筛选条件下矩阵为空；请调整同义/非同义或汉明距离筛选。", "warning")
    else:
        row_idx = [model.space.index(c) for c in rows]
        col_idx = [model.space.index(c) for c in cols]
        full_display = np.full((model.n_states, model.n_states), np.nan, dtype=float)
        full_display[np.ix_(row_idx, col_idx)] = display_matrix
        fig = rate_matrix_figure(
            full_display, model, title=title, dark=st.session_state.dark,
            log_scale=st.toggle("对数色标", value=True),
            row_codons=rows, col_codons=cols,
            height=max(420, min(900, 360 + 8 * max(len(rows), len(cols)))),
        )
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

    summary = matrix_summary(model, matrix)
    shares = model.component_expected_events()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("状态数", str(model.n_states), "有义密码子")
    with c2:
        metric_card("非零矩阵元", f"{summary['n_nonzero']:,}", "含对角元")
    with c3:
        metric_card("最大非对角速率", f"{summary['max_offdiag']:.4g}", "标准化后")
    with c4:
        metric_card("标准化", model.normalization, "总期望替换率 = 1")

    section_title("层级配额", "标准化不改变各层级的相对份额；份额按平稳分布下的期望事件数计算。")
    share_df = pd.DataFrame([
        {"层级": key, "期望事件/时间": shares.get(key, 0.0),
         "份额": shares.get(key, 0.0) / max(1e-15, sum(shares.values()))}
        for key in ("Q1", "Q2", "Q3")
    ])
    st.dataframe(
        share_df.style.format({"期望事件/时间": "{:.6g}", "份额": "{:.2%}"}),
        width="stretch", hide_index=True,
    )

    if start_filter != "全部" and target_filter != "全部":
        klass = classify_substitution(start_filter, target_filter, model.space.code)
        section_title("指定密码子对详情")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("替换", f"{start_filter} → {target_filter}", klass.event_level)
        with c2:
            metric_card("类型", klass.change_type_zh, klass.selection_class_zh)
        with c3:
            metric_card("改变位置", ", ".join(str(p) for p in klass.positions) or "无", "1-based")
        with c4:
            metric_card("氨基酸", f"{klass.amino_acid_from}→{klass.amino_acid_to}",
                        f"{klass.n_transitions} transitions / {klass.n_transversions} transversions")
        try:
            i, j = model.space.index(start_filter), model.space.index(target_filter)
            st.code(
                f"Q[{start_filter} -> {target_filter}] = {matrix[i, j]:.8g}\n"
                f"Q1={model.component_matrices()['Q1'][i, j]:.8g}  "
                f"Q2={model.component_matrices()['Q2'][i, j]:.8g}  "
                f"Q3={model.component_matrices()['Q3'][i, j]:.8g}",
                language="text",
            )
        except Exception:
            pass

    section_title("导出与完整长表", "矩阵以起始密码子为行、目标密码子为列；CSV 为长表格式并保留事件注释。")
    long_df = matrix_long_dataframe(matrix, model)
    if start_filter != "全部":
        long_df = long_df[long_df["from_codon"] == start_filter]
    if target_filter != "全部":
        long_df = long_df[long_df["to_codon"] == target_filter]
    if syn_filter == "同义":
        long_df = long_df[long_df["synonymous"]]
    elif syn_filter == "非同义":
        long_df = long_df[~long_df["synonymous"]]
    if dist_filter != "全部":
        long_df = long_df[long_df["event_level"] == dist_filter]
    st.dataframe(long_df.head(2000), width="stretch", hide_index=True, height=330)
    dataframe_download(long_df, "下载筛选后的矩阵 CSV", "ces_matrix_export.csv", "matrix_csv")
    st.caption(
        "注意：Q2/Q3 表示一次马尔可夫跳跃中两个/三个位置同时改变。"
        "两个/三个连续 Q1 跳跃同样会在 P(t) 中产生多位点差异，但不会计入 Q2/Q3 直接事件。"
    )
