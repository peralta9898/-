"""Page 4 — evolution simulation laboratory."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.evolution_simulator import simulate_sequence, simulate_tree
from core.model_factory import make_model
from core.transition_matrix import expected_direct_event_counts, gillespie_vs_matrix
from visualization.evolution_animation import (
    event_timeline_figure,
    final_state_figure,
    sequence_animation_figure,
)
from visualization.phylogeny_plot import tree_figure
from visualization.probability_plot import event_count_figure, gillespie_vs_matrix_figure
from .common import (
    PLOTLY_CONFIG,
    all_codons,
    callout,
    current_model,
    dataframe_download,
    metric_card,
    page_header,
    section_title,
    tree_is_compatible,
)


def _events_df(events) -> pd.DataFrame:
    return pd.DataFrame([e.to_dict() for e in events]) if events else pd.DataFrame()


def _render_tree_simulation(alignment, model) -> None:
    """Multi-species simulation with per-branch model and rate multipliers."""
    if not tree_is_compatible(st.session_state.tree, alignment):
        callout("多物种分化模拟需要与比对叶节点匹配的树。请先在多物种页构建或输入树。", "warning")
        return
    tree = st.session_state.tree
    section_title("多物种分化模拟", "沿给定树的分支模拟后代 CDS；可为每个分支选择替换模型并设置速率倍数。")
    root_default = "".join(alignment.codons[0, :15])
    c1, c2, c3 = st.columns([2.2, 1, 1])
    with c1:
        root_sequence = st.text_area("祖先序列（密码子连续书写）", value=root_default, height=100)
    with c2:
        seed = st.number_input("随机种子", min_value=0, max_value=2**31 - 1, value=2027, step=1, key="tree_seed")
    with c3:
        st.caption("每个分支的有效时间 = 枝长 × 速率倍数。选择不同模型时，Q 的结构也改变。")

    branches = [node for node in tree.preorder() if node is not tree]
    branch_rows = pd.DataFrame([
        {"branch": node.name, "parent": tree.name, "length": float(node.length),
         "model": "当前模型", "rate_multiplier": 1.0}
        for node in branches
    ])
    # Parent names are not stored on TreeNode; recover them for display.
    parent_map = {}
    for parent in tree.preorder():
        for child in parent.children:
            parent_map[child.name] = parent.name
    branch_rows["parent"] = [parent_map[n.name] for n in branches]
    edited = st.data_editor(
        branch_rows,
        width="stretch",
        hide_index=True,
        disabled=["branch", "parent"],
        column_config={
            "branch": st.column_config.TextColumn("分支"),
            "parent": st.column_config.TextColumn("父节点"),
            "length": st.column_config.NumberColumn("枝长", min_value=0.0, step=0.01, format="%.4f"),
            "model": st.column_config.SelectboxColumn(
                "替换模型", options=["当前模型", "CES-MNV", "GY94", "MG94"], required=True,
            ),
            "rate_multiplier": st.column_config.NumberColumn(
                "速率倍数", min_value=0.0, max_value=20.0, step=0.05, format="%.2f",
            ),
        },
        key="branch_simulation_editor",
    )
    if st.button("运行多物种模拟", type="primary", width="stretch"):
        try:
            gy = make_model("D", alignment, table_id=st.session_state.table_id,
                            kappa=st.session_state.kappa, omega=st.session_state.omega,
                            frequency_mode=st.session_state.frequency_mode,
                            pseudocount=st.session_state.pseudocount)
            mg = make_model("E", alignment, table_id=st.session_state.table_id,
                            kappa=st.session_state.kappa, omega=st.session_state.omega,
                            frequency_mode="f3x4", pseudocount=st.session_state.pseudocount)
            model_lookup = {"当前模型": model, "CES-MNV": model, "GY94": gy, "MG94": mg}
            scaled = tree.copy()
            settings = {str(row["branch"]): row for _, row in edited.iterrows()}
            branch_models = {}
            for node in scaled.preorder():
                if node is scaled:
                    continue
                row = settings.get(node.name)
                if row is None:
                    continue
                node.length = float(row["length"]) * float(row["rate_multiplier"])
                branch_models[node.name] = model_lookup[str(row["model"])]
            result = simulate_tree(scaled, root_sequence, branch_models, rng=int(seed))
            st.session_state.tree_simulation = {
                "result": result, "settings": edited, "root_sequence": root_sequence,
                "seed": int(seed), "scaled_tree": scaled,
            }
            st.success("多物种模拟完成。")
        except Exception as exc:
            st.error(f"多物种模拟失败：{exc}")
    stored = st.session_state.get("tree_simulation")
    if not stored:
        st.info("设置祖先序列与分支模型后点击运行。")
        return
    result = stored["result"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("叶节点序列", str(len(result.leaf_sequences)), "后代物种")
    with c2:
        metric_card("模拟事件", str(len(result.events)), "全部直接替换")
    with c3:
        metric_card("Q1 / Q2 / Q3", "/".join(
            str(sum(1 for e in result.events if e["event_level"] == level)) for level in ("Q1", "Q2", "Q3")
        ), "直接事件")
    with c4:
        metric_card("随机种子", str(stored["seed"]), "可复现")
    st.plotly_chart(
        tree_figure(stored["scaled_tree"], dark=st.session_state.dark,
                    title="多物种模拟树（有效枝长 = 枝长 × 速率倍数）"),
        width="stretch", config=PLOTLY_CONFIG,
    )
    leaf_df = pd.DataFrame([
        {"物种": name, "CDS": sequence}
        for name, sequence in result.leaf_sequences.items()
    ])
    st.dataframe(leaf_df, width="stretch", hide_index=True)
    stats = pd.DataFrame(result.branch_stats)
    st.dataframe(stats, width="stretch", hide_index=True)
    events = pd.DataFrame(result.events)
    if not events.empty:
        st.dataframe(events, width="stretch", hide_index=True, height=330)
        dataframe_download(events, "下载多物种事件 CSV", "ces_tree_events.csv", "tree_events")
    dataframe_download(stats, "下载分支统计 CSV", "ces_branch_stats.csv", "tree_branch")
    st.caption("每个分支使用其自身的 Q 与有效枝长；事件时间相对于分支起点。")


def render() -> None:
    alignment = st.session_state.alignment
    if alignment is None:
        page_header("CES PRO / SIMULATION", "进化模拟实验室", "请先载入密码子数据。")
        return
    page_header(
        "CES PRO / SIMULATION",
        "进化模拟实验室",
        "用精确 Gillespie 连续时间模拟或 P(t) 矩阵抽样，观察密码子序列在指定演化时间内的变化。"
        "事件表会明确标注 Q1/Q2/Q3 直接事件。",
        badges=["Gillespie", "矩阵抽样", "可复现随机种子"],
    )
    model = current_model()
    mode = st.radio("模拟对象", ["单密码子", "密码子序列", "多物种分化"], horizontal=True)
    if mode == "多物种分化":
        _render_tree_simulation(alignment, model)
        return
    if mode == "单密码子":
        start_codon = st.selectbox("起始密码子", all_codons(alignment), index=0)
        sequence = start_codon
    else:
        start_codon = None
        default_seq = "".join(alignment.codons[0, :12])
        sequence = st.text_area(
            "起始密码子序列（连续书写，勿含空格）", value=default_seq, height=110,
        )
        st.caption("必须是 3 的倍数且只含有义密码子；终止密码子会被拒绝。")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        time = st.slider("演化时间 t", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
    with c2:
        method = st.radio("模拟方式", ["Gillespie", "矩阵抽样"], horizontal=True)
    with c3:
        seed = st.number_input("随机种子", min_value=0, max_value=2**31 - 1, value=2026, step=1)
    with c4:
        st.caption("Gillespie 记录每个跳跃；矩阵抽样只抽取终点状态。")
    if st.button("运行模拟", type="primary", width="stretch"):
        try:
            result = simulate_sequence(
                model, sequence, float(time),
                rng=int(seed),
                method="gillespie" if method == "Gillespie" else "matrix",
            )
            st.session_state.simulation = {
                "result": result, "mode": mode, "time": float(time),
                "seed": int(seed), "method": method, "sequence": sequence,
            }
            st.session_state.pop("gillespie_comparison", None)
        except Exception as exc:
            st.error(f"模拟失败：{exc}")

    stored = st.session_state.get("simulation")
    if not stored:
        st.info("设置参数后点击“运行模拟”。")
        return
    result = stored["result"]
    st.caption(
        f"模型 {result.model_name} · 方法 {result.method} · t={stored['time']} · seed={stored['seed']} · "
        f"{result.n_sites} 个密码子位点"
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("事件总数", str(result.n_events), "仅 Gillespie 记录事件")
    with c2:
        metric_card("变化位点", str(sum(a != b for a, b in zip(result.start_codons, result.final_codons))), "终点 vs 起点")
    with c3:
        levels = {"Q1": 0, "Q2": 0, "Q3": 0}
        for event in result.events:
            levels[event.event_level] = levels.get(event.event_level, 0) + 1
        metric_card("Q1 / Q2 / Q3", f"{levels['Q1']} / {levels['Q2']} / {levels['Q3']}", "直接事件")
    with c4:
        syn = sum(event.synonymous for event in result.events)
        metric_card("同义 / 非同义", f"{syn} / {result.n_events - syn}", "按事件计数")

    if result.events:
        section_title("动态演化回放", "每个帧对应一个模拟事件时刻；这是对事件历史的精确重放。")
        st.plotly_chart(
            sequence_animation_figure(result, dark=st.session_state.dark),
            width="stretch", config=PLOTLY_CONFIG,
        )
        st.plotly_chart(
            event_timeline_figure([e.to_dict() for e in result.events], dark=st.session_state.dark),
            width="stretch", config=PLOTLY_CONFIG,
        )
    else:
        st.info("该时间范围内没有发生替换事件。可以增大 t、增加速率或更换起始密码子。")

    section_title("序列与事件")
    c1, c2 = st.columns(2)
    with c1:
        st.text_area("起始序列", result.start_sequence, height=130, disabled=True)
    with c2:
        st.text_area("终止序列", result.final_sequence, height=130, disabled=True)
    events_df = _events_df(result.events)
    if not events_df.empty:
        st.dataframe(events_df, width="stretch", hide_index=True, height=340)
        dataframe_download(events_df, "下载事件历史 CSV", "ces_events.csv", "sim_events")
    else:
        st.caption("矩阵抽样模式不产生事件历史；仅保留终点序列。")

    if mode == "单密码子":
        section_title("与矩阵概率的一致性", "对同一密码子做多次 Gillespie 模拟，比较终点频率与 P(t)。")
        if st.button("运行 1000 次一致性检验", width="content"):
            with st.spinner("正在重复模拟并计算总变差距离..."):
                comparison = gillespie_vs_matrix(
                    model, str(sequence), float(stored["time"]),
                    n_replicates=1000, rng=int(stored["seed"]) + 1,
                )
                st.session_state.gillespie_comparison = comparison
        comparison = st.session_state.get("gillespie_comparison")
        if comparison:
            c1, c2, c3 = st.columns(3)
            with c1:
                metric_card("总变差距离 TV", f"{comparison['tv_distance']:.4f}", "0 表示完全一致")
            with c2:
                metric_card("最大偏差", f"{comparison['max_abs_deviation']:.4f}", "逐状态绝对差")
            with c3:
                p = comparison.get("chi2_p_value")
                metric_card("卡方 p 值", "NA" if p is None else f"{p:.3g}", comparison["chi2_note"][:60])
            st.plotly_chart(
                gillespie_vs_matrix_figure(comparison, model, dark=st.session_state.dark),
                width="stretch", config=PLOTLY_CONFIG,
            )
        section_title("精确期望直接事件数", "通过增广矩阵指数对事件率积分，不依赖随机模拟。")
        counts = expected_direct_event_counts(model, str(sequence), float(stored["time"]))
        st.plotly_chart(
            event_count_figure(model, str(sequence), float(stored["time"]), dark=st.session_state.dark),
            width="stretch", config=PLOTLY_CONFIG,
        )
        st.dataframe(pd.DataFrame([counts]), width="stretch", hide_index=True)
        st.caption("期望事件数是模型在 [0,t] 内的数学期望，不是本次随机模拟的观测事件数。")
