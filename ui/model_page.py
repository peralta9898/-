"""Page 3 — multi-model laboratory."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from analysis.model_comparison import FREE_PARAMETERS, nested_likelihood_ratio_test
from core.model_factory import make_model
from core.parameter_estimation import fit_codon_model
from visualization.matrix_heatmap import rate_matrix_figure
from .common import (
    PLOTLY_CONFIG,
    callout,
    metric_card,
    page_header,
    safe_float,
    section_title,
    tree_is_compatible,
)


MODEL_INFO = {
    "CES-MNV": {
        "label": "CES-MNV（自定义多核苷酸替换模型）",
        "equation": r"Q = r_1Q_1 + r_2Q_2 + r_3Q_3;\quad q_{ij}^{(h)} = r_h\pi_j\kappa^{t_{ij}}\omega^{n_{ij}}",
        "question": "同时发生的双/三碱基替换是否提供额外解释力？",
    },
    "GY94": {
        "label": "GY94（Goldman–Yang 1994）",
        "equation": r"q_{ij} = \pi_j\,\kappa^{t_{ij}}\,\omega^{n_{ij}},\quad d(i,j)=1",
        "question": "在只允许逐步单碱基替换时，转换偏好和选择压力如何？",
    },
    "MG94": {
        "label": "MG94（Muse–Gaut 1994）",
        "equation": r"q_{ij} = \pi_{j_k}^{(k)}\,\kappa^{t_{ij}}\,\omega^{n_{ij}},\quad d(i,j)=1",
        "question": "以位置特异靶核苷酸频率约束平衡密码子频率时，结论是否改变？",
    },
}


def _estimate_table(estimate) -> pd.DataFrame:
    rows = []
    for name, value in estimate.parameters.items():
        se = estimate.standard_errors.get(name)
        ci = estimate.ci95.get(name)
        rows.append({
            "参数": name,
            "估计": value,
            "标准误": se,
            "95% CI 下限": ci[0] if ci else None,
            "95% CI 上限": ci[1] if ci else None,
            "边界": name in estimate.boundary_parameters,
        })
    return pd.DataFrame(rows)


def _fit(model, key: str, free: tuple[str, ...]) -> None:
    if not tree_is_compatible(st.session_state.tree, st.session_state.alignment):
        callout("树的叶节点与当前比对不一致，无法拟合。请先在多物种页设置匹配的树。", "warning")
        return
    with st.spinner(f"正在拟合 {model.name}（固定树与频率，多起点优化）..."):
        estimate = fit_codon_model(
            model, st.session_state.tree, st.session_state.alignment,
            free_parameters=free, n_starts=2, estimate_standard_errors=True,
        )
    st.session_state.single_estimates[key] = estimate
    st.success(f"{model.name} 拟合完成：lnL = {estimate.log_likelihood:.3f}")


def _render_estimate(estimate) -> None:
    if estimate is None:
        st.caption("尚未在当前数据上拟合该模型。")
        return
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("log-likelihood", f"{estimate.log_likelihood:.2f}", "越大越好")
    with c2:
        metric_card("收敛", "是" if estimate.convergence else "否", estimate.message[:58])
    with c3:
        metric_card("可识别性", estimate.identifiability_status, "边界/ Hessian 诊断")
    with c4:
        metric_card("参数个数", str(estimate.n_parameters), "不含固定频率参数")
    st.dataframe(
        _estimate_table(estimate).style.format({
            "估计": "{:.6g}", "标准误": "{:.4g}",
            "95% CI 下限": "{:.4g}", "95% CI 上限": "{:.4g}",
        }, na_rep="NA"),
        width="stretch", hide_index=True,
    )
    for note in estimate.diagnostics.get("notes", []):
        st.caption("• " + note)
    if estimate.diagnostics.get("difference_counts"):
        dc = estimate.diagnostics["difference_counts"]
        st.caption(
            f"观测到的序列间差异计数：h1={dc['observed_h1']}, h2={dc['observed_h2']}, h3={dc['observed_h3']}。"
            "这些是观察到的差异，不是直接事件计数。"
        )


def render() -> None:
    alignment = st.session_state.alignment
    if alignment is None:
        page_header("CES PRO / MODEL LAB", "多模型实验室", "请先载入密码子数据。")
        return
    page_header(
        "CES PRO / MODEL LAB",
        "多模型实验室",
        "在同一数据、同一频率与标准化框架下比较 CES-MNV 与经典密码子模型。"
        "本页先展示模型结构与参数估计，正式的 AIC/BIC 比较在“模型比较”页完成。",
        badges=["GY94", "MG94", "CES-MNV", "统一接口"],
    )
    model_choice = st.radio(
        "选择模型", ["CES-MNV", "GY94", "MG94"], horizontal=True,
        format_func=lambda x: MODEL_INFO[x]["label"],
    )
    info = MODEL_INFO[model_choice]
    st.markdown(f"**科学问题：** {info['question']}")
    st.latex(info["equation"])

    if model_choice == "CES-MNV":
        model = make_model(
            "C", alignment, table_id=st.session_state.table_id,
            kappa=st.session_state.kappa, omega=st.session_state.omega,
            r2=st.session_state.r2 if st.session_state.enable_q2 else 0.0,
            r3=st.session_state.r3 if st.session_state.enable_q3 else 0.0,
            frequency_mode=st.session_state.frequency_mode,
            normalization=st.session_state.normalization,
            pseudocount=st.session_state.pseudocount,
        )
        key, free = "CES-MNV", FREE_PARAMETERS["C"]
    elif model_choice == "GY94":
        model = make_model(
            "D", alignment, table_id=st.session_state.table_id,
            kappa=st.session_state.kappa, omega=st.session_state.omega,
            frequency_mode=st.session_state.frequency_mode,
            normalization=st.session_state.normalization,
            pseudocount=st.session_state.pseudocount,
        )
        key, free = "GY94", FREE_PARAMETERS["D"]
    else:
        mg_freq = st.selectbox(
            "MG94 核苷酸频率参数化", ["f3x4", "f1x4", "empirical"],
            format_func=lambda x: {"f3x4": "F3x4（经典推荐）", "f1x4": "F1x4", "empirical": "经验频率边际"}[x],
            key="mg_freq_mode",
        )
        model = make_model(
            "E", alignment, table_id=st.session_state.table_id,
            kappa=st.session_state.kappa, omega=st.session_state.omega,
            frequency_mode=mg_freq,
            normalization=st.session_state.normalization,
            pseudocount=st.session_state.pseudocount,
        )
        key, free = "MG94", FREE_PARAMETERS["E"]

    desc = model.get_model_description()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("模型", model.name, model.model_type)
    with c2:
        metric_card("自由参数", ", ".join(model.free_parameter_names), "总体尺度已标准化")
    with c3:
        metric_card("非零状态", f"{np.count_nonzero(model.build_rate_matrix())}", "含对角")
    with c4:
        shares = model.component_expected_events()
        metric_card("Q1 份额", f"{shares.get('Q1', 0):.1%}", "标准化后事件份额")
    st.caption(desc.get("normalisation", desc.get("normalization", "")))

    c1, c2 = st.columns([1.35, 1])
    with c1:
        comp = st.selectbox("显示组件", ["Q_total", "Q1", "Q2", "Q3"], key=f"component_{key}")
        if comp == "Q_total":
            matrix = model.build_rate_matrix()
        else:
            matrix = model.component_matrices().get(comp, np.zeros((model.n_states, model.n_states)))
        st.plotly_chart(
            rate_matrix_figure(
                matrix, model, title=f"{model.name} · {comp}",
                dark=st.session_state.dark, log_scale=True, height=620,
            ),
            width="stretch", config=PLOTLY_CONFIG,
        )
    with c2:
        section_title("参数与生物学解释")
        for name, value in model.parameter_dict().items():
            st.markdown(f"- **{name}** = `{safe_float(value, 5)}`")
        st.markdown(
            f"**关键区别：** {desc.get('difference_from_gy94', desc.get('key_distinction', '—'))}"
        )
        st.markdown("**假设：**")
        for item in desc["assumptions"][:3]:
            st.caption("• " + item)
        st.markdown("**局限：**")
        for item in desc["limitations"][:3]:
            st.caption("• " + item)
        if model.citations:
            citation = model.citations[0]
            st.markdown(
                f"**文献：** {citation.get('authors')} ({citation.get('year')}). "
                f"*{citation.get('title')}*. {citation.get('journal')}. "
                f"DOI: {citation.get('doi') or '—'}"
            )

    section_title("最大似然参数估计", "固定当前树与密码子频率，估计 κ、ω（以及 CES-MNV 的 r2/r1、r3/r1）。")
    c1, c2, c3 = st.columns([1, 1.4, 2])
    with c1:
        if st.button(f"拟合 {model.name}", type="primary", width="stretch", key=f"fit_{key}"):
            _fit(model, key, free)
    with c2:
        st.caption("多起点 L-BFGS-B；边界参数不报告 Wald 标准误。")
    with c3:
        if not tree_is_compatible(st.session_state.tree, alignment):
            st.warning("树与比对不匹配。")
    estimate = st.session_state.single_estimates.get(key)
    _render_estimate(estimate)

    if key == "CES-MNV":
        st.caption("Q1-only、Q1+Q2 与完整 CES-MNV 的嵌套比较（含边界似然比）在“模型比较”页统一执行。")

    section_title("扩展接口（明确标记，非完整实现）")
    ext = pd.DataFrame([
        {"扩展": "非平稳密码子进化", "状态": "接口预留", "说明": "当前所有模型默认时间齐次、平稳；需扩展 Q(t) 与根分布。"},
        {"扩展": "位点间速率异质性", "状态": "接口预留", "说明": "当前按单一速率模拟；可接入离散 Gamma 混合。"},
        {"扩展": "多位点/密码子上下文突变", "状态": "部分接口", "说明": "CES-MNV 接受对称 4×4 核苷酸交换性矩阵；尚无上下文依赖。"},
        {"扩展": "贝叶斯参数估计", "状态": "未实现", "说明": "未提供 MCMC；不应把频率学派优化结果宣称为后验。"},
        {"扩展": "不同密码子频率模型", "状态": "已实现", "说明": "经验、F1x4、F3x4 与均匀频率均可选。"},
    ])
    st.dataframe(ext, width="stretch", hide_index=True)
    st.caption("“接口预留”不等于已实现；本页不会为未实现模型生成结果。")
