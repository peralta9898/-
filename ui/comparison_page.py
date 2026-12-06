"""Page 7 — model comparison and scientific evidence."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from analysis.model_comparison import fit_model_set
from analysis.model_validation import (
    bootstrap_parameter_stability,
    heldout_predictive_comparison,
    parameter_recovery,
    residual_analysis,
    theoretical_vs_simulated,
)
from core.model_factory import make_model
from visualization.comparison_plot import (
    delta_ic_figure,
    information_criteria_figure,
    parameter_forest_figure,
    weight_figure,
)
from visualization.probability_plot import gillespie_vs_matrix_figure
from .common import (
    PLOTLY_CONFIG,
    all_codons,
    callout,
    dataframe_download,
    metric_card,
    page_header,
    section_title,
    tree_is_compatible,
)


MODEL_LABELS = {
    "A": "A · 仅 Q1",
    "B": "B · Q1+Q2",
    "C": "C · Q1+Q2+Q3",
    "D": "D · GY94",
    "E": "E · MG94",
}


def render() -> None:
    alignment = st.session_state.alignment
    page_header(
        "CES PRO / MODEL COMPARISON",
        "模型比较",
        "在同一比对、同一树、同一标准化方式下比较嵌套的 CES-MNV 模型与经典 GY94/MG94。"
        "结果回答：加入 Q2/Q3 后，模型是否真正获得更好的数据解释能力？",
        badges=["AIC / BIC", "边界似然比", "参数可识别性"],
    )
    if alignment is None:
        st.info("请先载入数据。")
        return
    if not tree_is_compatible(st.session_state.tree, alignment):
        callout("当前树与比对不匹配。模型比较需要固定树；请先在多物种页构建或输入树。", "warning")
        return
    section_title("比较设置")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        keys = st.multiselect(
            "候选模型", ["A", "B", "C", "D", "E"], default=["A", "B", "C", "D", "E"],
            format_func=lambda k: MODEL_LABELS[k],
        )
    with c2:
        n_starts = st.selectbox("多起点数", [1, 2, 3, 4], index=1)
    with c3:
        n_obs_def = st.selectbox(
            "BIC 的 n 定义", ["sites", "patterns", "taxa_x_sites"], index=0,
            format_func=lambda x: {"sites": "密码子位点数", "patterns": "唯一位点模式数",
                                   "taxa_x_sites": "物种数 × 位点数"}[x],
        )
    with c4:
        count_freq = st.checkbox("AIC/BIC 计入频率参数", value=True)
    estimate_se = st.checkbox("计算数值 Hessian / 标准误（较慢）", value=True)
    st.caption(
        "BIC 的 n 没有唯一正确答案。默认按条件似然的密码子列数作为 n；"
        "系统发生位点并非独立样本，因此 BIC 是启发式证据，报告会记录 n 的定义。"
    )
    if st.button("运行模型比较", type="primary", width="stretch", disabled=len(keys) < 2):
        progress = st.progress(0.0, text="准备拟合...")
        status = st.status("正在拟合候选模型", expanded=True)
        def callback(key: str, label: str) -> None:
            status.write(f"拟合 {key}: {label}")
        try:
            comparison = fit_model_set(
                alignment, st.session_state.tree, keys=keys,
                n_starts=int(n_starts), count_frequencies=bool(count_freq),
                n_obs_definition=n_obs_def,
                estimate_standard_errors=bool(estimate_se),
                pseudocount=float(st.session_state.pseudocount),
                progress_callback=callback,
            )
            progress.empty()
            status.update(label="模型比较完成", state="complete", expanded=False)
            st.session_state.comparison = comparison
        except Exception as exc:
            progress.empty()
            status.update(label="拟合失败", state="error")
            st.error(f"模型比较失败：{exc}")
    comparison = st.session_state.comparison
    if comparison is None:
        st.info("选择候选模型后运行比较。")
        return

    section_title("信息准则结果")
    c1, c2, c3, c4 = st.columns(4)
    best_bic = comparison.best("BIC")
    best_aic = comparison.best("AIC")
    with c1:
        metric_card("BIC 最佳", f"{best_bic.key} · {best_bic.model_name}", f"BIC={best_bic.bic:.2f}")
    with c2:
        metric_card("AIC 最佳", f"{best_aic.key} · {best_aic.model_name}", f"AIC={best_aic.aic:.2f}")
    with c3:
        metric_card("BIC 样本量 n", str(comparison.n_obs), comparison.n_obs_definition)
    with c4:
        metric_card("候选模型数", str(len(comparison.records)), "同一数据/树")
    display_cols = ["Model", "模型", "lnL", "k_total", "n", "AIC", "BIC", "ΔAIC", "ΔBIC", "BIC权重", "识别状态"]
    st.dataframe(
        comparison.table[display_cols],
        width="stretch", hide_index=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(information_criteria_figure(comparison, dark=st.session_state.dark),
                        width="stretch", config=PLOTLY_CONFIG)
    with c2:
        st.plotly_chart(delta_ic_figure(comparison, dark=st.session_state.dark),
                        width="stretch", config=PLOTLY_CONFIG)

    section_title("参数估计与不确定性")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(parameter_forest_figure(comparison, dark=st.session_state.dark),
                        width="stretch", config=PLOTLY_CONFIG)
    with c2:
        st.plotly_chart(weight_figure(comparison, dark=st.session_state.dark),
                        width="stretch", config=PLOTLY_CONFIG)
    with st.expander("逐模型参数与诊断", expanded=False):
        for key, record in comparison.records.items():
            st.markdown(f"**{key} · {record.label}** — lnL={record.log_likelihood:.3f}, "
                        f"k={record.k_total}, 收敛={record.estimate.convergence}, "
                        f"识别={record.estimate.identifiability_status}")
            params = pd.DataFrame([
                {"参数": name, "估计": value,
                 "标准误": record.estimate.standard_errors.get(name),
                 "边界": name in record.estimate.boundary_parameters}
                for name, value in record.estimate.parameters.items()
            ])
            st.dataframe(params, width="stretch", hide_index=True)
            for note in record.notes:
                st.caption("• " + note)
            for note in record.estimate.diagnostics.get("notes", []):
                st.caption("◦ " + note)

    section_title("嵌套模型与边界似然比检验")
    if comparison.lrt:
        lrt_rows = [{"比较": key, **value} for key, value in comparison.lrt.items()]
        st.dataframe(pd.DataFrame(lrt_rows), width="stretch", hide_index=True)
        a = comparison.records.get("A")
        b = comparison.records.get("B")
        c = comparison.records.get("C")
        if a is not None and b is not None:
            st.markdown(
                f"- **Q2 的增量**：2ΔlnL(A→B) = {comparison.lrt['A_vs_B']['LR_statistic']:.3f}，"
                f"p = {comparison.lrt['A_vs_B']['p_value']:.4g}。"
            )
        if b is not None and c is not None:
            st.markdown(
                f"- **Q3 的增量**：2ΔlnL(B→C) = {comparison.lrt['B_vs_C']['LR_statistic']:.3f}，"
                f"p = {comparison.lrt['B_vs_C']['p_value']:.4g}。"
            )
        st.caption("r2=0/r3=0 在参数空间边界，p 值采用 chi-bar-square 混合分布；这只是近似，参数自助更稳健。")
    else:
        st.caption("当前候选集不包含可定义的嵌套比较。")
    if "A" in comparison.records and "D" in comparison.records:
        delta = comparison.records["D"].log_likelihood - comparison.records["A"].log_likelihood
        st.info(
            f"实现一致性检查：Model A（Q1-only CES）与 GY94 的 lnL 差为 {delta:.6f}。"
            "在相同经验频率下两者应数值等价；明显偏离提示实现或频率设置错误。"
        )

    section_title("科学解释与限制")
    st.markdown(
        "**判读原则：** ΔBIC > 10 通常被视为强证据；2–6 为弱/中等；< 2 不值得声称模型更优。"
        "AIC 和 BIC 若指向不同模型，说明结论对复杂度惩罚敏感，应报告两者并做参数自助或留出预测。"
        "Q2/Q3 的统计改进不等于自然界中同时替换的绝对速率；它只说明在该参数化与数据下，"
        "直接多位点事件的似然贡献改善了拟合。"
    )
    for caveat in comparison.caveats:
        st.caption("• " + caveat)

    section_title("科研验证工具", "以下工具只在点击后运行，用于检查估计器行为、预测力、残差与边界稳定性。")
    best_model = best_aic.estimate.fitted_model
    if best_model is None:
        best_model = make_model("C", alignment)
    tabs = st.tabs(["参数恢复", "留出预测", "近似残差", "Bootstrap", "Gillespie 一致性"])

    with tabs[0]:
        st.markdown("**参数恢复**：用当前拟合模型模拟已知真值的数据，再重新估计，检查偏差与 RMSE。")
        c1, c2 = st.columns(2)
        with c1:
            n_recovery = st.number_input("恢复重复数", 1, 10, 3, key="recovery_reps")
        with c2:
            recovery_seed = st.number_input("恢复随机种子", 0, 2**31 - 1, 2026, key="recovery_seed")
        if st.button("运行参数恢复", key="run_recovery"):
            root = "".join(alignment.codons[0, : min(30, alignment.n_sites)])
            with st.spinner("模拟—重拟合..."):
                result = parameter_recovery(
                    best_model, st.session_state.tree, root,
                    n_replicates=int(n_recovery), n_starts=1, seed=int(recovery_seed),
                )
            st.session_state["validation_recovery"] = result
        recovery = st.session_state.get("validation_recovery")
        if recovery:
            st.dataframe(recovery["summary"], width="stretch", hide_index=True)
            st.caption(recovery["caveat"])

    with tabs[1]:
        st.markdown("**留出预测**：在训练位点子集上拟合，在未参与拟合的位点上比较 lnL/位点。")
        if st.button("运行留出预测", key="run_heldout"):
            with st.spinner("在训练/测试位点上拟合..."):
                result = heldout_predictive_comparison(
                    alignment, st.session_state.tree, keys=keys,
                    n_starts=1, seed=2026, pseudocount=0.5,
                )
            st.session_state["validation_heldout"] = result
        heldout = st.session_state.get("validation_heldout")
        if heldout:
            st.dataframe(heldout["table"], width="stretch", hide_index=True)
            st.caption(heldout["caveat"])

    with tabs[2]:
        st.markdown("**近似残差**：比较观测的 h1/h2/h3 序列差异与模型在叶对距离下的期望。")
        if st.button("计算近似残差", key="run_residual"):
            with st.spinner("计算期望差异类别..."):
                result = residual_analysis(best_model, st.session_state.tree, alignment)
            st.session_state["validation_residual"] = result
        residual = st.session_state.get("validation_residual")
        if residual:
            st.dataframe(residual["table"], width="stretch", hide_index=True)
            st.caption(
                f"χ²={residual['chi2_statistic']}，p={residual['chi2_p_value']}。"
                + residual["caveat"]
            )

    with tabs[3]:
        st.markdown("**Bootstrap**：按密码子位点重采样，检查参数估计的稳定性。")
        c1, c2 = st.columns(2)
        with c1:
            n_boot = st.number_input("bootstrap 重复数", 2, 50, 10, key="boot_reps")
        with c2:
            boot_seed = st.number_input("bootstrap 种子", 0, 2**31 - 1, 2027, key="boot_seed")
        if st.button("运行参数 bootstrap", key="run_bootstrap"):
            with st.spinner("重采样拟合中..."):
                result = bootstrap_parameter_stability(
                    best_model, st.session_state.tree, alignment,
                    n_replicates=int(n_boot), n_starts=1, seed=int(boot_seed),
                )
            st.session_state["validation_bootstrap"] = result
        boot = st.session_state.get("validation_bootstrap")
        if boot:
            st.dataframe(boot["summary"], width="stretch", hide_index=True)
            st.caption(boot["caveat"])

    with tabs[4]:
        st.markdown("**Gillespie vs P(t)**：验证随机模拟与矩阵概率的一致性。")
        c1, c2, c3 = st.columns(3)
        with c1:
            start_check = st.selectbox("起始密码子", all_codons(alignment), key="gv_start")
        with c2:
            check_time = st.number_input("时间 t", 0.01, 2.0, 0.2, 0.01, key="gv_time")
        with c3:
            n_check = st.number_input("重复数", 100, 5000, 1000, 100, key="gv_reps")
        if st.button("运行一致性检验", key="run_gv"):
            with st.spinner("重复 Gillespie 模拟..."):
                result = theoretical_vs_simulated(
                    best_model, start_check, float(check_time),
                    n_replicates=int(n_check), seed=2028,
                )
            st.session_state["validation_gv"] = result
        gv = st.session_state.get("validation_gv")
        if gv:
            st.metric("总变差距离 TV", f"{gv['tv_distance']:.4f}")
            st.plotly_chart(
                gillespie_vs_matrix_figure(gv, best_model, dark=st.session_state.dark),
                width="stretch", config=PLOTLY_CONFIG,
            )
            st.caption(gv["caveat"])

    dataframe_download(comparison.table, "下载模型比较 CSV", "ces_model_comparison.csv", "cmp_csv")
    st.download_button(
        "下载完整比较 JSON",
        data=json.dumps(comparison.to_dict(), ensure_ascii=False, indent=2, default=str).encode("utf-8"),
        file_name="ces_model_comparison.json",
        mime="application/json",
    )
