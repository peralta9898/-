"""Page 6 — multi-species data, tree inference and ancestral reconstruction."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis.codon_statistics import (
    codon_usage_table,
    observed_pairwise_changes,
    per_taxon_usage,
    site_variability,
    summary as codon_summary,
)
from analysis.phylogenetics import (
    infer_tree,
    iqtree_available,
    iqtree_install_instructions,
    nj_tree_with_bootstrap,
    parse_iqtree_log,
)
from analysis.sequence_analysis import (
    CodonAlignment,
    SequenceRecord,
    read_sequences,
    validate_codon_alignment,
)
from core.ancestral_reconstruction import reconstruct_ancestral_states
from core.genetic_code import get_genetic_code
from core.model_base import CodonModel
from core.model_factory import make_model
from core.parameter_estimation import fit_codon_model
from core.tree import from_newick, tree_summary
from visualization.phylogeny_plot import (
    ancestral_confidence_figure,
    support_bar_figure,
    tree_figure,
)
from visualization.theme import PALETTE, apply_layout
from .common import (
    PLOTLY_CONFIG,
    current_model,
    dataframe_download,
    metric_card,
    page_header,
    safe_float,
    section_title,
    tree_is_compatible,
)


def _load_upload(upload) -> None:
    try:
        raw = upload.getvalue().decode("utf-8-sig")
        suffix = Path(upload.name).suffix.lower()
        format_map = {
            ".fa": "fasta", ".fasta": "fasta", ".fna": "fasta", ".fas": "fasta",
            ".phy": "phylip", ".phylip": "phylip", ".nex": "nexus", ".nexus": "nexus",
            ".csv": "csv", ".tsv": "csv",
        }
        fmt = format_map.get(suffix)
        if fmt is None:
            raise ValueError(f"无法识别扩展名 {suffix}。")
        records = read_sequences(StringIO(raw), format=fmt)
        alignment = validate_codon_alignment(
            records, code=get_genetic_code(int(st.session_state.table_id)),
            source=upload.name,
        )
        if not alignment.report.ok:
            st.error("导入失败：\n- " + "\n- ".join(alignment.report.errors))
            return
        st.session_state.alignment = alignment
        st.session_state.alignment_records = list(alignment.records)
        st.session_state.source_label = upload.name
        st.session_state.comparison = None
        st.session_state.ancestral = None
        st.session_state.simulation = None
        st.session_state.single_estimates = {}
        if not tree_is_compatible(st.session_state.tree, alignment):
            st.session_state.tree = None
        st.success(f"已导入 {alignment.n_taxa} 条序列、{alignment.n_sites} 个密码子位点。")
        st.rerun()
    except Exception as exc:
        st.error(f"导入失败：{exc}")


def _render_alignment(alignment: CodonAlignment) -> None:
    section_title("数据质量与密码子比对", "通过校验的密码子对齐才允许进入似然、系统发生和祖先重建。")
    report = alignment.report
    if report.errors:
        st.error("校验错误：\n- " + "\n- ".join(report.errors))
    if report.warnings:
        for warning in report.warnings:
            st.warning(warning)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("物种数", str(alignment.n_taxa), "叶节点")
    with c2:
        metric_card("密码子位点", str(alignment.n_sites), f"{alignment.nucleotide_length} nt")
    with c3:
        metric_card("缺失/缺口", str(report.n_missing_codons), "完整密码子缺失")
    with c4:
        metric_card(
            "终止密码子", str(len(report.stop_codons)),
            "已移除/标记末端终止" if report.terminal_stop_removed else "未发现终止密码子",
        )
    with c5:
        metric_card("数据类型", "内置演示" if alignment.is_synthetic else "用户数据", f"frame {report.reading_frame_used}")
    with st.expander("序列与密码子预览", expanded=False):
        preview = pd.DataFrame({
            "taxon": alignment.names,
            "nucleotide (first 180 nt)": [r.sequence[:180] for r in alignment.records],
            "codons (first 20)": [" ".join(map(str, alignment.codons[i, :20])) for i in range(alignment.n_taxa)],
        })
        st.dataframe(preview, width="stretch", hide_index=True)
    with st.expander("密码子使用与偏好", expanded=False):
        usage = codon_usage_table(alignment)
        st.dataframe(
            usage[usage["count"] > 0].style.format({"frequency": "{:.3%}", "RSCU": "{:.3f}"}),
            width="stretch", hide_index=True, height=320,
        )
        st.dataframe(per_taxon_usage(alignment).style.format({"GC3": "{:.3f}", "GC": "{:.3f}"}),
                     width="stretch", hide_index=True)
        dataframe_download(usage, "下载密码子使用 CSV", "ces_codon_usage.csv", "usage_csv")
    summaries = codon_summary(alignment)
    st.caption(
        f"观测差异：{summaries['pairwise_differences']}；Q1/Q2/Q3 差异计数 "
        f"{summaries['observed_Q1']}/{summaries['observed_Q2']}/{summaries['observed_Q3']}。"
        "这些是序列间观察差异，不是直接替换事件。"
    )


def _render_tree_section(alignment: CodonAlignment) -> None:
    section_title("系统发生树", "NJ 是内置可运行回退方法；IQ-TREE 2 提供密码子最大似然与 bootstrap。")
    tree = st.session_state.tree
    newick_default = tree.to_newick() if tree is not None else ""
    with st.expander("输入或替换 Newick 树", expanded=False):
        newick = st.text_area("Newick（必须带分支长度）", value=newick_default, height=110)
        if st.button("应用 Newick", key="apply_newick"):
            try:
                parsed = from_newick(newick, require_branch_lengths=True)
                if set(parsed.leaf_names()) != set(alignment.names):
                    raise ValueError("树叶节点与比对物种名称不一致。")
                st.session_state.tree = parsed
                st.session_state.ancestral = None
                st.success("Newick 树已应用。")
                st.rerun()
            except Exception as exc:
                st.error(f"Newick 解析失败：{exc}")
    c1, c2, c3, c4 = st.columns([1, 1.2, 1.2, 2])
    with c1:
        bootstrap = st.number_input("bootstrap 次数", min_value=0, max_value=2000, value=100, step=50)
    with c2:
        if st.button("构建内置 NJ 树", width="stretch"):
            with st.spinner("正在计算距离矩阵、NJ 树与位点 bootstrap..."):
                try:
                    tree_result, support, result = nj_tree_with_bootstrap(
                        alignment, n_bootstrap=int(bootstrap),
                        seed=int(st.session_state.get("seed", 2026)),
                    )
                    st.session_state.tree = tree_result
                    st.session_state.tree_result = result
                    st.session_state.ancestral = None
                    st.success(f"NJ 完成，{len(support)} 个内部节点获得支持率。")
                except Exception as exc:
                    st.error(f"NJ 失败：{exc}")
    with c3:
        if st.button("检查 IQ-TREE 2", width="stretch"):
            if iqtree_available():
                st.success("已检测到 IQ-TREE 2。")
            else:
                st.warning(iqtree_install_instructions())
    with c4:
        proxy_model = st.selectbox("IQ-TREE 代理密码子模型", ["GY", "MG"])
        if iqtree_available() and st.button("运行 IQ-TREE 2", type="primary"):
            with st.spinner("IQ-TREE 2 正在运行；日志与命令将保留在 results/tree/..."):
                result = infer_tree(
                    alignment, method="iqtree", model=proxy_model,
                    bootstrap=int(bootstrap), workdir=Path("results/tree"),
                )
                if result.success and result.tree is not None:
                    st.session_state.tree = result.tree
                    st.session_state.tree_result = result
                    st.session_state.ancestral = None
                    st.success(result.message)
                else:
                    st.error(result.message)
                    if result.notes:
                        st.caption("；".join(result.notes))
    if st.session_state.tree is None:
        st.warning("当前没有与比对匹配的树。请构建 NJ/IQ-TREE 树或输入 Newick。")
        return
    tree = st.session_state.tree
    tree_result = st.session_state.tree_result
    if not tree_is_compatible(tree, alignment):
        st.error("当前树的叶节点与比对不一致，树相关分析已禁用。")
        return
    c1, c2 = st.columns([1.5, 1])
    with c1:
        st.plotly_chart(
            tree_figure(tree, dark=st.session_state.dark,
                        title=f"系统发生树 · {tree_result.method if tree_result else '用户输入'}"),
            width="stretch", config=PLOTLY_CONFIG,
        )
    with c2:
        summary = tree_summary(tree)
        st.write(pd.DataFrame([{
            "叶节点": summary["n_leaves"], "内部节点": summary["n_internal"],
            "总枝长": round(summary["total_branch_length"], 4),
            "二叉": summary["is_bifurcating"],
        }]))
        if any(node.support is not None for node in tree.internal_nodes()):
            st.plotly_chart(support_bar_figure(tree, dark=st.session_state.dark),
                            width="stretch", config=PLOTLY_CONFIG)
        if tree_result:
            if tree_result.command:
                st.code(" ".join(tree_result.command), language="bash")
            if tree_result.log_path:
                st.caption(f"原始日志：{tree_result.log_path}")
                parsed = parse_iqtree_log(tree_result.log_path)
                if parsed:
                    st.json(parsed)
            for note in tree_result.notes:
                st.caption("• " + note)


def _render_estimation(alignment: CodonAlignment, model: CodonModel) -> None:
    section_title("当前数据的参数估计", "固定树的枝长与频率；结果的可识别性由 Hessian、边界和观测多位点差异共同诊断。")
    free = ["kappa", "omega"]
    if model.name == "CES-MNV":
        if st.session_state.enable_q2:
            free.append("r2_over_r1")
        if st.session_state.enable_q3:
            free.append("r3_over_r1")
    if st.button("在当前数据与树上拟合参数", type="primary"):
        if not tree_is_compatible(st.session_state.tree, alignment):
            st.error("树与比对不匹配，无法拟合。")
            return
        with st.spinner("多起点最大似然优化中..."):
            try:
                estimate = fit_codon_model(
                    model, st.session_state.tree, alignment,
                    free_parameters=tuple(free), n_starts=3,
                    estimate_standard_errors=True,
                )
                st.session_state.single_estimates["multispecies"] = estimate
                st.success(f"拟合完成，lnL={estimate.log_likelihood:.3f}")
            except Exception as exc:
                st.error(f"拟合失败：{exc}")
    estimate = st.session_state.single_estimates.get("multispecies")
    if estimate:
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("log-likelihood", f"{estimate.log_likelihood:.2f}", "固定树")
        with c2:
            metric_card("收敛", "是" if estimate.convergence else "否", estimate.message[:52])
        with c3:
            metric_card("识别状态", estimate.identifiability_status, "边界参数见下表")
        rows = []
        for name, value in estimate.parameters.items():
            se = estimate.standard_errors.get(name)
            rows.append({"参数": name, "估计": value, "标准误": se,
                         "边界": name in estimate.boundary_parameters})
        st.dataframe(pd.DataFrame(rows).style.format({"估计": "{:.5g}", "标准误": "{:.4g}"}, na_rep="NA"),
                     width="stretch", hide_index=True)
        for note in estimate.diagnostics.get("notes", []):
            st.caption("• " + note)
        st.caption(
            "参数标准误仅在 Hessian 正定且参数不在边界时报告；"
            "r2/r3 的边界结果不能用普通 Wald 区间解释。"
        )


def _render_ancestral(alignment: CodonAlignment, model: CodonModel) -> None:
    section_title("祖先密码子状态重建", "内部节点后验分布、MAP 状态与置信度；可查看完整后验分布。")
    if not tree_is_compatible(st.session_state.tree, alignment):
        st.warning("需要与比对匹配的带枝长树。")
        return
    if st.button("重建祖先密码子状态", type="primary"):
        with st.spinner("计算内部节点边际后验..."):
            try:
                reconstruction = reconstruct_ancestral_states(
                    st.session_state.tree, model, alignment,
                )
                st.session_state.ancestral = reconstruction
                st.success("祖先重建完成。")
            except Exception as exc:
                st.error(f"重建失败：{exc}")
    reconstruction = st.session_state.ancestral
    if reconstruction is None:
        return
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("内部节点", str(len(reconstruction.nodes)), "不含叶节点")
    with c2:
        metric_card("平均 MAP 置信度", f"{reconstruction.mean_confidence:.1%}", "跨节点与位点")
    with c3:
        n_low = sum(1 for row in reconstruction.site_table if row["posterior_probability"] < 0.8)
        metric_card("低置信位点", str(n_low), "P(MAP) < 0.8")
    for warning in reconstruction.warnings:
        st.warning(warning)
    st.plotly_chart(
        ancestral_confidence_figure(reconstruction, dark=st.session_state.dark),
        width="stretch", config=PLOTLY_CONFIG,
    )
    seq_df = pd.DataFrame([
        {"内部节点": name, "MAP 祖先序列": seq}
        for name, seq in reconstruction.internal_sequences.items()
    ])
    st.dataframe(seq_df, width="stretch", hide_index=True)
    dataframe_download(seq_df, "下载祖先序列 CSV", "ces_ancestral_sequences.csv", "anc_seq")

    nodes = list(reconstruction.nodes)
    c1, c2 = st.columns(2)
    with c1:
        node_name = st.selectbox("查看节点", nodes)
    with c2:
        site = st.number_input("查看位点", min_value=1, max_value=max(1, reconstruction.n_sites), value=1)
    node = reconstruction.nodes[node_name]
    probs = node.probabilities[int(site) - 1]
    order = np.argsort(probs)[::-1][:10]
    fig = go.Figure(go.Bar(
        x=[model.space.codon(int(i)) for i in order],
        y=[float(probs[i]) for i in order],
        marker_color=PALETTE[0],
        hovertemplate="%{x}: %{y:.3%}<extra></extra>",
    ))
    apply_layout(fig, st.session_state.dark, title=f"{node_name} · 位点 {site} 的完整后验（前 10）", height=360)
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    table = pd.DataFrame([
        {"节点": row["node"], "位点": row["site"], "MAP": row["map_codon"],
         "P(MAP)": row["posterior_probability"], "熵": row["entropy"]}
        for row in reconstruction.site_table
    ])
    st.dataframe(table, width="stretch", hide_index=True, height=300)
    st.caption(reconstruction.to_dict()["caveat"])


def render() -> None:
    alignment = st.session_state.alignment
    page_header(
        "CES PRO / MULTI-SPECIES",
        "多物种进化分析",
        "导入同源 CDS，检查阅读框与密码子对齐，推断系统发生树，并在固定树上估计参数和重建祖先状态。",
        badges=["FASTA / PHYLIP / NEXUS / CSV", "IQ-TREE 2", "祖先后验"],
    )
    with st.expander("导入数据", expanded=alignment is None):
        upload = st.file_uploader(
            "上传同源 CDS 比对文件", type=["fasta", "fa", "fna", "fas", "phy", "phylip", "nex", "nexus", "csv", "tsv"],
        )
        c1, c2 = st.columns([1, 2])
        with c1:
            if upload is not None and st.button("导入并校验", type="primary"):
                _load_upload(upload)
        with c2:
            st.caption("要求：序列等长、长度为 3 的倍数、完整密码子缺口；内部终止密码子会导致校验失败。")
        if st.button("恢复内置演示数据"):
            from .common import load_demo_alignment, load_demo_tree
            st.session_state.alignment = load_demo_alignment()
            st.session_state.alignment_records = list(st.session_state.alignment.records)
            st.session_state.tree = load_demo_tree()
            st.session_state.source_label = "内置演示数据"
            st.session_state.ancestral = None
            st.session_state.single_estimates = {}
            st.rerun()
    alignment = st.session_state.alignment
    if alignment is None:
        st.info("请上传数据或恢复演示数据。")
        return
    st.caption(f"当前数据：{alignment.provenance}")
    _render_alignment(alignment)
    _render_tree_section(alignment)
    model = current_model()
    _render_estimation(alignment, model)
    _render_ancestral(alignment, model)
    section_title("树形与模型对推断的影响")
    st.markdown(
        "内置 NJ 与 IQ-TREE 的最大似然树可能不同；CES-MNV 在 IQ-TREE 中不可用，"
        "必须使用 GY/MG 代理并明确标注。不同模型下的树形比较应在相同比对、相同替换模型近似和相同支持率流程下进行。"
    )
