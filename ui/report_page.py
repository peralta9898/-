"""Page 8 — traceable research report centre."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from analysis.reporting import (
    ReportBundle,
    make_comparison_figure,
    now_utc,
)
from core.model_factory import model_parameter_count
from .common import (
    RESULTS_DIR,
    current_model,
    data_provenance,
    metric_card,
    page_header,
    safe_float,
    section_title,
    tree_is_compatible,
)


def _build_bundle(title: str, analyst: str, notes: str) -> ReportBundle:
    alignment = st.session_state.alignment
    tree = st.session_state.tree
    model = current_model()
    sections: list[dict[str, str]] = []
    tables: dict[str, pd.DataFrame] = {}
    synthetic = alignment.is_synthetic if alignment else True
    provenance = data_provenance(alignment)

    sections.append({
        "title": "研究背景与目标",
        "content": (
            "CES Pro（Codon Evolution Simulator Pro）用于研究密码子水平的多核苷酸替换："
            "单碱基（Q1）、双碱基（Q2）与三碱基（Q3）直接替换对分子进化模型解释力的影响。"
            "本报告由当前会话中的模型设置、数据摘要、拟合与模拟结果自动组装；"
            "未运行的分析会明确标记为“未运行”，不会生成占位结果。\n\n"
            f"分析者/项目：{analyst or '未填写'}\n\n"
            f"数据来源：{provenance}"
        ),
    })
    sections.append({
        "title": "数据与质量控制",
        "content": (
            f"物种数：{alignment.n_taxa if alignment else '未载入'}\n"
            f"密码子位点：{alignment.n_sites if alignment else '未载入'}\n"
            f"序列校验：{'通过' if alignment and alignment.report.ok else '未通过/未载入'}\n"
            f"缺失密码子：{alignment.report.n_missing_codons if alignment else 'NA'}\n"
            f"终止密码子：{len(alignment.report.stop_codons) if alignment else 'NA'}\n"
            f"树：{tree.to_newick() if tree else '未载入'}"
        ),
    })
    if alignment is not None:
        tables["数据摘要"] = pd.DataFrame([{
            "物种数": alignment.n_taxa,
            "密码子位点": alignment.n_sites,
            "核苷酸长度": alignment.nucleotide_length,
            "缺失密码子": alignment.report.n_missing_codons,
            "数据类型": "内置演示" if synthetic else "用户数据",
            "来源": provenance,
        }])

    desc = model.get_model_description()
    sections.append({
        "title": "数学模型与参数设置",
        "content": (
            f"当前模型：{model.name}（{model.full_name}）\n"
            f"方程：{desc.get('short_equation', desc.get('equation', '—'))}\n"
            f"状态空间：{model.n_states} 个有义密码子\n"
            f"标准化：{desc['normalization_label']}\n"
            f"自由参数：{', '.join(model.free_parameter_names)}\n"
            f"当前参数：{json.dumps(model.parameter_dict(), ensure_ascii=False)}\n"
            f"总体速率尺度被标准化，因此 r2/r1、r3/r1 是相对量；绝对速率与枝长不可同时识别。"
        ),
    })
    tables["当前模型参数"] = pd.DataFrame([
        {"参数": key, "值": value} for key, value in model.parameter_dict().items()
    ])

    estimate = st.session_state.single_estimates.get("multispecies")
    if estimate:
        sec = (
            f"最大似然 lnL = {estimate.log_likelihood:.6f}\n"
            f"收敛：{estimate.convergence}；识别状态：{estimate.identifiability_status}\n"
            f"观测 h2/h3 差异计数：{estimate.data_summary.get('observed_h2_differences', 'NA')} / "
            f"{estimate.data_summary.get('observed_h3_differences', 'NA')}\n\n"
        )
        for note in estimate.diagnostics.get("notes", []):
            sec += f"- {note}\n"
        sections.append({"title": "参数估计结果", "content": sec})
        tables["参数估计"] = pd.DataFrame([
            {"参数": name, "估计": value, "标准误": estimate.standard_errors.get(name),
             "边界": name in estimate.boundary_parameters}
            for name, value in estimate.parameters.items()
        ])
    else:
        sections.append({
            "title": "参数估计结果",
            "content": "本次会话尚未在当前数据上运行最大似然参数估计，或估计失败。未生成参数结果。",
        })

    comparison = st.session_state.comparison
    if comparison:
        best_bic = comparison.best("BIC")
        best_aic = comparison.best("AIC")
        sec = (
            f"比较模型：{', '.join(comparison.records)}\n"
            f"BIC 最佳：{best_bic.key}（{best_bic.model_name}，BIC={best_bic.bic:.3f}）\n"
            f"AIC 最佳：{best_aic.key}（{best_aic.model_name}，AIC={best_aic.aic:.3f}）\n"
            f"BIC 的 n 定义：{comparison.n_obs_definition} = {comparison.n_obs}\n\n"
        )
        for key, lrt in comparison.lrt.items():
            sec += (
                f"- {key}: 2ΔlnL={lrt['LR_statistic']:.3f}, df={lrt['df']}, "
                f"p={lrt['p_value']:.4g} ({lrt['null_distribution']})\n"
            )
        sec += "\n" + "\n".join("- " + c for c in comparison.caveats)
        sections.append({"title": "模型比较与统计证据", "content": sec})
        tables["模型比较"] = comparison.table
        if "A" in comparison.records and "D" in comparison.records:
            delta = comparison.records["D"].log_likelihood - comparison.records["A"].log_likelihood
            sections.append({
                "title": "实现一致性检查",
                "content": (
                    f"Model A（Q1-only CES）与 GY94 的 lnL 差为 {delta:.6f}。"
                    "在相同频率与标准化下两者应数值等价。"
                ),
            })
    else:
        sections.append({
            "title": "模型比较与统计证据",
            "content": "本次会话尚未运行 AIC/BIC 模型比较。未生成模型选择结论。",
        })

    validation_sections = []
    if st.session_state.get("validation_heldout"):
        h = st.session_state["validation_heldout"]
        tables["留出预测"] = h["table"]
        validation_sections.append("已运行留出位点预测比较。")
    if st.session_state.get("validation_residual"):
        r = st.session_state["validation_residual"]
        tables["近似残差"] = r["table"]
        validation_sections.append(
            f"近似残差 χ²={r['chi2_statistic']}，p={r['chi2_p_value']}（忽略叶对共享祖先相关）。"
        )
    if st.session_state.get("validation_bootstrap"):
        b = st.session_state["validation_bootstrap"]
        tables["Bootstrap 参数稳定性"] = b["summary"]
        validation_sections.append("已运行密码子位点 bootstrap。")
    if st.session_state.get("validation_recovery"):
        rec = st.session_state["validation_recovery"]
        tables["参数恢复"] = rec["summary"]
        validation_sections.append("已运行参数恢复模拟。")
    if st.session_state.get("validation_gv"):
        gv = st.session_state["validation_gv"]
        validation_sections.append(
            f"Gillespie vs P(t) 总变差距离={gv['tv_distance']:.4f}（n={gv['n_replicates']}）。"
        )
    if validation_sections:
        sections.append({
            "title": "验证性分析",
            "content": "\n".join("- " + v for v in validation_sections)
            + "\n验证结果用于检查估计器/实现，不等于独立的外部验证。",
        })

    simulation = st.session_state.simulation
    if simulation:
        result = simulation["result"]
        sections.append({
            "title": "进化模拟结果",
            "content": (
                f"模型：{result.model_name}；方法：{result.method}；t={simulation['time']}；"
                f"随机种子：{simulation['seed']}\n"
                f"起始序列长度：{result.n_sites} codons；事件数：{result.n_events}\n"
                f"终止序列：{result.final_sequence}\n\n"
                "事件为模型生成的随机路径。"
            ),
        })
        if result.events:
            tables["模拟事件"] = pd.DataFrame([e.to_dict() for e in result.events[:500]])
    else:
        sections.append({
            "title": "进化模拟结果",
            "content": "本次会话尚未运行序列/密码子模拟，或模拟没有产生可导出事件。",
        })

    tree_simulation = st.session_state.get("tree_simulation")
    if tree_simulation:
        tree_result = tree_simulation["result"]
        sections.append({
            "title": "多物种分化模拟",
            "content": (
                f"祖先序列：{tree_simulation['root_sequence']}\n"
                f"叶节点：{', '.join(tree_result.leaf_sequences)}\n"
                f"总模拟事件：{len(tree_result.events)}；随机种子：{tree_simulation['seed']}\n"
                "每个分支的有效枝长 = 枝长 × 速率倍数。"
            ),
        })
        tables["多物种分支统计"] = pd.DataFrame(tree_result.branch_stats)

    reconstruction = st.session_state.ancestral
    if reconstruction:
        sections.append({
            "title": "祖先密码子状态重建",
            "content": (
                f"内部节点数：{len(reconstruction.nodes)}；平均 MAP 置信度：{reconstruction.mean_confidence:.3%}\n"
                "祖先状态为边际后验概率重建；可结合置信度查看。"
                + ("\n" + "\n".join("- " + w for w in reconstruction.warnings) if reconstruction.warnings else "")
            ),
        })
        tables["祖先序列"] = pd.DataFrame([
            {"内部节点": name, "MAP 序列": sequence}
            for name, sequence in reconstruction.internal_sequences.items()
        ])
    else:
        sections.append({
            "title": "祖先密码子状态重建",
            "content": "本次会话尚未运行祖先状态重建。未生成祖先序列或置信度结论。",
        })

    sections.append({
        "title": "生物学解释与局限",
        "content": (
            "1. Q2/Q3 是直接同时替换模型参数，不应直接等同于自然界中的绝对突变率。\n"
            "2. 参数可识别性依赖数据量、树长、频率设定与观测到的多位点差异；边界估计不得报告为精确值。\n"
            "3. 系统发生树的枝长固定时，AIC/BIC 不比较拓扑不确定性；BIC 的 n 在系统发生数据中没有唯一答案。\n"
            "4. 所有结果的可追溯信息（模型、数据、参数、命令、日志）应随分析记录保存。"
        ),
    })
    if notes.strip():
        sections.append({"title": "分析者备注", "content": notes.strip()})

    figures: list[str] = []
    fig_path = make_comparison_figure(tables, RESULTS_DIR / "report_figures")
    if fig_path:
        figures.append(fig_path)
    raw = {
        "provenance": provenance,
        "is_synthetic": synthetic,
        "model": desc,
        "model_parameter_count": model_parameter_count(model, count_frequencies=True),
        "tree": tree.to_newick() if tree else None,
        "parameter_estimate": estimate.to_dict() if estimate else None,
        "comparison": comparison.to_dict() if comparison else None,
        "validation": {
            "heldout": st.session_state.get("validation_heldout", {}).get("table").to_dict(orient="records")
            if st.session_state.get("validation_heldout") else None,
            "residual": st.session_state.get("validation_residual", {}).get("table").to_dict(orient="records")
            if st.session_state.get("validation_residual") else None,
            "bootstrap": st.session_state.get("validation_bootstrap", {}).get("summary").to_dict(orient="records")
            if st.session_state.get("validation_bootstrap") else None,
            "recovery": st.session_state.get("validation_recovery", {}).get("summary").to_dict(orient="records")
            if st.session_state.get("validation_recovery") else None,
            "gillespie_vs_matrix": {
                k: v for k, v in st.session_state.get("validation_gv", {}).items()
                if k not in {"theoretical", "empirical", "counts"}
            } if st.session_state.get("validation_gv") else None,
        },
        "simulation": simulation["result"].to_dict() if simulation else None,
        "tree_simulation": tree_simulation["result"].to_dict() if tree_simulation else None,
        "ancestral": reconstruction.to_dict() if reconstruction else None,
    }
    return ReportBundle(
        title=title,
        generated_at=now_utc(),
        sections=sections,
        tables=tables,
        figures=figures,
        raw=raw,
    )


def render() -> None:
    page_header(
        "CES PRO / REPORT CENTRE",
        "科研报告中心",
        "自动组装可追溯报告：研究背景、数据、数学模型、参数、结果、模型比较与局限。"
        "未运行的分析会明确标记，不伪造结果。",
        badges=["PDF", "JSON", "CSV bundle", "可追溯"],
    )
    alignment = st.session_state.alignment
    if alignment is None:
        st.info("请先载入数据。")
        return
    st.caption(f"数据来源：{data_provenance(alignment)}")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        title = st.text_input("报告标题", value="CES Pro 密码子进化分析报告")
        analyst = st.text_input("分析者 / 项目", value="")
    with c2:
        notes = st.text_area("分析者备注（可选）", value="", height=110)
    if st.button("生成报告", type="primary", width="stretch"):
        with st.spinner("组装报告、生成 PDF 与图表..."):
            try:
                bundle = _build_bundle(title, analyst, notes)
                outdir = RESULTS_DIR / "reports"
                outdir.mkdir(parents=True, exist_ok=True)
                stem = "ces_report"
                (outdir / f"{stem}.md").write_text(bundle.to_markdown(), encoding="utf-8")
                (outdir / f"{stem}.json").write_text(bundle.to_json(), encoding="utf-8")
                (outdir / f"{stem}_tables.zip").write_bytes(bundle.to_csv_bytes())
                bundle.to_pdf(outdir / f"{stem}.pdf")
                st.session_state.report_bundle = bundle
                st.session_state.report_dir = str(outdir)
                st.success(f"报告已生成：{outdir / (stem + '.pdf')}")
            except Exception as exc:
                st.error(f"报告生成失败：{exc}")
    bundle = st.session_state.get("report_bundle")
    if bundle is None:
        st.caption("生成后可下载 PDF、JSON、CSV 压缩包并预览 Markdown。")
        return
    section_title("报告预览")
    st.markdown(bundle.to_markdown())
    outdir = Path(st.session_state.get("report_dir", RESULTS_DIR / "reports"))
    c1, c2, c3 = st.columns(3)
    with c1:
        pdf_path = outdir / "ces_report.pdf"
        if pdf_path.exists():
            st.download_button(
                "下载 PDF", data=pdf_path.read_bytes(),
                file_name="ces_report.pdf", mime="application/pdf",
                width="stretch",
            )
    with c2:
        st.download_button(
            "下载 JSON", data=bundle.to_json().encode("utf-8"),
            file_name="ces_report.json", mime="application/json",
            width="stretch",
        )
    with c3:
        st.download_button(
            "下载 CSV 压缩包", data=bundle.to_csv_bytes(),
            file_name="ces_report_tables.zip", mime="application/zip",
            width="stretch",
        )
