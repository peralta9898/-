"""Run a fully synthetic CES Pro demonstration and write reproducible outputs.

All outputs are explicitly labelled synthetic.  The script is intentionally
kept as executable evidence for the README and final report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.model_comparison import fit_model_set, information_criteria  # noqa: E402
from analysis.sequence_analysis import load_codon_alignment  # noqa: E402
from analysis.phylogenetics import neighbor_joining_tree, robinson_foulds  # noqa: E402
from analysis.reporting import ReportBundle, now_utc  # noqa: E402
from core.ancestral_reconstruction import reconstruct_ancestral_states  # noqa: E402
from core.evolution_simulator import simulate_sequence  # noqa: E402
from core.model_factory import MODEL_SPECS  # noqa: E402
from core.transition_matrix import state_distribution  # noqa: E402
from core.tree import read_newick  # noqa: E402

OUT = ROOT / "results" / "demo"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
})


def save_heatmap(matrix, space, title, path, log=True):
    m = np.array(matrix, dtype=float)
    np.fill_diagonal(m, np.nan)
    if log:
        m = np.log10(np.clip(m, 0, None) + 1e-10)
    fig, ax = plt.subplots(figsize=(7.6, 6.7))
    im = ax.imshow(m, cmap="viridis", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Target codon")
    ax.set_ylabel("Source codon")
    ticks = list(range(0, 61, 5))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([space.codon(i) for i in ticks], rotation=90, fontsize=6)
    ax.set_yticklabels([space.codon(i) for i in ticks], fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.75, label="log10(rate + 1e-10)" if log else "rate")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_tree(tree, path):
    leaves = tree.leaves()
    y = {leaf.name: i for i, leaf in enumerate(leaves)}

    def assign(node):
        if node.is_leaf:
            return y[node.name]
        val = np.mean([assign(c) for c in node.children])
        y[node.name] = val
        return val

    assign(tree)
    x = {tree.name: 0.0}

    def assign_x(node):
        for child in node.children:
            x[child.name] = x[node.name] + child.length
            assign_x(child)

    assign_x(tree)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for parent in tree.preorder():
        if not parent.children:
            continue
        ys = [y[c.name] for c in parent.children]
        ax.plot([x[parent.name], x[parent.name]], [min(ys), max(ys)], color="#334155", lw=1.2)
        for child in parent.children:
            ax.plot([x[parent.name], x[child.name]], [y[child.name], y[child.name]], color="#2563EB", lw=1.6)
    max_x = max(x.values())
    for leaf in leaves:
        ax.text(max_x + 0.02 * max_x, y[leaf.name], leaf.name, va="center", fontsize=8)
    for node in tree.internal_nodes():
        if node.support is not None:
            support = node.support * 100 if 0 < node.support <= 1 else node.support
            ax.text(x[node.name], y[node.name] + 0.12, f"{support:.0f}", fontsize=7, color="#059669")
    ax.set_xlabel("Branch length (expected substitutions)")
    ax.set_yticks([])
    ax.set_title("Demo tree (synthetic)")
    ax.set_xlim(-0.02 * max_x, max_x * 1.22)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    alignment = load_codon_alignment(ROOT / "data/demo_sequences.fasta")
    tree = read_newick(ROOT / "data/demo_tree.nwk")
    comparison = fit_model_set(
        alignment, tree, n_starts=2, estimate_standard_errors=True,
        count_frequencies=True, n_obs_definition="sites", maxiter=300,
    )
    comparison.table.to_csv(OUT / "model_comparison.csv", index=False, encoding="utf-8-sig")

    parameter_rows = []
    for key, record in comparison.records.items():
        est = record.estimate
        for name, value in est.parameters.items():
            parameter_rows.append({
                "model": key,
                "model_name": record.model_name,
                "parameter": name,
                "estimate": value,
                "std_error": est.standard_errors.get(name),
                "ci_low": est.ci95.get(name)[0] if est.ci95.get(name) else None,
                "ci_high": est.ci95.get(name)[1] if est.ci95.get(name) else None,
                "boundary": name in est.boundary_parameters,
                "log_likelihood": est.log_likelihood,
                "identifiability_status": est.identifiability_status,
            })
    params_df = pd.DataFrame(parameter_rows)
    params_df.to_csv(OUT / "parameter_estimates.csv", index=False, encoding="utf-8-sig")

    # Frequency-parameter sensitivity of AIC/BIC.
    sens_rows = []
    for key, record in comparison.records.items():
        ic_with = information_criteria(record.log_likelihood, record.k_total, record.n_obs)
        ic_without = information_criteria(record.log_likelihood, record.k_substitution, record.n_obs)
        sens_rows.append({
            "model": key,
            "lnL": record.log_likelihood,
            "k_with_freq": record.k_total,
            "AIC_with_freq": ic_with["AIC"], "BIC_with_freq": ic_with["BIC"],
            "k_sub_only": record.k_substitution,
            "AIC_sub_only": ic_without["AIC"], "BIC_sub_only": ic_without["BIC"],
        })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT / "information_criteria_sensitivity.csv", index=False, encoding="utf-8-sig")

    best_aic = comparison.best("AIC")
    best_bic = comparison.best("BIC")
    fit_model = best_aic.estimate.fitted_model
    if fit_model is None:
        raise RuntimeError("fitted model missing")

    # Figures: components and comparison.
    for level in ("Q1", "Q2", "Q3"):
        save_heatmap(
            fit_model.component_matrices()[level], alignment.space,
            f"CES-MNV {level} instantaneous rates (standardised)",
            FIG / f"rate_{level}.png",
        )
    sens_best_aic = sens_df.loc[sens_df["AIC_sub_only"].idxmin(), "model"]
    sens_best_bic = sens_df.loc[sens_df["BIC_sub_only"].idxmin(), "model"]

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    keys = list(comparison.records)
    x = np.arange(len(keys))
    width = 0.38
    ax.bar(x - width / 2, [comparison.records[k].aic for k in keys], width, label="AIC", color="#5B8FF9")
    ax.bar(x + width / 2, [comparison.records[k].bic for k in keys], width, label="BIC", color="#F6BD16")
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.set_ylabel("Information criterion")
    ax.set_title("Synthetic demo: model comparison")
    all_ic = [comparison.records[k].aic for k in keys] + [comparison.records[k].bic for k in keys]
    margin = 0.08 * (max(all_ic) - min(all_ic) + 1)
    ax.set_ylim(min(all_ic) - margin, max(all_ic) + margin)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png")
    plt.close(fig)

    # Probability curves.
    times = np.linspace(0, 3, 80)
    dist = state_distribution(fit_model, "AAA", 3.0)
    top = [alignment.space.codon(int(i)) for i in np.argsort(dist)[::-1][:6]]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for codon in top:
        j = alignment.space.index(codon)
        ax.plot(times, [fit_model.calculate_transition_matrix(float(t))[alignment.space.index("AAA"), j] for t in times], label=codon)
    ax.set_xlabel("Evolutionary time t")
    ax.set_ylabel("P(AAA -> target)")
    ax.set_title("Probability evolution from AAA (fitted CES-MNV)")
    ax.legend(frameon=False, ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "probability_curves.png")
    plt.close(fig)

    # NJ tree and RF comparison against the known synthetic tree.
    nj = neighbor_joining_tree(alignment)
    save_tree(nj, FIG / "nj_tree.png")
    rf = robinson_foulds(tree, nj)

    # Ancestral reconstruction.
    ancestral = reconstruct_ancestral_states(tree, fit_model, alignment)
    conf = np.vstack([ancestral.nodes[name].confidence for name in ancestral.nodes])
    fig, ax = plt.subplots(figsize=(7.6, 2.5))
    im = ax.imshow(conf, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_yticks(range(len(ancestral.nodes)))
    ax.set_yticklabels(list(ancestral.nodes), fontsize=7)
    ax.set_xlabel("Codon site")
    ax.set_title("Ancestral MAP posterior confidence (synthetic)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="P(MAP)")
    fig.tight_layout()
    fig.savefig(FIG / "ancestral_confidence.png")
    plt.close(fig)
    pd.DataFrame(ancestral.site_table).to_csv(OUT / "ancestral_sites.csv", index=False, encoding="utf-8-sig")

    # Simulation.
    root = "".join(alignment.codons[0, :30])
    simulation = simulate_sequence(fit_model, root, 0.8, rng=2026, method="gillespie")
    sim_events = pd.DataFrame([e.to_dict() for e in simulation.events])
    sim_events.to_csv(OUT / "simulation_events.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for level, color in (("Q1", "#5B8FF9"), ("Q2", "#F6BD16"), ("Q3", "#9661BC")):
        subset = [e for e in simulation.events if e.event_level == level]
        if subset:
            ax.scatter([e.time for e in subset], [e.site for e in subset], s=18, label=level, color=color)
    ax.set_xlabel("Time within branch")
    ax.set_ylabel("Codon site")
    ax.set_title("Synthetic Gillespie event history")
    if simulation.events:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "simulation_events.png")
    plt.close(fig)

    # Summary JSON.
    summary = {
        "data_type": "SYNTHETIC",
        "warning": "All results in results/demo are from simulated data and are not evidence about real species.",
        "alignment": alignment.summary(),
        "tree": tree.to_newick(),
        "best_aic": {"model": best_aic.key, "name": best_aic.model_name, "AIC": best_aic.aic},
        "best_bic": {"model": best_bic.key, "name": best_bic.model_name, "BIC": best_bic.bic},
        "bic_without_frequency_penalty": sens_best_bic,
        "aic_without_frequency_penalty": sens_best_aic,
        "lrt": comparison.lrt,
        "nj_vs_known_tree_rf": rf,
        "ancestral_mean_confidence": ancestral.mean_confidence,
        "simulation": simulation.to_dict(),
        "comparison_caveats": comparison.caveats,
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    sections = [
        {"title": "数据声明", "content": (
            "本报告以及 results/demo 下的全部图表均由 scripts/build_demo_data.py 生成的合成数据计算。"
            "原始树与参数已知，仅用于方法演示、模型比较与软件验证，不能作为真实物种进化的证据。"
        )},
        {"title": "数据与树", "content": (
            f"合成比对：{alignment.n_taxa} 个分类单元 × {alignment.n_sites} 个密码子位点。\n"
            f"真实模拟树（已知）：{tree.to_newick()}\n"
            f"NJ 树与已知合成树的 Robinson–Foulds 距离：{rf['rf_distance']}，"
            f"归一化 RF：{rf['normalized_rf']:.3f}。"
        )},
        {"title": "模型比较", "content": (
            f"AIC 最佳：{best_aic.key}（{best_aic.model_name}，AIC={best_aic.aic:.3f}）。\n"
            f"BIC 最佳（计频率参数）：{best_bic.key}（{best_bic.model_name}，BIC={best_bic.bic:.3f}）。\n"
            f"若仅按替换参数计复杂度，AIC 最佳={sens_best_aic}，BIC 最佳={sens_best_bic}。\n"
            + "\n".join(
                f"{key}: 2ΔlnL={val['LR_statistic']:.3f}, p={val['p_value']:.4g}, "
                f"{val['null_distribution']}" for key, val in comparison.lrt.items()
            )
            + "\n注意：r2=0/r3=0 在边界，p 值为 chi-bar-square 近似；更强的证据应来自参数自助。"
        )},
        {"title": "祖先重建", "content": (
            f"使用 AIC 最佳模型在已知合成树上重建祖先密码子；平均 MAP 置信度={ancestral.mean_confidence:.2%}。"
            "MAP 状态不是已观察到的真实历史；完整后验见 ancestral_sites.csv。"
        )},
        {"title": "科学解释与限制", "content": (
            "演示数据由 CES-MNV 生成，因此 Q2/Q3 的改进是预期内的模型恢复，而不是自然界的独立证据。"
            "BIC 对密码子频率参数化非常敏感；将经验频率参数计入复杂度时，参数更简约的 MG94 可能被偏好，"
            "即使其条件似然更差。此类冲突必须如实报告。\n"
            "AIC/BIC 的 n 使用密码子位点数；系统发生数据中位点并非独立样本，BIC 只是启发式。"
        )},
    ]
    tables = {
        "模型比较": comparison.table,
        "参数估计": params_df,
        "信息准则敏感性": sens_df,
        "祖先位点后验": pd.DataFrame(ancestral.site_table),
        "模拟事件": sim_events.head(500),
    }
    figures = [
        str(FIG / "rate_Q1.png"), str(FIG / "rate_Q2.png"), str(FIG / "rate_Q3.png"),
        str(FIG / "model_comparison.png"), str(FIG / "probability_curves.png"),
        str(FIG / "nj_tree.png"), str(FIG / "ancestral_confidence.png"),
        str(FIG / "simulation_events.png"),
    ]
    bundle = ReportBundle(
        title="CES Pro 合成数据演示报告",
        generated_at=now_utc(),
        sections=sections,
        tables=tables,
        figures=figures,
        raw=summary,
    )
    (OUT / "analysis_report.md").write_text(bundle.to_markdown(), encoding="utf-8")
    (OUT / "analysis_report.json").write_text(bundle.to_json(), encoding="utf-8")
    (OUT / "tables.zip").write_bytes(bundle.to_csv_bytes())
    bundle.to_pdf(OUT / "CES_Pro_demo_report.pdf")
    print("Demo analysis complete.")
    print(f"AIC best={best_aic.key}, BIC best={best_bic.key}, raw-BIC best={sens_best_bic}")
    print(f"Outputs: {OUT}")


if __name__ == "__main__":
    main()
