"""Shared Streamlit components, state and cached demo loaders."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from analysis.sequence_analysis import CodonAlignment, load_codon_alignment, validate_codon_alignment
from core.model_base import CodonModel
from core.model_factory import MODEL_SPECS, make_model
from core.tree import TreeNode, read_newick

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def _resolve_results_dir() -> Path:
    """Choose a writable results directory for local, Docker and cloud runs.

    Streamlit Community Cloud/Render containers may have an ephemeral or
    read-only application checkout.  ``CES_RESULTS_DIR`` takes precedence;
    otherwise the project results directory is used when writable, with a
    temporary directory as the final fallback.  Reports are still downloadable
    from the page even when the fallback is ephemeral.
    """
    candidates: list[Path] = []
    configured = os.environ.get("CES_RESULTS_DIR", "").strip()
    if configured:
        path = Path(configured)
        candidates.append(path if path.is_absolute() else ROOT / path)
    candidates.append(ROOT / "results")
    candidates.append(Path(tempfile.gettempdir()) / "ces_pro_results")
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir()) / "ces_pro_results"


RESULTS_DIR = _resolve_results_dir()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_PARAMS = {
    "table_id": 1,
    "normalization": "events",
    "frequency_mode": "empirical",
    "pseudocount": 0.5,
    "kappa": 2.0,
    "omega": 0.3,
    "r2": 0.10,
    "r3": 0.02,
    "enable_q2": True,
    "enable_q3": True,
    "dark": False,
}


@st.cache_resource(show_spinner=False)
def load_demo_alignment() -> CodonAlignment:
    return load_codon_alignment(DATA_DIR / "demo_sequences.fasta", table_id=1)


@st.cache_resource(show_spinner=False)
def load_demo_tree() -> TreeNode:
    return read_newick(DATA_DIR / "demo_tree.nwk")


def init_state() -> None:
    defaults = {
        **DEFAULT_PARAMS,
        "alignment": None,
        "tree": None,
        "alignment_records": None,
        "source_label": "未载入",
        "current_task": "科研工作台",
        "comparison": None,
        "simulation": None,
        "ancestral": None,
        "single_estimates": {},
        "tree_result": None,
        "report_bundle": None,
        "selected_page": "科研工作台",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if st.session_state.alignment is None:
        try:
            alignment = load_demo_alignment()
            st.session_state.alignment = alignment
            st.session_state.alignment_records = list(alignment.records)
            st.session_state.tree = load_demo_tree()
            st.session_state.source_label = "内置演示数据"
        except Exception as exc:
            st.session_state.source_label = f"演示数据加载失败: {exc}"


def setup_page(title: str, icon: str = "🧬") -> None:
    st.set_page_config(
        page_title=f"{title} · CES Pro",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )


def inject_css(dark: bool = False) -> None:
    accent = "#61DDAA" if dark else "#2563EB"
    hero1 = "rgba(97,221,170,0.10)" if dark else "rgba(37,99,235,0.10)"
    hero2 = "rgba(37,99,235,0.08)" if dark else "rgba(97,221,170,0.08)"
    st.markdown(f"""
<style>
:root {{
  --ces-accent: {accent};
  --ces-border: rgba(127,127,127,0.22);
  --ces-panel: rgba(127,127,127,0.065);
}}
.stApp {{
  background:
    radial-gradient(1100px 480px at 8% -8%, {hero1}, transparent 58%),
    radial-gradient(850px 380px at 96% 0%, {hero2}, transparent 52%);
  color: inherit;
}}
.block-container {{ padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1500px; }}
[data-testid="stSidebar"] {{
  background: rgba(127,127,127,0.055);
  border-right: 1px solid var(--ces-border);
}}
.ces-hero {{
  border: 1px solid var(--ces-border);
  background: linear-gradient(120deg, rgba(127,127,127,0.10), rgba(127,127,127,0.025));
  border-radius: 22px;
  padding: 30px 34px 26px 34px;
  box-shadow: 0 18px 50px rgba(15, 35, 60, 0.07);
  margin-bottom: 20px;
  position: relative;
  overflow: hidden;
  color: inherit;
}}
.ces-hero:after {{
  content: "";
  position: absolute; right: -60px; top: -80px; width: 280px; height: 280px;
  background: radial-gradient(circle, {hero1}, transparent 68%);
  pointer-events: none;
}}
.ces-eyebrow {{
  font-size: 0.78rem; letter-spacing: 0.16em; text-transform: uppercase;
  color: var(--ces-accent); font-weight: 700; margin-bottom: 8px;
}}
.ces-title {{ font-size: 2.25rem; line-height: 1.15; font-weight: 800; margin: 0 0 8px 0; letter-spacing: -0.02em; color: inherit; }}
.ces-subtitle {{ opacity: 0.72; font-size: 1.02rem; line-height: 1.6; max-width: 980px; margin: 0; color: inherit; }}
.ces-badge {{
  display: inline-block; padding: 4px 10px; border-radius: 999px;
  border: 1px solid var(--ces-border); font-size: 0.76rem; margin: 6px 6px 0 0;
  opacity: 0.82; background: rgba(127,127,127,0.06); color: inherit;
}}
.ces-badge.accent {{ color: var(--ces-accent); border-color: var(--ces-accent); opacity: 1; }}
.ces-card {{
  border: 1px solid var(--ces-border); background: var(--ces-panel);
  border-radius: 16px; padding: 16px 18px; min-height: 112px;
  box-shadow: 0 8px 24px rgba(15,35,60,0.035);
  color: inherit;
}}
.ces-card .k {{ opacity: 0.62; font-size: 0.76rem; letter-spacing: 0.08em; text-transform: uppercase; }}
.ces-card .v {{ font-size: 1.5rem; font-weight: 750; margin-top: 5px; line-height: 1.2; }}
.ces-card .d {{ opacity: 0.64; font-size: 0.82rem; margin-top: 4px; }}
.ces-section {{ margin: 24px 0 8px 0; font-size: 1.16rem; font-weight: 750; color: inherit; }}
.ces-muted {{ opacity: 0.66; color: inherit; }}
.ces-callout {{
  border-left: 3px solid var(--ces-accent); background: rgba(37,99,235,0.055);
  border-radius: 0 12px 12px 0; padding: 12px 15px; margin: 10px 0;
  color: inherit; font-size: 0.9rem;
}}
.ces-warning {{ border-left-color: #F6BD16; background: rgba(246,189,22,0.10); }}
.ces-danger {{ border-left-color: #F6903D; background: rgba(246,144,61,0.10); }}
.ces-question {{
  border: 1px dashed var(--ces-border); border-radius: 14px; padding: 13px 15px;
  margin-bottom: 9px; background: rgba(127,127,127,0.035); color: inherit;
}}
.ces-question b {{ color: var(--ces-accent); }}
[data-testid="stMetric"] {{
  background: var(--ces-panel); border: 1px solid var(--ces-border);
  padding: 12px 14px; border-radius: 14px;
}}
.stButton > button, .stDownloadButton > button {{
  border-radius: 10px; border: 1px solid var(--ces-border); font-weight: 650;
}}
.stButton > button[kind="primary"] {{ background: var(--ces-accent); color: #fff; border: none; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--ces-border); border-radius: 12px; }}
code {{ color: var(--ces-accent); }}
.js-plotly-plot .plotly text, .js-plotly-plot .plotly .annotation-text {{
  fill: currentColor !important;
}}
.js-plotly-plot .main-svg {{ background: transparent !important; }}
</style>
""", unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str, badges: list[str] | None = None) -> None:
    badge_html = "".join(f'<span class="ces-badge accent">{b}</span>' for b in (badges or []))
    st.markdown(f"""
<div class="ces-hero">
  <div class="ces-eyebrow">{eyebrow}</div>
  <div class="ces-title">{title}</div>
  <p class="ces-subtitle">{subtitle}</p>
  <div>{badge_html}</div>
</div>
""", unsafe_allow_html=True)


def section_title(title: str, subtitle: str | None = None) -> None:
    st.markdown(f'<div class="ces-section">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="ces-muted">{subtitle}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, detail: str = "") -> None:
    st.markdown(
        f'<div class="ces-card"><div class="k">{label}</div>'
        f'<div class="v">{value}</div><div class="d">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def callout(text: str, kind: str = "info") -> None:
    cls = {"info": "", "warning": "ces-warning", "danger": "ces-danger"}.get(kind, "")
    st.markdown(f'<div class="ces-callout {cls}">{text}</div>', unsafe_allow_html=True)


def data_provenance(alignment: CodonAlignment | None) -> str:
    if alignment is None:
        return "未载入数据"
    return alignment.provenance


def current_model(
    *,
    family: str = "CES-MNV",
    key: str | None = None,
    normalization: str | None = None,
    frequency_mode: str | None = None,
    use_global_levels: bool = True,
) -> CodonModel:
    alignment = st.session_state.alignment
    if alignment is None:
        raise ValueError("请先载入密码子比对数据。")
    normalization = normalization or st.session_state.normalization
    frequency_mode = frequency_mode or st.session_state.frequency_mode
    r2 = st.session_state.r2 if st.session_state.enable_q2 else 0.0
    r3 = st.session_state.r3 if st.session_state.enable_q3 else 0.0
    if not use_global_levels:
        r2, r3 = 0.0, 0.0
    return make_model(
        key or family,
        alignment,
        table_id=st.session_state.table_id,
        kappa=float(st.session_state.kappa),
        omega=float(st.session_state.omega),
        r2=float(r2),
        r3=float(r3),
        frequency_mode=frequency_mode,
        normalization=normalization,
        pseudocount=float(st.session_state.pseudocount),
    )


def model_status_label(model: CodonModel) -> str:
    levels = []
    if hasattr(model, "enabled_levels"):
        levels = [f"Q{x}" for x in model.enabled_levels]
    return f"{model.name} · {'+'.join(levels) if levels else 'Q1'}"


def frequency_quality(alignment: CodonAlignment) -> dict[str, Any]:
    from core.frequencies import frequency_diagnostics
    from core.model_factory import build_frequency_result

    freq = build_frequency_result(
        alignment, mode=st.session_state.frequency_mode,
        table_id=alignment.space.code.table_id,
        pseudocount=float(st.session_state.pseudocount),
    )
    return {
        "frequency_mode": st.session_state.frequency_mode,
        "pseudocount": st.session_state.pseudocount,
        **frequency_diagnostics(freq.codon_frequencies),
    }


def all_codons(alignment: CodonAlignment | None = None) -> list[str]:
    if alignment is None:
        alignment = st.session_state.alignment
    return list(alignment.space.codons) if alignment is not None else []


def model_levels(model: CodonModel) -> list[str]:
    if hasattr(model, "enabled_levels"):
        return [f"Q{x}" for x in model.enabled_levels]
    return ["Q1"]


def tree_is_compatible(tree: TreeNode | None, alignment: CodonAlignment | None) -> bool:
    if tree is None or alignment is None:
        return False
    return set(tree.leaf_names()) == set(alignment.names)


def safe_float(value: Any, digits: int = 3) -> str:
    try:
        value = float(value)
        if not np.isfinite(value):
            return "NA"
        return f"{value:.{digits}g}"
    except (TypeError, ValueError):
        return "NA"


def dataframe_download(df: pd.DataFrame, label: str, filename: str, key: str) -> None:
    if df is None or df.empty:
        return
    st.download_button(
        label,
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def sidebar_brand() -> None:
    st.sidebar.markdown("""
<div style="display:flex;align-items:center;gap:12px;margin:8px 0 18px 0;">
  <div style="width:44px;height:44px;border-radius:13px;display:flex;align-items:center;justify-content:center;
       background:linear-gradient(135deg,#2563EB,#61DDAA);font-size:24px;color:white;">🧬</div>
  <div>
    <div style="font-size:1.18rem;font-weight:800;letter-spacing:-0.02em;">CES Pro</div>
    <div style="font-size:0.72rem;color:#8FA3BF;letter-spacing:0.08em;">CODON EVOLUTION LAB</div>
  </div>
</div>
""", unsafe_allow_html=True)


def model_parameter_sidebar() -> None:
    st.sidebar.markdown("### 模型设置")
    st.sidebar.selectbox(
        "NCBI 遗传密码表", options=[1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 23],
        format_func=lambda x: {1: "1 · Standard", 2: "2 · Vertebrate Mitochondrial", 3: "3 · Yeast Mitochondrial",
                               4: "4 · Mold/Protozoan Mitochondrial", 5: "5 · Invertebrate Mitochondrial",
                               6: "6 · Ciliate Nuclear", 9: "9 · Echinoderm Mitochondrial",
                               10: "10 · Euplotid Nuclear", 11: "11 · Bacterial/Plant Plastid",
                               12: "12 · Alternative Yeast Nuclear", 23: "23 · Thraustochytrium Mitochondrial"}.get(x, str(x)),
        key="table_id",
    )
    st.sidebar.selectbox(
        "速率标准化",
        options=["events", "nucleotides"],
        format_func=lambda x: "期望替换事件 / 时间" if x == "events" else "期望核苷酸替换 / 时间",
        key="normalization",
    )
    st.sidebar.selectbox(
        "密码子平衡频率",
        options=["empirical", "f1x4", "f3x4", "uniform"],
        format_func=lambda x: {
            "empirical": "经验密码子频率", "f1x4": "F1x4 位置共享",
            "f3x4": "F3x4 位置特异", "uniform": "均匀频率（演示）",
        }[x],
        key="frequency_mode",
    )
    st.sidebar.number_input("频率伪计数", min_value=0.0, max_value=10.0, step=0.1, key="pseudocount")
    st.sidebar.slider("κ · 转换/颠换", min_value=0.05, max_value=20.0, step=0.05, key="kappa")
    st.sidebar.slider("ω · 非同义/同义", min_value=0.01, max_value=5.0, step=0.01, key="omega")
    st.sidebar.checkbox("启用 Q2 双碱基直接替换", key="enable_q2")
    st.sidebar.slider("r2 / r1（双碱基相对速率）", min_value=0.0, max_value=5.0, step=0.01, key="r2",
                      disabled=not st.session_state.enable_q2)
    st.sidebar.checkbox("启用 Q3 三碱基直接替换", key="enable_q3")
    st.sidebar.slider("r3 / r1（三碱基相对速率）", min_value=0.0, max_value=1.0, step=0.005, key="r3",
                      disabled=not st.session_state.enable_q3)
    st.sidebar.caption("总体速率尺度被标准化，因此只有 r2/r1、r3/r1 比例具有可解释性；绝对尺度与枝长不可同时识别。")
