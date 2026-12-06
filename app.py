"""CES Pro — Codon Evolution Simulator Pro.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from analysis.sequence_analysis import validate_codon_alignment  # noqa: E402
from core.genetic_code import get_genetic_code  # noqa: E402
from ui.common import (  # noqa: E402
    init_state,
    inject_css,
    model_parameter_sidebar,
    model_status_label,
    setup_page,
    sidebar_brand,
)
from ui import (  # noqa: E402
    comparison_page,
    dashboard,
    matrix_page,
    model_page,
    phylogeny_page,
    probability_page,
    report_page,
    simulation_page,
)


setup_page("密码子演化科研平台", "🧬")

try:
    _native_dark = st.context.theme.type == "dark"
except Exception:
    _native_dark = False
st.session_state.dark = bool(_native_dark)
inject_css(st.session_state.dark)


def _require_access_password() -> None:
    """Optional password gate for public deployments.

    Set ``CES_ACCESS_PASSWORD`` in the server environment to enable it.  With
    no environment variable the local/offline workflow is unchanged.
    """
    required = os.environ.get("CES_ACCESS_PASSWORD", "").strip()
    if not required:
        try:
            required = str(st.secrets.get("CES_ACCESS_PASSWORD", "") or "").strip()
        except Exception:
            required = ""
    if not required or st.session_state.get("_ces_authorized", False):
        return
    st.markdown("""
<div class="ces-hero" style="max-width:760px;margin:6vh auto 20px auto;">
  <div class="ces-eyebrow">CES PRO / PRIVATE ACCESS</div>
  <div class="ces-title" style="font-size:1.8rem;">受保护的科研平台</div>
  <p class="ces-subtitle">该实例部署在公网。请输入管理员提供的访问密码。</p>
</div>
""", unsafe_allow_html=True)
    with st.form("ces_access_form"):
        password = st.text_input("访问密码", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("进入 CES Pro", type="primary", width="stretch")
    if submitted:
        if hmac.compare_digest(password, required):
            st.session_state["_ces_authorized"] = True
            st.rerun()
        st.error("密码不正确。")
    st.caption("密码由服务器环境变量 CES_ACCESS_PASSWORD 设置；不会写入代码或日志。")
    st.stop()


_require_access_password()
init_state()

PAGES = [
    ("科研工作台", "01", dashboard.render),
    ("密码子矩阵实验室", "02", matrix_page.render),
    ("多模型实验室", "03", model_page.render),
    ("进化模拟实验室", "04", simulation_page.render),
    ("概率演化分析", "05", probability_page.render),
    ("多物种进化分析", "06", phylogeny_page.render),
    ("模型比较", "07", comparison_page.render),
    ("科研报告中心", "08", report_page.render),
]
PAGE_LABELS = {name: f"{idx}  {name}" for name, idx, _ in PAGES}

sidebar_brand()
try:
    native_dark = st.context.theme.type == "dark"
except Exception:
    native_dark = False
st.session_state.dark = bool(native_dark)
page_name = st.sidebar.radio(
    "研究页面",
    [name for name, _, _ in PAGES],
    format_func=lambda name: PAGE_LABELS[name],
    key="nav_page",
)
st.sidebar.caption("界面与图表自动跟随 Streamlit 原生明暗主题（右上角 ⋮ → Settings → Theme）。")
inject_css(st.session_state.dark)

st.sidebar.divider()
model_parameter_sidebar()

# Keep the alignment and genetic-code table consistent.  Re-validating from
# the raw records is necessary because stop-codon definitions can change.
alignment = st.session_state.alignment
if alignment is not None and alignment.space.code.table_id != int(st.session_state.table_id):
    try:
        new_code = get_genetic_code(int(st.session_state.table_id))
        rebuilt = validate_codon_alignment(
            st.session_state.alignment_records or list(alignment.records),
            code=new_code,
            source=st.session_state.source_label,
        )
        if not rebuilt.report.ok:
            raise ValueError("；".join(rebuilt.report.errors))
        st.session_state.alignment = rebuilt
        st.session_state.comparison = None
        st.session_state.ancestral = None
        st.session_state.single_estimates = {}
        st.rerun()
    except Exception as exc:
        st.sidebar.error(f"无法切换到该遗传密码表：{exc}")
        st.session_state.table_id = int(alignment.space.code.table_id)
        st.rerun()

alignment = st.session_state.alignment
st.sidebar.divider()
try:
    from ui.common import current_model
    _model = current_model()
    st.sidebar.markdown(
        f"<div style='font-size:0.78rem;color:#8FA3BF;letter-spacing:.08em'>CURRENT MODEL</div>"
        f"<div style='font-size:1.05rem;font-weight:700;margin:3px 0 2px 0'>{_model.name}</div>"
        f"<div style='font-size:0.78rem;color:#8FA3BF'>{model_status_label(_model)} · {_model.n_states} states</div>",
        unsafe_allow_html=True,
    )
except Exception:
    st.sidebar.caption("模型尚未就绪。")
if alignment is not None:
    st.sidebar.caption(f"数据：{alignment.n_taxa} taxa × {alignment.n_sites} codons")

st.session_state.current_task = page_name
render = dict((name, fn) for name, _, fn in PAGES)[page_name]
try:
    render()
except Exception as exc:
    st.error(f"页面渲染失败：{exc}")
    with st.expander("技术细节（用于调试）", expanded=False):
        st.exception(exc)

st.markdown("---")
st.caption("CES Pro · Codon Evolution Simulator Pro")
