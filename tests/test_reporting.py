from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd

from analysis.reporting import ReportBundle, make_comparison_figure, now_utc


def _bundle() -> ReportBundle:
    return ReportBundle(
        title="CES Pro 测试报告",
        generated_at=now_utc(),
        sections=[
            {"title": "研究背景", "content": "这是合成数据的方法测试，不是真实物种证据。"},
            {"title": "模型", "content": "Q = Q1 + Q2 + Q3"},
        ],
        tables={
            "模型比较": pd.DataFrame([
                {"Model": "A", "AIC": 100.0, "BIC": 120.0},
                {"Model": "B", "AIC": 95.0, "BIC": 118.0},
            ]),
        },
        raw={"synthetic": True, "n": 10},
    )


def test_report_markdown_and_json():
    bundle = _bundle()
    md = bundle.to_markdown()
    assert "CES Pro 测试报告" in md
    assert "模型比较" in md
    payload = json.loads(bundle.to_json())
    assert payload["title"] == "CES Pro 测试报告"
    assert payload["raw"]["synthetic"] is True


def test_report_csv_zip():
    bundle = _bundle()
    data = bundle.to_csv_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        assert "模型比较.csv" in names
        assert "README.txt" in names


def test_report_pdf(tmp_path):
    bundle = _bundle()
    path = bundle.to_pdf(tmp_path / "report.pdf")
    data = Path(path).read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) > 1000


def test_report_comparison_figure(tmp_path):
    bundle = _bundle()
    figure = make_comparison_figure(bundle.tables, tmp_path)
    assert figure is not None
    assert Path(figure).exists()
    assert Path(figure).stat().st_size > 0
