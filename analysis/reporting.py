"""Traceable research-report export (Markdown, JSON, CSV bundle, PDF)."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ReportBundle:
    title: str
    generated_at: str
    sections: list[dict[str, str]] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", "", f"生成时间：{self.generated_at}", ""]
        for section in self.sections:
            lines.append(f"## {section['title']}")
            lines.append("")
            lines.append(section["content"].strip())
            lines.append("")
        for name, table in self.tables.items():
            if table is None or table.empty:
                continue
            lines.append(f"## 表：{name}")
            lines.append("")
            try:
                lines.append(table.to_markdown(index=False))
            except Exception:
                lines.append("```\n" + table.to_string(index=False) + "\n```")
            lines.append("")
        if self.figures:
            lines.append("## 图表")
            lines.append("")
            for path in self.figures:
                lines.append(f"![figure]({Path(path).name})")
                lines.append("")
        return "\n".join(lines)

    def to_json(self) -> str:
        payload = {
            "title": self.title,
            "generated_at": self.generated_at,
            "sections": self.sections,
            "tables": {k: _jsonable(v.to_dict(orient="records")) for k, v in self.tables.items()},
            "figures": [str(p) for p in self.figures],
            "raw": _jsonable(self.raw),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def to_csv_bytes(self) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, table in self.tables.items():
                if table is None or table.empty:
                    continue
                safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name)
                zf.writestr(f"{safe}.csv", table.to_csv(index=False))
            zf.writestr("README.txt", (
                "CES Pro CSV export bundle.\n"
                "Each table is a separate CSV. See report.json for model settings and caveats.\n"
                "Synthetic demo data must not be interpreted as real species evidence.\n"
            ))
        return buffer.getvalue()

    def to_pdf(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
            from reportlab.lib.units import mm
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.cidfonts import UnicodeCIDFont
            from reportlab.platypus import (
                Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError("PDF 导出需要 reportlab。") from exc

        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        styles = getSampleStyleSheet()
        body = ParagraphStyle(
            "CESBody", parent=styles["BodyText"], fontName="STSong-Light",
            fontSize=9.5, leading=15, spaceAfter=5,
        )
        heading = ParagraphStyle(
            "CESHeading", parent=styles["Heading2"], fontName="STSong-Light",
            fontSize=13, leading=18, spaceBefore=8, spaceAfter=6,
        )
        title_style = ParagraphStyle(
            "CESTitle", parent=styles["Title"], fontName="STSong-Light",
            fontSize=20, leading=26, spaceAfter=10,
        )
        doc = SimpleDocTemplate(
            str(path), pagesize=A4,
            leftMargin=18 * mm, rightMargin=18 * mm,
            topMargin=16 * mm, bottomMargin=16 * mm,
            title=self.title,
        )
        story: list[Any] = [
            Paragraph(self.title, title_style),
            Paragraph(f"生成时间：{self.generated_at}", body),
            Spacer(1, 6),
        ]
        for section in self.sections:
            story.append(Paragraph(section["title"], heading))
            for paragraph in section["content"].split("\n\n"):
                text = paragraph.strip()
                if not text:
                    continue
                escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                story.append(Paragraph(escaped.replace("\n", "<br/>"), body))
        for figure in self.figures:
            fig_path = Path(figure)
            if fig_path.exists():
                story.append(Spacer(1, 6))
                story.append(Image(str(fig_path), width=165 * mm, height=85 * mm, kind="proportional"))
        for name, table in self.tables.items():
            if table is None or table.empty:
                continue
            story.append(PageBreak())
            story.append(Paragraph(f"表：{name}", heading))
            display = table.copy()
            display = display.iloc[:30, :9]
            data = [list(display.columns)] + display.astype(str).values.tolist()
            col_width = (A4[0] - 36 * mm) / max(1, len(display.columns))
            pdf_table = Table(data, colWidths=[col_width] * len(display.columns), repeatRows=1)
            pdf_table.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B8C4D8")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story.append(pdf_table)
            if len(table) > 30:
                story.append(Paragraph(f"表中仅显示前 30 行，共 {len(table)} 行；完整数据见 CSV/JSON 导出。", body))
        doc.build(story)
        return path


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    return value


def now_utc() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def make_comparison_figure(bundle_tables: dict[str, pd.DataFrame], outdir: str | Path) -> str | None:
    """Create a simple AIC/BIC figure with matplotlib for PDF embedding."""
    table = bundle_tables.get("模型比较")
    if table is None:
        table = bundle_tables.get("Model comparison")
    if table is None or table.empty or not {"Model", "AIC", "BIC"}.issubset(table.columns):
        return None
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "model_comparison.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        subset = table.head(12)
        x = np.arange(len(subset))
        width = 0.38
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
        ax.bar(x - width / 2, subset["AIC"].astype(float), width, label="AIC", color="#5B8FF9")
        ax.bar(x + width / 2, subset["BIC"].astype(float), width, label="BIC", color="#F6BD16")
        ax.set_xticks(x)
        ax.set_xticklabels(subset["Model"].astype(str))
        ax.set_ylabel("Information criterion")
        ax.set_title("Model comparison (lower is better)")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return str(path)
    except Exception:
        return None
