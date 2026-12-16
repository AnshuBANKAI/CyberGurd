"""PDF incident report. All user-supplied strings are XML-escaped (v1 passed raw text
into ReportLab's markup parser, which could crash or inject markup)."""
from __future__ import annotations

import io
from datetime import UTC, datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

MAX_FIELD = 4000


def _p(text, style) -> Paragraph:
    return Paragraph(escape(str(text or "N/A"))[:MAX_FIELD].replace("\n", "<br/>"), style)


def build_pdf(data: dict, analysis: dict | None = None, image_bytes: bytes | None = None) -> io.BytesIO:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="Cyberbullying Incident Report")
    s = getSampleStyleSheet()
    story = [Paragraph("Cyberbullying Incident Report", s["Title"]),
             _p(f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC", s["Italic"]),
             Spacer(1, 14), Paragraph("Incident details", s["Heading2"])]

    table = Table([["Date of incident", escape(str(data.get("date") or "N/A"))],
                   ["Platform", escape(str(data.get("platform") or "N/A").capitalize())]],
                  colWidths=[120, 330])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                               ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke)]))
    story += [table, Spacer(1, 12), Paragraph("Description", s["Heading2"]),
              _p(data.get("description"), s["Normal"]), Spacer(1, 12),
              Paragraph("Reported content", s["Heading2"]),
              _p(data.get("offensive_text"), s["Normal"]), Spacer(1, 12)]

    if analysis:
        story.append(Paragraph("Automated analysis", s["Heading2"]))
        rows = [["Verdict", analysis.get("verdict", "N/A")],
                ["Risk level", str(analysis.get("risk_level", "N/A")).replace("_", " ")],
                ["Score / threshold", f"{analysis.get('score', 'N/A')} / {analysis.get('threshold', 'N/A')}"],
                ["Category", analysis.get("category") or "N/A"],
                ["Model", (analysis.get("model") or {}).get("version", "N/A")]]
        t = Table([[k, escape(str(v))] for k, v in rows], colWidths=[120, 330])
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                               ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke)]))
        story += [t, Spacer(1, 6),
                  _p("Automated assessments can be wrong. This report is supporting "
                     "information, not proof; a human should review it.", s["Italic"])]

    if image_bytes:
        try:
            img = RLImage(io.BytesIO(image_bytes))
            img._restrictSize(440, 320)
            story += [Spacer(1, 12), Paragraph("Attached screenshot", s["Heading2"]), img]
        except Exception:  # noqa: BLE001
            story.append(_p("(Attached image could not be rendered)", s["Italic"]))

    doc.build(story)
    buf.seek(0)
    return buf
