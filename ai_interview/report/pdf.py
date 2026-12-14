"""report.pdf: the output as a document (scores, summary, each question, the plan, proctoring at a glance)."""

from __future__ import annotations

import io
from typing import Any
from xml.sax.saxutils import escape


def _mmss(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def build(output: dict[str, Any]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#475569"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)
    h3 = ParagraphStyle("h3", parent=styles["Heading3"], fontSize=10.5, spaceBefore=6, spaceAfter=2)
    cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11.5)
    grid = TableStyle([("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9), ("FONT", (0, 1), (-1, -1), "Helvetica", 9),
                       ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2ff")),
                       ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                       ("VALIGN", (0, 0), (-1, -1), "TOP")])

    def p(text: Any, style: ParagraphStyle = body) -> Paragraph:
        return Paragraph(escape(str(text or "")), style)

    def bullets(items: list[str]) -> list[Paragraph]:
        return [Paragraph("&bull; " + escape(str(i)), body) for i in items] or [p("-")]

    r = output.get("report") or {}
    cand = output.get("candidate") or {}
    out: list[Any] = [Paragraph("Interview report", styles["Title"])]
    facts = [["Candidate", " ".join(filter(None, [cand.get("name"), f"({cand['ref']})" if cand.get("ref") else ""]))
              or "-"],
             ["Role", f"{output.get('role')} ({output.get('level')})"],
             ["When", f"{output.get('started_at') or '-'} ({round((output.get('duration_s') or 0) / 60, 1)} min)"],
             ["Interview id", output.get("interview_id")],
             ["Overall", "-" if r.get("overall") is None else f"{r['overall']:.0f} / 100"],
             ["Readiness", f"{r.get('readiness', '-')} (confidence: {r.get('confidence', '-')})"]]
    t = Table([[k, p(v, cell)] for k, v in facts], colWidths=[32 * mm, 138 * mm])
    t.setStyle(TableStyle([("FONT", (0, 0), (0, -1), "Helvetica-Bold", 9), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#e2e8f0"))]))
    out.append(t)

    out += [Paragraph("Summary", h2), p(r.get("summary"))]
    if r.get("recommendation"):
        out += [Spacer(1, 2 * mm), p(r["recommendation"])]
    if r.get("dimensions"):
        out.append(Paragraph("Scores", h2))
        rows = [["Dimension", "Score"]] + [[k.replace("_", " ").capitalize(), f"{v:.0f}"]
                                           for k, v in r["dimensions"].items()]
        tbl = Table(rows, colWidths=[120 * mm, 50 * mm])
        tbl.setStyle(grid)
        out.append(tbl)
        for note in r.get("score_notes") or []:
            out.append(p(note, small))
    out += [Paragraph("Strengths", h2), *bullets(r.get("strengths") or []),
            Paragraph("To improve", h2), *bullets(r.get("improvements") or [])]
    if r.get("practice_topics"):
        out += [Paragraph("Practice topics", h2), p(", ".join(r["practice_topics"]))]
    if r.get("jd_coverage"):
        out.append(Paragraph("Job description coverage", h2))
        rows = [["Requirement", "Status", "Evidence"]] + [
            [p(c["requirement"], cell), c["status"].replace("_", " "), p(c.get("evidence"), cell)]
            for c in r["jd_coverage"]]
        tbl = Table(rows, colWidths=[55 * mm, 22 * mm, 93 * mm])
        tbl.setStyle(grid)
        out.append(tbl)

    out.append(Paragraph("Question by question", h2))
    for q in r.get("per_question") or []:
        score = "-" if q.get("score") is None else f"{q['score']:.0f}"
        block = [Paragraph(f"Question {q['n']} (at {_mmss(q.get('asked_at_s'))}) - score {score}", h3),
                 p(q["question"]), Paragraph("<b>Answer:</b> " + escape(q["answer"][:1500]), small)]
        if q.get("verdict"):
            block.append(Paragraph("<b>Verdict:</b> " + escape(q["verdict"]), body))
        if q.get("key_points_missed"):
            block.append(Paragraph("<b>Missed:</b> " + escape("; ".join(q["key_points_missed"])), body))
        if q.get("stronger_answer"):
            block.append(Paragraph("<b>A stronger answer:</b> " + escape(q["stronger_answer"]), body))
        out.append(KeepTogether(block))

    plan = r.get("improvement_plan") or {}
    if plan.get("focus_areas"):
        out.append(Paragraph("Improvement plan", h2))
        for f in plan["focus_areas"]:
            out += [Paragraph(f"{escape(f['weeks'])}: {escape(f['area'])} ({f['current']} &rarr; {f['target']})", h3),
                    p(f["why"]), *bullets(f["actions"]), Paragraph("<b>Practice:</b> " + escape(f["practice"]), body),
                    Paragraph("<b>Done when:</b> " + escape(f["success_measure"]), body)]
        out += [Spacer(1, 2 * mm), p(plan.get("next_mock"), body), p(plan.get("basis"), small)]

    proc = output.get("proctoring")
    if proc:
        out.append(Paragraph("Proctoring", h2))
        flags = proc.get("flags") or []
        out.append(p(f"{len(flags)} item(s) flagged for a person to review: " + ", ".join(f['rule'].replace('_', ' ')
                                                                                         for f in flags)
                     if flags else "Nothing was flagged for review."))
        out.append(p(proc.get("note"), small))

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                      bottomMargin=18 * mm, title="Interview report", author="KonnectNXT AI Interview").build(out)
    return buf.getvalue()
