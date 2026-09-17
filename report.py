"""Generate a shareable PDF screening report."""
from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
)

from analyzer import AnalysisResult


def build_pdf(res: AnalysisResult, candidate_name: str = "Candidate",
              role: str = "Role") -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=LETTER,
                            leftMargin=0.7*inch, rightMargin=0.7*inch,
                            topMargin=0.7*inch, bottomMargin=0.7*inch)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("H", parent=styles["Heading1"],
                              textColor=colors.HexColor("#0f172a"), fontSize=20))
    styles.add(ParagraphStyle("Sub", parent=styles["Normal"],
                              textColor=colors.HexColor("#64748b"), fontSize=10))

    story = []
    story.append(Paragraph("TalentMatch Screening Report", styles["H"]))
    story.append(Paragraph(
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        styles["Sub"]))
    story.append(Spacer(1, 14))

    story.append(Paragraph(f"<b>Candidate:</b> {candidate_name}", styles["Normal"]))
    story.append(Paragraph(f"<b>Role:</b> {role}", styles["Normal"]))
    story.append(Spacer(1, 12))

    # Score card
    verdict = _verdict(res.match_percent)
    data = [
        ["Overall Match", f"{res.match_percent}%"],
        ["Skill Coverage", f"{res.skill_coverage}%"],
        ["Lexical Similarity", f"{res.cosine_score}%"],
        ["Semantic Similarity",
         f"{res.semantic_score}%" if res.semantic_used else "—"],
        ["Years of Experience", f"{res.years_experience}"],
        ["Education", res.education_level],
        ["Verdict", verdict],
    ]
    t = Table(data, colWidths=[2.2*inch, 3.5*inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#0f172a")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
    ]))
    story.append(t)
    story.append(Spacer(1, 16))

    # Contact
    if res.contact_info:
        story.append(Paragraph("<b>Contact</b>", styles["Heading3"]))
        for k, v in res.contact_info.items():
            story.append(Paragraph(f"{k.title()}: {v}", styles["Normal"]))
        story.append(Spacer(1, 10))

    # Matched
    story.append(Paragraph("<b>Matched Skills</b>", styles["Heading3"]))
    story.append(Paragraph(
        ", ".join(res.matched_skills) or "None", styles["Normal"]))
    story.append(Spacer(1, 10))

    # Missing
    story.append(Paragraph("<b>Missing Skills</b>", styles["Heading3"]))
    story.append(Paragraph(
        ", ".join(res.missing_skills) or "None", styles["Normal"]))
    story.append(Spacer(1, 10))

    # Paraphrase evidence
    if res.paraphrase_hits:
        story.append(Paragraph(
            "<b>Implicit Evidence</b> (skills likely present but not named)",
            styles["Heading3"]))
        for skill, sentence, score in res.paraphrase_hits:
            story.append(Paragraph(
                f"<b>{skill}</b> ({score:.2f}) — <i>{sentence}</i>",
                styles["Normal"]))
        story.append(Spacer(1, 10))

    doc.build(story)
    buf.seek(0)
    return buf.read()


def _verdict(pct: float) -> str:
    if pct >= 80: return "Strong fit — advance to interview."
    if pct >= 65: return "Good fit — worth a closer read."
    if pct >= 45: return "Partial fit — coachable gaps."
    return "Weak fit — missing core requirements."