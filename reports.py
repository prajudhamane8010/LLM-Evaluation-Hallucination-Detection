from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

def make_pdf_report(result):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [Paragraph("LLM Evaluation Report", styles["Title"]), Spacer(1, 14)]
    fields = [
        ("Question", result["question"]),
        ("AI Answer", result["answer"]),
        ("Relevance", f'{result["relevance"]}/100'),
        ("Faithfulness", "N/A" if result["faithfulness"] is None else f'{result["faithfulness"]}/100'),
        ("Grounded", str(result["grounded"])),
        ("Hallucination risk", result["risk"]),
        ("Explanation", result["explanation"]),
        ("Potentially unsupported terms", ", ".join(result["unsupported"]) or "None identified")
    ]
    for label, value in fields:
        safe = str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        story.append(Paragraph(f"<b>{label}:</b> {safe}", styles["BodyText"]))
        story.append(Spacer(1, 8))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Disclaimer: Scores are heuristic screening signals, not proof of factual correctness.", styles["Italic"]))
    doc.build(story)
    return buffer.getvalue()
