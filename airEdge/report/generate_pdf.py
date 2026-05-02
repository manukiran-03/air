"""Generate a simple PDF from a Markdown file for the AirEdge report.

This is a lightweight converter that maps headings and list items to
ReportLab Paragraphs. It is not a full Markdown renderer but is sufficient
for the demo report produced by `make_report()`.
"""
import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet


def generate_pdf(md_path: str | None = None, out_path: str | None = None) -> str:
    root = os.path.dirname(os.path.dirname(__file__))
    if md_path is None:
        md_path = os.path.join(root, "report", "AirEdge_report.md")
    if out_path is None:
        out_path = os.path.join(root, "report", "AirEdge_report.pdf")

    if not os.path.exists(md_path):
        raise FileNotFoundError(f"Markdown file not found: {md_path}")

    with open(md_path, "r", encoding="utf-8") as f:
        raw_lines = [l.rstrip() for l in f.readlines()]

    # normalize problematic unicode for ReportLab's default fonts
    lines = []
    for l in raw_lines:
        nl = l.replace("≈", "~").replace("—", "-").replace("–", "-")
        # remove any non-printable characters
        nl = "".join(ch for ch in nl if ord(ch) >= 9)
        lines.append(nl)

    doc = SimpleDocTemplate(out_path, pagesize=letter)
    styles = getSampleStyleSheet()
    elems = []

    for line in lines:
        if not line.strip():
            elems.append(Spacer(1, 6))
            continue

        if line.startswith("# "):
            elems.append(Paragraph(line[2:].strip(), styles["Heading1"]))
            elems.append(Spacer(1, 6))
            continue

        if line.startswith("## "):
            elems.append(Paragraph(line[3:].strip(), styles["Heading2"]))
            elems.append(Spacer(1, 4))
            continue

        if line.lstrip().startswith("- "):
            text = line.lstrip()[2:].strip()
            elems.append(Paragraph("• " + text, styles["Normal"]))
            continue

        elems.append(Paragraph(line.strip(), styles["Normal"]))

    doc.build(elems)
    return out_path


if __name__ == "__main__":
    p = generate_pdf()
    print("Wrote PDF:", p)
