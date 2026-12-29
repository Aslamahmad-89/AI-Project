
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable
)


def generate_pdf_report(df, insights, ai_report):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=20,
        spaceAfter=15
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#1F4E79"),
        spaceBefore=14,
        spaceAfter=8
    )

    body_style = styles["BodyText"]

    elements = []

    # Title
    elements.append(
        Paragraph("AI Business Intelligence Report", title_style)
    )

    elements.append(
        Paragraph(
            "Automated Data Analysis and AI-Powered Insights",
            styles["Italic"]
        )
    )

    elements.append(Spacer(1, 20))

    # Dataset overview
    elements.append(
        Paragraph("1. Dataset Overview", heading_style)
    )

    overview_data = [
        ["Metric", "Value"],
        ["Total Records", f"{len(df):,}"],
        ["Total Columns", f"{len(df.columns):,}"],
        ["Missing Values", f"{int(df.isnull().sum().sum()):,}"],
        ["Duplicate Rows", f"{int(df.duplicated().sum()):,}"]
    ]

    overview_table = Table(
        overview_data,
        colWidths=[3 * inch, 2 * inch]
    )

    overview_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    elements.append(overview_table)
    elements.append(Spacer(1, 15))

    # Automated insights
    elements.append(
        Paragraph("2. Automated Business Insights", heading_style)
    )

    for index, insight in enumerate(insights, start=1):
        safe_insight = escape(str(insight))
        elements.append(
            Paragraph(f"{index}. {safe_insight}", body_style)
        )
        elements.append(Spacer(1, 7))

    # AI explanation
    elements.append(
        Paragraph("3. AI-Generated Business Report", heading_style)
    )

    for line in str(ai_report).splitlines():

        line = line.strip()

        if not line:
            elements.append(Spacer(1, 6))
            continue

        if line.startswith("### "):
            elements.append(
                Paragraph(escape(line[4:]), heading_style)
            )

        elif line.startswith("## "):
            elements.append(
                Paragraph(escape(line[3:]), heading_style)
            )

        elif line.startswith("# "):
            elements.append(
                Paragraph(escape(line[2:]), heading_style)
            )

        elif line.startswith("- ") or line.startswith("* "):
            elements.append(
                Paragraph(
                    "&#8226; " + escape(line[2:]),
                    body_style
                )
            )

        else:
            elements.append(
                Paragraph(escape(line), body_style)
            )

        elements.append(Spacer(1, 5))

    document.build(elements)

    buffer.seek(0)

    return buffer.getvalue()
