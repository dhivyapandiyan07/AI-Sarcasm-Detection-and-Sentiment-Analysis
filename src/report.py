
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

def create_report(
    text,
    prediction,
    confidence
):

    pdf = SimpleDocTemplate(
        "reports/predictions.pdf"
    )

    content = []

    content.append(
        Paragraph(
            "AI-Powered Sarcasm Detection Report"
        )
    )

    content.append(
        Spacer(1,12)
    )

    content.append(
        Paragraph(
            f"Input Text: {text}"
        )
    )

    content.append(
        Paragraph(
            f"Prediction: {prediction}"
        )
    )

    content.append(
        Paragraph(
            f"Confidence: {confidence}%"
        )
    )

    pdf.build(content)

