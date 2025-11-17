from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Table, TableStyle, Image
)
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import matplotlib.pyplot as plt
import pandas as pd
import os


# ---------------------------------------------------------
# BUILD PROFESSIONAL MULTI-PAGE PDF
# ---------------------------------------------------------

def build_pdf_report(summary, transactions, insights, out_path="enhanced_report.pdf"):
    """
    Creates a professional multi-page PDF report:
    - Cover Page
    - Summary Table
    - Category Chart
    - Top Merchants Chart
    - AI Insights Page
    """

    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    heading = styles["Heading1"]
    normal = styles["Normal"]

    # Custom paragraph style for insights
    bullet_style = ParagraphStyle(
        'Bullet',
        parent=normal,
        leftIndent=20,
        bulletIndent=10,
        bulletFontName='Helvetica'
    )

    story = []

    # -----------------------------------------------------
    # PAGE 1 – COVER
    # -----------------------------------------------------
    story.append(Paragraph("<b>AI Financial Guardian</b>", title_style))
    story.append(Spacer(1, 24))

    story.append(Paragraph(
        "Your Personalized AI-Powered Financial Report",
        styles["Heading2"]
    ))
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "Automatically generated using Machine Learning and Financial Intelligence.",
        styles["Normal"]
    ))
    story.append(PageBreak())

    # -----------------------------------------------------
    # PAGE 2 – SUMMARY TABLE
    # -----------------------------------------------------
    story.append(Paragraph("<b>📌 Monthly Summary</b>", heading))
    story.append(Spacer(1, 12))

    table_data = [[k, str(v)] for k, v in summary.items()]
    table_data.insert(0, ["Metric", "Value"])

    summary_table = Table(table_data, colWidths=[200, 250])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
        ('TEXTCOLOR', (0,0), (-1,0), colors.black),
        ('GRID', (0,0), (-1,-1), 0.25, colors.grey),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
    ]))

    story.append(summary_table)
    story.append(PageBreak())

    # -----------------------------------------------------
    # PAGE 3 – CATEGORY PIE CHART
    # -----------------------------------------------------
    story.append(Paragraph("<b>📊 Category Spending Breakdown</b>", heading))
    story.append(Spacer(1, 12))

    cat_path = "category_chart.png"
    spend_only = transactions[transactions["type"] == "debit"]
    cat_df = spend_only.groupby("category")["amount"].sum()


    plt.figure(figsize=(6, 6))
    cat_df.plot.pie(autopct='%1.1f%%')
    plt.ylabel("")
    plt.title("Spending by Category")
    plt.tight_layout()
    plt.savefig(cat_path)
    plt.close()

    story.append(Image(cat_path, width=400, height=400))
    story.append(PageBreak())

    # -----------------------------------------------------
    # PAGE 4 – TOP MERCHANTS BAR CHART
    # -----------------------------------------------------
    story.append(Paragraph("<b>🏦 Top 10 Merchants by Spend</b>", heading))
    story.append(Spacer(1, 12))

    mer_path = "merchant_chart.png"
    mer_df = transactions.groupby("merchant")["amount"].sum().sort_values(ascending=False).head(10)

    plt.figure(figsize=(7, 5))
    mer_df.plot.bar(color="skyblue")
    plt.ylabel("Amount (₹)")
    plt.title("Top Merchants")
    plt.tight_layout()
    plt.savefig(mer_path)
    plt.close()

    story.append(Image(mer_path, width=450, height=300))
    story.append(PageBreak())

    # -----------------------------------------------------
    # PAGE 5 – AI INSIGHTS
    # -----------------------------------------------------
    story.append(Paragraph("<b>🤖 AI Insights & Recommendations</b>", heading))
    story.append(Spacer(1, 12))

    if insights:
        for ins in insights:
            story.append(Paragraph("• " + ins, bullet_style))
            story.append(Spacer(1, 8))
    else:
        story.append(Paragraph("No insights available.", normal))

    # -----------------------------------------------------
    # BUILD PDF
    # -----------------------------------------------------

    doc = SimpleDocTemplate(out_path, pagesize=A4)
    doc.build(story)

    # Clean temp images
    if os.path.exists(cat_path): os.remove(cat_path)
    if os.path.exists(mer_path): os.remove(mer_path)

    return out_path
