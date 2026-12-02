import re
from pathlib import Path

import nbformat
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer

ROOT = Path(__file__).parent
NOTEBOOK_PATH = ROOT / '作业1_出租车预测.ipynb'
PDF_PATH = ROOT / '作业1_出租车预测.pdf'
FONT_PATH = Path('C:/Windows/Fonts/simhei.ttf')

pdfmetrics.registerFont(TTFont('SimHei', str(FONT_PATH)))
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='ChineseTitle', parent=styles['Title'], fontName='SimHei', fontSize=18, leading=24, alignment=TA_CENTER, spaceAfter=12))
styles.add(ParagraphStyle(name='ChineseHeading', parent=styles['Heading2'], fontName='SimHei', fontSize=13, leading=18, spaceBefore=10, spaceAfter=6))
styles.add(ParagraphStyle(name='ChineseBody', parent=styles['BodyText'], fontName='SimHei', fontSize=10, leading=16, spaceAfter=6))
styles.add(ParagraphStyle(name='ChineseCode', parent=styles['Code'], fontName='SimHei', fontSize=7.2, leading=9, leftIndent=5, rightIndent=5, backColor=colors.whitesmoke, borderColor=colors.lightgrey, borderWidth=0.5, borderPadding=5))


def as_paragraph(text):
    escaped = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    escaped = escaped.replace('\n', '<br/>')
    return Paragraph(escaped, styles['ChineseBody'])


def add_markdown_cell(story, source):
    lines = source.splitlines()
    for line in lines:
        text = line.strip()
        if not text:
            continue
        image_match = re.search(r'!\[(.*?)\]\((.*?)\)', text)
        if image_match:
            image_path = (ROOT / image_match.group(2)).resolve()
            if image_path.exists():
                story.append(Image(str(image_path), width=175 * mm, height=73 * mm))
            continue
        if text.startswith('# '):
            story.append(Paragraph(text[2:], styles['ChineseTitle']))
        elif text.startswith('## '):
            story.append(Paragraph(text[3:], styles['ChineseHeading']))
        elif text.startswith('### '):
            story.append(Paragraph(text[4:], styles['ChineseHeading']))
        elif text.startswith('- '):
            story.append(as_paragraph('• ' + text[2:]))
        else:
            story.append(as_paragraph(text))
    story.append(Spacer(1, 3 * mm))


notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
story = []
for cell in notebook.cells:
    source = cell.source.strip()
    if not source:
        continue
    if cell.cell_type == 'markdown':
        add_markdown_cell(story, source)
    else:
        story.append(Paragraph('代码', styles['ChineseHeading']))
        story.append(Preformatted(source, styles['ChineseCode']))
        story.append(Spacer(1, 3 * mm))

for plot_name in ['taxi_analysis_summary.png', 'feature_analysis.png']:
    plot_path = ROOT / plot_name
    if plot_path.exists():
        story.append(PageBreak())
        story.append(Paragraph('可视化图表', styles['ChineseHeading']))
        story.append(Image(str(plot_path), width=175 * mm, height=73 * mm))
        break

doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, rightMargin=15 * mm, leftMargin=15 * mm, topMargin=15 * mm, bottomMargin=15 * mm)
doc.build(story)
print(f'PDF saved: {PDF_PATH}')
