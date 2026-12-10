"""Build the December 11 data report, or verify its saved Word artifact.

This builder uses the prior public report's formatting helpers. It does not
require or republish the user's private cumulative meeting document.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from build_meeting_reports import configure, fonts

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/2026-12-11_weekly_dsge/meeting_report_20261211.md'
OUTPUT = SOURCE.with_suffix('.docx')
MANIFEST = SOURCE.parent / 'document_manifest.json'
LINK = re.compile(r'\[([^\]]+)\]\((https?://[^\s)]+)\)')
EVIDENCE = [
    'docs/17_core_data_recovery_20261210.md',
    'docs/20_public_data_download_audit_20261210.md',
    'docs/23_data_integration_progress_20261210.md',
    'references/core_panel_verification_20261210.json',
    'references/fred_verification_20261210.json',
    'data/public_downloads/quality.json',
    'docs/validation/monthly_observations_20261210.json',
    'scripts/build_meeting_reports.py',
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_text(paragraph, text, size=11, bold=False):
    pos = 0
    for match in LINK.finditer(text):
        run = paragraph.add_run(text[pos:match.start()])
        fonts(run._r.get_or_add_rPr(), size, bold)
        link = OxmlElement('w:hyperlink')
        link.set(qn('r:id'), paragraph.part.relate_to(match[2], RT.HYPERLINK, is_external=True))
        run_xml, prop = OxmlElement('w:r'), OxmlElement('w:rPr')
        fonts(prop, size, bold)
        for tag, value in [('color', '1F4E79'), ('u', 'single')]:
            node = OxmlElement('w:' + tag)
            node.set(qn('w:val'), value)
            prop.append(node)
        run_xml.append(prop)
        node = OxmlElement('w:t')
        node.text = match[1]
        run_xml.append(node)
        link.append(run_xml)
        paragraph._p.append(link)
        pos = match.end()
    run = paragraph.add_run(text[pos:])
    fonts(run._r.get_or_add_rPr(), size, bold)


def add_table(doc, lines, index):
    rows = [[part.strip() for part in line.strip('|').split('|')] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r':?-+:?', c) for c in row)]
    table = doc.add_table(rows=len(rows), cols=3)
    table.style = 'Table Grid'
    table.autofit = False
    widths = [4.1, 6.4, 6.5] if index == 0 else [3.4, 7.1, 6.5]
    for col, width in zip(table.columns, widths):
        col.width = Cm(width)
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        node = OxmlElement('w:' + edge)
        for name, value in [('val', 'single'), ('sz', '4'), ('color', 'D9D9D9')]:
            node.set(qn('w:' + name), value)
        borders.append(node)
    table._tbl.tblPr.append(borders)
    for r, values in enumerate(rows):
        props = table.rows[r]._tr.get_or_add_trPr()
        props.append(OxmlElement('w:cantSplit'))
        if r == 0:
            props.append(OxmlElement('w:tblHeader'))
        for c, value in enumerate(values):
            cell = table.cell(r, c)
            cell.width = Cm(widths[c])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf = paragraph.paragraph_format
            pf.first_line_indent = Pt(0)
            pf.space_before = pf.space_after = Pt(3)
            pf.line_spacing = 1.1
            pf.keep_with_next = r == 0
            add_text(paragraph, value, size=10.5, bold=r == 0)
            if r == 0:
                shading = OxmlElement('w:shd')
                shading.set(qn('w:fill'), 'F2F2F2')
                cell._tc.get_or_add_tcPr().append(shading)


def structure(path):
    with ZipFile(path) as archive:
        from lxml import etree
        xml = etree.fromstring(archive.read('word/document.xml'))
        style_xml = etree.fromstring(archive.read('word/styles.xml'))
        rels = etree.fromstring(archive.read('word/_rels/document.xml.rels'))
        ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
              'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
        defined = set(style_xml.xpath('//w:style/@w:styleId', namespaces=ns))
        used = set(xml.xpath('//w:pStyle/@w:val', namespaces=ns))
        return {
            'editable_office_math_count': len(xml.xpath('//m:oMath', namespaces=ns)),
            'display_equation_count': len(xml.xpath('//m:oMathPara', namespaces=ns)),
            'tables': len(xml.xpath('//w:tbl', namespaces=ns)),
            'figures': len(xml.xpath('//w:drawing', namespaces=ns)),
            'source_download_links': len(xml.xpath('//w:hyperlink', namespaces=ns)),
            'source_urls': sorted(r.get('Target') for r in rels if r.get('Type', '').endswith('/hyperlink')),
            'paragraph_styles_resolved': used <= defined,
        }


def build():
    doc = Document()
    configure(doc)
    lines = SOURCE.read_text(encoding='utf-8').splitlines()
    i, table_count, in_refs = 0, 0, False
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('|'):
            block = []
            while i < len(lines) and lines[i].startswith('|'):
                block.append(lines[i])
                i += 1
            add_table(doc, block, table_count)
            table_count += 1
            continue
        if line.startswith('# '):
            p = doc.add_paragraph(style='Title')
            add_text(p, line[2:], 14, True)
        elif line.startswith('## '):
            heading = line[3:]
            p = doc.add_paragraph(style='Heading 1')
            add_text(p, heading, 11.5, True)
            if heading.startswith('三 ') or heading == '资料来源':
                p.paragraph_format.page_break_before = True
            in_refs = heading == '资料来源'
        elif len(doc.paragraphs) == 1:
            p = doc.add_paragraph(style='Subtitle')
            add_text(p, line, 11.5)
        else:
            p = doc.add_paragraph(style='Normal')
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Pt(0 if in_refs else 22)
            p.paragraph_format.keep_together = True
            if in_refs:
                p.paragraph_format.space_after = Pt(6)
                p.paragraph_format.line_spacing = 1.1
            add_text(p, line, 10 if in_refs else 11)
        i += 1
    footer = doc.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    doc.core_properties.title = '12月11日组会汇报 历史核心数据恢复与权威公开数据补充'
    doc.core_properties.author = 'DSGE-LC'
    doc.core_properties.created = doc.core_properties.modified = datetime(2026, 12, 10, tzinfo=timezone.utc)
    doc.save(OUTPUT)
    record = {
        'model_id': 'LC_DSGE_EQCHAIN_20261126',
        'prepared_on': '2026-12-10', 'meeting_date': '2026-12-11',
        'source': str(SOURCE.relative_to(ROOT)), 'source_sha256': digest(SOURCE),
        'builder': str(Path(__file__).resolve().relative_to(ROOT)),
        'builder_sha256': digest(Path(__file__)),
        'docx': str(OUTPUT.relative_to(ROOT)), 'docx_sha256': digest(OUTPUT),
        'source_kind': 'data_preparation_report',
        'numerical_results_included': False, 'industry_calibration_completed': False,
        'publication_scope': 'historical core data recovery and official public data supplementation',
        'style_reference': 'User-supplied cumulative 12.04 report: A4, 2 cm margins, 11 pt body, 1.15 line spacing',
        'private_cumulative_document_republished': False,
        'supporting_evidence_sha256': {name: digest(ROOT / name) for name in EVIDENCE},
        **structure(OUTPUT),
    }
    MANIFEST.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    check()


def check():
    record = json.loads(MANIFEST.read_text(encoding='utf-8'))
    for key in ('source', 'builder', 'docx'):
        assert digest(ROOT / record[key]) == record[key + '_sha256'], key
    for name, expected in record['supporting_evidence_sha256'].items():
        assert digest(ROOT / name) == expected, name
    observed = structure(OUTPUT)
    for key, value in observed.items():
        assert record[key] == value, key
    expected_urls = sorted(set(match[2] for match in LINK.finditer(SOURCE.read_text(encoding='utf-8'))))
    assert observed['source_urls'] == expected_urls
    assert observed['tables'] == 2 and observed['figures'] == 0
    assert observed['paragraph_styles_resolved']
    print(json.dumps({'passed': True, 'meeting_date': '2026-12-11', 'tables': 2,
                      'hyperlinks': observed['source_download_links']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify without rebuilding')
    args = parser.parse_args()
    check() if args.check else build()
