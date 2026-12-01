"""Build the November revision and December meeting report with editable math.

The Markdown files are the public sources. The private cumulative meeting Word
file is a style/content reference only and is never required or copied by this
builder. Render and inspect the generated documents before publishing them.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
FONT_CJK = "Noto Serif CJK SC"
FONT_LATIN = "Times New Roman"
FONT_MATH = "Latin Modern Math"
REPORTS = {
    "20261126": {
        "source": "reports/2026-11-26_weekly_dsge/meeting_report_20261126_revised.md",
        "manifest": "document_manifest_revised.json",
        "title": "11月26日组会汇报 中期答辩后的DSGE模型调整",
        "meeting_date": "2026-11-26",
        "display_equations": 11,
        "tables": 1,
        "download_links": 4,
        "scope": "midterm feedback and DSGE equation revisions; no numerical results",
    },
    "20261204": {
        "source": "reports/2026-12-04_weekly_dsge/meeting_report_20261204.md",
        "manifest": "document_manifest.json",
        "title": "12月4日组会汇报 DSGE模型的基准设定与经营成本冲击传导",
        "meeting_date": "2026-12-04",
        "display_equations": 7,
        "tables": 2,
        "download_links": 6,
        "scope": "baseline, steady-state relations, operating-cost shock and parameter evidence; no numerical IRFs",
    },
}


def fonts(rpr, size, bold=None):
    node = rpr.find(qn("w:rFonts"))
    if node is None:
        node = OxmlElement("w:rFonts")
        rpr.insert(0, node)
    for key, val in (("ascii", FONT_LATIN), ("hAnsi", FONT_LATIN),
                     ("eastAsia", FONT_CJK), ("cs", FONT_LATIN)):
        node.set(qn("w:" + key), val)
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        node.attrib.pop(qn("w:" + key), None)
    for key in ("sz", "szCs"):
        child = rpr.find(qn("w:" + key))
        if child is None:
            child = OxmlElement("w:" + key)
            rpr.append(child)
        child.set(qn("w:val"), str(round(size * 2)))
    if bold is not None:
        for key in ("b", "bCs"):
            child = rpr.find(qn("w:" + key))
            if child is None:
                child = OxmlElement("w:" + key)
                rpr.append(child)
            child.set(qn("w:val"), "1" if bold else "0")


def configure(doc):
    for sec in doc.sections:
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2)
        sec.top_margin = sec.bottom_margin = Cm(2)
        sec.header_distance = sec.footer_distance = Cm(.8)
    for name, size, bold in (("Normal", 11, False), ("Body Text", 11, False),
                             ("First Paragraph", 11, False), ("List Paragraph", 11, False),
                             ("Title", 14, True), ("Subtitle", 11.5, False),
                             ("Heading 1", 11.5, True), ("Heading 2", 11, True),
                             ("Heading 3", 11, True)):
        if name not in doc.styles:
            continue
        style = doc.styles[name]
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.name = FONT_LATIN
        style.font.size = Pt(size)
        style.font.bold = bold
        style.font.italic = False
        fonts(style.element.get_or_add_rPr(), size, bold)
        pf = style.paragraph_format
        pf.line_spacing = 1.15
        pf.space_after, pf.space_before = Pt(3), Pt(0)
        pf.widow_control = True
        if name.startswith("Heading"):
            pf.space_before, pf.space_after = Pt(7), Pt(4)
            pf.keep_with_next = pf.keep_together = True
        if name in ("Title", "Subtitle"):
            pf.keep_with_next = True
            pf.space_after = Pt(5)
        border = style.element.get_or_add_pPr().find(qn("w:pBdr"))
        if border is not None:
            border.getparent().remove(border)
    mpr = doc.settings.element.find(qn("m:mathPr"))
    if mpr is None:
        mpr = OxmlElement("m:mathPr")
        doc.settings.element.append(mpr)
    mf = mpr.find(qn("m:mathFont"))
    if mf is None:
        mf = OxmlElement("m:mathFont")
        mpr.append(mf)
    mf.set(qn("m:val"), FONT_MATH)


def normalize_math(doc):
    for acc in list(doc.element.xpath(".//m:acc")):
        prop = acc.find(qn("m:accPr"))
        char = prop.find(qn("m:chr")) if prop is not None else None
        if char is not None and char.get(qn("m:val")) in ("\u00af", "\u203e", "\u0304", "\u0305"):
            bar, bpr, pos = (OxmlElement("m:" + n) for n in ("bar", "barPr", "pos"))
            pos.set(qn("m:val"), "top")
            bpr.append(pos)
            bar.append(bpr)
            bar.append(acc.find(qn("m:e")))
            acc.getparent().replace(acc, bar)
    for sep in list(doc.element.xpath(".//m:dPr/m:sepChr")):
        if not sep.get(qn("m:val")):
            sep.getparent().remove(sep)


def normalize_links(doc):
    # Retain native, clickable links and give the label direct font properties
    # so it does not depend on a reference template's Hyperlink character style.
    for old in list(doc.element.xpath(".//w:hyperlink")):
        target = old.get(qn("r:id"))
        label = "".join(old.xpath(".//w:t/text()"))
        link = OxmlElement("w:hyperlink")
        link.set(qn("r:id"), target)
        link.set(qn("w:history"), "1")
        run, prop = OxmlElement("w:r"), OxmlElement("w:rPr")
        fonts(prop, 10)
        color = OxmlElement("w:color")
        color.set(qn("w:val"), "1F4E79")
        prop.append(color)
        underline = OxmlElement("w:u")
        underline.set(qn("w:val"), "single")
        prop.append(underline)
        run.append(prop)
        text = OxmlElement("w:t")
        text.text = label
        run.append(text)
        link.append(run)
        old.getparent().replace(old, link)


def normalize_paragraph_styles(doc):
    """Resolve Pandoc's first-paragraph style before applying pagination.

    The python-docx reference template does not define FirstParagraph, although
    Pandoc still writes references to it. LibreOffice's handling of that dangling
    style both ignored keep/page-break properties and inserted a visible X after
    the first reference entry. Mapping it to the explicitly configured Normal
    style fixes both without changing prose, native Office Math or link targets.
    """
    defined = {style.style_id for style in doc.styles}
    for node in doc.element.xpath(".//w:pStyle"):
        style_id = node.get(qn("w:val"))
        if style_id in ("FirstParagraph", "Compact"):
            node.set(qn("w:val"), "Normal")
        elif style_id not in defined:
            raise ValueError(f"Undefined paragraph style: {style_id}")


def tables(doc, date):
    for index, old in enumerate(list(doc.tables)):
        rows, cols = len(old.rows), len(old.columns)
        new = doc.add_table(rows=rows, cols=cols)
        new.style = "Table Grid"
        new.autofit = False
        widths = ([3.1, 7.2, 6.7] if date == "20261126" else
                  ([3.0, 5.5, 8.5] if index == 0 else [4.3, 6.0, 6.7]))
        if cols != len(widths):
            raise ValueError("Unexpected table columns")
        for col, width in zip(new.columns, widths):
            col.width = Cm(width)
        tpr = new._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            b = OxmlElement("w:" + edge)
            for attr, value in (("val", "single"), ("sz", "4"), ("color", "D9D9D9")):
                b.set(qn("w:" + attr), value)
            borders.append(b)
        tpr.append(borders)
        for i, row in enumerate(new.rows):
            trpr = row._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trpr.append(OxmlElement("w:tblHeader"))
            for j, cell in enumerate(row.cells):
                cell.width = Cm(widths[j])
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for child in list(cell._tc):
                    if child.tag != qn("w:tcPr"):
                        cell._tc.remove(child)
                for child in old.rows[i].cells[j]._tc:
                    if child.tag != qn("w:tcPr"):
                        cell._tc.append(deepcopy(child))
                tcpr = cell._tc.get_or_add_tcPr()
                margin = OxmlElement("w:tcMar")
                for edge, value in (("top", "85"), ("bottom", "85"), ("left", "100"), ("right", "100")):
                    e = OxmlElement("w:" + edge)
                    e.set(qn("w:w"), value)
                    e.set(qn("w:type"), "dxa")
                    margin.append(e)
                tcpr.append(margin)
                if i == 0:
                    shading = OxmlElement("w:shd")
                    shading.set(qn("w:fill"), "EDEDED")
                    tcpr.append(shading)
                for p in cell.paragraphs:
                    p.style = doc.styles["Normal"]
                    pf = p.paragraph_format
                    pf.first_line_indent = Pt(0)
                    pf.space_before = pf.space_after = Pt(0)
                    pf.line_spacing = 1.1
                    pf.keep_with_next = i == 0
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    for run in p._p.xpath(".//w:r"):
                        rpr = run.find(qn("w:rPr"))
                        if rpr is None:
                            rpr = OxmlElement("w:rPr")
                            run.insert(0, rpr)
                        fonts(rpr, 10.5, i == 0)
        old._tbl.getparent().replace(old._tbl, new._tbl)


def build(date):
    config = REPORTS[date]
    source = ROOT / config["source"]
    output = source.with_suffix(".docx")
    if not shutil.which("pandoc"):
        raise RuntimeError("Pandoc is required for editable Office Math")
    with tempfile.TemporaryDirectory(prefix="lc_meeting_") as tmp:
        reference = Path(tmp) / "reference.docx"
        reference_doc = Document()
        configure(reference_doc)
        reference_doc.save(reference)
        subprocess.run(["pandoc", str(source), "--from=markdown+tex_math_dollars",
                        "--to=docx", "--standalone", "--reference-doc=" + str(reference),
                        "--output=" + str(output)], check=True, cwd=ROOT)
    doc = Document(output)
    configure(doc)
    normalize_paragraph_styles(doc)
    in_refs = False
    for i, p in enumerate(doc.paragraphs):
        text = p.text.strip()
        pf = p.paragraph_format
        if i == 0:
            p.style = doc.styles["Title"]
        elif i == 1:
            p.style = doc.styles["Subtitle"]
            pf.space_after = Pt(8)
        elif p.style.name == "Heading 2":
            p.style = doc.styles["Heading 1"]
        elif p.style.name == "Heading 3":
            p.style = doc.styles["Heading 2"]
        if text == "参考文献":
            in_refs = True
            pf.page_break_before = True
        if p._p.xpath(".//m:oMathPara"):
            pf.first_line_indent = Pt(0)
            pf.space_before = pf.space_after = Pt(4)
            pf.keep_together = True
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif p.style.name in ("Normal", "Body Text", "First Paragraph", "List Paragraph") and text:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pf.first_line_indent = Pt(0 if in_refs else 22)
            pf.keep_together = True
            if in_refs:
                pf.line_spacing = 1.1
                pf.space_after = Pt(6)
                pf.keep_together = True
        for run in p._p.xpath(".//w:r"):
            rpr = run.find(qn("w:rPr"))
            if rpr is None:
                rpr = OxmlElement("w:rPr")
                run.insert(0, rpr)
            if in_refs and not p.style.name.startswith("Heading"):
                fonts(rpr, 10)
            elif run.getparent().tag == qn("w:hyperlink"):
                fonts(rpr, 11)
        if p.style.name.startswith("Heading") or p.style.name in ("Title", "Subtitle"):
            for run in p.runs:
                run.font.color.rgb = RGBColor(0, 0, 0)
            border = p._p.get_or_add_pPr().find(qn("w:pBdr"))
            if border is not None:
                border.getparent().remove(border)
        if (date == "20261204" and text.startswith("稳态仍需要持续开工")) or (
                date == "20261126" and (text.startswith("需求冲击作用于")
                                         or text == "2 调整期货持仓和定价条件")):
            pf.page_break_before = True
    ps = doc.paragraphs
    for i, p in enumerate(ps[:-1]):
        if ps[i + 1]._p.xpath(".//m:oMathPara") and p.text.strip():
            p.paragraph_format.keep_with_next = True
    tables(doc, date)
    normalize_math(doc)
    normalize_links(doc)
    for sec in doc.sections:
        footer = sec.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        footer._p.append(fld)
        footer.paragraph_format.space_after = Pt(0)
    doc.core_properties.title = config["title"]
    doc.core_properties.subject = config["scope"]
    doc.core_properties.author = "DSGE-LC"
    doc.core_properties.comments = "Public meeting section rebuilt from Markdown; editable Office Math and working source hyperlinks."
    doc.core_properties.created = doc.core_properties.modified = datetime(2026, 12, 1, tzinfo=timezone.utc)
    doc.save(output)
    with ZipFile(output) as z:
        xml = etree.fromstring(z.read("word/document.xml"))
        ns = {"m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
              "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        math_count = len(xml.xpath("//m:oMath", namespaces=ns))
        display_count = len(xml.xpath("//m:oMathPara", namespaces=ns))
        links = len(xml.xpath("//w:hyperlink", namespaces=ns))
        assert display_count == config["display_equations"], (display_count, config)
        assert len(doc.tables) == config["tables"]
        assert links == config["download_links"], (links, config)
        assert len(doc.inline_shapes) == 0
        assert not any(n.startswith("word/media/") for n in z.namelist())
        style_xml = etree.fromstring(z.read("word/styles.xml"))
        defined = set(style_xml.xpath("//w:style/@w:styleId", namespaces=ns))
        used = set(xml.xpath("//w:pStyle/@w:val", namespaces=ns))
        assert used <= defined, used - defined
    manifest = {
        "model_id": "LC_DSGE_EQCHAIN_20261126",
        "prepared_on": "2026-12-01",
        "meeting_date": config["meeting_date"],
        "source": config["source"],
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "builder": "scripts/build_meeting_reports.py",
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "docx": str(output.relative_to(ROOT)),
        "docx_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "editable_office_math_count": math_count,
        "display_equation_count": display_count,
        "tables": len(doc.tables), "figures": 0, "source_download_links": links,
        "numerical_results_included": False,
        "industry_calibration_completed": False,
        "publication_scope": config["scope"],
        "style_reference": "User-supplied 11.26 cumulative meeting report; A4, 2 cm margins, plain black headings, 11 pt body, 1.15 spacing",
        "private_cumulative_document_republished": False,
        "paragraph_styles_resolved": True,
    }
    (output.parent / config["manifest"]).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"date": date, "output": str(output), "math": math_count,
            "display_equations": display_count, "tables": len(doc.tables), "source_links": links}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", choices=["all", *REPORTS], default="all")
    args = parser.parse_args()
    dates = REPORTS if args.date == "all" else [args.date]
    for date in dates:
        print(json.dumps(build(date), ensure_ascii=False))


if __name__ == "__main__":
    main()
