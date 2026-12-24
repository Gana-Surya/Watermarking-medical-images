"""Pure-Python OOXML (.docx) builder producing an editable IEEE 2-column conference paper.

Zero external dependencies beyond Python stdlib (zipfile, xml.sax.saxutils) and Pillow.
Generates valid WordprocessingML with:
  - US Letter page (8.5 x 11 in) with IEEE conference margins
  - Single-column header section (title, subtitle, author block)
  - Continuous section break -> Two-column body (0.25 in gutter)
  - Times New Roman typography matching IEEE conference conventions
  - Bordered tables, shaded numbered equations, embedded 300-DPI PNG figures
  - Hanging-indent IEEE numbered references
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

EMU_PER_INCH = 914400


def _runs_xml(segments, default_size=19, default_font="Times New Roman", default_color="000000"):
    if isinstance(segments, str):
        segments = [(segments, {})]
    out = []
    for txt, st in segments:
        bold = st.get("b", False)
        italic = st.get("i", False)
        sup = st.get("sup", False)
        sub = st.get("sub", False)
        sz = st.get("sz", default_size)
        col = st.get("color", default_color)
        font = st.get("font", default_font)
        rpr = f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
        if bold:
            rpr += "<w:b/>"
        if italic:
            rpr += "<w:i/>"
        if sup:
            rpr += '<w:vertAlign w:val="superscript"/>'
        if sub:
            rpr += '<w:vertAlign w:val="subscript"/>'
        if col != "000000":
            rpr += f'<w:color w:val="{col}"/>'
        rpr += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
        out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(str(txt))}</w:t></w:r>')
    return "".join(out)


class IEEEDocxBuilder:
    def __init__(self):
        self.body_parts: list[str] = []
        self.media: list[tuple[str, Path, int, int]] = []
        self._img_counter = 0

    def add_p(
        self,
        segments,
        align="both",
        space_before=0,
        space_after=65,
        line=230,
        first_line=0,
        left=0,
        hanging=0,
        keep_next=False,
        default_size=19,
        shading=None,
        border_bottom=False,
    ):
        ind_attrs = []
        if first_line:
            ind_attrs.append(f'w:firstLine="{first_line}"')
        if left:
            ind_attrs.append(f'w:left="{left}"')
        if hanging:
            ind_attrs.append(f'w:hanging="{hanging}"')
        ind = f'<w:ind {" ".join(ind_attrs)}/>' if ind_attrs else ""
        kn = "<w:keepNext/>" if keep_next else ""
        shd = f'<w:shd w:val="clear" w:color="auto" w:fill="{shading}"/>' if shading else ""
        pbdr = '<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="2" w:color="1B365D"/></w:pBdr>' if border_bottom else ""
        ppr = (
            f'<w:pPr>{kn}{shd}{pbdr}'
            f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line}" w:lineRule="auto"/>'
            f'{ind}<w:jc w:val="{align}"/></w:pPr>'
        )
        self.body_parts.append(f"<w:p>{ppr}{_runs_xml(segments, default_size=default_size)}</w:p>")

    def add_title(self, title: str, subtitle: str = ""):
        self.add_p([(title, {"b": True, "sz": 42})], align="center", space_before=40, space_after=50, line=255)
        if subtitle:
            self.add_p([(subtitle, {"i": True, "sz": 23, "color": "333333"})], align="center", space_before=0, space_after=80, line=235)

    def add_authors(self, rows: list[tuple[str, str]]):
        cols = len(rows)
        col_w = int(10440 / max(cols, 1))
        grid = "".join(f'<w:gridCol w:w="{col_w}"/>' for _ in rows)
        cells = []
        for name, affil in rows:
            p_name = (
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="30" w:after="20"/></w:pPr>'
                f'{_runs_xml([(name, {"b": True, "sz": 21})])}</w:p>'
            )
            p_aff = "".join(
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="10" w:line="210" w:lineRule="auto"/></w:pPr>'
                f'{_runs_xml([(line, {"i": idx == 0, "sz": 17, "color": "222222"})])}</w:p>'
                for idx, line in enumerate(affil.split("\n"))
            )
            cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>'
                f'<w:tcBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>'
                f'</w:tcPr>{p_name}{p_aff}</w:tc>'
            )
        tbl = (
            f'<w:tbl><w:tblPr><w:tblW w:w="10440" w:type="dxa"/><w:jc w:val="center"/>'
            f'<w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            f'<w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>'
            f'<w:tblGrid>{grid}</w:tblGrid><w:tr>{"".join(cells)}</w:tr></w:tbl>'
        )
        self.body_parts.append(tbl)

    def add_section_break_two_col(self):
        self.body_parts.append(
            '<w:p><w:pPr><w:spacing w:before="0" w:after="60"/><w:sectPr>'
            '<w:type w:val="continuous"/>'
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="900" w:right="810" w:bottom="900" w:left="810" w:header="450" w:footer="450" w:gutter="0"/>'
            '<w:cols w:space="360"/>'
            '</w:sectPr></w:pPr></w:p>'
        )

    def add_abstract(self, text: str):
        self.add_p([("Abstract—", {"b": True, "i": True, "sz": 18}), (text, {"sz": 18})], space_before=60, space_after=60, line=220)

    def add_keywords(self, text: str):
        self.add_p([("Index Terms—", {"b": True, "i": True, "sz": 18}), (text, {"i": True, "sz": 18})], space_before=0, space_after=90, line=220)

    def add_h1(self, text: str):
        self.add_p([(text.upper(), {"b": True, "sz": 20, "color": "1B365D"})], align="center", space_before=140, space_after=55, line=220, keep_next=True, border_bottom=True)

    def add_h2(self, text: str):
        self.add_p([(text, {"b": True, "i": True, "sz": 19})], align="left", space_before=85, space_after=35, line=220, keep_next=True)

    def add_body(self, text: str):
        self.add_p(text, align="both", space_before=0, space_after=60, line=225, first_line=220, default_size=18)

    def add_bullet(self, text: str):
        self.add_p([("•  ", {"b": True, "sz": 18}), (text, {"sz": 17})], align="both", space_before=0, space_after=40, line=218, left=220, hanging=140)

    def add_equation(self, eq_text: str, number: int):
        col_l, col_r = 4450, 550
        tbl = (
            f'<w:tbl><w:tblPr><w:tblW w:w="{col_l + col_r}" w:type="dxa"/>'
            f'<w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="single" w:sz="12" w:space="0" w:color="1B365D"/><w:right w:val="none"/>'
            f'<w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>'
            f'<w:tblGrid><w:gridCol w:w="{col_l}"/><w:gridCol w:w="{col_r}"/></w:tblGrid><w:tr>'
            f'<w:tc><w:tcPr><w:tcW w:w="{col_l}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="F4F6F9"/>'
            f'<w:tcMar><w:top w:w="50" w:type="dxa"/><w:bottom w:w="50" w:type="dxa"/><w:left w:w="90" w:type="dxa"/><w:right w:w="40" w:type="dxa"/></w:tcMar></w:tcPr>'
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="0"/></w:pPr>{_runs_xml([(eq_text, {"i": True, "sz": 17})])}</w:p></w:tc>'
            f'<w:tc><w:tcPr><w:tcW w:w="{col_r}" w:type="dxa"/><w:shd w:val="clear" w:color="auto" w:fill="F4F6F9"/><w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:jc w:val="right"/><w:spacing w:before="0" w:after="0"/></w:pPr>{_runs_xml([(f"({number})", {"sz": 17})])}</w:p></w:tc>'
            f'</w:tr></w:tbl>'
        )
        self.body_parts.append(tbl)
        self.add_p("", space_before=0, space_after=40, line=100, default_size=8)

    def add_table(self, caption: str, headers: list[str], rows: list[list[str]], col_widths_in: list[float], font_size: int = 14):
        self.add_p([(caption, {"b": True, "sz": 15, "color": "1B365D"})], align="center", space_before=80, space_after=30, line=200, keep_next=True)
        col_tw = [int(w * 1440) for w in col_widths_in]
        total_tw = sum(col_tw)
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_tw)
        borders = (
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="6" w:color="555555"/>'
            '<w:bottom w:val="single" w:sz="6" w:color="555555"/>'
            '<w:left w:val="single" w:sz="4" w:color="888888"/>'
            '<w:right w:val="single" w:sz="4" w:color="888888"/>'
            '<w:insideH w:val="single" w:sz="4" w:color="AAAAAA"/>'
            '<w:insideV w:val="single" w:sz="4" w:color="AAAAAA"/>'
            '</w:tblBorders>'
        )

        def make_row(vals, header=False):
            cells = []
            for v, w in zip(vals, col_tw):
                shd = '<w:shd w:val="clear" w:color="auto" w:fill="DCE6F2"/>' if header else ""
                cells.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}'
                    f'<w:tcMar><w:top w:w="28" w:type="dxa"/><w:bottom w:w="28" w:type="dxa"/>'
                    f'<w:left w:w="32" w:type="dxa"/><w:right w:w="32" w:type="dxa"/></w:tcMar></w:tcPr>'
                    f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="0" w:line="180" w:lineRule="auto"/></w:pPr>'
                    f'{_runs_xml([(str(v), {"b": header, "sz": font_size})])}</w:p></w:tc>'
                )
            return f'<w:tr>{"".join(cells)}</w:tr>'

        tbl = (
            f'<w:tbl><w:tblPr><w:tblW w:w="{total_tw}" w:type="dxa"/><w:jc w:val="center"/>{borders}</w:tblPr>'
            f'<w:tblGrid>{grid}</w:tblGrid>'
            f'{make_row(headers, header=True)}'
            f'{"".join(make_row(r, header=False) for r in rows)}</w:tbl>'
        )
        self.body_parts.append(tbl)
        self.add_p("", space_before=0, space_after=50, line=100, default_size=8)

    def add_figure(self, img_path: Path, caption: str, width_in: float = 3.4):
        if not img_path.exists():
            self.add_p([(f"[Missing figure: {img_path.name}]", {"i": True, "color": "C0392B", "sz": 16})], align="center")
            return
        self._img_counter += 1
        rid = f"rIdImg{self._img_counter}"
        with Image.open(img_path) as im:
            px_w, px_h = im.size
        w_emu = int(width_in * EMU_PER_INCH)
        h_emu = int(w_emu * (px_h / max(px_w, 1)))
        self.media.append((rid, img_path, w_emu, h_emu))
        doc_pr_id = self._img_counter + 10
        drawing = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="65" w:after="25"/></w:pPr>'
            f'<w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0" '
            f'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
            f'<wp:extent cx="{w_emu}" cy="{h_emu}"/>'
            f'<wp:docPr id="{doc_pr_id}" name="Picture {self._img_counter}"/>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{doc_pr_id}" name="{escape(img_path.name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>'
            f'<a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{w_emu}" cy="{h_emu}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic>'
            f'</wp:inline></w:drawing></w:r></w:p>'
        )
        self.body_parts.append(drawing)
        self.add_p([(caption, {"sz": 15, "color": "222222"})], align="both", space_before=0, space_after=70, line=195)

    def add_references(self, refs: list[str]):
        for i, ref in enumerate(refs, start=1):
            self.add_p(
                [(f"[{i}]\t", {"b": True, "sz": 15}), (ref, {"sz": 15})],
                align="both", space_before=0, space_after=35, line=195, left=340, hanging=340,
            )

    def save(self, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        final_sect = (
            '<w:sectPr>'
            '<w:type w:val="continuous"/>'
            '<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="860" w:right="810" w:bottom="860" w:left="810" w:header="450" w:footer="450" w:gutter="0"/>'
            '<w:cols w:num="2" w:space="360"/>'
            '</w:sectPr>'
        )
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document '
            'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<w:body>{"".join(self.body_parts)}{final_sect}</w:body></w:document>'
        )

        rels_entries = [
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/img{idx}.png"/>'
            for idx, (rid, _, _, _) in enumerate(self.media, start=1)
        ]
        doc_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels_entries)}</Relationships>'
        )
        root_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )
        content_types_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>'
        )

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types_xml)
            zf.writestr("_rels/.rels", root_rels_xml)
            zf.writestr("word/document.xml", document_xml)
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            for idx, (_, img_path, _, _) in enumerate(self.media, start=1):
                zf.write(img_path, f"word/media/img{idx}.png")
