#!/usr/bin/env python3
"""Post-process Google Docs-exported .docx files for LibreOffice Writer & PDF export
using TH Sarabun New (zero external dependencies, Python 3 stdlib only).

Features:
- Replaces non-monospace fonts with TH Sarabun New across styles, document,
  headers, footers, footnotes, endnotes, and numbering (setting w:ascii,
  w:hAnsi, w:cs, w:eastAsia and removing w:*Theme overrides).
- Preserves monospace code fonts (Courier, Consolas, Mono, Menlo, Monaco,
  Inconsolata, Fira Code, JetBrains, Source Code, DejaVu Sans Mono, Ubuntu Mono).
- Always synchronizes w:szCs with w:sz so Thai/complex script matches Latin sizes.
- Optional size normalization (--enforce-sizes, on by default; disable with
  --fonts-only) for Title/H1, H2+, Body, Captions, and Table cells.
- Optional orphan caption prevention (--keep-captions, on by default) via <w:keepNext/>.
- Clean OOXML namespace preservation and byte-for-byte copying of untouched zip parts.
- Built-in audit report, --dry-run, --in-place, and --to-pdf via LibreOffice.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile


# Standard OOXML namespaces to register for clean serialization.
STANDARD_NAMESPACES: dict[str, str] = {
    "wpc": "http://schemas.microsoft.com/office/word/2010/wordprocessingCanvas",
    "cx": "http://schemas.microsoft.com/office/drawing/2014/chartex",
    "cx1": "http://schemas.microsoft.com/office/drawing/2015/9/8/chartex",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "aink": "http://schemas.microsoft.com/office/drawing/2016/ink",
    "am3d": "http://schemas.microsoft.com/office/drawing/2017/model3d",
    "o": "urn:schemas-microsoft-com:office:office",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "v": "urn:schemas-microsoft-com:vml",
    "wp14": "http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "w10": "urn:schemas-microsoft-com:office:word",
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "w14": "http://schemas.microsoft.com/office/word/2010/wordml",
    "w15": "http://schemas.microsoft.com/office/word/2012/wordml",
    "w16cex": "http://schemas.microsoft.com/office/word/2018/wordml/cex",
    "w16cid": "http://schemas.microsoft.com/office/word/2016/wordml/cid",
    "w16": "http://schemas.microsoft.com/office/word/2018/wordml",
    "w16sdtdh": "http://schemas.microsoft.com/office/word/2020/wordml/sdtdatahash",
    "w16se": "http://schemas.microsoft.com/office/word/2015/wordml/symex",
    "wpg": "http://schemas.microsoft.com/office/word/2010/wordprocessingGroup",
    "wpi": "http://schemas.microsoft.com/office/word/2010/wordprocessingInk",
    "wne": "http://schemas.microsoft.com/office/word/2006/wordml",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "dgm": "http://schemas.openxmlformats.org/drawingml/2006/diagram",
    "lc": "http://schemas.openxmlformats.org/drawingml/2006/lockedCanvas",
}

W_NS = STANDARD_NAMESPACES["w"]
W = f"{{{W_NS}}}"

RFONTS_ATTRS = (f"{W}ascii", f"{W}hAnsi", f"{W}cs", f"{W}eastAsia")
RFONTS_THEME_ATTRS = (
    f"{W}asciiTheme",
    f"{W}hAnsiTheme",
    f"{W}csTheme",
    f"{W}eastAsiaTheme",
)

MONOSPACE_PATTERNS = (
    "courier",
    "consolas",
    "mono",
    "menlo",
    "monaco",
    "inconsolata",
    "fira code",
    "jetbrains",
    "source code",
    "dejavu sans mono",
    "ubuntu mono",
)

# Symbol/bullet fonts that should not be overwritten inside word/numbering.xml.
SYMBOL_FONT_PATTERNS = (
    "symbol",
    "wingdings",
    "webdings",
    "opensymbol",
    "marlett",
)

CAPTION_RE = re.compile(
    r"^\s*(?:(?:figure|fig\.?|table)\s+(?:[A-Za-z]\.?)?\d+(?:\.\d+)*\s*[:—–-]|(?:รูปที่|ตารางที่)\s*(?:[A-Za-zก-ฮ]\.?)?\d+(?:\.\d+)*\s*(?:[:—–-]|$|\s+\S))",
    re.IGNORECASE,
)
TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:table\s+(?:[A-Za-z]\.?)?\d+(?:\.\d+)*\s*[:—–-]|ตารางที่\s*(?:[A-Za-zก-ฮ]\.?)?\d+(?:\.\d+)*\s*(?:[:—–-]|$|\s+\S))",
    re.IGNORECASE,
)

TARGET_PART_RE = re.compile(
    r"^word/(?:document|styles|footnotes|endnotes|numbering|header\d*|footer\d*)\.xml$"
)

ROOT_START_TAG_RE = re.compile(
    rb"^(?:\s*<\?xml[^?]*\?>\s*)?(<[A-Za-z_][A-Za-z0-9_.:-]*\b[^>]*?>)",
    re.DOTALL,
)
XMLNS_DECL_RE = re.compile(
    rb'\s+(xmlns(?::[A-Za-z_][A-Za-z0-9_.-]*)?)\s*=\s*("[^"]*"|\'[^\']*\')'
)


for _prefix, _uri in STANDARD_NAMESPACES.items():
    ET.register_namespace(_prefix, _uri)


def is_monospace_font(font_name: str | None) -> bool:
    if not font_name:
        return False
    low = font_name.strip().lower()
    return any(pat in low for pat in MONOSPACE_PATTERNS)


def is_symbol_font(font_name: str | None) -> bool:
    if not font_name:
        return False
    low = font_name.strip().lower()
    return any(pat in low for pat in SYMBOL_FONT_PATTERNS)


def pt_to_half_points(pt: float) -> str:
    return str(int(round(pt * 2)))


def half_points_to_pt(val: str | None) -> float | None:
    if val is None:
        return None
    try:
        return int(val) / 2.0
    except ValueError:
        return None


def fmt_pt(pt: float) -> str:
    return f"{int(pt)}" if float(pt).is_integer() else f"{pt:.1f}"


@dataclass
class Config:
    font: str = "TH Sarabun New"
    enforce_sizes: bool = True
    h1_size: float = 20.0
    h2_size: float = 18.0
    body_size: float = 16.0
    caption_size: float = 14.0
    table_size: float | None = 14.0  # None means "keep"
    keep_captions: bool = True


@dataclass
class StyleInfo:
    style_id: str
    name: str = ""
    style_type: str = ""
    based_on: str | None = None
    is_monospace: bool = False
    outline_lvl: int | None = None
    sz: str | None = None


@dataclass
class AuditReport:
    parts_inspected: list[str] = field(default_factory=list)
    parts_modified: list[str] = field(default_factory=list)
    fonts_replaced: Counter[str] = field(default_factory=Counter)
    monospace_preserved: Counter[str] = field(default_factory=Counter)
    styles_updated: list[str] = field(default_factory=list)
    captions_detected: list[str] = field(default_factory=list)
    keep_next_added: int = 0
    sz_cs_synced: int = 0
    unexpected_sizes: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    monospace_runs_untouched: int = 0


def extract_root_xmlns(xml_bytes: bytes) -> list[tuple[bytes, bytes]]:
    """Extract (xmlns_attr_name, quoted_value) pairs from the original root element."""
    m = ROOT_START_TAG_RE.match(xml_bytes)
    if not m:
        return []
    start_tag = m.group(1)
    return [(k, v) for k, v in XMLNS_DECL_RE.findall(start_tag)]


def parse_xml_preserving_ns(xml_bytes: bytes) -> tuple[ET.Element, list[tuple[bytes, bytes]]]:
    """Parse XML bytes and register any custom namespaces declared in the document."""
    orig_xmlns = extract_root_xmlns(xml_bytes)
    # Register namespaces found in the document (do not override standard prefixes
    # unless the URI is not already mapped).
    known_uris = set(STANDARD_NAMESPACES.values())
    try:
        for _event, (prefix, uri) in ET.iterparse(io.BytesIO(xml_bytes), events=("start-ns",)):
            if prefix and uri not in known_uris and prefix not in STANDARD_NAMESPACES:
                ET.register_namespace(prefix, uri)
                known_uris.add(uri)
    except ET.ParseError:
        pass
    root = ET.fromstring(xml_bytes)
    return root, orig_xmlns


def serialize_xml_preserving_ns(
    root: ET.Element, orig_xmlns: list[tuple[bytes, bytes]]
) -> bytes:
    """Serialize ElementTree root while re-injecting any root xmlns declarations
    that ElementTree omitted (e.g., prefixes referenced only in mc:Ignorable)."""
    xml_out = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if not orig_xmlns:
        return xml_out

    m = ROOT_START_TAG_RE.match(xml_out)
    if not m:
        return xml_out

    start_tag = m.group(1)
    existing_keys = {k for k, _ in XMLNS_DECL_RE.findall(start_tag)}
    missing = [(k, v) for k, v in orig_xmlns if k not in existing_keys]
    if not missing:
        return xml_out

    inject = b"".join(b" " + k + b"=" + v for k, v in missing)
    tag_start, tag_end = m.span(1)
    if start_tag.endswith(b"/>"):
        new_tag = start_tag[:-2] + inject + b"/>"
    else:
        new_tag = start_tag[:-1] + inject + b">"
    return xml_out[:tag_start] + new_tag + xml_out[tag_end:]


def ensure_child(parent: ET.Element, tag: str, insert_index: int | None = None) -> ET.Element:
    child = parent.find(tag)
    if child is not None:
        return child
    child = ET.Element(tag)
    if insert_index is None:
        parent.append(child)
    else:
        parent.insert(insert_index, child)
    return child


def insert_rfonts(rpr: ET.Element) -> ET.Element:
    existing = rpr.find(f"{W}rFonts")
    if existing is not None:
        return existing
    # OOXML order: rStyle comes before rFonts.
    idx = 0
    for i, ch in enumerate(list(rpr)):
        if ch.tag == f"{W}rStyle":
            idx = i + 1
    el = ET.Element(f"{W}rFonts")
    rpr.insert(idx, el)
    return el


def set_rfonts_target(
    rfonts: ET.Element,
    target_font: str,
    report: AuditReport,
    preserve_symbols: bool = False,
) -> bool:
    """Replace font attributes on a w:rFonts element unless monospace (or symbol in numbering).
    Returns True if the element was modified."""
    existing_fonts = [
        rfonts.attrib[a] for a in RFONTS_ATTRS if a in rfonts.attrib and rfonts.attrib[a]
    ]
    for f in existing_fonts:
        if is_monospace_font(f):
            report.monospace_preserved[f] += 1
            return False
        if preserve_symbols and is_symbol_font(f):
            return False

    changed = False
    for f in existing_fonts:
        if f != target_font:
            report.fonts_replaced[f] += 1

    # Also record theme font replacements if no explicit font name was set.
    if not existing_fonts:
        for ta in RFONTS_THEME_ATTRS:
            if ta in rfonts.attrib:
                report.fonts_replaced[f"theme:{rfonts.attrib[ta]}"] += 1

    for attr in RFONTS_ATTRS:
        if rfonts.attrib.get(attr) != target_font:
            rfonts.attrib[attr] = target_font
            changed = True

    for tattr in RFONTS_THEME_ATTRS:
        if tattr in rfonts.attrib:
            del rfonts.attrib[tattr]
            changed = True

    return changed


def sync_sz_and_szcs(rpr: ET.Element, report: AuditReport) -> bool:
    """Ensure w:szCs matches w:sz whenever either is present."""
    sz_el = rpr.find(f"{W}sz")
    szcs_el = rpr.find(f"{W}szCs")
    sz_val = sz_el.attrib.get(f"{W}val") if sz_el is not None else None
    szcs_val = szcs_el.attrib.get(f"{W}val") if szcs_el is not None else None

    if sz_val is None and szcs_val is None:
        return False

    changed = False
    if sz_val is not None:
        if szcs_el is None:
            szcs_el = ET.Element(f"{W}szCs", {f"{W}val": sz_val})
            # Insert immediately after w:sz
            idx = list(rpr).index(sz_el) + 1
            rpr.insert(idx, szcs_el)
            report.sz_cs_synced += 1
            changed = True
        elif szcs_val != sz_val:
            szcs_el.attrib[f"{W}val"] = sz_val
            report.sz_cs_synced += 1
            changed = True
    elif szcs_val is not None:
        sz_el = ET.Element(f"{W}sz", {f"{W}val": szcs_val})
        idx = list(rpr).index(szcs_el)
        rpr.insert(idx, sz_el)
        report.sz_cs_synced += 1
        changed = True

    return changed


def set_rpr_size(rpr: ET.Element, half_pts: str, report: AuditReport) -> bool:
    """Set both w:sz and w:szCs on w:rPr to half_pts."""
    changed = False
    sz_el = rpr.find(f"{W}sz")
    if sz_el is None:
        sz_el = ET.SubElement(rpr, f"{W}sz", {f"{W}val": half_pts})
        changed = True
    elif sz_el.attrib.get(f"{W}val") != half_pts:
        sz_el.attrib[f"{W}val"] = half_pts
        changed = True

    szcs_el = rpr.find(f"{W}szCs")
    if szcs_el is None:
        szcs_el = ET.Element(f"{W}szCs", {f"{W}val": half_pts})
        idx = list(rpr).index(sz_el) + 1
        rpr.insert(idx, szcs_el)
        report.sz_cs_synced += 1
        changed = True
    elif szcs_el.attrib.get(f"{W}val") != half_pts:
        szcs_el.attrib[f"{W}val"] = half_pts
        report.sz_cs_synced += 1
        changed = True

    return changed


def classify_style_role(style_id: str, style_name: str, outline_lvl: int | None) -> str | None:
    """Classify a style into 'h1', 'h2', 'caption', 'body', or None."""
    sid = style_id.strip().lower()
    sname = style_name.strip().lower()

    if "caption" in sid or "caption" in sname:
        return "caption"
    if sid in ("title", "heading1", "heading 1") or sname in ("title", "heading 1"):
        return "h1"
    if re.fullmatch(r"heading\s*[2-9]", sid) or re.fullmatch(r"heading\s*[2-9]", sname):
        return "h2"
    if sid == "subtitle" or sname == "subtitle":
        return "h2"
    if outline_lvl is not None:
        if outline_lvl == 0:
            return "h1"
        if 1 <= outline_lvl <= 8:
            return "h2"
    if sid in ("normal", "bodytext", "body text", "listparagraph", "list paragraph") or sname in (
        "normal",
        "body text",
        "list paragraph",
    ):
        return "body"
    return None


def parse_styles(styles_root: ET.Element) -> dict[str, StyleInfo]:
    """Parse word/styles.xml into a lookup table with resolved inheritance."""
    styles: dict[str, StyleInfo] = {}
    for st in styles_root.findall(f"{W}style"):
        sid = st.attrib.get(f"{W}styleId", "")
        if not sid:
            continue
        stype = st.attrib.get(f"{W}type", "")
        name_el = st.find(f"{W}name")
        sname = name_el.attrib.get(f"{W}val", "") if name_el is not None else ""
        based_el = st.find(f"{W}basedOn")
        based_on = based_el.attrib.get(f"{W}val") if based_el is not None else None

        is_mono = False
        rpr = st.find(f"{W}rPr")
        sz_val = None
        if rpr is not None:
            rfonts = rpr.find(f"{W}rFonts")
            if rfonts is not None:
                for attr in RFONTS_ATTRS:
                    if is_monospace_font(rfonts.attrib.get(attr)):
                        is_mono = True
                        break
            sz_el = rpr.find(f"{W}sz")
            if sz_el is not None:
                sz_val = sz_el.attrib.get(f"{W}val")

        outline_lvl = None
        ppr = st.find(f"{W}pPr")
        if ppr is not None:
            ol = ppr.find(f"{W}outlineLvl")
            if ol is not None and f"{W}val" in ol.attrib:
                try:
                    outline_lvl = int(ol.attrib[f"{W}val"])
                except ValueError:
                    pass

        styles[sid] = StyleInfo(
            style_id=sid,
            name=sname,
            style_type=stype,
            based_on=based_on,
            is_monospace=is_mono,
            outline_lvl=outline_lvl,
            sz=sz_val,
        )

    # Resolve inheritance for monospace and outlineLvl (with cycle guard).
    for sid, info in styles.items():
        seen = {sid}
        cur = info.based_on
        while cur and cur in styles and cur not in seen:
            seen.add(cur)
            parent = styles[cur]
            if parent.is_monospace:
                info.is_monospace = True
            if info.outline_lvl is None and parent.outline_lvl is not None:
                info.outline_lvl = parent.outline_lvl
            if info.sz is None and parent.sz is not None:
                info.sz = parent.sz
            cur = parent.based_on

    return styles


def process_styles_xml(
    root: ET.Element, cfg: Config, report: AuditReport
) -> tuple[bool, dict[str, StyleInfo]]:
    """Process word/styles.xml: update docDefaults and style rFonts/sizes."""
    styles = parse_styles(root)
    modified = False

    # 1. Update w:docDefaults/w:rPrDefault/w:rPr
    doc_defaults = root.find(f"{W}docDefaults")
    if doc_defaults is not None:
        rpr_default = ensure_child(doc_defaults, f"{W}rPrDefault", insert_index=0)
        rpr = ensure_child(rpr_default, f"{W}rPr")
        rfonts = insert_rfonts(rpr)
        if set_rfonts_target(rfonts, cfg.font, report):
            modified = True
        if cfg.enforce_sizes:
            if set_rpr_size(rpr, pt_to_half_points(cfg.body_size), report):
                modified = True
        else:
            if sync_sz_and_szcs(rpr, report):
                modified = True

    # 2. Update each w:style
    role_to_size = {
        "h1": cfg.h1_size,
        "h2": cfg.h2_size,
        "body": cfg.body_size,
        "caption": cfg.caption_size,
    }

    for st in root.findall(f"{W}style"):
        sid = st.attrib.get(f"{W}styleId", "")
        info = styles.get(sid)
        style_changed = False

        rpr = st.find(f"{W}rPr")
        is_mono_style = info.is_monospace if info else False

        if rpr is not None:
            rfonts = rpr.find(f"{W}rFonts")
            if rfonts is not None:
                if set_rfonts_target(rfonts, cfg.font, report):
                    style_changed = True
            elif sid.lower() == "normal" and not is_mono_style:
                rfonts = insert_rfonts(rpr)
                if set_rfonts_target(rfonts, cfg.font, report):
                    style_changed = True

            if not is_mono_style:
                role = (
                    classify_style_role(info.style_id, info.name, info.outline_lvl)
                    if info
                    else None
                )
                if cfg.enforce_sizes and role in role_to_size:
                    if set_rpr_size(rpr, pt_to_half_points(role_to_size[role]), report):
                        style_changed = True
                else:
                    if sync_sz_and_szcs(rpr, report):
                        style_changed = True
            else:
                if sync_sz_and_szcs(rpr, report):
                    style_changed = True
        elif sid.lower() == "normal" and not is_mono_style:
            rpr = ET.SubElement(st, f"{W}rPr")
            rfonts = insert_rfonts(rpr)
            if set_rfonts_target(rfonts, cfg.font, report):
                style_changed = True
            if cfg.enforce_sizes:
                if set_rpr_size(rpr, pt_to_half_points(cfg.body_size), report):
                    style_changed = True

        if style_changed:
            modified = True
            label = f"{sid} ({info.name})" if (info and info.name and info.name != sid) else sid
            report.styles_updated.append(label)

    # Refresh parsed styles after updates
    return modified, parse_styles(root)


def get_paragraph_text(p: ET.Element) -> str:
    return "".join(t.text or "" for t in p.iter(f"{W}t"))


def paragraph_has_drawing(p: ET.Element) -> bool:
    for tag in (f"{W}drawing", f"{W}pict", f"{W}object"):
        if p.find(f".//{tag}") is not None:
            return True
    return False


def run_has_text(r: ET.Element) -> bool:
    for tag in (f"{W}t", f"{W}instrText", f"{W}delText"):
        for el in r.findall(tag):
            if el.text:
                return True
    return False


def is_run_monospace(
    r: ET.Element, p_is_mono: bool, styles: dict[str, StyleInfo]
) -> bool:
    rpr = r.find(f"{W}rPr")
    if rpr is not None:
        rfonts = rpr.find(f"{W}rFonts")
        if rfonts is not None:
            explicit = [rfonts.attrib[a] for a in RFONTS_ATTRS if a in rfonts.attrib]
            if explicit:
                return any(is_monospace_font(f) for f in explicit)
        rstyle = rpr.find(f"{W}rStyle")
        if rstyle is not None:
            sid = rstyle.attrib.get(f"{W}val", "")
            if sid in styles and styles[sid].is_monospace:
                return True
    return p_is_mono


def classify_paragraph(
    p: ET.Element, in_table: bool, styles: dict[str, StyleInfo]
) -> tuple[str, bool]:
    """Return (role, is_caption) for a paragraph in document.xml.
    Roles: 'h1', 'h2', 'caption', 'table', 'body'.
    """
    ppr = p.find(f"{W}pPr")
    pstyle_id = ""
    p_outline = None
    if ppr is not None:
        ps = ppr.find(f"{W}pStyle")
        if ps is not None:
            pstyle_id = ps.attrib.get(f"{W}val", "")
        ol = ppr.find(f"{W}outlineLvl")
        if ol is not None and f"{W}val" in ol.attrib:
            try:
                p_outline = int(ol.attrib[f"{W}val"])
            except ValueError:
                pass

    sinfo = styles.get(pstyle_id)
    style_role = None
    if sinfo is not None:
        style_role = classify_style_role(
            sinfo.style_id, sinfo.name, p_outline if p_outline is not None else sinfo.outline_lvl
        )
    elif pstyle_id or p_outline is not None:
        style_role = classify_style_role(pstyle_id, "", p_outline)

    if in_table:
        return "table", False

    if style_role == "caption":
        return "caption", True
    if style_role in ("h1", "h2"):
        return style_role, False

    text = get_paragraph_text(p).strip()
    if text and CAPTION_RE.match(text):
        return "caption", True

    return "body", False


def add_keep_next(p: ET.Element) -> bool:
    """Add <w:keepNext/> to paragraph's w:pPr if not already present."""
    ppr = p.find(f"{W}pPr")
    if ppr is None:
        ppr = ET.Element(f"{W}pPr")
        p.insert(0, ppr)
    if ppr.find(f"{W}keepNext") is not None:
        return False
    idx = 0
    for i, ch in enumerate(list(ppr)):
        if ch.tag == f"{W}pStyle":
            idx = i + 1
    ppr.insert(idx, ET.Element(f"{W}keepNext"))
    return True


def process_paragraph_runs(
    p: ET.Element,
    role: str | None,
    styles: dict[str, StyleInfo],
    cfg: Config,
    report: AuditReport,
    is_document_body: bool,
) -> bool:
    """Process fonts and sizes for a single paragraph and its descendant runs."""
    modified = False

    ppr = p.find(f"{W}pPr")
    pstyle_id = ""
    if ppr is not None:
        ps = ppr.find(f"{W}pStyle")
        if ps is not None:
            pstyle_id = ps.attrib.get(f"{W}val", "")
    p_is_mono = bool(pstyle_id in styles and styles[pstyle_id].is_monospace)

    target_pt: float | None = None
    if is_document_body and role is not None:
        if role == "h1":
            target_pt = cfg.h1_size
        elif role == "h2":
            target_pt = cfg.h2_size
        elif role == "caption":
            target_pt = cfg.caption_size
        elif role == "table":
            target_pt = cfg.table_size  # None if "keep"
        elif role == "body":
            target_pt = cfg.body_size

    # Paragraph mark rPr (w:p/w:pPr/w:rPr)
    if ppr is not None:
        p_rpr = ppr.find(f"{W}rPr")
        if p_rpr is not None:
            rfonts = p_rpr.find(f"{W}rFonts")
            if rfonts is not None:
                if set_rfonts_target(rfonts, cfg.font, report):
                    modified = True
            if is_document_body and cfg.enforce_sizes and target_pt is not None and not p_is_mono:
                if set_rpr_size(p_rpr, pt_to_half_points(target_pt), report):
                    modified = True
            else:
                if sync_sz_and_szcs(p_rpr, report):
                    modified = True

    # Process all runs inside this paragraph (including inside hyperlinks, smartTags, etc.,
    # but NOT inside nested tables/textboxes which are processed in their own containers).
    for r in iter_direct_paragraph_runs(p):
        mono = is_run_monospace(r, p_is_mono, styles)
        rpr = r.find(f"{W}rPr")

        if mono:
            report.monospace_runs_untouched += 1
            if rpr is not None:
                rfonts = rpr.find(f"{W}rFonts")
                if rfonts is not None:
                    # Record preserved monospace font in report
                    set_rfonts_target(rfonts, cfg.font, report)
                if sync_sz_and_szcs(rpr, report):
                    modified = True
            continue

        # Non-monospace run: replace font if w:rFonts is present
        if rpr is not None:
            rfonts = rpr.find(f"{W}rFonts")
            if rfonts is not None:
                if set_rfonts_target(rfonts, cfg.font, report):
                    modified = True

        # Size handling
        if is_document_body and cfg.enforce_sizes and target_pt is not None:
            if run_has_text(r):
                if rpr is None:
                    rpr = ET.Element(f"{W}rPr")
                    r.insert(0, rpr)
                if set_rpr_size(rpr, pt_to_half_points(target_pt), report):
                    modified = True
            elif rpr is not None:
                if sync_sz_and_szcs(rpr, report):
                    modified = True
        else:
            if rpr is not None:
                if sync_sz_and_szcs(rpr, report):
                    modified = True

        # Audit run size against expected target_pt (for document body text runs)
        if is_document_body and target_pt is not None and run_has_text(r):
            eff_sz = None
            if rpr is not None:
                sz_el = rpr.find(f"{W}sz")
                if sz_el is not None:
                    eff_sz = sz_el.attrib.get(f"{W}val")
            if eff_sz is None and pstyle_id in styles:
                eff_sz = styles[pstyle_id].sz
            found_pt = half_points_to_pt(eff_sz)
            if found_pt is not None and abs(found_pt - target_pt) > 0.01:
                report.unexpected_sizes[(role or "body", fmt_pt(found_pt), fmt_pt(target_pt))] += 1

    return modified


def iter_direct_paragraph_runs(p: ET.Element):
    """Yield w:r elements belonging to paragraph p without descending into nested w:p."""
    stack = list(reversed(list(p)))
    while stack:
        el = stack.pop()
        if el.tag == f"{W}p":
            continue
        if el.tag == f"{W}r":
            yield el
            continue
        # Descend into wrappers like w:hyperlink, w:ins, w:del, w:sdtContent, etc.
        # Avoid descending into drawings/textboxes which have their own w:p containers.
        if el.tag in (f"{W}drawing", f"{W}pict", f"{W}txbxContent"):
            continue
        stack.extend(reversed(list(el)))


def process_block_container(
    container: ET.Element,
    in_table: bool,
    styles: dict[str, StyleInfo],
    cfg: Config,
    report: AuditReport,
    is_document_body: bool,
) -> bool:
    """Recursively process block-level children (w:p, w:tbl, w:sdt, etc.)."""
    modified = False
    children = list(container)
    roles: list[tuple[str | None, bool]] = []

    for child in children:
        if child.tag == f"{W}p":
            role, is_cap = (
                classify_paragraph(child, in_table=in_table, styles=styles)
                if is_document_body
                else (None, False)
            )
            roles.append((role, is_cap))
            if is_cap:
                preview = get_paragraph_text(child).strip()
                report.captions_detected.append(preview[:80])
            if process_paragraph_runs(
                child, role, styles, cfg, report, is_document_body=is_document_body
            ):
                modified = True
            # Also process any textboxes embedded inside drawings in this paragraph
            for txbx in child.iter(f"{W}txbxContent"):
                if process_block_container(
                    txbx, in_table=in_table, styles=styles, cfg=cfg, report=report,
                    is_document_body=False,
                ):
                    modified = True
        elif child.tag == f"{W}tbl":
            roles.append((None, False))
            if process_table(child, styles, cfg, report, is_document_body=is_document_body):
                modified = True
        elif child.tag == f"{W}sdt":
            roles.append((None, False))
            sdt_content = child.find(f"{W}sdtContent")
            if sdt_content is not None:
                if process_block_container(
                    sdt_content, in_table=in_table, styles=styles, cfg=cfg, report=report,
                    is_document_body=is_document_body,
                ):
                    modified = True
        else:
            roles.append((None, False))

    # Orphan caption prevention on document body block flow
    if is_document_body and cfg.keep_captions and not in_table:
        for idx, (child, (_role, is_cap)) in enumerate(zip(children, roles)):
            if not is_cap or child.tag != f"{W}p":
                continue
            cap_text = get_paragraph_text(child).strip()
            next_is_tbl = idx + 1 < len(children) and children[idx + 1].tag == f"{W}tbl"

            # Table caption immediately above a table -> keep caption attached to table
            if next_is_tbl and TABLE_CAPTION_RE.match(cap_text):
                if add_keep_next(child):
                    report.keep_next_added += 1
                    modified = True
                continue

            # Figure/general caption -> keep preceding paragraph (and image before empty spacer) attached
            if idx > 0 and children[idx - 1].tag == f"{W}p":
                prev_p = children[idx - 1]
                if add_keep_next(prev_p):
                    report.keep_next_added += 1
                    modified = True
                # If prev_p is an empty spacer and idx-2 has an image/drawing, keep that too
                if (
                    not get_paragraph_text(prev_p).strip()
                    and not paragraph_has_drawing(prev_p)
                    and idx > 1
                    and children[idx - 2].tag == f"{W}p"
                    and paragraph_has_drawing(children[idx - 2])
                ):
                    if add_keep_next(children[idx - 2]):
                        report.keep_next_added += 1
                        modified = True

    return modified


def process_table(
    tbl: ET.Element,
    styles: dict[str, StyleInfo],
    cfg: Config,
    report: AuditReport,
    is_document_body: bool,
) -> bool:
    modified = False
    for tr in tbl.findall(f"{W}tr"):
        for tc in tr.findall(f"{W}tc"):
            if process_block_container(
                tc,
                in_table=True,
                styles=styles,
                cfg=cfg,
                report=report,
                is_document_body=is_document_body,
            ):
                modified = True
    return modified


def process_generic_xml_part(
    root: ET.Element,
    cfg: Config,
    report: AuditReport,
    preserve_symbols: bool = False,
) -> bool:
    """Process headers, footers, footnotes, endnotes, and numbering.xml:
    replace non-monospace fonts with target font and sync w:szCs with w:sz."""
    modified = False
    for rpr in root.iter(f"{W}rPr"):
        rfonts = rpr.find(f"{W}rFonts")
        if rfonts is not None:
            if set_rfonts_target(rfonts, cfg.font, report, preserve_symbols=preserve_symbols):
                modified = True
        if sync_sz_and_szcs(rpr, report):
            modified = True
    return modified


def process_docx(
    input_path: Path,
    output_path: Path | None,
    cfg: Config,
    dry_run: bool = False,
) -> AuditReport:
    report = AuditReport()

    with zipfile.ZipFile(input_path, "r") as zin:
        entries = zin.infolist()
        raw_parts: dict[str, bytes] = {info.filename: zin.read(info.filename) for info in entries}

    modified_parts: dict[str, bytes] = {}
    styles: dict[str, StyleInfo] = {}

    # Process word/styles.xml first so style inheritance is available for document.xml
    if "word/styles.xml" in raw_parts:
        report.parts_inspected.append("word/styles.xml")
        s_root, s_xmlns = parse_xml_preserving_ns(raw_parts["word/styles.xml"])
        s_mod, styles = process_styles_xml(s_root, cfg, report)
        if s_mod:
            modified_parts["word/styles.xml"] = serialize_xml_preserving_ns(s_root, s_xmlns)
            report.parts_modified.append("word/styles.xml")

    # Process remaining target XML parts
    for info in entries:
        name = info.filename
        if name == "word/styles.xml" or not TARGET_PART_RE.match(name):
            continue
        report.parts_inspected.append(name)
        root, orig_xmlns = parse_xml_preserving_ns(raw_parts[name])

        if name == "word/document.xml":
            body = root.find(f"{W}body")
            part_mod = (
                process_block_container(
                    body,
                    in_table=False,
                    styles=styles,
                    cfg=cfg,
                    report=report,
                    is_document_body=True,
                )
                if body is not None
                else False
            )
        elif name == "word/numbering.xml":
            part_mod = process_generic_xml_part(root, cfg, report, preserve_symbols=True)
        else:
            part_mod = process_generic_xml_part(root, cfg, report, preserve_symbols=False)

        if part_mod:
            modified_parts[name] = serialize_xml_preserving_ns(root, orig_xmlns)
            report.parts_modified.append(name)

    if dry_run or output_path is None:
        return report

    # Write output archive safely (supports --in-place via atomic temp file swap)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".thsarabun_", suffix=".docx", dir=str(output_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w") as zout:
            for info in entries:
                data = modified_parts.get(info.filename, raw_parts[info.filename])
                # Preserve ZipInfo metadata (compression type, timestamps, permissions)
                new_info = zipfile.ZipInfo(filename=info.filename, date_time=info.date_time)
                new_info.compress_type = info.compress_type
                new_info.external_attr = info.external_attr
                new_info.comment = info.comment
                new_info.extra = info.extra
                new_info.create_system = info.create_system
                zout.writestr(new_info, data)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return report


def convert_to_pdf(docx_path: Path) -> Path:
    lo_bin = shutil.which("libreoffice") or shutil.which("soffice")
    if not lo_bin:
        raise RuntimeError("Neither 'libreoffice' nor 'soffice' was found in PATH.")

    outdir = docx_path.parent.resolve()
    cmd = [
        lo_bin,
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        str(outdir),
        str(docx_path.resolve()),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"LibreOffice PDF conversion failed (exit {res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )
    pdf_path = outdir / f"{docx_path.stem}.pdf"
    if not pdf_path.exists():
        raise RuntimeError(f"Expected PDF was not created at {pdf_path}")
    return pdf_path


def print_audit_report(
    report: AuditReport,
    input_path: Path,
    output_path: Path | None,
    cfg: Config,
    dry_run: bool,
) -> None:
    print("=" * 68)
    print(f"DOCX TH Sarabun New Formatter Audit {'[DRY RUN]' if dry_run else ''}")
    print("=" * 68)
    print(f"Input          : {input_path}")
    print(f"Output         : {'(none - dry run)' if dry_run else output_path}")
    print(f"Target font    : {cfg.font}")
    if cfg.enforce_sizes:
        tbl_str = "keep" if cfg.table_size is None else f"{fmt_pt(cfg.table_size)} pt"
        print(
            f"Size mode      : enforce (H1={fmt_pt(cfg.h1_size)}pt, H2+={fmt_pt(cfg.h2_size)}pt, "
            f"Body={fmt_pt(cfg.body_size)}pt, Caption={fmt_pt(cfg.caption_size)}pt, Table={tbl_str})"
        )
    else:
        print("Size mode      : fonts-only (no size overrides; w:szCs synced to w:sz)")
    print(f"Keep captions  : {'on' if cfg.keep_captions else 'off'}")
    print("-" * 68)
    print(
        f"XML parts      : {len(report.parts_inspected)} inspected, "
        f"{len(report.parts_modified)} modified"
    )
    if report.parts_modified:
        print(f"  Modified     : {', '.join(report.parts_modified)}")

    print("\nFonts found & replaced:")
    if report.fonts_replaced:
        for font_name, count in report.fonts_replaced.most_common():
            print(f"  - {font_name} ({count}x) -> {cfg.font}")
    else:
        print("  (none)")

    print("\nMonospace fonts preserved:")
    if report.monospace_preserved:
        for font_name, count in report.monospace_preserved.most_common():
            print(f"  - {font_name} ({count}x)")
    else:
        print("  (none)")

    print(f"\nStyles updated ({len(report.styles_updated)}):")
    if report.styles_updated:
        print("  " + ", ".join(report.styles_updated))
    else:
        print("  (none)")

    print(f"\nCaption paragraphs detected ({len(report.captions_detected)}):")
    for cap in report.captions_detected[:10]:
        print(f"  - {cap}")
    if len(report.captions_detected) > 10:
        print(f"  ... and {len(report.captions_detected) - 10} more")

    print(f"\nOrphan caption guards (<w:keepNext/>) added: {report.keep_next_added}")
    print(f"Complex-script sizes (w:szCs) synced       : {report.sz_cs_synced}")
    print(f"Monospace runs left size-untouched         : {report.monospace_runs_untouched}")

    print("\nRuns outside expected sizes:")
    if report.unexpected_sizes:
        for (role, found_pt, expected_pt), count in report.unexpected_sizes.most_common():
            print(f"  - [{role}] {found_pt} pt (expected {expected_pt} pt): {count} run(s)")
    else:
        print("  (none - all audited runs match expected sizes)")
    print("=" * 68)


def parse_table_size(val: str) -> float | None:
    if val.strip().lower() == "keep":
        return None
    try:
        pt = float(val)
        if pt <= 0:
            raise ValueError
        return pt
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid --table-size '{val}': must be a positive number or 'keep'."
        ) from exc


def parse_positive_float(val: str) -> float:
    try:
        pt = float(val)
        if pt <= 0:
            raise ValueError
        return pt
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected positive number, got '{val}'.") from exc


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Post-process Google Docs-exported .docx files for LibreOffice Writer & PDF "
            "export using TH Sarabun New (zero external dependencies)."
        )
    )
    p.add_argument("input", type=Path, help="Input .docx file path.")

    out_group = p.add_mutually_exclusive_group()
    out_group.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .docx path (default: <stem>_thsarabun.docx).",
    )
    out_group.add_argument(
        "--in-place",
        action="store_true",
        help="Modify the input .docx file in place.",
    )

    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze and print audit report without writing output files.",
    )
    p.add_argument(
        "--font",
        default="TH Sarabun New",
        help="Target font family (default: 'TH Sarabun New').",
    )

    size_group = p.add_mutually_exclusive_group()
    size_group.add_argument(
        "--enforce-sizes",
        dest="enforce_sizes",
        action="store_true",
        default=True,
        help="Normalize font sizes by paragraph role (default: enabled).",
    )
    size_group.add_argument(
        "--fonts-only",
        dest="enforce_sizes",
        action="store_false",
        help="Disable font size overrides (only replace fonts and sync w:szCs).",
    )

    p.add_argument(
        "--h1-size",
        type=parse_positive_float,
        default=20.0,
        help="Title / Heading 1 size in pt (default: 20).",
    )
    p.add_argument(
        "--h2-size",
        type=parse_positive_float,
        default=18.0,
        help="Heading 2 / Heading 3 / lower headings size in pt (default: 18).",
    )
    p.add_argument(
        "--body-size",
        type=parse_positive_float,
        default=16.0,
        help="Normal body paragraph size in pt (default: 16).",
    )
    p.add_argument(
        "--caption-size",
        type=parse_positive_float,
        default=14.0,
        help="Caption paragraph size in pt (default: 14).",
    )
    p.add_argument(
        "--table-size",
        type=parse_table_size,
        default=14.0,
        help="Table cell text size in pt, or 'keep' to leave untouched (default: 14).",
    )

    p.add_argument(
        "--keep-captions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add <w:keepNext/> to prevent orphan captions (default: enabled).",
    )
    p.add_argument(
        "--to-pdf",
        action="store_true",
        help="Invoke 'libreoffice --headless --convert-to pdf' after writing .docx.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input
    if not input_path.is_file():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    if args.in_place:
        output_path = input_path
    elif args.output is not None:
        output_path = args.output
    else:
        output_path = input_path.with_name(f"{input_path.stem}_thsarabun{input_path.suffix}")

    cfg = Config(
        font=args.font,
        enforce_sizes=args.enforce_sizes,
        h1_size=args.h1_size,
        h2_size=args.h2_size,
        body_size=args.body_size,
        caption_size=args.caption_size,
        table_size=args.table_size,
        keep_captions=args.keep_captions,
    )

    try:
        report = process_docx(input_path, output_path, cfg, dry_run=args.dry_run)
    except zipfile.BadZipFile:
        print(f"Error: '{input_path}' is not a valid .docx (ZIP) archive.", file=sys.stderr)
        return 1

    print_audit_report(report, input_path, output_path, cfg, dry_run=args.dry_run)

    if args.to_pdf:
        if args.dry_run:
            print("Note: --to-pdf skipped because --dry-run is active.")
        else:
            try:
                pdf_path = convert_to_pdf(output_path)
                print(f"PDF exported   : {pdf_path}")
            except RuntimeError as err:
                print(f"Error: {err}", file=sys.stderr)
                return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
