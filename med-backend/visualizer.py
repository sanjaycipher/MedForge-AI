"""Annotated Lab Report Preview Generator for MedForge-AI."""

from __future__ import annotations

import base64
import io
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

_FLAG_COLORS: Dict[str, Tuple[int, int, int]] = {
    "CRITICAL_HIGH": (220, 38, 38),   # #DC2626
    "CRITICAL_LOW": (220, 38, 38),    # #DC2626
    "HIGH": (217, 119, 6),            # #D97706
    "LOW": (217, 119, 6),             # #D97706
    "NORMAL": (5, 150, 105),          # #059669
}

_SLATE_BLUE = (71, 85, 105)           # #475569


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _group_boxes_into_rows(
    ocr_boxes: List[Dict[str, Any]],
    y_tolerance: float = 12.0,
) -> List[List[Dict[str, Any]]]:
    """Group OCR boxes into horizontal rows sorted top-to-bottom, left-to-right."""
    if not ocr_boxes:
        return []
    enriched = []
    for box in ocr_boxes:
        bbox = box.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox]
        yc = (y1 + y2) * 0.5
        enriched.append((yc, x1, box))
    enriched.sort(key=lambda item: (item[0], item[1]))

    rows: List[List[Dict[str, Any]]] = []
    current_row: List[Dict[str, Any]] = []
    row_y: Optional[float] = None
    for yc, _x1, box in enriched:
        x1, y1, x2, y2 = [float(v) for v in box["bbox"]]
        tol = max(y_tolerance, (y2 - y1) * 0.55)
        if row_y is None or abs(yc - row_y) <= tol:
            current_row.append(box)
            if row_y is None:
                row_y = yc
        else:
            current_row.sort(key=lambda b: float(b["bbox"][0]))
            rows.append(current_row)
            current_row = [box]
            row_y = yc
    if current_row:
        current_row.sort(key=lambda b: float(b["bbox"][0]))
        rows.append(current_row)
    return rows


def _get_field(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _match_biomarker_to_row(
    biomarker: Any,
    rows: List[List[Dict[str, Any]]],
) -> Optional[Tuple[int, int, int, int]]:
    """Find the combined [x1, y1, x2, y2] bounding box of the OCR row matching a biomarker."""
    test_name = str(_get_field(biomarker, "test_name", "")).strip().lower()
    value = _get_field(biomarker, "value", None)
    val_str = f"{value:g}" if isinstance(value, (int, float)) else str(value or "")
    name_tokens = [tok for tok in re.split(r"[^a-z0-9]+", test_name) if len(tok) >= 2]

    best_score = 0
    best_bbox: Optional[Tuple[int, int, int, int]] = None
    for row in rows:
        row_text = " ".join(str(b.get("text", "")) for b in row).lower()
        score = 0
        for tok in name_tokens:
            if tok in row_text:
                score += 2
        if val_str and val_str in row_text:
            score += 2
        if score > best_score and score >= 2:
            best_score = score
            x1 = min(int(b["bbox"][0]) for b in row)
            y1 = min(int(b["bbox"][1]) for b in row)
            x2 = max(int(b["bbox"][2]) for b in row)
            y2 = max(int(b["bbox"][3]) for b in row)
            best_bbox = (x1, y1, x2, y2)
    return best_bbox


def generate_annotated_report_preview(
    image_bytes: bytes,
    ocr_boxes: List[Dict[str, Any]],
    biomarkers: List[Any],
) -> str:
    """
    Render an annotated clinical audit PNG with:
      1. Top summary banner (biomarker count, abnormal count, average OCR confidence)
      2. Slate-blue word/line bounding boxes for all OCR detections
      3. High-contrast color-coded boxes + floating callout tags for matched biomarkers
      4. Bottom extracted-text audit strip listing parsed biomarkers and OCR rows
    Returns base64-encoded PNG string.
    """
    with Image.open(io.BytesIO(image_bytes)) as src:
        report_img = src.convert("RGB")

    rep_w, rep_h = report_img.size
    header_h = 64
    scale = max(1.0, rep_w / 1400.0)
    font_banner = _load_font(int(20 * scale))
    font_tag = _load_font(int(14 * scale))
    font_audit_hdr = _load_font(int(17 * scale))
    font_audit = _load_font(int(14 * scale))

    # Build audit strip lines
    parsed_lines: List[str] = []
    for b in biomarkers:
        name = _get_field(b, "test_name", "")
        val = _get_field(b, "value", "")
        unit = _get_field(b, "unit", "")
        ref_low = _get_field(b, "reference_low", None)
        ref_high = _get_field(b, "reference_high", None)
        flag = _get_field(b, "flag", "NORMAL")
        if ref_low is not None and ref_high is not None:
            ref_s = f"{ref_low} - {ref_high}"
        elif ref_high is not None:
            ref_s = f"< {ref_high}"
        elif ref_low is not None:
            ref_s = f"> {ref_low}"
        else:
            ref_s = "N/A"
        parsed_lines.append(f"[{flag}] {name} = {val} {unit}  (Ref: {ref_s})")

    rows = _group_boxes_into_rows(ocr_boxes)
    raw_row_lines = [" ".join(str(b.get("text", "")) for b in row).strip() for row in rows if row]

    line_h = int(22 * scale)
    audit_rows_to_show = max(len(parsed_lines), min(len(raw_row_lines), 16))
    audit_h = max(140, 70 + audit_rows_to_show * line_h + 24)

    canvas = Image.new("RGB", (rep_w, header_h + rep_h + audit_h), color=(255, 255, 255))
    canvas.paste(report_img, (0, header_h))
    draw = ImageDraw.Draw(canvas)

    # 1. Top Header Banner
    draw.rectangle([(0, 0), (rep_w, header_h)], fill=(15, 23, 42))
    total_bio = len(biomarkers)
    abnormal_count = sum(1 for b in biomarkers if _get_field(b, "flag", "NORMAL") != "NORMAL")
    confs = [float(b.get("confidence", 0.9)) for b in ocr_boxes if b.get("confidence") is not None]
    avg_conf = round((sum(confs) / len(confs)) * 100.0, 1) if confs else 0.0
    banner_text = (
        f"MedForge Spatial OCR Audit  |  Extracted Biomarkers: {total_bio}  |  "
        f"Abnormal Findings: {abnormal_count}  |  OCR Confidence: {avg_conf:.1f}% ({len(ocr_boxes)} tokens)"
    )
    draw.text((20, max(14, (header_h - int(22 * scale)) // 2)), banner_text, fill=(248, 250, 252), font=font_banner)

    # 2. Subtle Slate-Blue Bounding Boxes for all OCR words/lines
    for box in ocr_boxes:
        bbox = box.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        draw.rectangle([(x1, y1 + header_h), (x2, y2 + header_h)], outline=_SLATE_BLUE, width=1)

    # 3. High-Contrast Color-Coded Boxes + Floating Callout Tags for Biomarkers
    for b in biomarkers:
        row_bbox = _match_biomarker_to_row(b, rows)
        if not row_bbox:
            continue
        x1, y1, x2, y2 = row_bbox
        y1_off = y1 + header_h
        y2_off = y2 + header_h
        flag = str(_get_field(b, "flag", "NORMAL"))
        color = _FLAG_COLORS.get(flag, (5, 150, 105))

        pad = 4
        draw.rectangle(
            [(max(0, x1 - pad), max(header_h, y1_off - pad)), (min(rep_w - 1, x2 + pad), y2_off + pad)],
            outline=color,
            width=3,
        )

        tag_text = f"{_get_field(b, 'test_name', '')} = {_get_field(b, 'value', '')} {_get_field(b, 'unit', '')} [{flag}]"
        tb = draw.textbbox((0, 0), tag_text, font=font_tag)
        tw = tb[2] - tb[0] + 12
        th = tb[3] - tb[1] + 8
        tx = min(max(4, x1), max(4, rep_w - tw - 4))
        ty = max(header_h + 2, y1_off - th - 6)
        draw.rectangle([(tx, ty), (tx + tw, ty + th)], fill=color)
        draw.text((tx + 6, ty + 3), tag_text, fill=(255, 255, 255), font=font_tag)

    # 4. Bottom Extracted-Text Audit Strip
    audit_top = header_h + rep_h
    draw.rectangle([(0, audit_top), (rep_w, audit_top + audit_h)], fill=(248, 250, 252))
    draw.line([(0, audit_top), (rep_w, audit_top)], fill=(203, 213, 225), width=2)

    mid_x = rep_w // 2
    draw.text((20, audit_top + 14), "Parsed Biomarkers (Key = Value [Ref Range])", fill=(15, 23, 42), font=font_audit_hdr)
    draw.text((mid_x + 20, audit_top + 14), "Spatial Row-Aligned OCR Transcript", fill=(15, 23, 42), font=font_audit_hdr)

    y_cur = audit_top + 48
    for line in parsed_lines[:18]:
        draw.text((20, y_cur), line[:85], fill=(30, 41, 59), font=font_audit)
        y_cur += line_h

    y_cur = audit_top + 48
    for line in raw_row_lines[:18]:
        draw.text((mid_x + 20, y_cur), line[:85], fill=(71, 85, 105), font=font_audit)
        y_cur += line_h

    out_buf = io.BytesIO()
    canvas.save(out_buf, format="PNG")
    return base64.b64encode(out_buf.getvalue()).decode("ascii")
