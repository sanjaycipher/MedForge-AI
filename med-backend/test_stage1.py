"""Stage 1 verification test: synthetic multi-panel blood report -> strict JSON biomarkers."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import pymupdf
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from extractor import extract_lab_report
from main import app
from schemas import LabExtractionResult

EXPECTED_ROWS = [
    ("HbA1c", "Glycemic", 7.4, "%", 4.0, 5.6, "HIGH"),
    ("Hemoglobin", "CBC", 9.8, "g/dL", 13.5, 17.5, "LOW"),
    ("Ferritin", "Vitamins/Iron", 11.0, "ng/mL", 30.0, 400.0, "CRITICAL_LOW"),
    ("TSH", "Thyroid", 8.6, "uIU/mL", 0.4, 4.0, "CRITICAL_HIGH"),
    ("Potassium", "Electrolytes", 6.2, "mmol/L", 3.5, 5.1, "CRITICAL_HIGH"),
    ("LDL Cholesterol", "Lipid", 168.0, "mg/dL", None, 100.0, "CRITICAL_HIGH"),
    ("Creatinine", "Renal", 1.85, "mg/dL", 0.70, 1.30, "HIGH"),
    ("eGFR", "Renal", 38.0, "mL/min", 60.0, None, "CRITICAL_LOW"),
    ("Glucose", "Glycemic", 92.0, "mg/dL", 70.0, 99.0, "NORMAL"),
]


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_synthetic_report_png(output_path: Path) -> bytes:
    """Render a clean multi-panel clinical laboratory report PNG."""
    width, height = 1500, 980
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(34)
    header_font = _load_font(24)
    body_font = _load_font(22)

    draw.text((60, 40), "MEDFORGE CLINICAL DIAGNOSTICS - COMPREHENSIVE LAB REPORT", fill=(15, 23, 42), font=title_font)
    draw.text((60, 95), "Patient Age: 54    Sex: M    Report Date: 2026-11-28", fill=(30, 41, 59), font=header_font)
    draw.line([(60, 140), (1440, 140)], fill=(100, 116, 139), width=2)

    col_x = [60, 430, 620, 860, 1180]
    headers = ["Test Name", "Result", "Unit", "Reference Range", "Status"]
    for x, hdr in zip(col_x, headers):
        draw.text((x, 165), hdr, fill=(15, 23, 42), font=header_font)
    draw.line([(60, 205), (1440, 205)], fill=(148, 163, 184), width=2)

    y = 230
    for name, _cat, val, unit, ref_low, ref_high, flag in EXPECTED_ROWS:
        if ref_low is not None and ref_high is not None:
            ref_str = f"{ref_low} - {ref_high}"
        elif ref_high is not None:
            ref_str = f"< {ref_high}"
        else:
            ref_str = f"> {ref_low}"

        row_values = [name, f"{val}", unit, ref_str, flag]
        for x, text in zip(col_x, row_values):
            draw.text((x, y), text, fill=(15, 23, 42), font=body_font)
        y += 72

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    output_path.write_bytes(png_bytes)
    return png_bytes


def wrap_png_as_pdf(png_bytes: bytes) -> bytes:
    """Create a single-page PDF containing the synthetic lab report image."""
    doc = pymupdf.open()
    page = doc.new_page(width=792, height=612)
    page.insert_image(pymupdf.Rect(0, 0, 792, 612), stream=png_bytes)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def assert_extraction_matches(result: LabExtractionResult, source_label: str) -> None:
    """Assert 100% accuracy on demographics and all expected biomarkers."""
    assert result.patient_age == 54, f"[{source_label}] Expected age 54, got {result.patient_age}"
    assert result.patient_sex == "M", f"[{source_label}] Expected sex M, got {result.patient_sex}"
    assert result.report_date == "2026-11-28", f"[{source_label}] Expected date 2026-11-28, got {result.report_date}"
    assert result.extraction_confidence >= 0.7, f"[{source_label}] Low confidence: {result.extraction_confidence}"

    by_name: Dict[str, object] = {b.test_name.lower(): b for b in result.biomarkers}
    assert len(result.biomarkers) == len(EXPECTED_ROWS), (
        f"[{source_label}] Expected {len(EXPECTED_ROWS)} biomarkers, got {len(result.biomarkers)}: "
        f"{[b.test_name for b in result.biomarkers]}"
    )

    for name, cat, val, unit, ref_low, ref_high, flag in EXPECTED_ROWS:
        item = by_name.get(name.lower())
        assert item is not None, f"[{source_label}] Missing biomarker '{name}'"
        assert item.category == cat, f"[{source_label}] {name} category {item.category} != {cat}"
        assert abs(item.value - val) < 1e-6, f"[{source_label}] {name} value {item.value} != {val}"
        assert item.unit == unit, f"[{source_label}] {name} unit '{item.unit}' != '{unit}'"
        assert item.reference_low == ref_low, f"[{source_label}] {name} ref_low {item.reference_low} != {ref_low}"
        assert item.reference_high == ref_high, f"[{source_label}] {name} ref_high {item.reference_high} != {ref_high}"
        assert item.flag == flag, f"[{source_label}] {name} flag {item.flag} != {flag}"


def main() -> int:
    sample_png_path = Path(__file__).parent / "sample_lab_report.png"
    png_bytes = generate_synthetic_report_png(sample_png_path)
    pdf_bytes = wrap_png_as_pdf(png_bytes)

    print(f"Generated synthetic lab report: {sample_png_path}")

    # 1. Direct PNG extraction
    png_result = extract_lab_report(png_bytes, "sample_lab_report.png")
    assert_extraction_matches(png_result, "PNG direct")
    assert png_result.annotated_report_base64, "Missing annotated_report_base64"
    assert png_result.ocr_word_count > 0, "Expected ocr_word_count > 0"
    assert len(png_result.raw_ocr_lines) >= len(EXPECTED_ROWS), "Expected raw_ocr_lines >= EXPECTED_ROWS"
    annotated_out_path = Path(__file__).parent / "sample_annotated_lab.png"
    annotated_out_path.write_bytes(base64.b64decode(png_result.annotated_report_base64))
    print(f"[PASS] Direct PNG extraction verified ({len(EXPECTED_ROWS)}/{len(EXPECTED_ROWS)} biomarkers, 100% accuracy).")
    print(f"[PASS] Saved annotated preview: {annotated_out_path} ({png_result.ocr_word_count} OCR words).")

    # 2. Direct PDF extraction (PyMuPDF 300 DPI -> extractor)
    pdf_result = extract_lab_report(pdf_bytes, "sample_lab_report.pdf")
    assert_extraction_matches(pdf_result, "PDF direct")
    print(f"[PASS] Direct PDF extraction verified ({len(EXPECTED_ROWS)}/{len(EXPECTED_ROWS)} biomarkers, 100% accuracy).")

    # 3. FastAPI endpoint verification
    client = TestClient(app)
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    print("[PASS] GET /api/health -> 200 OK")

    upload_resp = client.post(
        "/api/extract-report",
        files={"file": ("sample_lab_report.png", png_bytes, "image/png")},
    )
    assert upload_resp.status_code == 200, upload_resp.text
    api_result = LabExtractionResult.model_validate(upload_resp.json())
    assert_extraction_matches(api_result, "POST /api/extract-report")
    assert api_result.annotated_report_base64, "API missing annotated_report_base64"
    print("[PASS] POST /api/extract-report -> 200 OK & 100% schema-validated accuracy.")

    summary_dump = api_result.model_dump()
    summary_dump["annotated_report_base64"] = f"<base64 PNG {len(api_result.annotated_report_base64)} chars>"
    print("\nExtracted JSON output:")
    print(json.dumps(summary_dump, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
