"""Multimodal lab report extractor: PyMuPDF + Ollama Vision + OCR fallback."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf
import httpx
import cv2
import numpy as np
from PIL import Image

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None

from schemas import (
    BiomarkerCategory,
    BiomarkerItem,
    LabExtractionResult,
    compute_biomarker_flag,
)
from visualizer import generate_annotated_report_preview

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
PREFERRED_VISION_MODELS = (
    "hf.co/unsloth/medgemma-1.5-4b-it-GGUF:Q4_K_M",
    "medgemma1.5",
    "medgemma-1.5",
    "qwen2.5vl",
    "llama3.2-vision",
)
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}

SYSTEM_PROMPT = """You are a clinical laboratory data extraction engine.
Extract all laboratory test results from the provided lab report image(s) into a single strict JSON object.

CRITICAL RULES:
1. Preserve EXACT decimal values and digits as printed (e.g., 6.2 must NEVER become 62; 0.85 must NEVER become 85).
2. Extract reference_low and reference_high as floats when a range like "13.5 - 17.5" or "13.5-17.5" is shown. If only an upper bound like "< 100" or "<= 100" is shown, set reference_low to null and reference_high to 100.0. If only a lower bound like "> 60" or ">= 60" is shown, set reference_low to 60.0 and reference_high to null.
3. Map each test to one of these exact categories:
   "CBC", "Renal", "Hepatic", "Lipid", "Thyroid", "Glycemic", "Cardiac", "Electrolytes", "Vitamins/Iron"
4. Output ONLY valid JSON matching this schema:
{
  "patient_age": int or null,
  "patient_sex": "M" or "F" or null,
  "report_date": "YYYY-MM-DD" or string or null,
  "extraction_confidence": float between 0.0 and 1.0,
  "biomarkers": [
    {
      "test_name": string,
      "category": one of the 9 categories above,
      "value": float,
      "unit": string,
      "reference_low": float or null,
      "reference_high": float or null,
      "flag": "LOW" | "NORMAL" | "HIGH" | "CRITICAL_LOW" | "CRITICAL_HIGH"
    }
  ]
}
"""

_CATEGORY_KEYWORDS: List[Tuple[BiomarkerCategory, Tuple[str, ...]]] = [
    ("Glycemic", ("hba1c", "a1c", "glucose", "insulin", "fructosamine")),
    ("CBC", ("hemoglobin", "hb", "wbc", "rbc", "platelet", "hematocrit", "hct", "mcv", "mch", "mchc")),
    ("Vitamins/Iron", ("ferritin", "iron", "tibc", "transferrin", "vitamin d", "vitamin b12", "b12", "folate")),
    ("Thyroid", ("tsh", "free t4", "ft4", "free t3", "ft3", "t4", "t3", "thyroid")),
    ("Lipid", ("ldl", "hdl", "cholesterol", "triglyceride", "vldl", "non-hdl")),
    ("Renal", ("creatinine", "egfr", "bun", "urea", "uric acid", "cystatin")),
    ("Electrolytes", ("potassium", "sodium", "chloride", "bicarbonate", "co2", "calcium", "magnesium", "phosphate")),
    ("Hepatic", ("alt", "ast", "alp", "bilirubin", "albumin", "ggt", "total protein", "sgpt", "sgot")),
    ("Cardiac", ("troponin", "bnp", "nt-probnp", "ck-mb", "hs-crp", "crp")),
]

_VALID_CATEGORIES = {
    "CBC",
    "Renal",
    "Hepatic",
    "Lipid",
    "Thyroid",
    "Glycemic",
    "Cardiac",
    "Electrolytes",
    "Vitamins/Iron",
}


def infer_category(test_name: str) -> BiomarkerCategory:
    """Map a biomarker name to one of the 9 supported clinical categories."""
    lowered = test_name.strip().lower()
    for category, keywords in _CATEGORY_KEYWORDS:
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", lowered) or kw in lowered:
                return category
    return "CBC"


def render_input_to_png_bytes(
    file_bytes: bytes, filename: str
) -> Tuple[List[bytes], List[List[Dict[str, Any]]]]:
    """
    Convert uploaded PDF (300 DPI) or image bytes into:
      - list of PNG byte buffers (one per page)
      - list of native PDF word bounding-box lists (empty list per page for raster images)
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        try:
            pages: List[bytes] = []
            native_word_pages: List[List[Dict[str, Any]]] = []
            scale = 300.0 / 72.0
            mat = pymupdf.Matrix(scale, scale)
            for page in doc:
                pix = page.get_pixmap(matrix=mat, alpha=False)
                pages.append(pix.tobytes("png"))

                raw_words = page.get_text("words") or []
                page_boxes: List[Dict[str, Any]] = []
                for w in raw_words:
                    x0, y0, x1, y1, word_text = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip()
                    if not word_text:
                        continue
                    page_boxes.append(
                        {
                            "bbox": [max(0, int(x0 * scale) - 6), int(y0 * scale), int(x1 * scale) + 6, int(y1 * scale)],
                            "text": word_text,
                            "confidence": 0.99,
                        }
                    )
                native_word_pages.append(page_boxes)

            if not pages:
                raise ValueError("PDF contains no renderable pages.")
            return pages, native_word_pages
        finally:
            doc.close()

    with Image.open(io.BytesIO(file_bytes)) as img:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return [buf.getvalue()], [[]]


def _select_ollama_model(client: httpx.Client) -> Optional[str]:
    """Return the highest-priority available Ollama vision model, or None if offline."""
    try:
        resp = client.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2.0)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
    except Exception:
        return None

    for preferred in PREFERRED_VISION_MODELS:
        for installed in models:
            if installed == preferred or installed.startswith(f"{preferred}:") or preferred in installed:
                return installed
    return None


def _extract_json_block(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from model output, stripping optional markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    return json.loads(cleaned)


def _call_ollama_vision(
    png_pages: List[bytes],
    row_transcript: str = "",
) -> Optional[Tuple[Dict[str, Any], str]]:
    """Call local Ollama vision model with both image(s) and spatial row-aligned OCR transcript."""
    timeout_sec = float(os.getenv("OLLAMA_TIMEOUT", "180"))
    try:
        with httpx.Client(timeout=timeout_sec) as client:
            model = _select_ollama_model(client)
            if not model:
                return None

            b64_images = [base64.b64encode(p).decode("ascii") for p in png_pages]
            user_prompt = "Extract all patient metadata and laboratory biomarkers from this report."
            if row_transcript.strip():
                user_prompt += (
                    "\n\nRow-aligned spatial OCR transcript (use this to preserve exact decimals and columns):\n"
                    f"{row_transcript}"
                )

            payload = {
                "model": model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": user_prompt,
                        "images": b64_images,
                    },
                ],
            }
            resp = client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            return _extract_json_block(content), model
    except Exception:
        return None


_rapidocr_engine = None


def _get_rapidocr():
    global _rapidocr_engine
    if _rapidocr_engine is None and RapidOCR is not None:
        _rapidocr_engine = RapidOCR()
    return _rapidocr_engine


def _preprocess_for_ocr(png_bytes: bytes) -> np.ndarray:
    """Apply grayscale, adaptive CLAHE (for low-contrast scans), deskewing, and gentle sharpening."""
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Unable to decode image for OCR preprocessing.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Apply CLAHE only when image contrast is low (e.g., thermal prints / phone photos)
    if float(np.std(gray)) < 55.0:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
    else:
        enhanced = gray

    # Deskew if slight rotation is detected (0.5° to 12.0°)
    try:
        _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) > 200:
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            if 0.5 <= abs(angle) <= 12.0:
                h, w = enhanced.shape
                M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
                enhanced = cv2.warpAffine(
                    enhanced, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
    except Exception:
        pass

    # Gentle adaptive sharpening for blurry scans
    if float(np.std(gray)) < 55.0:
        blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
        enhanced = cv2.addWeighted(enhanced, 1.3, blurred, -0.3, 0)
    # Pad 6 px horizontally so leading/trailing digits near edges are never clipped
    enhanced = cv2.copyMakeBorder(enhanced, 0, 0, 6, 6, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def _ocr_with_rapidocr(png_bytes: bytes) -> List[Dict[str, Any]]:
    """Run RapidOCR on preprocessed image and return spatial word/line bounding boxes."""
    engine = _get_rapidocr()
    if engine is None:
        return []
    try:
        pre_img = _preprocess_for_ocr(png_bytes)
        result, _ = engine(pre_img)
        boxes: List[Dict[str, Any]] = []
        if not result:
            return boxes
        for item in result:
            poly, text, conf = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            xs = [float(p[0]) - 6.0 for p in poly]
            ys = [float(p[1]) for p in poly]
            boxes.append(
                {
                    "bbox": [max(0, int(min(xs)) - 6), int(min(ys)), int(max(xs)) + 6, int(max(ys))],
                    "text": text,
                    "confidence": conf,
                }
            )
        return boxes
    except Exception:
        return []


def _reconstruct_spatial_rows(
    ocr_boxes: List[Dict[str, Any]],
    y_tolerance: float = 12.0,
) -> List[str]:
    """Group OCR boxes into horizontal Y-bands (y_tolerance=12 px) sorted left-to-right."""
    if not ocr_boxes:
        return []
    enriched = []
    for box in ocr_boxes:
        x1, y1, x2, y2 = [float(v) for v in box["bbox"]]
        yc = (y1 + y2) * 0.5
        enriched.append((yc, x1, box))
    enriched.sort(key=lambda t: (t[0], t[1]))

    rows: List[List[Dict[str, Any]]] = []
    cur_row: List[Dict[str, Any]] = []
    row_y: Optional[float] = None
    for yc, _x1, box in enriched:
        x1, y1, x2, y2 = [float(v) for v in box["bbox"]]
        tol = max(y_tolerance, (y2 - y1) * 0.45)
        if row_y is None or abs(yc - row_y) <= tol:
            cur_row.append(box)
            if row_y is None:
                row_y = yc
        else:
            cur_row.sort(key=lambda b: float(b["bbox"][0]))
            rows.append(cur_row)
            cur_row = [box]
            row_y = yc
    if cur_row:
        cur_row.sort(key=lambda b: float(b["bbox"][0]))
        rows.append(cur_row)

    return [" ".join(str(b["text"]).strip() for b in r if str(b["text"]).strip()) for r in rows if r]


def _ocr_with_pytesseract(png_bytes: bytes) -> Optional[str]:
    """Attempt OCR with pytesseract if tesseract binary is installed."""
    try:
        import pytesseract

        with Image.open(io.BytesIO(png_bytes)) as img:
            return pytesseract.image_to_string(img, config="--psm 6")
    except Exception:
        return None


def _ocr_with_windows_winrt(png_bytes: bytes) -> Optional[str]:
    """Fallback OCR on Windows 10/11 using built-in Windows.Media.Ocr via PowerShell."""
    if os.name != "nt":
        return None

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(png_bytes)
            tmp_path = tmp.name

        escaped = tmp_path.replace("'", "''")
        ps_script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]

function Await-WinRT($WinRtTask, $ResultType) {{
    $asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
        $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1
    }})[0].MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait()
    return $netTask.Result
}}

$file = Await-WinRT ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{escaped}')) ([Windows.Storage.StorageFile])
$stream = Await-WinRT ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$result = Await-WinRT ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$words = @()
foreach ($line in $result.Lines) {{
    foreach ($w in $line.Words) {{
        $words += [PSCustomObject]@{{
            Text = $w.Text
            X = [double]$w.BoundingRect.X
            Y = [double]$w.BoundingRect.Y + ([double]$w.BoundingRect.Height / 2.0)
            H = [double]$w.BoundingRect.Height
        }}
    }}
}}
$sorted = $words | Sort-Object Y, X
$rows = @()
$currentRow = @()
$rowY = $null
foreach ($w in $sorted) {{
    $tol = [Math]::Max(14.0, $w.H * 0.75)
    if ($null -eq $rowY -or [Math]::Abs($w.Y - $rowY) -le $tol) {{
        $currentRow += $w
        if ($null -eq $rowY) {{ $rowY = $w.Y }}
    }} else {{
        $rows += (($currentRow | Sort-Object X | ForEach-Object {{ $_.Text }}) -join ' ')
        $currentRow = @($w)
        $rowY = $w.Y
    }}
}}
if ($currentRow.Count -gt 0) {{
    $rows += (($currentRow | Sort-Object X | ForEach-Object {{ $_.Text }}) -join ' ')
}}
$rows -join "`n"
"""
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout
        return None
    except Exception:
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _ocr_page_spatial(
    png_bytes: bytes,
    native_boxes: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Extract spatial OCR boxes & row-aligned lines:
      1. Native PDF word boxes (if >= 5 words)
      2. RapidOCR on preprocessed image
      3. pytesseract / Windows WinRT OCR text fallback
    """
    if native_boxes and len(native_boxes) >= 5:
        return _reconstruct_spatial_rows(native_boxes, y_tolerance=12.0), native_boxes

    rapid_boxes = _ocr_with_rapidocr(png_bytes)
    if rapid_boxes:
        return _reconstruct_spatial_rows(rapid_boxes, y_tolerance=12.0), rapid_boxes

    text = _ocr_with_pytesseract(png_bytes)
    if text and text.strip():
        return [ln.strip() for ln in text.splitlines() if ln.strip()], []
    text = _ocr_with_windows_winrt(png_bytes)
    if text and text.strip():
        return [ln.strip() for ln in text.splitlines() if ln.strip()], []
    raise RuntimeError(
        "No OCR backend succeeded. Ensure rapidocr-onnxruntime, Ollama vision, or Tesseract is available."
    )


def _parse_reference_range(ref_text: str) -> Tuple[Optional[float], Optional[float]]:
    """Parse reference range strings such as '13.5 - 17.5', '< 100', or '> 60'."""
    cleaned = ref_text.strip()
    range_match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:[-–to]+|\s)\s*(-?\d+(?:\.\d+)?)", cleaned, re.IGNORECASE)
    if range_match:
        return float(range_match.group(1)), float(range_match.group(2))

    upper_match = re.search(r"(?:<=|<|up to)\s*(-?\d+(?:\.\d+)?)", cleaned, re.IGNORECASE)
    if upper_match:
        return None, float(upper_match.group(1))

    lower_match = re.search(r"(?:>=|>)\s*(-?\d+(?:\.\d+)?)", cleaned, re.IGNORECASE)
    if lower_match:
        return float(lower_match.group(1)), None

    return None, None


def _parse_ocr_text_to_dict(full_text: str) -> Dict[str, Any]:
    """Parse OCR text lines into a raw LabExtractionResult-compatible dictionary."""
    age_match = re.search(r"Age\s*[:/]\s*(\d{1,3})", full_text, re.IGNORECASE)
    sex_match = re.search(r"(?:Sex|Gender)\s*[:/]\s*(Male|Female|M|F)(?=\b|Report|Date|\s|$)", full_text, re.IGNORECASE)
    date_match = re.search(
        r"(?:Report\s*Date|Date)\s*[:/]\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})",
        full_text,
        re.IGNORECASE,
    )

    biomarkers: List[Dict[str, Any]] = []
    # Match rows: Test Name [: | whitespace] Value Unit Reference Range [Optional Flag]
    row_pattern = re.compile(
        r"^(?P<name>[A-Za-z][A-Za-z0-9\s/\-\(\)\+]{1,42}?)\s*[:\|]?\s+"
        r"(?P<value>\d+(?:\.\d+)?)\s+"
        r"(?P<unit>[A-Za-z%/\^\d\.\u00b5\u03bc]+(?:/[A-Za-z0-9\^\.\u00b5\u03bc]+)*)\s+"
        r"(?P<ref>(?:(?:<=|>=|<|>)\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?))"
        r"(?:\s+(?:LOW|HIGH|NORMAL|CRITICAL[_\s]LOW|CRITICAL[_\s]HIGH|L|H))?\s*$",
        re.IGNORECASE,
    )

    for raw_line in full_text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        if any(hdr in line.lower() for hdr in ("test name", "reference range", "patient", "laboratory")):
            if not re.search(r"\d+\.\d+", line):
                continue

        match = row_pattern.match(line)
        if not match:
            continue

        test_name = match.group("name").strip(" :|-")
        value = float(match.group("value"))
        unit = match.group("unit").strip()
        if unit == "mlU/L":
            unit = "mIU/L"
        elif unit == "ulU/mL":
            unit = "uIU/mL"
        elif unit == "7p/6":
            unit = "g/dL"
        ref_low, ref_high = _parse_reference_range(match.group("ref"))

        biomarkers.append(
            {
                "test_name": test_name,
                "category": infer_category(test_name),
                "value": value,
                "unit": unit,
                "reference_low": ref_low,
                "reference_high": ref_high,
                "flag": compute_biomarker_flag(value, ref_low, ref_high, test_name),
            }
        )

    confidence = 0.88 if biomarkers else 0.2
    return {
        "patient_age": int(age_match.group(1)) if age_match else None,
        "patient_sex": sex_match.group(1) if sex_match else None,
        "report_date": date_match.group(1) if date_match else None,
        "biomarkers": biomarkers,
        "extraction_confidence": confidence,
    }


def _sanitize_and_validate(raw: Dict[str, Any]) -> LabExtractionResult:
    """Normalize raw dictionary fields and validate strictly via LabExtractionResult."""
    sanitized_items: List[BiomarkerItem] = []
    for row in raw.get("biomarkers", []):
        test_name = str(row.get("test_name", "")).strip()
        if not test_name:
            continue

        raw_cat = str(row.get("category", "")).strip()
        category: BiomarkerCategory = raw_cat if raw_cat in _VALID_CATEGORIES else infer_category(test_name)  # type: ignore[assignment]

        value = float(row["value"])
        unit = str(row.get("unit", "")).strip() or "unit"
        ref_low = float(row["reference_low"]) if row.get("reference_low") is not None else None
        ref_high = float(row["reference_high"]) if row.get("reference_high") is not None else None

        sanitized_items.append(
            BiomarkerItem(
                test_name=test_name,
                category=category,
                value=value,
                unit=unit,
                reference_low=ref_low,
                reference_high=ref_high,
                flag=compute_biomarker_flag(value, ref_low, ref_high, test_name),
            )
        )

    confidence = float(raw.get("extraction_confidence", 0.85 if sanitized_items else 0.0))
    confidence = max(0.0, min(1.0, confidence))

    return LabExtractionResult(
        patient_age=int(raw["patient_age"]) if raw.get("patient_age") is not None else None,
        patient_sex=raw.get("patient_sex"),
        report_date=raw.get("report_date"),
        biomarkers=sanitized_items,
        extraction_confidence=confidence,
    )


def extract_lab_report(file_bytes: bytes, filename: str) -> LabExtractionResult:
    """Ingest a PDF or image lab report and return schema-validated LabExtractionResult with visual audit."""
    png_pages, native_word_pages = render_input_to_png_bytes(file_bytes, filename)

    all_ocr_lines: List[str] = []
    all_page_boxes: List[List[Dict[str, Any]]] = []
    for page_png, native_boxes in zip(png_pages, native_word_pages):
        try:
            page_lines, page_boxes = _ocr_page_spatial(page_png, native_boxes)
        except Exception:
            page_lines, page_boxes = [], []
        all_ocr_lines.extend(page_lines)
        all_page_boxes.append(page_boxes)

    row_transcript = "\n".join(all_ocr_lines)
    word_count = sum(len(str(b.get("text", "")).split()) for page_b in all_page_boxes for b in page_b)
    if word_count == 0 and all_ocr_lines:
        word_count = sum(len(ln.split()) for ln in all_ocr_lines)

    ollama_result = _call_ollama_vision(png_pages, row_transcript=row_transcript)
    if ollama_result is not None:
        raw_dict, _model_name = ollama_result
        sanitized = _sanitize_and_validate(raw_dict)
    else:
        if not row_transcript.strip():
            raise RuntimeError(
                "No OCR backend succeeded. Start Ollama with medgemma1.5/qwen2.5vl/llama3.2-vision or check RapidOCR."
            )
        raw_dict = _parse_ocr_text_to_dict(row_transcript)
        sanitized = _sanitize_and_validate(raw_dict)

    first_page_boxes = all_page_boxes[0] if all_page_boxes else []
    annotated_b64 = generate_annotated_report_preview(
        image_bytes=png_pages[0],
        ocr_boxes=first_page_boxes,
        biomarkers=sanitized.biomarkers,
    )

    return sanitized.model_copy(
        update={
            "annotated_report_base64": annotated_b64,
            "raw_ocr_lines": all_ocr_lines,
            "ocr_word_count": word_count,
        }
    )
