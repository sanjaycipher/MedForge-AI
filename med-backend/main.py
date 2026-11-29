"""FastAPI application for MedForge-AI (Stages 1-3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from biochem_engine import analyze_biochemistry
from extractor import SUPPORTED_EXTENSIONS, extract_lab_report
from rag_pharmacology import retrieve_clinical_guidelines
from schemas import LabExtractionResult
from synthesizer import ClinicalDiagnosisReport, synthesize_diagnosis

app = FastAPI(
    title="MedForge-AI Clinical Lab & Diagnostic Intelligence",
    version="0.3.0",
    description="Multimodal lab extraction, deterministic biochemistry guardrails, and Qdrant-grounded MedGemma synthesis.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FullDiagnosticResponse(BaseModel):
    filename: str
    extraction: LabExtractionResult
    biochemistry: Dict[str, Any]
    retrieved_guidelines: List[Dict[str, Any]]
    diagnosis: ClinicalDiagnosisReport


@app.get("/api/health")
async def health_check() -> dict[str, str]:
    """Service health endpoint."""
    return {"status": "ok", "service": "medforge-ai-backend", "stage": "4"}


@app.get("/api/sample-report")
async def get_sample_report() -> Response:
    """Return a sample abnormal multi-panel blood report PNG for instant demo testing."""
    sample_path = Path(__file__).parent / "sample_lab_report.png"
    if not sample_path.exists():
        from test_stage1 import generate_synthetic_report_png

        png_bytes = generate_synthetic_report_png(sample_path)
    else:
        png_bytes = sample_path.read_bytes()
    return Response(content=png_bytes, media_type="image/png")


@app.post("/api/extract-report", response_model=LabExtractionResult)
async def extract_report_endpoint(file: UploadFile = File(...)) -> LabExtractionResult:
    """Extract structured biomarkers from an uploaded PDF or image lab report."""
    filename = file.filename or "report.png"
    lower_name = filename.lower()
    if not any(lower_name.endswith(ext) for ext in SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type for '{filename}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        return extract_lab_report(file_bytes=file_bytes, filename=filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}") from exc


def _run_full_pipeline(file_bytes: bytes, filename: str) -> FullDiagnosticResponse:
    extraction = extract_lab_report(file_bytes=file_bytes, filename=filename)
    biochem = analyze_biochemistry(extraction)

    queries: List[str] = list(biochem.get("syndromes", []))
    for b in extraction.biomarkers:
        if b.flag != "NORMAL":
            queries.append(f"{b.flag.lower()} {b.test_name}")
    if not queries:
        queries = ["general metabolic health"]

    contra_drugs: List[str] = []
    for lock in biochem.get("drug_contraindications", []):
        if lock.get("severity") == "BLOCKED":
            contra_drugs.extend(lock.get("drugs", []))

    guidelines = retrieve_clinical_guidelines(queries, contra_drugs, top_k=6)
    diagnosis = synthesize_diagnosis(extraction, biochem, guidelines)

    return FullDiagnosticResponse(
        filename=filename,
        extraction=extraction,
        biochemistry=biochem,
        retrieved_guidelines=guidelines,
        diagnosis=diagnosis,
    )


@app.post("/api/diagnose-report", response_model=FullDiagnosticResponse)
async def diagnose_report_endpoint(file: UploadFile = File(...)) -> FullDiagnosticResponse:
    """End-to-end diagnostic pipeline: extract -> biochem -> Qdrant RAG -> MedGemma synthesis."""
    filename = file.filename or "report.png"
    lower_name = filename.lower()
    if not any(lower_name.endswith(ext) for ext in SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type for '{filename}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        return _run_full_pipeline(file_bytes=file_bytes, filename=filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Diagnostic pipeline failed: {exc}") from exc


@app.post("/api/diagnose-batch", response_model=List[FullDiagnosticResponse])
async def diagnose_batch_endpoint(files: List[UploadFile] = File(...)) -> List[FullDiagnosticResponse]:
    """Process multiple uploaded lab reports through the full diagnostic pipeline."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results: List[FullDiagnosticResponse] = []
    for upload in files:
        filename = upload.filename or "report.png"
        lower_name = filename.lower()
        if not any(lower_name.endswith(ext) for ext in SUPPORTED_EXTENSIONS):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type for '{filename}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        file_bytes = await upload.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail=f"Uploaded file '{filename}' is empty.")
        results.append(_run_full_pipeline(file_bytes=file_bytes, filename=filename))

    return results
