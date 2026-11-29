"""Stage 3 end-to-end integration test: Qdrant RAG + Contraindication Filtering + /api/diagnose-report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from main import FullDiagnosticResponse, app
from rag_pharmacology import QDRANT_DB_PATH, retrieve_clinical_guidelines
from test_stage1 import generate_synthetic_report_png


def test_qdrant_rag_and_contraindication_filtering() -> None:
    guidelines = retrieve_clinical_guidelines(
        syndrome_queries=[
            "Chronic Kidney Disease & Hyperkalemia",
            "Dyslipidemia / High LDL Cholesterol",
        ],
        contraindications=["ACE Inhibitors", "ARBs", "Statins"],
        top_k=4,
    )
    assert QDRANT_DB_PATH.exists(), "Qdrant local DB directory was not created."
    assert len(guidelines) >= 2

    all_safe_drugs = " ".join(
        f"{a['generic_name']} {a['drug_class']}".lower()
        for g in guidelines
        for a in g["first_line_agents"]
    )
    assert "atorvastatin" not in all_safe_drugs, "Statins should have been filtered out!"
    assert "lisinopril" not in all_safe_drugs, "ACE Inhibitors/ARBs should have been filtered out!"
    assert "ezetimibe" in all_safe_drugs, "Non-statin Ezetimibe should remain available!"
    print("[PASS] Qdrant RAG indexed & contraindication filtering verified.")


def test_diagnose_report_endpoint() -> None:
    sample_png = Path(__file__).parent / "sample_lab_report.png"
    png_bytes = generate_synthetic_report_png(sample_png)

    client = TestClient(app)
    resp = client.post(
        "/api/diagnose-report",
        files={"file": ("sample_lab_report.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200, resp.text
    payload = FullDiagnosticResponse.model_validate(resp.json())

    # Verify full schema completeness
    assert len(payload.extraction.biomarkers) == 8
    assert len(payload.biochemistry["panic_alerts"]) >= 1  # Potassium 6.4 > 6.0
    assert payload.diagnosis.clinical_summary
    assert len(payload.diagnosis.pathophysiology_breakdown) >= 1
    assert len(payload.diagnosis.differential_diagnoses) >= 1
    assert len(payload.diagnosis.guideline_pharmacotherapy) >= 1
    assert len(payload.diagnosis.treatment_and_lifestyle_plan.nutrition) >= 1
    assert "licensed physician" in payload.diagnosis.medical_disclaimer.lower()

    # Verify Potassium > 5.2 blocked ACEi / ARBs / Spironolactone in final pharmacotherapy
    final_drugs = " ".join(
        f"{p.generic_name} {p.drug_class}".lower()
        for p in payload.diagnosis.guideline_pharmacotherapy
    )
    assert "lisinopril" not in final_drugs and "losartan" not in final_drugs
    assert "spironolactone" not in final_drugs

    # Verify batch endpoint as well
    batch_resp = client.post(
        "/api/diagnose-batch",
        files=[("files", ("sample_lab_report.png", png_bytes, "image/png"))],
    )
    assert batch_resp.status_code == 200, batch_resp.text
    assert len(batch_resp.json()) == 1

    print("[PASS] POST /api/diagnose-report & /api/diagnose-batch verified.")
    print(json.dumps(payload.diagnosis.model_dump(), indent=2)[:1200] + "\n...")


def main() -> int:
    test_qdrant_rag_and_contraindication_filtering()
    test_diagnose_report_endpoint()
    print("\nStage 3 integration tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
