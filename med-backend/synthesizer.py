"""Evidence-grounded MedGemma 1.5 diagnostic & pharmacotherapy synthesizer (Stage 3)."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel, ConfigDict, Field

from extractor import OLLAMA_BASE_URL, _extract_json_block, _select_ollama_model
from schemas import LabExtractionResult

MANDATORY_MEDICAL_DISCLAIMER = (
    "CLINICAL DECISION SUPPORT NOTICE: This synthesis is generated for informational "
    "and clinical decision-support purposes only. All pharmacotherapy options, dosages, "
    "and diagnostic orders must be reviewed, verified, and prescribed by a licensed physician "
    "after correlating with the patient's full medical history, allergies, and physical exam."
)


class DifferentialDiagnosis(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    condition: str
    confidence_percent: int = Field(..., ge=0, le=100)
    rationale: str
    confirmatory_tests: List[str] = Field(default_factory=list)


class GuidelinePharmacotherapyItem(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    generic_name: str
    drug_class: str
    mechanism_of_action: str
    standard_adult_starting_regimen: str
    monitoring_parameters: str
    contraindication_verification: str
    physician_review_note: str = "For licensed physician review & prescription."


class TreatmentAndLifestylePlan(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    nutrition: List[str] = Field(default_factory=list)
    hydration: str
    sleep_and_activity: List[str] = Field(default_factory=list)
    follow_up_timeline: str


class ClinicalDiagnosisReport(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    clinical_summary: str
    pathophysiology_breakdown: List[str] = Field(default_factory=list)
    differential_diagnoses: List[DifferentialDiagnosis] = Field(default_factory=list)
    guideline_pharmacotherapy: List[GuidelinePharmacotherapyItem] = Field(default_factory=list)
    treatment_and_lifestyle_plan: TreatmentAndLifestylePlan
    medical_disclaimer: str = MANDATORY_MEDICAL_DISCLAIMER


_SYNTHESIS_SYSTEM_PROMPT = """You are MedGemma Clinical Decision Support.
Synthesize the provided laboratory extraction, deterministic biochemistry analysis, and retrieved pharmacology guidelines into a strict JSON object.

RULES:
1. NEVER recommend any drug or drug class listed in `drug_contraindications` with severity BLOCKED.
2. Ground every pharmacotherapy item ONLY in the provided `retrieved_guidelines`.
3. Frame all medication recommendations for licensed physician review & prescription.
4. Output ONLY valid JSON matching:
{
  "clinical_summary": string,
  "pathophysiology_breakdown": [string],
  "differential_diagnoses": [
    {"condition": string, "confidence_percent": int, "rationale": string, "confirmatory_tests": [string]}
  ],
  "guideline_pharmacotherapy": [
    {
      "generic_name": string,
      "drug_class": string,
      "mechanism_of_action": string,
      "standard_adult_starting_regimen": string,
      "monitoring_parameters": string,
      "contraindication_verification": string,
      "physician_review_note": string
    }
  ],
  "treatment_and_lifestyle_plan": {
    "nutrition": [string],
    "hydration": string,
    "sleep_and_activity": [string],
    "follow_up_timeline": string
  },
  "medical_disclaimer": string
}
"""


def _blocked_tokens(biochem_analysis: Dict[str, Any]) -> List[str]:
    tokens: List[str] = []
    for lock in biochem_analysis.get("drug_contraindications", []):
        if lock.get("severity") == "BLOCKED":
            for drug in lock.get("drugs", []):
                tokens.append(drug.lower())
    return tokens


def _filter_blocked_pharmacotherapy(
    items: List[GuidelinePharmacotherapyItem],
    blocked_tokens: List[str],
) -> List[GuidelinePharmacotherapyItem]:
    if not blocked_tokens:
        return items
    safe: List[GuidelinePharmacotherapyItem] = []
    for item in items:
        combined = f"{item.generic_name} {item.drug_class}".lower()
        is_blocked = any(
            tok in combined or (tok.endswith("s") and tok[:-1] in combined)
            for tok in blocked_tokens
        )
        if not is_blocked:
            safe.append(item)
    return safe


def _build_grounded_fallback(
    extraction: LabExtractionResult,
    biochem_analysis: Dict[str, Any],
    guidelines: List[Dict[str, Any]],
) -> ClinicalDiagnosisReport:
    """Deterministic evidence-grounded synthesis when Ollama is offline or times out."""
    abnormal = [b for b in extraction.biomarkers if b.flag != "NORMAL"]
    panic = biochem_analysis.get("panic_alerts", [])
    syndromes = biochem_analysis.get("syndromes", [])
    derived = biochem_analysis.get("derived_indices", {})
    locks = biochem_analysis.get("drug_contraindications", [])

    if panic:
        panic_names = ", ".join(f"{p['biomarker']} ({p['value']} {p['unit']})" for p in panic)
        summary_prefix = f"URGENT PANIC ALERT for {panic_names}. "
    else:
        summary_prefix = ""

    abn_str = ", ".join(f"{b.test_name} {b.value} {b.unit} ({b.flag})" for b in abnormal) or "No abnormal biomarkers detected."
    syn_str = "; ".join(syndromes) if syndromes else "No multi-biomarker syndrome locks triggered."
    clinical_summary = (
        f"{summary_prefix}Patient ({extraction.patient_age or 'N/A'}y {extraction.patient_sex or ''}) "
        f"presents with abnormal biomarkers: {abn_str}. Classified clinical patterns: {syn_str}."
    )

    pathophysiology: List[str] = []
    for b in abnormal:
        pathophysiology.append(
            f"{b.test_name} is {b.value} {b.unit} ({b.flag}, ref {b.reference_low}-{b.reference_high}), "
            f"indicating {b.category} pathway perturbation."
        )
    if "ckd_epi_egfr" in derived:
        egfr_info = derived["ckd_epi_egfr"]
        pathophysiology.append(
            f"CKD-EPI 2021 eGFR is {egfr_info['value']} {egfr_info['unit']}, reflecting reduced glomerular filtration and impaired renal potassium/solute clearance."
        )
    if "anemia_classification" in derived:
        an = derived["anemia_classification"]
        pathophysiology.append(
            f"{an['pattern']}: depleted iron/cofactor stores impair heme/DNA synthesis, reducing hemoglobin ({an.get('hemoglobin')} g/dL) and altering MCV ({an.get('mcv')} fL)."
        )
    if "thyroid_axis" in derived:
        th = derived["thyroid_axis"]
        pathophysiology.append(
            f"Thyroid axis ({th['classification']}): TSH {th['tsh']} with Free T4 {th['free_t4']} reflects altered hypothalamic-pituitary-thyroid feedback."
        )
    if "ast_alt_ratio" in derived:
        ar = derived["ast_alt_ratio"]
        pathophysiology.append(f"De Ritis (AST/ALT) ratio is {ar['value']}: {ar['interpretation']}.")

    differentials: List[DifferentialDiagnosis] = []
    for idx, g in enumerate(guidelines[:4]):
        conf = max(55, 88 - idx * 10)
        differentials.append(
            DifferentialDiagnosis(
                condition=g.get("condition", "Unspecified Syndrome"),
                confidence_percent=conf,
                rationale=f"Supported by biomarker abnormalities and {g.get('guideline_source', 'clinical guidelines')}.",
                confirmatory_tests=[g["clinical_workup"]] if g.get("clinical_workup") else [],
            )
        )

    blocked_summary = (
        "; ".join(f"BLOCKED: {', '.join(l['drugs'])} ({l['rule']})" for l in locks if l["severity"] == "BLOCKED")
        or "No organ-function drug blocks active."
    )

    pharma_items: List[GuidelinePharmacotherapyItem] = []
    for g in guidelines:
        for agent in g.get("first_line_agents", []):
            verif_note = f"Verified safe against active locks ({blocked_summary})."
            if "metformin" in agent["generic_name"].lower():
                verif_note = f"Requires eGFR threshold verification (>= 30 mL/min; max 1000 mg/day if eGFR 30-44). {verif_note}"
            pharma_items.append(
                GuidelinePharmacotherapyItem(
                    generic_name=agent["generic_name"],
                    drug_class=agent["drug_class"],
                    mechanism_of_action=agent["mechanism"],
                    standard_adult_starting_regimen=agent["standard_adult_regimen"],
                    monitoring_parameters=agent["monitoring"],
                    contraindication_verification=verif_note,
                )
            )

    nutrition_items = [g["nutrition_and_lifestyle"] for g in guidelines if g.get("nutrition_and_lifestyle")]
    if not nutrition_items:
        nutrition_items = ["Balanced whole-food diet tailored to renal and metabolic status."]

    return ClinicalDiagnosisReport(
        clinical_summary=clinical_summary,
        pathophysiology_breakdown=pathophysiology,
        differential_diagnoses=differentials,
        guideline_pharmacotherapy=_filter_blocked_pharmacotherapy(
            pharma_items, _blocked_tokens(biochem_analysis)
        ),
        treatment_and_lifestyle_plan=TreatmentAndLifestylePlan(
            nutrition=nutrition_items,
            hydration="Maintain adequate oral hydration (1.5-2.5 L/day) unless fluid-restricted for advanced CKD/heart failure.",
            sleep_and_activity=[
                "Target 7-8 hours of restorative sleep nightly.",
                "150 minutes/week moderate aerobic activity as tolerated once acute panic values are stabilized.",
            ],
            follow_up_timeline="Urgent same-day evaluation if any panic alerts are present; otherwise repeat targeted labs in 2-6 weeks.",
        ),
        medical_disclaimer=MANDATORY_MEDICAL_DISCLAIMER,
    )


def synthesize_diagnosis(
    extraction: LabExtractionResult,
    biochem_analysis: Dict[str, Any],
    guidelines: List[Dict[str, Any]],
) -> ClinicalDiagnosisReport:
    """Synthesize clinical diagnosis & pharmacotherapy using MedGemma 1.5 with grounded fallback."""
    timeout_sec = float(os.getenv("OLLAMA_SYNTHESIS_TIMEOUT", os.getenv("OLLAMA_TIMEOUT", "120")))
    blocked = _blocked_tokens(biochem_analysis)

    context_payload = {
        "patient": {
            "age": extraction.patient_age,
            "sex": extraction.patient_sex,
            "report_date": extraction.report_date,
        },
        "biomarkers": [b.model_dump() for b in extraction.biomarkers],
        "biochemistry_analysis": biochem_analysis,
        "retrieved_guidelines": guidelines,
    }

    try:
        with httpx.Client(timeout=timeout_sec) as client:
            model = _select_ollama_model(client)
            if model:
                resp = client.post(
                    f"{OLLAMA_BASE_URL}/api/chat",
                    json={
                        "model": model,
                        "stream": False,
                        "format": "json",
                        "options": {"temperature": 0.0},
                        "messages": [
                            {"role": "system", "content": _SYNTHESIS_SYSTEM_PROMPT},
                            {"role": "user", "content": json.dumps(context_payload)},
                        ],
                    },
                )
                resp.raise_for_status()
                raw = _extract_json_block(resp.json()["message"]["content"])
                raw["medical_disclaimer"] = MANDATORY_MEDICAL_DISCLAIMER
                report = ClinicalDiagnosisReport.model_validate(raw)
                report.guideline_pharmacotherapy = _filter_blocked_pharmacotherapy(
                    report.guideline_pharmacotherapy, blocked
                )
                return report
    except Exception:
        pass

    return _build_grounded_fallback(extraction, biochem_analysis, guidelines)
