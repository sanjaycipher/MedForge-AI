"""Stage 2 unit tests: deterministic biochemistry engine & pharmacology safety locks."""

from __future__ import annotations

import sys

from biochem_engine import analyze_biochemistry
from schemas import BiomarkerItem, LabExtractionResult


def test_iron_deficiency_anemia_profile() -> None:
    extraction = LabExtractionResult(
        patient_age=32,
        patient_sex="F",
        report_date="2026-11-28",
        extraction_confidence=0.95,
        biomarkers=[
            BiomarkerItem(test_name="Hemoglobin", category="CBC", value=8.8, unit="g/dL", reference_low=12.0, reference_high=15.5),
            BiomarkerItem(test_name="MCV", category="CBC", value=69.5, unit="fL", reference_low=80.0, reference_high=100.0),
            BiomarkerItem(test_name="RDW", category="CBC", value=17.8, unit="%", reference_low=11.5, reference_high=14.5),
            BiomarkerItem(test_name="Ferritin", category="Vitamins/Iron", value=9.0, unit="ng/mL", reference_low=30.0, reference_high=200.0),
            BiomarkerItem(test_name="Vitamin B12", category="Vitamins/Iron", value=420.0, unit="pg/mL", reference_low=200.0, reference_high=900.0),
        ],
    )
    res = analyze_biochemistry(extraction)
    assert res["panic_alerts"] == []
    assert res["derived_indices"]["anemia_classification"]["pattern"] == "Iron Deficiency Anemia Pattern"
    assert "Iron Deficiency Anemia Pattern" in res["syndromes"]
    assert res["drug_contraindications"] == []
    print("[PASS] Profile 1: Iron Deficiency Anemia")


def test_diabetic_nephropathy_hyperkalemia_profile() -> None:
    extraction = LabExtractionResult(
        patient_age=64,
        patient_sex="M",
        report_date="2026-11-28",
        extraction_confidence=0.94,
        biomarkers=[
            BiomarkerItem(test_name="Creatinine", category="Renal", value=3.2, unit="mg/dL", reference_low=0.7, reference_high=1.3),
            BiomarkerItem(test_name="BUN", category="Renal", value=42.0, unit="mg/dL", reference_low=7.0, reference_high=20.0),
            BiomarkerItem(test_name="Potassium", category="Electrolytes", value=6.2, unit="mmol/L", reference_low=3.5, reference_high=5.1),
            BiomarkerItem(test_name="Glucose", category="Glycemic", value=248.0, unit="mg/dL", reference_low=70.0, reference_high=99.0),
        ],
    )
    res = analyze_biochemistry(extraction)

    # Panic alert for K+ > 6.0
    assert any(a["biomarker"] == "Potassium" for a in res["panic_alerts"])
    # CKD-EPI eGFR computed < 30
    egfr_val = res["derived_indices"]["ckd_epi_egfr"]["value"]
    assert egfr_val < 30.0, f"Expected eGFR < 30, got {egfr_val}"
    assert res["derived_indices"]["bun_creatinine_ratio"]["value"] == 13.12

    # Contraindication locks: Metformin/NSAIDs/Enoxaparin BLOCKED, Gabapentin/Allopurinol/Nitrofurantoin DOSE_ADJUST, ACEi/ARBs/Spironolactone BLOCKED
    blocked_drugs = {d for lock in res["drug_contraindications"] if lock["severity"] == "BLOCKED" for d in lock["drugs"]}
    adjust_drugs = {d for lock in res["drug_contraindications"] if lock["severity"] == "DOSE_ADJUST" for d in lock["drugs"]}
    assert {"Metformin", "NSAIDs", "Enoxaparin (full-dose)"}.issubset(blocked_drugs)
    assert {"ACE Inhibitors", "ARBs", "Spironolactone"}.issubset(blocked_drugs)
    assert {"Gabapentin", "Allopurinol", "Nitrofurantoin"}.issubset(adjust_drugs)
    print("[PASS] Profile 2: Diabetic Nephropathy with Hyperkalemia")


def test_primary_hypothyroidism_profile() -> None:
    extraction = LabExtractionResult(
        patient_age=45,
        patient_sex="F",
        report_date="2026-11-28",
        extraction_confidence=0.96,
        biomarkers=[
            BiomarkerItem(test_name="TSH", category="Thyroid", value=18.4, unit="mIU/L", reference_low=0.4, reference_high=4.0),
            BiomarkerItem(test_name="Free T4", category="Thyroid", value=0.45, unit="ng/dL", reference_low=0.8, reference_high=1.8),
            BiomarkerItem(test_name="Total Cholesterol", category="Lipid", value=255.0, unit="mg/dL", reference_low=None, reference_high=200.0),
            BiomarkerItem(test_name="HDL", category="Lipid", value=42.0, unit="mg/dL", reference_low=40.0, reference_high=None),
            BiomarkerItem(test_name="Triglycerides", category="Lipid", value=210.0, unit="mg/dL", reference_low=None, reference_high=150.0),
        ],
    )
    res = analyze_biochemistry(extraction)
    assert res["derived_indices"]["thyroid_axis"]["classification"] == "Primary Hypothyroidism"
    assert "Primary Hypothyroidism" in res["syndromes"]
    assert res["derived_indices"]["non_hdl_cholesterol"]["value"] == 213.0
    assert res["derived_indices"]["tg_hdl_ratio"]["value"] == 5.0
    assert res["derived_indices"]["tg_hdl_ratio"]["insulin_resistance_risk"] is True
    print("[PASS] Profile 3: Primary Hypothyroidism & Cardiometabolic Indices")


def test_acute_hepatic_injury_profile() -> None:
    extraction = LabExtractionResult(
        patient_age=51,
        patient_sex="M",
        report_date="2026-11-28",
        extraction_confidence=0.93,
        biomarkers=[
            BiomarkerItem(test_name="ALT", category="Hepatic", value=310.0, unit="U/L", reference_low=7.0, reference_high=40.0),
            BiomarkerItem(test_name="AST", category="Hepatic", value=186.0, unit="U/L", reference_low=10.0, reference_high=40.0),
            BiomarkerItem(test_name="Albumin", category="Hepatic", value=2.5, unit="g/dL", reference_low=3.5, reference_high=5.0),
            BiomarkerItem(test_name="Calcium", category="Electrolytes", value=7.8, unit="mg/dL", reference_low=8.5, reference_high=10.5),
            BiomarkerItem(test_name="Platelets", category="CBC", value=24.0, unit="10^3/uL", reference_low=150.0, reference_high=450.0),
        ],
    )
    res = analyze_biochemistry(extraction)
    assert res["derived_indices"]["ast_alt_ratio"]["value"] == 0.6
    assert res["derived_indices"]["albumin_corrected_calcium"]["value"] == 9.0
    assert "Acute Hepatic Injury Pattern (> 3x ULN)" in res["syndromes"]
    assert any(a["biomarker"] == "Platelets" for a in res["panic_alerts"])
    blocked_drugs = {d for lock in res["drug_contraindications"] if lock["severity"] == "BLOCKED" for d in lock["drugs"]}
    assert {"Statins", "Isoniazid", "Acetaminophen (high-dose)"}.issubset(blocked_drugs)
    print("[PASS] Profile 4: Acute Hepatic Injury & Corrected Calcium")


def main() -> int:
    test_iron_deficiency_anemia_profile()
    test_diabetic_nephropathy_hyperkalemia_profile()
    test_primary_hypothyroidism_profile()
    test_acute_hepatic_injury_profile()
    print("\nAll Stage 2 biochemistry & safety guardrail tests passed (4/4 profiles).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
