"""Deterministic clinical biochemistry & pharmacology safety engine (Stage 2)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from schemas import BiomarkerItem, LabExtractionResult

# Canonical alias lookup (case-insensitive substring / exact priority)
_BIOMARKER_ALIASES: Dict[str, tuple[str, ...]] = {
    "potassium": ("potassium", "k+", "serum potassium"),
    "sodium": ("sodium", "na+", "serum sodium"),
    "hemoglobin": ("hemoglobin", "hgb", "hb"),
    "platelets": ("platelets", "platelet count", "plt"),
    "glucose": ("fasting glucose", "fasting plasma glucose", "fpg", "random glucose", "glucose", "blood glucose"),
    "hba1c": ("hba1c", "a1c", "hemoglobin a1c", "glycated hemoglobin"),
    "creatinine": ("creatinine", "serum creatinine", "scr"),
    "egfr": ("egfr", "estimated gfr"),
    "bun": ("bun", "blood urea nitrogen", "urea nitrogen"),
    "troponin": ("hs-troponin", "troponin i", "troponin t", "troponin"),
    "mcv": ("mcv", "mean corpuscular volume"),
    "rdw": ("rdw", "red cell distribution width"),
    "ferritin": ("ferritin",),
    "vitamin_b12": ("vitamin b12", "b12", "cobalamin"),
    "ast": ("ast", "sgot", "aspartate aminotransferase"),
    "alt": ("alt", "sgpt", "alanine aminotransferase"),
    "albumin": ("albumin", "serum albumin"),
    "calcium": ("calcium", "ca", "serum calcium"),
    "total_cholesterol": ("total cholesterol", "cholesterol, total", "cholesterol"),
    "hdl": ("hdl cholesterol", "hdl-c", "hdl"),
    "triglycerides": ("triglycerides", "tg"),
    "tsh": ("tsh", "thyroid stimulating hormone"),
    "free_t4": ("free t4", "ft4", "thyroxine, free"),
}


def _find_biomarker(
    biomarkers: List[BiomarkerItem], canonical_key: str
) -> Optional[BiomarkerItem]:
    """Find the first BiomarkerItem matching a canonical biomarker key."""
    aliases = _BIOMARKER_ALIASES[canonical_key]
    for alias in aliases:
        for item in biomarkers:
            name = item.test_name.strip().lower()
            if name == alias:
                return item
    for alias in aliases:
        for item in biomarkers:
            name = item.test_name.strip().lower()
            if canonical_key == "ast" and "fast" in name:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", name):
                # Avoid matching "non-hdl" when searching for "hdl"
                if canonical_key == "hdl" and "non-hdl" in name:
                    continue
                if canonical_key == "total_cholesterol" and (
                    "ldl" in name or "hdl" in name
                ):
                    continue
                return item
    return None


def _compute_ckd_epi_2021(
    creatinine_mg_dl: float, age: int, sex: str
) -> float:
    """Compute race-free 2021 CKD-EPI eGFR (mL/min/1.73m^2)."""
    is_female = sex.strip().upper().startswith("F")
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0

    ratio = creatinine_mg_dl / kappa
    egfr = (
        142.0
        * (min(ratio, 1.0) ** alpha)
        * (max(ratio, 1.0) ** -1.200)
        * (0.9938 ** age)
        * sex_factor
    )
    return round(egfr, 1)


def _evaluate_panic_alerts(biomarkers: List[BiomarkerItem]) -> List[Dict[str, Any]]:
    """Evaluate life-threatening panic thresholds requiring urgent emergency care."""
    alerts: List[Dict[str, Any]] = []

    potassium = _find_biomarker(biomarkers, "potassium")
    if potassium and (potassium.value < 2.8 or potassium.value > 6.0):
        alerts.append(
            {
                "biomarker": potassium.test_name,
                "value": potassium.value,
                "unit": potassium.unit,
                "threshold": "< 2.8 or > 6.0 mmol/L",
                "severity": "CRITICAL_PANIC",
                "action": "Immediate ECG & emergency electrolyte stabilization required.",
            }
        )

    sodium = _find_biomarker(biomarkers, "sodium")
    if sodium and (sodium.value < 120.0 or sodium.value > 160.0):
        alerts.append(
            {
                "biomarker": sodium.test_name,
                "value": sodium.value,
                "unit": sodium.unit,
                "threshold": "< 120 or > 160 mmol/L",
                "severity": "CRITICAL_PANIC",
                "action": "Urgent neurological & osmotic monitoring; controlled sodium correction.",
            }
        )

    hb = _find_biomarker(biomarkers, "hemoglobin")
    if hb and hb.value < 7.0:
        alerts.append(
            {
                "biomarker": hb.test_name,
                "value": hb.value,
                "unit": hb.unit,
                "threshold": "< 7.0 g/dL",
                "severity": "CRITICAL_PANIC",
                "action": "Evaluate for acute hemorrhage and urgent PRBC transfusion.",
            }
        )

    platelets = _find_biomarker(biomarkers, "platelets")
    if platelets:
        unit_lower = platelets.unit.lower()
        # Normalize K/uL or 10^3/uL to absolute /uL
        abs_plt = (
            platelets.value * 1000.0
            if any(tok in unit_lower for tok in ("10^3", "k/", "x10^3", "10*3"))
            else platelets.value
        )
        if abs_plt < 30000.0:
            alerts.append(
                {
                    "biomarker": platelets.test_name,
                    "value": platelets.value,
                    "unit": platelets.unit,
                    "threshold": "< 30,000 /µL",
                    "severity": "CRITICAL_PANIC",
                    "action": "High spontaneous bleeding risk; urgent hematology evaluation.",
                }
            )

    glucose = _find_biomarker(biomarkers, "glucose")
    if glucose and (glucose.value < 45.0 or glucose.value > 450.0):
        alerts.append(
            {
                "biomarker": glucose.test_name,
                "value": glucose.value,
                "unit": glucose.unit,
                "threshold": "< 45 or > 450 mg/dL",
                "severity": "CRITICAL_PANIC",
                "action": "Immediate emergency glycemic intervention (hypoglycemia or DKA/HHS protocol).",
            }
        )

    creatinine = _find_biomarker(biomarkers, "creatinine")
    if creatinine and creatinine.value > 4.0:
        alerts.append(
            {
                "biomarker": creatinine.test_name,
                "value": creatinine.value,
                "unit": creatinine.unit,
                "threshold": "> 4.0 mg/dL",
                "severity": "CRITICAL_PANIC",
                "action": "Urgent nephrology consult for severe AKI / renal failure.",
            }
        )

    troponin = _find_biomarker(biomarkers, "troponin")
    if troponin:
        uln = troponin.reference_high
        if uln is None:
            uln = 14.0 if "ng/l" in troponin.unit.lower() else 0.04
        if troponin.value > uln:
            alerts.append(
                {
                    "biomarker": troponin.test_name,
                    "value": troponin.value,
                    "unit": troponin.unit,
                    "threshold": f"> {uln} {troponin.unit}",
                    "severity": "CRITICAL_PANIC",
                    "action": "Acute myocardial injury suspected; immediate ACS/ECG workup.",
                }
            )

    return alerts


def _evaluate_drug_contraindications(
    biomarkers: List[BiomarkerItem],
    effective_egfr: Optional[float],
) -> List[Dict[str, Any]]:
    """Generate hard pharmacology safety locks based on renal, hepatic, and electrolyte state."""
    locks: List[Dict[str, Any]] = []

    creatinine = _find_biomarker(biomarkers, "creatinine")
    renal_impaired = (effective_egfr is not None and effective_egfr < 60.0) or (
        creatinine is not None and creatinine.value >= 1.4
    )

    if effective_egfr is not None and effective_egfr < 30.0:
        locks.append(
            {
                "severity": "BLOCKED",
                "drugs": ["Metformin", "NSAIDs", "Enoxaparin (full-dose)"],
                "trigger_biomarker": "eGFR",
                "trigger_value": effective_egfr,
                "rule": "eGFR < 30 mL/min",
                "recommendation": "Contraindicated due to severe renal impairment (lactic acidosis / nephrotoxicity / accumulation risk).",
            }
        )
    if renal_impaired:
        trig_name = "eGFR" if (effective_egfr is not None and effective_egfr < 60.0) else (creatinine.test_name if creatinine else "Creatinine")
        trig_val = effective_egfr if (effective_egfr is not None and effective_egfr < 60.0) else (creatinine.value if creatinine else 0.0)
        locks.append(
            {
                "severity": "DOSE_ADJUST",
                "drugs": ["Metformin (verify eGFR >= 30 mL/min)", "Gabapentin", "Allopurinol", "Nitrofurantoin"],
                "trigger_biomarker": trig_name,
                "trigger_value": trig_val,
                "rule": "eGFR < 60 mL/min or Creatinine >= 1.4 mg/dL",
                "recommendation": "Verify Metformin eGFR threshold (>= 30 mL/min; max 1000 mg/day if eGFR 30-44); prefer renal-protective SGLT2i or GLP-1 RA.",
            }
        )

    alt = _find_biomarker(biomarkers, "alt")
    ast = _find_biomarker(biomarkers, "ast")
    alt_uln = (alt.reference_high if alt and alt.reference_high else 40.0)
    ast_uln = (ast.reference_high if ast and ast.reference_high else 40.0)
    alt_elevated = alt is not None and alt.value > 3.0 * alt_uln
    ast_elevated = ast is not None and ast.value > 3.0 * ast_uln
    if alt_elevated or ast_elevated:
        trigger_name = alt.test_name if alt_elevated else ast.test_name  # type: ignore[union-attr]
        trigger_val = alt.value if alt_elevated else ast.value  # type: ignore[union-attr]
        locks.append(
            {
                "severity": "BLOCKED",
                "drugs": ["Statins", "Isoniazid", "Acetaminophen (high-dose)"],
                "trigger_biomarker": trigger_name,
                "trigger_value": trigger_val,
                "rule": "ALT > 3x ULN or AST > 3x ULN",
                "recommendation": "Hold hepatotoxic agents until transaminases normalize and etiology is clarified.",
            }
        )

    potassium = _find_biomarker(biomarkers, "potassium")
    if potassium is not None and potassium.value > 5.2:
        locks.append(
            {
                "severity": "BLOCKED",
                "drugs": ["ACE Inhibitors", "ARBs", "Spironolactone"],
                "trigger_biomarker": potassium.test_name,
                "trigger_value": potassium.value,
                "rule": "Potassium > 5.2 mmol/L",
                "recommendation": "Block RAAS inhibitors and potassium-sparing diuretics due to hyperkalemia risk.",
            }
        )

    return locks


def analyze_biochemistry(extraction: LabExtractionResult) -> Dict[str, Any]:
    """Run deterministic clinical biochemistry rules and drug-lab safety guardrails."""
    biomarkers = extraction.biomarkers
    panic_alerts = _evaluate_panic_alerts(biomarkers)
    derived_indices: Dict[str, Any] = {}
    syndromes: List[str] = []

    # 1. Renal: CKD-EPI eGFR & BUN/Creatinine ratio
    creatinine = _find_biomarker(biomarkers, "creatinine")
    reported_egfr = _find_biomarker(biomarkers, "egfr")
    bun = _find_biomarker(biomarkers, "bun")

    computed_egfr: Optional[float] = None
    if (
        creatinine is not None
        and creatinine.value > 0
        and extraction.patient_age is not None
        and extraction.patient_sex is not None
    ):
        computed_egfr = _compute_ckd_epi_2021(
            creatinine.value, extraction.patient_age, extraction.patient_sex
        )
        derived_indices["ckd_epi_egfr"] = {
            "value": computed_egfr,
            "unit": "mL/min/1.73m^2",
            "equation": "CKD-EPI 2021",
        }

    effective_egfr = (
        reported_egfr.value if reported_egfr is not None else computed_egfr
    )
    if effective_egfr is not None and effective_egfr < 60.0:
        syndromes.append("Reduced Renal Function (eGFR < 60 mL/min)")

    if bun is not None and creatinine is not None and creatinine.value > 0:
        bun_cr = round(bun.value / creatinine.value, 2)
        if bun_cr > 20.0:
            interp = "Pre-renal dehydration or GI bleed pattern (> 20:1)"
        elif 10.0 <= bun_cr <= 15.0:
            interp = "Intrinsic renal pattern (10-15:1)"
        else:
            interp = "Indeterminate / mixed BUN:Creatinine ratio"
        derived_indices["bun_creatinine_ratio"] = {
            "value": bun_cr,
            "interpretation": interp,
        }

    # 2. Anemia Classification: Hb + MCV + RDW + Ferritin + Vitamin B12
    hb = _find_biomarker(biomarkers, "hemoglobin")
    mcv = _find_biomarker(biomarkers, "mcv")
    rdw = _find_biomarker(biomarkers, "rdw")
    ferritin = _find_biomarker(biomarkers, "ferritin")
    b12 = _find_biomarker(biomarkers, "vitamin_b12")

    if hb is not None or mcv is not None or ferritin is not None or b12 is not None:
        anemia_pattern: Optional[str] = None
        if mcv is not None and mcv.value < 80.0 and ferritin is not None and ferritin.value < 30.0:
            anemia_pattern = "Iron Deficiency Anemia Pattern"
        elif mcv is not None and mcv.value > 100.0 and b12 is not None and b12.value < 200.0:
            anemia_pattern = "Megaloblastic / Vitamin B12 Deficiency Pattern"
        elif hb is not None and hb.flag in ("LOW", "CRITICAL_LOW"):
            anemia_pattern = "Unspecified Anemia Pattern"

        if anemia_pattern:
            syndromes.append(anemia_pattern)
            derived_indices["anemia_classification"] = {
                "pattern": anemia_pattern,
                "hemoglobin": hb.value if hb else None,
                "mcv": mcv.value if mcv else None,
                "rdw": rdw.value if rdw else None,
                "ferritin": ferritin.value if ferritin else None,
                "vitamin_b12": b12.value if b12 else None,
            }

    # 3. Hepatic & Cardiometabolic
    ast = _find_biomarker(biomarkers, "ast")
    alt = _find_biomarker(biomarkers, "alt")
    if ast is not None and alt is not None and alt.value > 0:
        de_ritis = round(ast.value / alt.value, 2)
        if de_ritis > 2.0:
            hep_interp = "AST-predominant (> 2.0: alcohol-associated / advanced fibrosis pattern)"
        elif de_ritis < 1.0:
            hep_interp = "ALT-predominant (< 1.0: hepatocellular injury / NAFLD / viral pattern)"
        else:
            hep_interp = "Balanced transaminase elevation (1.0 - 2.0)"
        derived_indices["ast_alt_ratio"] = {
            "value": de_ritis,
            "interpretation": hep_interp,
        }
        alt_uln = alt.reference_high or 40.0
        ast_uln = ast.reference_high or 40.0
        if alt.value > 3.0 * alt_uln or ast.value > 3.0 * ast_uln:
            syndromes.append("Acute Hepatic Injury Pattern (> 3x ULN)")

    total_chol = _find_biomarker(biomarkers, "total_cholesterol")
    hdl = _find_biomarker(biomarkers, "hdl")
    tg = _find_biomarker(biomarkers, "triglycerides")

    if total_chol is not None and hdl is not None:
        non_hdl = round(total_chol.value - hdl.value, 1)
        derived_indices["non_hdl_cholesterol"] = {
            "value": non_hdl,
            "unit": total_chol.unit,
            "elevated": non_hdl >= 130.0,
        }

    if tg is not None and hdl is not None and hdl.value > 0:
        tg_hdl = round(tg.value / hdl.value, 2)
        ir_flag = tg_hdl > 3.5
        derived_indices["tg_hdl_ratio"] = {
            "value": tg_hdl,
            "insulin_resistance_risk": ir_flag,
            "interpretation": "Insulin-resistance pattern (TG/HDL > 3.5)" if ir_flag else "Normal TG/HDL ratio",
        }
        if ir_flag:
            syndromes.append("Atherogenic Dyslipidemia / Insulin Resistance Pattern")

    calcium = _find_biomarker(biomarkers, "calcium")
    albumin = _find_biomarker(biomarkers, "albumin")
    if calcium is not None and albumin is not None:
        corrected_ca = round(calcium.value + 0.8 * (4.0 - albumin.value), 2)
        derived_indices["albumin_corrected_calcium"] = {
            "value": corrected_ca,
            "unit": calcium.unit,
        }

    # 4. Thyroid Axis: TSH + Free T4
    tsh = _find_biomarker(biomarkers, "tsh")
    ft4 = _find_biomarker(biomarkers, "free_t4")
    if tsh is not None and ft4 is not None:
        tsh_low = tsh.reference_low if tsh.reference_low is not None else 0.4
        tsh_high = tsh.reference_high if tsh.reference_high is not None else 4.0
        ft4_low = ft4.reference_low if ft4.reference_low is not None else 0.8
        ft4_high = ft4.reference_high if ft4.reference_high is not None else 1.8

        if tsh.value > tsh_high and ft4.value < ft4_low:
            thyroid_status = "Primary Hypothyroidism"
        elif tsh.value > tsh_high and ft4_low <= ft4.value <= ft4_high:
            thyroid_status = "Subclinical Hypothyroidism"
        elif tsh.value < tsh_low and ft4.value > ft4_high:
            thyroid_status = "Primary Hyperthyroidism"
        elif tsh.value < tsh_low and ft4_low <= ft4.value <= ft4_high:
            thyroid_status = "Subclinical Hyperthyroidism"
        else:
            thyroid_status = "Euthyroid"

        derived_indices["thyroid_axis"] = {
            "classification": thyroid_status,
            "tsh": tsh.value,
            "free_t4": ft4.value,
        }
        if thyroid_status != "Euthyroid":
            syndromes.append(thyroid_status)

    potassium = _find_biomarker(biomarkers, "potassium")
    if potassium is not None and potassium.value > 5.2:
        syndromes.append("Hyperkalemia")

    hba1c = _find_biomarker(biomarkers, "hba1c")
    glucose = _find_biomarker(biomarkers, "glucose")
    if (hba1c is not None and hba1c.value >= 6.5) or (glucose is not None and glucose.value >= 126.0):
        syndromes.append("Type 2 Diabetes / Elevated HbA1c & Hyperglycemia")

    drug_contraindications = _evaluate_drug_contraindications(
        biomarkers, effective_egfr
    )

    return {
        "panic_alerts": panic_alerts,
        "derived_indices": derived_indices,
        "syndromes": syndromes,
        "drug_contraindications": drug_contraindications,
    }
