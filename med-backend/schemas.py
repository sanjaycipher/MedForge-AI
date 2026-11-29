"""Strict Pydantic v2 schemas for MedForge-AI Stage 1 lab extraction."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BiomarkerCategory = Literal[
    "CBC",
    "Renal",
    "Hepatic",
    "Lipid",
    "Thyroid",
    "Glycemic",
    "Cardiac",
    "Electrolytes",
    "Vitamins/Iron",
]

BiomarkerFlag = Literal[
    "LOW",
    "NORMAL",
    "HIGH",
    "CRITICAL_LOW",
    "CRITICAL_HIGH",
]

# Clinical panic/critical thresholds for common biomarkers when reference bounds
# alone do not capture immediate life-safety thresholds.
_CLINICAL_CRITICAL_THRESHOLDS: dict[str, tuple[Optional[float], Optional[float]]] = {
    "potassium": (2.8, 6.2),
    "k+": (2.8, 6.2),
    "sodium": (120.0, 160.0),
    "na+": (120.0, 160.0),
    "hemoglobin": (7.0, 20.0),
    "hb": (7.0, 20.0),
    "glucose": (45.0, 450.0),
    "platelets": (20.0, 1000.0),
    "calcium": (6.5, 13.0),
}


def compute_biomarker_flag(
    value: float,
    reference_low: Optional[float],
    reference_high: Optional[float],
    test_name: Optional[str] = None,
) -> BiomarkerFlag:
    """Compute clinical flag deterministically from value and reference interval."""
    has_clinical_threshold = False
    if test_name:
        key = test_name.strip().lower()
        for alias, (crit_low, crit_high) in _CLINICAL_CRITICAL_THRESHOLDS.items():
            if alias in key:
                has_clinical_threshold = True
                if crit_low is not None and value <= crit_low:
                    return "CRITICAL_LOW"
                if crit_high is not None and value >= crit_high:
                    return "CRITICAL_HIGH"
                break

    if reference_low is not None and value < reference_low:
        if not has_clinical_threshold and reference_low > 0 and value <= reference_low * 0.7:
            return "CRITICAL_LOW"
        return "LOW"

    if reference_high is not None and value > reference_high:
        if not has_clinical_threshold and reference_high > 0 and value >= reference_high * 1.5:
            return "CRITICAL_HIGH"
        return "HIGH"

    return "NORMAL"


class BiomarkerItem(BaseModel):
    """Single validated laboratory biomarker measurement."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    test_name: str = Field(..., min_length=1, description="Canonical or reported test name.")
    category: BiomarkerCategory = Field(..., description="Clinical panel category.")
    value: float = Field(..., description="Measured numeric result.")
    unit: str = Field(..., min_length=1, description="Measurement unit (e.g. g/dL, mEq/L).")
    reference_low: Optional[float] = Field(default=None, description="Lower reference bound.")
    reference_high: Optional[float] = Field(default=None, description="Upper reference bound.")
    flag: BiomarkerFlag = Field(default="NORMAL", description="Computed clinical range flag.")

    @model_validator(mode="after")
    def _recompute_flag(self) -> "BiomarkerItem":
        self.flag = compute_biomarker_flag(
            value=self.value,
            reference_low=self.reference_low,
            reference_high=self.reference_high,
            test_name=self.test_name,
        )
        return self


class LabExtractionResult(BaseModel):
    """Schema-validated laboratory report extraction output."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    patient_age: Optional[int] = Field(default=None, ge=0, le=130)
    patient_sex: Optional[str] = Field(default=None)
    report_date: Optional[str] = Field(default=None)
    biomarkers: List[BiomarkerItem] = Field(default_factory=list)
    extraction_confidence: float = Field(..., ge=0.0, le=1.0)
    annotated_report_base64: Optional[str] = Field(default=None)
    raw_ocr_lines: List[str] = Field(default_factory=list)
    ocr_word_count: int = Field(default=0, ge=0)

    @field_validator("patient_sex")
    @classmethod
    def _normalize_sex(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip().upper()
        if cleaned in {"M", "MALE"}:
            return "M"
        if cleaned in {"F", "FEMALE"}:
            return "F"
        return v.strip() or None
