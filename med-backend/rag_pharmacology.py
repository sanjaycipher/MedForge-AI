"""Local Qdrant clinical pharmacology & guideline RAG (Stage 3)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

QDRANT_DB_PATH = Path(__file__).parent / "qdrant_clinical_db"
COLLECTION_NAME = "clinical_pharmacology_guidelines"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Verified clinical treatment monographs grounded in standard guidelines.
CLINICAL_MONOGRAPHS: List[Dict[str, Any]] = [
    {
        "id": "iron_deficiency_anemia",
        "condition": "Iron Deficiency Anemia",
        "keywords": ["iron deficiency anemia", "low hemoglobin", "low ferritin", "microcytic anemia", "low mcv"],
        "guideline_source": "ASH / BSH Iron Deficiency Anemia Guidelines",
        "first_line_agents": [
            {
                "generic_name": "Ferrous Sulfate / Ferrous Bisglycinate",
                "drug_class": "Oral Iron Supplement",
                "mechanism": "Replenishes elemental iron for hemoglobin synthesis and erythropoiesis.",
                "standard_adult_regimen": "325 mg Ferrous Sulfate (65 mg elemental iron) once daily or every other day on an empty stomach; co-administer with Vitamin C (250-500 mg) to enhance non-heme iron absorption.",
                "monitoring": "Retest CBC & reticulocyte count in 2-4 weeks; recheck Ferritin in 8-12 weeks (target > 50-100 ng/mL).",
                "contraindication_tags": ["iron overload", "hemochromatosis"],
            }
        ],
        "clinical_workup": "Evaluate occult GI blood loss (fecal immunochemical test, upper/lower endoscopy in adults > 50 or post-menopausal women) and celiac serology.",
        "nutrition_and_lifestyle": "Increase heme iron (lean red meat, poultry, fish) and non-heme iron (lentils, spinach) paired with Vitamin C; separate iron doses by 2 hours from tea, coffee, calcium, and PPIs.",
    },
    {
        "id": "vitamin_b12_deficiency",
        "condition": "Vitamin B12 / Megaloblastic Anemia",
        "keywords": ["vitamin b12 deficiency", "megaloblastic anemia", "macrocytic anemia", "high mcv", "low b12"],
        "guideline_source": "BSH Cobalamin & Folate Guidelines",
        "first_line_agents": [
            {
                "generic_name": "Cyanocobalamin / Methylcobalamin",
                "drug_class": "Vitamin B12 Replacement",
                "mechanism": "Cofactor for methionine synthase and methylmalonyl-CoA mutase required for DNA synthesis and myelin integrity.",
                "standard_adult_regimen": "Oral 1,000-2,000 mcg daily (high-dose oral bypasses intrinsic factor via passive diffusion) OR IM 1,000 mcg 3x/week for 2 weeks then monthly if severe neurologic symptoms or malabsorption.",
                "monitoring": "Reticulocyte response at 7-10 days; CBC and serum B12/homocysteine/MMA at 4-8 weeks.",
                "contraindication_tags": ["cobalt hypersensitivity"],
            }
        ],
        "clinical_workup": "Check intrinsic factor antibodies, parietal cell antibodies, methylmalonic acid (MMA), and folate levels before initiating empiric folate.",
        "nutrition_and_lifestyle": "Include B12-rich foods (fish, eggs, dairy, fortified cereals); long-term Metformin or PPI users require periodic B12 surveillance.",
    },
    {
        "id": "dyslipidemia_high_ldl",
        "condition": "Dyslipidemia / Elevated LDL Cholesterol",
        "keywords": ["dyslipidemia", "high ldl", "hypercholesterolemia", "atherogenic dyslipidemia", "non-hdl", "tg/hdl"],
        "guideline_source": "ACC/AHA Multisociety Cholesterol Guideline",
        "first_line_agents": [
            {
                "generic_name": "Atorvastatin / Rosuvastatin",
                "drug_class": "Statins (HMG-CoA Reductase Inhibitor)",
                "mechanism": "Inhibits hepatic HMG-CoA reductase, upregulating hepatic LDL receptors and accelerating LDL-C clearance.",
                "standard_adult_regimen": "Moderate-intensity: Atorvastatin 10-20 mg or Rosuvastatin 5-10 mg once daily; High-intensity (LDL >= 190 or high ASCVD risk): Atorvastatin 40-80 mg or Rosuvastatin 20-40 mg daily.",
                "monitoring": "Repeat fasting lipid panel in 4-12 weeks; baseline ALT/AST and check CK if myalgias occur.",
                "contraindication_tags": ["statins", "active liver disease", "alt > 3x uln", "ast > 3x uln"],
            },
            {
                "generic_name": "Ezetimibe",
                "drug_class": "Cholesterol Absorption Inhibitor",
                "mechanism": "Inhibits NPC1L1 sterol transporter in the small intestine brush border, reducing intestinal cholesterol absorption.",
                "standard_adult_regimen": "10 mg orally once daily (useful non-statin option when Statins are contraindicated or for add-on LDL lowering).",
                "monitoring": "Repeat lipid panel in 4-12 weeks.",
                "contraindication_tags": [],
            },
        ],
        "clinical_workup": "Calculate 10-year ASCVD risk, screen secondary causes (TSH, HbA1c, eGFR/urine albumin), and consider Lp(a) if premature CAD history.",
        "nutrition_and_lifestyle": "Mediterranean or DASH dietary pattern: saturated fat < 7% of calories, soluble fiber 10-25 g/day (oats, psyllium, legumes), 150 min/week aerobic exercise.",
    },
    {
        "id": "type2_diabetes_hyperglycemia",
        "condition": "Type 2 Diabetes / Elevated HbA1c & Hyperglycemia",
        "keywords": ["type 2 diabetes", "elevated hba1c", "hyperglycemia", "insulin resistance", "high glucose"],
        "guideline_source": "ADA Standards of Care in Diabetes",
        "first_line_agents": [
            {
                "generic_name": "Metformin XR",
                "drug_class": "Biguanide",
                "mechanism": "Decreases hepatic gluconeogenesis and improves peripheral insulin sensitivity via AMPK activation.",
                "standard_adult_regimen": "Start 500 mg XR once daily with evening meal; titrate by 500 mg weekly up to 1,000-2,000 mg/day as tolerated. Contraindicated if eGFR < 30 mL/min.",
                "monitoring": "HbA1c every 3 months until at goal; annual eGFR and Vitamin B12.",
                "contraindication_tags": ["metformin", "egfr < 30"],
            },
            {
                "generic_name": "Empagliflozin / Dapagliflozin",
                "drug_class": "SGLT2 Inhibitor",
                "mechanism": "Inhibits renal SGLT2 in the proximal tubule, promoting glucosuria and intraglomerular pressure reduction.",
                "standard_adult_regimen": "Empagliflozin 10 mg or Dapagliflozin 10 mg once daily in the morning (renal-protective first-line option down to eGFR >= 20 mL/min).",
                "monitoring": "Check BMP/eGFR 2-4 weeks after initiation; counsel on hydration and genital mycotic infection hygiene.",
                "contraindication_tags": ["dka", "type 1 diabetes"],
            },
            {
                "generic_name": "Semaglutide / Dulaglutide",
                "drug_class": "GLP-1 Receptor Agonist",
                "mechanism": "Enhances glucose-dependent insulin secretion, suppresses glucagon, and provides proven cardiorenal protection in CKD.",
                "standard_adult_regimen": "Semaglutide 0.25 mg SC weekly x 4 weeks then 0.5-1 mg weekly (or Dulaglutide 0.75-1.5 mg SC weekly); no renal dose adjustment required.",
                "monitoring": "Monitor GI tolerance, HbA1c every 3 months, and renal function.",
                "contraindication_tags": ["medullary thyroid carcinoma", "men2"],
            },
        ],
        "clinical_workup": "Confirm with HbA1c >= 6.5% or repeat fasting plasma glucose >= 126 mg/dL; obtain urine albumin-to-creatinine ratio (uACR) and dilated eye exam.",
        "nutrition_and_lifestyle": "Low-glycemic, high-fiber whole foods; eliminate sugar-sweetened beverages; 150 min/week moderate aerobic + resistance training; 5-10% weight reduction if overweight.",
    },
    {
        "id": "hypothyroidism",
        "condition": "Primary & Subclinical Hypothyroidism",
        "keywords": ["primary hypothyroidism", "subclinical hypothyroidism", "high tsh", "low free t4", "hypothyroidism"],
        "guideline_source": "ATA Guidelines for Treatment of Hypothyroidism",
        "first_line_agents": [
            {
                "generic_name": "Levothyroxine",
                "drug_class": "Synthetic T4 Thyroid Hormone",
                "mechanism": "Exogenous L-thyroxine converted peripherally to active T3, restoring metabolic rate and negative feedback on pituitary TSH.",
                "standard_adult_regimen": "Full replacement ~1.6 mcg/kg/day (typical 50-100 mcg daily) in healthy adults; start low (25-50 mcg/day) in elderly or CAD patients. Take with water 30-60 min before breakfast.",
                "monitoring": "Recheck TSH and Free T4 in 6 weeks after initiation or any dose adjustment; separate by 4 hours from calcium, iron, and antacids.",
                "contraindication_tags": ["uncorrected adrenal insufficiency", "thyrotoxicosis"],
            }
        ],
        "clinical_workup": "Check anti-TPO antibodies to confirm autoimmune Hashimoto thyroiditis; review lipid panel (hypothyroidism elevates LDL).",
        "nutrition_and_lifestyle": "Consistent daily timing on an empty stomach; avoid taking simultaneously with soy, high-fiber supplements, iron, or calcium.",
    },
    {
        "id": "hyperuricemia_gout",
        "condition": "Hyperuricemia / Gout",
        "keywords": ["hyperuricemia", "gout", "high uric acid", "urate"],
        "guideline_source": "ACR Guideline for Management of Gout",
        "first_line_agents": [
            {
                "generic_name": "Allopurinol",
                "drug_class": "Xanthine Oxidase Inhibitor",
                "mechanism": "Inhibits xanthine oxidase, blocking conversion of hypoxanthine/xanthine to uric acid.",
                "standard_adult_regimen": "Start 100 mg once daily (50 mg/day if eGFR < 60 mL/min); titrate every 2-5 weeks to target serum urate < 6.0 mg/dL.",
                "monitoring": "Serum urate every 2-4 weeks during titration; renal function and hypersensitivity rash surveillance.",
                "contraindication_tags": ["hla-b*5801 positive"],
            },
            {
                "generic_name": "Febuxostat",
                "drug_class": "Non-purine Xanthine Oxidase Inhibitor",
                "mechanism": "Selectively inhibits xanthine oxidase without requiring renal dose reduction in mild-to-moderate CKD.",
                "standard_adult_regimen": "40 mg once daily (increase to 80 mg if serum urate > 6.0 mg/dL after 2 weeks).",
                "monitoring": "Serum urate and hepatic transaminases.",
                "contraindication_tags": ["azathioprine", "mercaptopurine"],
            },
        ],
        "clinical_workup": "Assess renal function (eGFR), screen for metabolic syndrome, and consider HLA-B*5801 testing in high-risk ancestry.",
        "nutrition_and_lifestyle": "Limit high-purine organ meats/shellfish, beer/spirits, and high-fructose corn syrup; maintain >= 2 L/day hydration and include low-fat dairy/cherries.",
    },
    {
        "id": "vitamin_d_deficiency",
        "condition": "Vitamin D Deficiency",
        "keywords": ["vitamin d deficiency", "low vitamin d", "25-oh vitamin d", "hypovitaminosis d"],
        "guideline_source": "Endocrine Society Clinical Practice Guideline",
        "first_line_agents": [
            {
                "generic_name": "Cholecalciferol (Vitamin D3)",
                "drug_class": "Vitamin D Analog",
                "mechanism": "Converted to calcidiol and calcitriol to enhance intestinal calcium and phosphate absorption.",
                "standard_adult_regimen": "Loading: 60,000 IU once weekly (or 6,000 IU daily) for 8 weeks, followed by maintenance 1,000-2,000 IU daily with a fat-containing meal.",
                "monitoring": "Recheck serum 25-OH Vitamin D and serum calcium in 8-12 weeks (target 30-50 ng/mL).",
                "contraindication_tags": ["hypercalcemia", "hypervitaminosis d"],
            }
        ],
        "clinical_workup": "Check serum calcium, phosphorus, PTH, and alkaline phosphatase if severe deficiency (< 12 ng/mL) or bone pain.",
        "nutrition_and_lifestyle": "Take with the largest meal containing healthy fats; include fortified dairy/plant milks, fatty fish, and safe midday sunlight exposure.",
    },
    {
        "id": "ckd_electrolyte_imbalance",
        "condition": "Chronic Kidney Disease & Electrolyte Imbalances (Hyperkalemia / Reduced eGFR)",
        "keywords": ["chronic kidney disease", "reduced renal function", "hyperkalemia", "high potassium", "high creatinine", "low egfr", "diabetic nephropathy"],
        "guideline_source": "KDIGO CKD & Electrolyte Management Guidelines",
        "first_line_agents": [
            {
                "generic_name": "Lisinopril / Losartan",
                "drug_class": "ACE Inhibitors / ARBs",
                "mechanism": "Dilates efferent glomerular arteriole, lowering intraglomerular pressure and proteinuria.",
                "standard_adult_regimen": "Start low and titrate for renoprotection ONLY when Potassium <= 5.0-5.2 mmol/L. Strictly HOLD/BLOCK if Potassium > 5.2 mmol/L.",
                "monitoring": "Check BMP (Creatinine, eGFR, Potassium) within 1-2 weeks of initiation or dose change.",
                "contraindication_tags": ["ace inhibitors", "arbs", "potassium > 5.2", "hyperkalemia"],
            },
            {
                "generic_name": "Sodium Zirconium Cyclosilicate / Patiromer",
                "drug_class": "Oral Potassium Binder",
                "mechanism": "Selectively exchanges potassium in the GI tract for excretion, lowering serum potassium safely.",
                "standard_adult_regimen": "Sodium Zirconium Cyclosilicate 10 g TID for up to 48 hours (acute/subacute), then 5-10 g once daily maintenance if persistent hyperkalemia.",
                "monitoring": "Serial serum potassium, ECG if K+ > 6.0 mmol/L, and serum magnesium (with Patiromer).",
                "contraindication_tags": ["bowel obstruction"],
            },
        ],
        "clinical_workup": "Obtain 12-lead ECG immediately if K+ > 5.5-6.0 mmol/L; check urine albumin-to-creatinine ratio (uACR), renal ultrasound, and review all nephrotoxic/K+-raising drugs (NSAIDs, K+-sparing diuretics).",
        "nutrition_and_lifestyle": "Low-potassium renal diet (< 2,000 mg/day: limit bananas, potatoes, tomatoes, orange juice), sodium restriction (< 2,000 mg/day), avoid NSAIDs and salt substitutes (KCl).",
    },
]

_MODEL_CACHE: Optional[SentenceTransformer] = None
_CLIENT_CACHE: Optional[QdrantClient] = None


def _get_embedder() -> SentenceTransformer:
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _MODEL_CACHE


def _get_qdrant_client() -> QdrantClient:
    global _CLIENT_CACHE
    if _CLIENT_CACHE is None:
        QDRANT_DB_PATH.mkdir(parents=True, exist_ok=True)
        _CLIENT_CACHE = QdrantClient(path=str(QDRANT_DB_PATH))
    return _CLIENT_CACHE


def ensure_indexed() -> QdrantClient:
    """Initialize local Qdrant collection and index all clinical monographs if needed."""
    client = _get_qdrant_client()
    embedder = _get_embedder()

    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION_NAME not in existing:
        dim = embedder.get_sentence_embedding_dimension()
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    # Always upsert so monograph updates (e.g. renal-safe GLP-1 RA) take effect immediately
    if True:
        points: List[PointStruct] = []
        for idx, doc in enumerate(CLINICAL_MONOGRAPHS):
            agent_summary = "; ".join(
                f"{a['generic_name']} ({a['drug_class']}): {a['standard_adult_regimen']}"
                for a in doc["first_line_agents"]
            )
            embed_text = (
                f"{doc['condition']}. Keywords: {', '.join(doc['keywords'])}. "
                f"Treatments: {agent_summary}. Workup: {doc['clinical_workup']}"
            )
            vec = embedder.encode(embed_text, normalize_embeddings=True).tolist()
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc["id"]))
            points.append(PointStruct(id=point_id, vector=vec, payload=doc))

        client.upsert(collection_name=COLLECTION_NAME, points=points)

    return client


def _is_agent_contraindicated(
    agent: Dict[str, Any], contraindication_tokens: List[str]
) -> bool:
    """Return True if an agent matches any active drug/class contraindication lock."""
    if not contraindication_tokens:
        return False

    haystack = " ".join(
        [
            agent.get("generic_name", ""),
            agent.get("drug_class", ""),
            " ".join(agent.get("contraindication_tags", [])),
        ]
    ).lower()

    for token in contraindication_tokens:
        tok = token.strip().lower()
        if not tok:
            continue
        if tok in haystack:
            return True
        # Handle plural/singular variants (e.g. "statins" vs "statin", "ace inhibitors")
        if tok.endswith("s") and tok[:-1] in haystack:
            return True
    return False


def retrieve_clinical_guidelines(
    syndrome_queries: Sequence[str],
    contraindications: Sequence[str],
    top_k: int = 4,
) -> List[Dict[str, Any]]:
    """Retrieve matching monographs from local Qdrant and filter out contraindicated drugs."""
    if not syndrome_queries:
        return []

    client = ensure_indexed()
    embedder = _get_embedder()

    combined_query = " ; ".join(q for q in syndrome_queries if q.strip())
    query_vec = embedder.encode(combined_query, normalize_embeddings=True).tolist()

    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=min(top_k, len(CLINICAL_MONOGRAPHS)),
    ).points

    contra_tokens = [c.strip().lower() for c in contraindications if c and c.strip()]
    results: List[Dict[str, Any]] = []

    for hit in hits:
        payload = dict(hit.payload or {})
        raw_agents = payload.get("first_line_agents", [])
        safe_agents: List[Dict[str, Any]] = []
        filtered_out: List[str] = []

        for agent in raw_agents:
            if _is_agent_contraindicated(agent, contra_tokens):
                filtered_out.append(f"{agent['generic_name']} ({agent['drug_class']})")
            else:
                safe_agents.append(agent)

        results.append(
            {
                "id": payload.get("id"),
                "condition": payload.get("condition"),
                "guideline_source": payload.get("guideline_source"),
                "relevance_score": round(float(hit.score), 4),
                "first_line_agents": safe_agents,
                "filtered_contraindicated_agents": filtered_out,
                "clinical_workup": payload.get("clinical_workup"),
                "nutrition_and_lifestyle": payload.get("nutrition_and_lifestyle"),
            }
        )

    # Guarantee glycemic monograph is surfaced whenever diabetes/HbA1c/hyperglycemia is queried
    q_lower = combined_query.lower()
    if any(tok in q_lower for tok in ("type 2 diabetes", "hba1c", "hyperglycemia", "high glucose")):
        if not any(r.get("id") == "type2_diabetes_hyperglycemia" for r in results):
            dm_doc = next((m for m in CLINICAL_MONOGRAPHS if m.get("id") == "type2_diabetes_hyperglycemia"), None)
            if dm_doc is not None:
                safe_agents = [a for a in dm_doc.get("first_line_agents", []) if not _is_agent_contraindicated(a, contra_tokens)]
                filtered_out = [
                    f"{a['generic_name']} ({a['drug_class']})"
                    for a in dm_doc.get("first_line_agents", [])
                    if _is_agent_contraindicated(a, contra_tokens)
                ]
                results.append(
                    {
                        "id": dm_doc.get("id"),
                        "condition": dm_doc.get("condition"),
                        "guideline_source": dm_doc.get("guideline_source"),
                        "relevance_score": 0.85,
                        "first_line_agents": safe_agents,
                        "filtered_contraindicated_agents": filtered_out,
                        "clinical_workup": dm_doc.get("clinical_workup"),
                        "nutrition_and_lifestyle": dm_doc.get("nutrition_and_lifestyle"),
                    }
                )

    return results
