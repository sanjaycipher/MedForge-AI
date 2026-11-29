# MedForge-AI — Hybrid Neuro-Symbolic Clinical Lab & Diagnostic Copilot

An end-to-end Clinical Decision Support System (CDSS) that ingests multi-page blood and medical test reports (PDF/PNG/JPG), performs spatial word-level OCR with annotated visual bounding-box auditing, applies deterministic clinical biochemistry & contraindication guardrails, and synthesizes evidence-grounded differential diagnoses and treatment pathways.

> **Clinical Decision Support Disclaimer:** MedForge-AI is engineered for clinical decision-support, educational, and research purposes only. All pharmacotherapy regimens, contraindication flags, and diagnostic workups must be verified by a licensed physician before clinical action.

---

## System Architecture

MedForge-AI pairs deterministic biochemical rules with multimodal vision-language reasoning to eliminate decimal misreads and medication hallucinations:

1. **Spatial Multimodal Extraction (`extractor.py` & `visualizer.py`)**
   - Renders PDFs at 300 DPI (`PyMuPDF`) and extracts word-level bounding boxes (`RapidOCR` + `OpenCV` CLAHE preprocessing) grouped along horizontal Y-bands to prevent multi-column table shifting.
   - Generates an annotated visual audit PNG boxing every detected word and color-coding abnormal biomarkers (`CRITICAL`, `HIGH`, `LOW`, `NORMAL`).

2. **Deterministic Biochemistry & Contraindication Engine (`biochem_engine.py`)**
   - **Critical Panic Triage:** Flags life-threatening values (`K+ > 6.0 mmol/L`, `Na+ < 120 mmol/L`, `Hb < 7.0 g/dL`, severe thrombocytopenia) for immediate emergency stabilization.
   - **Derived Physiological Indices:** Computes CKD-EPI `eGFR`, `BUN/Creatinine` ratio, anemia morphology (`MCV` + `RDW` + `Ferritin` + `B12`), thyroid axis feedback (`TSH` + `Free T4`), `Non-HDL` / `TG:HDL` ratios, and `AST/ALT` De Ritis ratios.
   - **Organ-Function Contraindication Locks:** Automatically blocks unsafe drug classes based on lab thresholds (e.g., blocking `ACEi/ARBs/Spironolactone` when `K+ > 5.2 mmol/L`, or flagging `Metformin`/`NSAIDs` when `eGFR` is reduced).

3. **Evidence-Grounded Pharmacology RAG (`rag_pharmacology.py`)**
   - Uses a local persistent **Qdrant** vector database with `BAAI/bge-small-en-v1.5` embeddings indexed on clinical treatment guidelines, filtering retrieved regimens against active lab contraindication locks.

4. **Clinical Synthesis & Doctor Dashboard (`synthesizer.py` & `med-frontend/`)**
   - Synthesizes root-cause pathophysiology ("Why It Happened"), ranked differential diagnoses with confirmatory workups, contraindication-verified pharmacotherapy options, and exportable `jsPDF` clinical consultation summaries.

---

## Tech Stack

- **Backend:** Python 3.11, FastAPI, Pydantic v2, PyMuPDF (`fitz`), RapidOCR (`onnxruntime`), OpenCV, NumPy
- **AI / RAG:** Ollama (`MedGemma 1.5 4B`), Qdrant (Local Persistent Vector DB), Sentence-Transformers (`BAAI/bge-small-en-v1.5`)
- **Frontend:** React 19, Vite, Material UI (MUI), jsPDF

---

## Quick Start

### 1. Backend Setup

```bash
cd med-backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Local MedGemma Model (Optional via Ollama)

```bash
ollama pull hf.co/unsloth/medgemma-1.5-4b-it-GGUF:Q4_K_M
```

### 3. Frontend Setup

```bash
cd med-frontend
npm install
npm run dev
```

---

## Author

**Sanjay Kumar R** — Clinical Cardiac Analyst & Applied AI/Full-Stack Engineer  
GitHub: [@sanjaycipher](https://github.com/sanjaycipher)  
Portfolio: [sanjaykumarmk14.vercel.app](https://sanjaykumarmk14.vercel.app/)
