# ESG & LCA Research Gap-Analysis RAG Copilot

An offline-first Retrieval-Augmented Generation (RAG) and methodology auditing copilot built for Life Cycle Assessment (ISO 14040/14044) researchers, sustainability analysts, and climate-tech product teams. It ingests multi-document LCA papers and SEBI BRSR disclosures, retrieves page-cited evidence via hybrid BM25 + TF-IDF cosine search, and extracts a structured Comparative Gap Matrix flagging hidden comparability traps (functional units, system boundaries, grid emission factors, allocation rules, and data proxies).

## Verified Benchmark Run (`python main.py`)

Executed deterministically offline over 6 generated ESG/LCA PDF briefs (`data/sample_pdfs/`):

| Metric | Computed Value |
|---|---|
| Indexed Research & BRSR PDFs | 6 documents |
| Sliding-Window Text Chunks | 27 chunks (95 words, 25-word overlap) |
| Distinct Functional Units Detected | 6 (non-comparable without conversion) |
| Distinct Allocation Rules Detected | 6 (`Cut-off`, `System expansion`, `Mass`, `Economic`, etc.) |
| Grid Carbon Factor Spread | `0.140` to `0.810 kg CO2e/kWh` (`5.79x` spread) |
| Total Documented Data Gaps Flagged | 18 gaps (3 per study) |
| Benchmark Query Top-1 Hybrid Relevance | `0.993` to `1.000` across all 5 benchmark queries |

### Extracted Comparative Gap Matrix Snapshot

| Study | Functional Unit | Grid Factor (`kg CO2e/kWh`) | GWP Range | Allocation Method |
|---|---|---:|---|---|
| Li-Ion Pyrometallurgical LCA (2023) | `1 kWh` recovered cell capacity | 0.255 | `48.2 - 64.5 kg CO2e/kWh` | Cut-off (100:0) |
| Li-Ion Hydrometallurgical LCA India (2024) | `1 kg` spent battery pack | 0.716 | `3.85 - 5.10 kg CO2e/kg` | System expansion |
| Li-Ion Direct Cathode Recycling (2024) | `1 kg` NMC622 CAM | 0.140 | `4.10 - 6.80 kg CO2e/kg CAM` | Mass allocation |
| Solar PV Mono-PERC & TOPCon LCA (2023) | `1 MWh` AC electricity (25 yr) | 0.680 | `32.4 - 46.8 kg CO2e/MWh` | Economic allocation |
| Indian Flat-Steel BRSR Core (FY24) | `1 tCS` crude steel | 0.810 | `2180 - 2420 kg CO2e/tCS` | Physical mass (slag) |
| Indian 2W EV OEM BRSR & PCF (FY24) | `1 vkm` over 60,000 km | 0.716 | `0.041 - 0.058 kg CO2e/vkm` | Cut-off (Al scrap) |

## Architecture & Offline-First Design

- **PDF Extraction & Chunking (`src/rag_engine.py`)**: Extracts per-page cleaned text via `pymupdf` and constructs overlapping sliding-window chunks preserving exact `[document, page]` provenance.
- **Zero-Dependency Hybrid Retriever (`HybridRetriever`)**: Pure-Python + NumPy Okapi BM25 (`k1=1.5, b=0.75`) fused with sublinear L2-normalized TF-IDF cosine similarity (`0.55` BM25 / `0.45` TF-IDF default). Runs 100% locally with zero GPU or heavy embedding model downloads.
- **Comparative Methodology Auditor**: Heuristic/regex parser extracts functional units, system boundaries, numeric electricity grid intensities, GWP intervals, allocation rules, and data-gap clauses, emitting cross-study comparability warnings.
- **Dual-Mode Synthesis**: Uses a grounded deterministic extractive synthesizer offline by default. If `GEMINI_API_KEY` or `OPENAI_API_KEY` is set in the environment, seamlessly routes synthesis to Gemini 2.0 Flash or GPT-4o-mini with strict citation grounding.

## Project Structure

```text
17-esg-lca-research-rag-copilot/
├── data/sample_pdfs/             # 6 reproducible ESG/LCA PDF briefs
├── src/
│   ├── build_sample_corpus.py    # PyMuPDF corpus generator
│   └── rag_engine.py             # Extractor, chunker, BM25+TF-IDF retriever, gap auditor, synthesizer
├── outputs/                      # Generated gap_matrix.csv, comparability_diagnostics.json, benchmark_report.md
├── tests/test_rag_engine.py      # Pytest verification suite
├── main.py                       # Headless batch ingestion & benchmark runner
├── app.py                        # Streamlit Copilot UI with custom PDF upload
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt

# Run headless corpus build, gap extraction, and 5-query benchmark audit
python main.py

# Launch interactive Streamlit Copilot (supports uploading your own PDFs)
streamlit run app.py

# Run test suite
pytest -q
```

**Author:** Ankit Prajapati (`ankitramakant9516-bit`) | M.Tech Sustainable Energy Engineering, IIT Kanpur
