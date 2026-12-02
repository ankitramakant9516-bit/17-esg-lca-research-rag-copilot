"""Unit and integration tests for the ESG & LCA RAG Copilot."""

from pathlib import Path

from src.build_sample_corpus import build_sample_corpus
from src.rag_engine import (
    HybridRetriever,
    compare_methodology_gaps,
    extract_gap_matrix,
    ingest_directory,
    synthesize_answer,
)


def test_corpus_build_and_ingestion(tmp_path: Path) -> None:
    pdf_paths = build_sample_corpus(tmp_path)
    assert len(pdf_paths) == 6
    doc_pages, chunks = ingest_directory(tmp_path)
    assert len(doc_pages) == 6
    assert len(chunks) >= 18
    for name, pages in doc_pages.items():
        assert len(pages) >= 1
        assert "Data Gap:" in "\n".join(p.text for p in pages)


def test_gap_matrix_and_diagnostics(tmp_path: Path) -> None:
    build_sample_corpus(tmp_path)
    doc_pages, _ = ingest_directory(tmp_path)
    gap_df = extract_gap_matrix(doc_pages)

    assert len(gap_df) == 6
    assert gap_df["grid_factor_kg_co2e_kwh"].notna().all()
    assert int(gap_df["gap_count"].sum()) == 18

    diag = compare_methodology_gaps(gap_df)
    assert diag["distinct_functional_units"] == 6
    assert diag["distinct_allocation_methods"] >= 4
    assert diag["grid_spread_ratio"] > 5.0
    assert len(diag["comparability_warnings"]) == 3


def test_hybrid_retrieval_accuracy(tmp_path: Path) -> None:
    build_sample_corpus(tmp_path)
    doc_pages, chunks = ingest_directory(tmp_path)
    retriever = HybridRetriever(chunks)

    steel_hits = retriever.search("CBAM coking coal fugitive methane ferro-alloy steel BRSR", top_k=3)
    assert steel_hits
    assert steel_hits[0].chunk.doc_name == "05_brsr_indian_steel_climate_disclosure_fy24.pdf"

    solar_hits = retriever.search("TOPCon Mono-PERC polysilicon Rajasthan irradiance ISO 14040", top_k=3)
    assert solar_hits
    assert solar_hits[0].chunk.doc_name == "04_solar_pv_mono_si_iso14040_2023.pdf"

    direct_hits = retriever.search("hydrothermal relithiation autoclave NMC622 cathode regeneration", top_k=3)
    assert direct_hits
    assert direct_hits[0].chunk.doc_name == "03_li_ion_direct_cathode_recycling_2024.pdf"


def test_offline_synthesis_cites_sources(tmp_path: Path) -> None:
    build_sample_corpus(tmp_path)
    doc_pages, chunks = ingest_directory(tmp_path)
    gap_df = extract_gap_matrix(doc_pages)
    retriever = HybridRetriever(chunks)

    hits = retriever.search("Compare pyrometallurgical and hydrometallurgical battery recycling grid mix", top_k=4)
    result = synthesize_answer("Compare pyrometallurgical and hydrometallurgical grid mix", hits, gap_df=gap_df, allow_external_llm=False)

    assert result["engine"] == "offline-extractive"
    assert "Grounded Evidence Summary:" in result["answer"]
    assert ".pdf, p." in result["answer"]
    assert len(result["citations"]) == len(hits)
