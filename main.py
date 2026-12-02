"""Headless CLI runner for the ESG and LCA Research Gap-Analysis RAG Copilot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from src.build_sample_corpus import build_sample_corpus
from src.rag_engine import (
    HybridRetriever,
    compare_methodology_gaps,
    extract_gap_matrix,
    ingest_directory,
    synthesize_answer,
)


BENCHMARK_QUERIES: List[str] = [
    "Why are GWP results across pyrometallurgical, hydrometallurgical, and direct Li-ion recycling not directly comparable?",
    "How does Indian grid carbon intensity affect hydrometallurgical black-mass recovery and direct cathode regeneration?",
    "What are the primary upstream Scope 3 and CBAM data gaps in the Indian flat-steel BRSR filing?",
    "What drives lifecycle carbon intensity in utility-scale TOPCon vs Mono-PERC solar PV under ISO 14040?",
    "What charging loss and battery second-life gaps exist in the Indian two-wheeler EV OEM product carbon footprint?",
]


def run_pipeline(base_dir: Path) -> dict:
    pdf_dir = base_dir / "data" / "sample_pdfs"
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(list(pdf_dir.glob("*.pdf"))) < 6:
        build_sample_corpus(pdf_dir)

    doc_pages, chunks = ingest_directory(pdf_dir)
    gap_df = extract_gap_matrix(doc_pages)
    diagnostics = compare_methodology_gaps(gap_df)

    retriever = HybridRetriever(chunks)
    benchmark_results = []
    for query in BENCHMARK_QUERIES:
        hits = retriever.search(query, top_k=4, bm25_weight=0.55)
        result = synthesize_answer(query, hits, gap_df=gap_df, allow_external_llm=True)
        benchmark_results.append(result)

    gap_csv_path = out_dir / "gap_matrix.csv"
    diag_json_path = out_dir / "comparability_diagnostics.json"
    bench_json_path = out_dir / "benchmark_queries.json"
    bench_md_path = out_dir / "benchmark_report.md"

    gap_df.to_csv(gap_csv_path, index=False, encoding="utf-8")
    diag_json_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    bench_json_path.write_text(json.dumps(benchmark_results, indent=2), encoding="utf-8")

    md_lines = [
        "# ESG and LCA Benchmark RAG Audit Report",
        "",
        f"- Indexed Documents: {len(doc_pages)}",
        f"- Indexed Chunks: {len(chunks)}",
        f"- Total Flagged Data Gaps: {diagnostics['total_flagged_data_gaps']}",
        f"- Grid Carbon Factor Spread: {diagnostics['min_grid_factor_kg_co2e_kwh']} to "
        f"{diagnostics['max_grid_factor_kg_co2e_kwh']} kg CO2e/kWh ({diagnostics['grid_spread_ratio']}x)",
        "",
        "## Cross-Study Comparability Warnings",
    ]
    for warning in diagnostics["comparability_warnings"]:
        md_lines.append(f"- {warning}")

    md_lines.extend(["", "## Benchmark Query Outputs"])
    for idx, res in enumerate(benchmark_results, start=1):
        top_doc = res["citations"][0]["document"] if res["citations"] else "None"
        top_score = res["citations"][0]["hybrid_score"] if res["citations"] else 0.0
        md_lines.extend(
            [
                f"### Q{idx}: {res['query']}",
                f"- Synthesis Engine: `{res['engine']}` | Top Match: `{top_doc}` (hybrid score: {top_score:.3f})",
                "",
                res["answer"],
                "",
            ]
        )
    bench_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "document_count": len(doc_pages),
        "chunk_count": len(chunks),
        "diagnostics": diagnostics,
        "benchmark_results": benchmark_results,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    summary = run_pipeline(base_dir)
    diag = summary["diagnostics"]

    print("ESG & LCA Research Gap-Analysis RAG Copilot - Batch Run Complete")
    print("-" * 68)
    print(f"Documents Indexed          : {summary['document_count']}")
    print(f"Sliding-Window Chunks      : {summary['chunk_count']}")
    print(f"Distinct Functional Units  : {diag['distinct_functional_units']}")
    print(f"Distinct Allocation Rules  : {diag['distinct_allocation_methods']}")
    print(f"Grid Factor Range          : {diag['min_grid_factor_kg_co2e_kwh']:.3f} - {diag['max_grid_factor_kg_co2e_kwh']:.3f} kg CO2e/kWh ({diag['grid_spread_ratio']}x)")
    print(f"Total Flagged Data Gaps    : {diag['total_flagged_data_gaps']}")
    print("-" * 68)
    for idx, res in enumerate(summary["benchmark_results"], start=1):
        top = res["citations"][0]
        print(f"Q{idx} [{res['engine']}] Top Hit: {top['document']} (p.{top['page']}, score={top['hybrid_score']:.3f})")


if __name__ == "__main__":
    main()
