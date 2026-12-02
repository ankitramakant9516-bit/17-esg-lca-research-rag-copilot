"""Streamlit UI for the ESG and LCA Research Gap-Analysis RAG Copilot."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import plotly.express as px
import streamlit as st

from src.build_sample_corpus import build_sample_corpus
from src.rag_engine import (
    DocumentPage,
    HybridRetriever,
    chunk_pages,
    compare_methodology_gaps,
    extract_gap_matrix,
    extract_pdf_pages,
    ingest_directory,
    synthesize_answer,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_PDF_DIR = BASE_DIR / "data" / "sample_pdfs"

PRESET_QUERIES = [
    "Why are GWP results across pyrometallurgical, hydrometallurgical, and direct Li-ion recycling not directly comparable?",
    "How does Indian grid carbon intensity affect hydrometallurgical black-mass recovery and direct cathode regeneration?",
    "What are the primary upstream Scope 3 and CBAM data gaps in the Indian flat-steel BRSR filing?",
    "What drives lifecycle carbon intensity in utility-scale TOPCon vs Mono-PERC solar PV under ISO 14040?",
    "What charging loss and battery second-life gaps exist in the Indian two-wheeler EV OEM product carbon footprint?",
]


@st.cache_resource
def load_sample_corpus() -> Dict[str, List[DocumentPage]]:
    if len(list(SAMPLE_PDF_DIR.glob("*.pdf"))) < 6:
        build_sample_corpus(SAMPLE_PDF_DIR)
    doc_pages, _ = ingest_directory(SAMPLE_PDF_DIR)
    return doc_pages


def main() -> None:
    st.set_page_config(page_title="ESG & LCA Research Gap-Analysis Copilot", layout="wide")
    st.title("ESG & LCA Research Gap-Analysis RAG Copilot")
    st.caption(
        "Hybrid BM25 + TF-IDF literature retrieval and cross-study ISO 14040 / BRSR methodology auditing."
    )

    doc_pages: Dict[str, List[DocumentPage]] = dict(load_sample_corpus())

    with st.sidebar:
        st.header("Corpus & Retrieval Settings")
        uploaded_files = st.file_uploader(
            "Upload additional LCA / BRSR PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            for up in uploaded_files:
                pages = extract_pdf_pages(up.getvalue(), doc_name=up.name)
                if pages:
                    doc_pages[up.name] = pages

        bm25_weight = st.slider("BM25 Weight (vs TF-IDF Cosine)", 0.0, 1.0, 0.55, 0.05)
        top_k = st.slider("Retrieved Chunks (Top-K)", 2, 8, 4, 1)
        chunk_words = st.slider("Chunk Size (words)", 60, 160, 95, 5)

        has_llm = bool(os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY"))
        use_llm = st.checkbox("Use External LLM Synthesis (if API key set)", value=has_llm, disabled=not has_llm)
        st.info(
            "Synthesis Mode: External LLM API Enabled"
            if (has_llm and use_llm)
            else "Synthesis Mode: 100% Offline Deterministic Extractive Engine"
        )

    all_chunks = []
    for pages in doc_pages.values():
        all_chunks.extend(chunk_pages(pages, chunk_words=chunk_words, overlap_words=min(25, chunk_words // 3)))

    retriever = HybridRetriever(all_chunks)
    gap_df = extract_gap_matrix(doc_pages)
    diagnostics = compare_methodology_gaps(gap_df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Indexed PDFs", diagnostics["document_count"])
    col2.metric("Indexed Chunks", len(all_chunks))
    col3.metric("Flagged Data Gaps", diagnostics["total_flagged_data_gaps"])
    spread = diagnostics.get("grid_spread_ratio")
    col4.metric("Grid Factor Spread", f"{spread}x" if spread else "N/A")

    tab_qa, tab_matrix, tab_corpus = st.tabs(
        ["Q&A Research Copilot", "Comparative Gap Matrix", "Corpus Inspector"]
    )

    with tab_qa:
        preset = st.selectbox("Select a benchmark research question or write your own below:", ["Custom query"] + PRESET_QUERIES)
        default_q = "" if preset == "Custom query" else preset
        query = st.text_input("Research Question", value=default_q, placeholder="e.g., Compare allocation methods across battery recycling LCAs")

        if query.strip():
            hits = retriever.search(query, top_k=top_k, bm25_weight=bm25_weight)
            result = synthesize_answer(query, hits, gap_df=gap_df, allow_external_llm=use_llm)

            st.subheader("Synthesized Answer")
            st.markdown(result["answer"])
            st.caption(f"Engine: {result['engine']} | Top-{len(hits)} grounded evidence passages")

            st.subheader("Retrieved Source Passages")
            for idx, hit in enumerate(hits, start=1):
                header = (
                    f"#{idx} | {hit.chunk.doc_name} (p.{hit.chunk.page_number}) "
                    f"| Hybrid: {hit.hybrid_score:.3f} | BM25: {hit.bm25_score:.2f} | TF-IDF: {hit.tfidf_score:.3f}"
                )
                with st.expander(header, expanded=(idx <= 2)):
                    st.write(hit.chunk.text)

    with tab_matrix:
        st.subheader("Structured Cross-Study Comparability Audit")
        for warn in diagnostics.get("comparability_warnings", []):
            st.warning(warn)

        display_cols = [
            "document",
            "domain",
            "functional_unit",
            "system_boundary",
            "grid_factor_kg_co2e_kwh",
            "gwp_range",
            "allocation_method",
            "gap_count",
        ]
        st.dataframe(gap_df[display_cols], use_container_width=True, hide_index=True)

        valid_grid_df = gap_df.dropna(subset=["grid_factor_kg_co2e_kwh"]).sort_values("grid_factor_kg_co2e_kwh")
        if not valid_grid_df.empty:
            fig = px.bar(
                valid_grid_df,
                x="grid_factor_kg_co2e_kwh",
                y="document",
                color="domain",
                orientation="h",
                title="Electricity Grid Carbon Intensity Assumptions Across Studies (kg CO2e/kWh)",
                labels={"grid_factor_kg_co2e_kwh": "Grid Factor (kg CO2e/kWh)", "document": "Study Document"},
            )
            fig.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download Comparative Gap Matrix (CSV)",
            data=gap_df.to_csv(index=False).encode("utf-8"),
            file_name="esg_lca_gap_matrix.csv",
            mime="text/csv",
        )

    with tab_corpus:
        selected_doc = st.selectbox("Inspect Document", sorted(doc_pages.keys()))
        row = gap_df[gap_df["document"] == selected_doc].iloc[0]
        st.markdown(f"**Domain:** {row['domain']}")
        st.markdown(f"**Functional Unit:** {row['functional_unit']}")
        st.markdown(f"**Allocation Method:** {row['allocation_method']}")
        st.markdown("**Flagged Methodology & Data Gaps:**")
        for gap in str(row["flagged_data_gaps"]).split(" | "):
            st.markdown(f"- {gap}")

        with st.expander("Extracted Full PDF Text"):
            for page in doc_pages[selected_doc]:
                st.markdown(f"**Page {page.page_number}**")
                st.text(page.text)


if __name__ == "__main__":
    main()
