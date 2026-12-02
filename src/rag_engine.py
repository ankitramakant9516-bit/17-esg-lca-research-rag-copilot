"""Offline hybrid BM25 + TF-IDF RAG engine and ESG/LCA gap-matrix extractor."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pymupdf
import requests


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "per",
    "that", "the", "their", "this", "to", "under", "was", "were", "which",
    "while", "with", "over", "than", "between", "across", "using", "used",
}

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


@dataclass(frozen=True)
class DocumentPage:
    doc_name: str
    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_name: str
    page_number: int
    text: str
    tokens: Tuple[str, ...]


@dataclass(frozen=True)
class RetrievalHit:
    chunk: TextChunk
    hybrid_score: float
    bm25_score: float
    tfidf_score: float


def tokenize(text: str) -> List[str]:
    return [tok for tok in TOKEN_PATTERN.findall(text.lower()) if tok not in STOPWORDS and len(tok) > 1]


def extract_pdf_pages(source: Path | bytes, doc_name: Optional[str] = None) -> List[DocumentPage]:
    if isinstance(source, Path):
        resolved_name = doc_name or source.name
        pdf = pymupdf.open(source)
    else:
        resolved_name = doc_name or "uploaded_document.pdf"
        pdf = pymupdf.open(stream=source, filetype="pdf")

    pages: List[DocumentPage] = []
    try:
        for idx, page in enumerate(pdf, start=1):
            raw = page.get_text("text")
            cleaned = re.sub(r"[ \t]+", " ", raw)
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
            if cleaned:
                pages.append(DocumentPage(doc_name=resolved_name, page_number=idx, text=cleaned))
    finally:
        pdf.close()
    return pages


def chunk_pages(
    pages: Sequence[DocumentPage],
    chunk_words: int = 95,
    overlap_words: int = 25,
) -> List[TextChunk]:
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")

    chunks: List[TextChunk] = []
    stride = chunk_words - overlap_words
    for page in pages:
        words = page.text.split()
        if not words:
            continue
        start = 0
        part = 1
        while start < len(words):
            window = words[start : start + chunk_words]
            text = " ".join(window)
            chunks.append(
                TextChunk(
                    chunk_id=f"{page.doc_name}::p{page.page_number}::c{part}",
                    doc_name=page.doc_name,
                    page_number=page.page_number,
                    text=text,
                    tokens=tuple(tokenize(text)),
                )
            )
            if start + chunk_words >= len(words):
                break
            start += stride
            part += 1
    return chunks


class HybridRetriever:
    """Pure-Python/NumPy BM25 + TF-IDF cosine retriever."""

    def __init__(self, chunks: Sequence[TextChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks: List[TextChunk] = list(chunks)
        self.k1 = k1
        self.b = b
        self._build_index()

    def _build_index(self) -> None:
        n_docs = len(self.chunks)
        self.doc_term_freqs: List[Counter[str]] = [Counter(c.tokens) for c in self.chunks]
        self.doc_lengths = np.array([len(c.tokens) for c in self.chunks], dtype=float)
        self.avg_dl = float(self.doc_lengths.mean()) if n_docs else 1.0

        df_counts: Counter[str] = Counter()
        for tf in self.doc_term_freqs:
            df_counts.update(tf.keys())

        self.vocab: Dict[str, int] = {term: idx for idx, term in enumerate(sorted(df_counts.keys()))}
        self.bm25_idf: Dict[str, float] = {
            term: math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in df_counts.items()
        }
        self.tfidf_idf = np.zeros(len(self.vocab), dtype=float)
        for term, idx in self.vocab.items():
            self.tfidf_idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counts[term])) + 1.0

        matrix = np.zeros((n_docs, len(self.vocab)), dtype=float)
        for row_idx, tf in enumerate(self.doc_term_freqs):
            for term, count in tf.items():
                col_idx = self.vocab[term]
                matrix[row_idx, col_idx] = (1.0 + math.log(count)) * self.tfidf_idf[col_idx]

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self.tfidf_matrix = matrix / norms

    def search(self, query: str, top_k: int = 5, bm25_weight: float = 0.55) -> List[RetrievalHit]:
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        bm25_scores = np.zeros(len(self.chunks), dtype=float)
        for idx, tf in enumerate(self.doc_term_freqs):
            dl = self.doc_lengths[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avg_dl, 1e-9)))
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.bm25_idf.get(term, 0.0)
                score += idf * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            bm25_scores[idx] = score

        q_vec = np.zeros(len(self.vocab), dtype=float)
        for term, count in Counter(q_tokens).items():
            col_idx = self.vocab.get(term)
            if col_idx is not None:
                q_vec[col_idx] = (1.0 + math.log(count)) * self.tfidf_idf[col_idx]
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            tfidf_scores = self.tfidf_matrix @ (q_vec / q_norm)
        else:
            tfidf_scores = np.zeros(len(self.chunks), dtype=float)

        bm25_max = float(bm25_scores.max())
        bm25_norm = bm25_scores / bm25_max if bm25_max > 0 else bm25_scores
        tfidf_max = float(tfidf_scores.max())
        tfidf_norm = tfidf_scores / tfidf_max if tfidf_max > 0 else tfidf_scores

        hybrid = bm25_weight * bm25_norm + (1.0 - bm25_weight) * tfidf_norm
        ranked_indices = np.argsort(hybrid)[::-1][:top_k]

        hits: List[RetrievalHit] = []
        for idx in ranked_indices:
            if hybrid[idx] <= 0.0:
                continue
            hits.append(
                RetrievalHit(
                    chunk=self.chunks[int(idx)],
                    hybrid_score=round(float(hybrid[idx]), 4),
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    tfidf_score=round(float(tfidf_scores[idx]), 4),
                )
            )
        return hits


def _extract_field(text: str, label: str, fallback: str = "Not explicitly stated") -> str:
    pattern = re.compile(rf"{re.escape(label)}\s*:\s*([^\n]+)", re.IGNORECASE)
    match = pattern.search(text)
    if match:
        return match.group(1).strip()
    return fallback


def _extract_grid_numeric(grid_text: str, full_text: str) -> Optional[float]:
    for candidate in (grid_text, full_text):
        match = re.search(r"(\d+\.\d+)\s*kg\s*CO2e\s*/\s*kWh", candidate, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def _extract_data_gaps(full_text: str) -> List[str]:
    normalized = re.sub(r"\s+", " ", full_text)
    explicit = re.findall(r"Data Gap:\s*(.+?\.)(?=\s+Data Gap:|\s*$)", normalized, re.IGNORECASE)
    if explicit:
        return [gap.strip() for gap in explicit]

    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    gap_keywords = ("lack", "omitted", "proxy", "proxies", "unverified", "extrapolated", "excluded", "default", "unquantified")
    inferred = [s.strip() for s in sentences if any(k in s.lower() for k in gap_keywords)]
    return inferred[:4]


def extract_gap_matrix(doc_pages_map: Dict[str, List[DocumentPage]]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for doc_name, pages in sorted(doc_pages_map.items()):
        full_text = "\n".join(p.text for p in pages)
        domain = _extract_field(full_text, "Domain", "General ESG / LCA")
        fu = _extract_field(full_text, "Functional Unit")
        boundary = _extract_field(full_text, "System Boundary")
        grid_raw = _extract_field(full_text, "Grid Factor")
        grid_num = _extract_grid_numeric(grid_raw, full_text)
        gwp_range = _extract_field(full_text, "GWP Range")
        allocation = _extract_field(full_text, "Allocation Method")
        gaps = _extract_data_gaps(full_text)

        rows.append(
            {
                "document": doc_name,
                "domain": domain,
                "functional_unit": fu,
                "system_boundary": boundary,
                "grid_factor_raw": grid_raw,
                "grid_factor_kg_co2e_kwh": grid_num,
                "gwp_range": gwp_range,
                "allocation_method": allocation,
                "gap_count": len(gaps),
                "flagged_data_gaps": " | ".join(gaps) if gaps else "None detected",
            }
        )
    return pd.DataFrame(rows)


def compare_methodology_gaps(gap_df: pd.DataFrame) -> Dict[str, object]:
    if gap_df.empty:
        return {"document_count": 0, "warnings": []}

    valid_grids = gap_df["grid_factor_kg_co2e_kwh"].dropna()
    min_grid = float(valid_grids.min()) if not valid_grids.empty else None
    max_grid = float(valid_grids.max()) if not valid_grids.empty else None
    grid_spread_ratio = round(max_grid / min_grid, 2) if (min_grid and max_grid and min_grid > 0) else None

    unique_fus = gap_df["functional_unit"].nunique()
    unique_allocs = gap_df["allocation_method"].nunique()
    unique_boundaries = gap_df["system_boundary"].nunique()
    total_gaps = int(gap_df["gap_count"].sum())

    warnings: List[str] = []
    if unique_fus > 1:
        warnings.append(
            f"Functional unit mismatch across corpus ({unique_fus} distinct bases): direct GWP numbers cannot be ranked without physical conversion."
        )
    if unique_allocs > 1:
        warnings.append(
            f"Allocation divergence ({unique_allocs} distinct rules, e.g., cut-off vs system expansion vs mass/economic): recycling credits are non-comparable."
        )
    if grid_spread_ratio and grid_spread_ratio >= 2.0:
        warnings.append(
            f"Electricity grid intensity varies {grid_spread_ratio}x ({min_grid:.3f} to {max_grid:.3f} kg CO2e/kWh), dominating cross-study GWP variance."
        )

    return {
        "document_count": int(len(gap_df)),
        "distinct_functional_units": int(unique_fus),
        "distinct_system_boundaries": int(unique_boundaries),
        "distinct_allocation_methods": int(unique_allocs),
        "min_grid_factor_kg_co2e_kwh": min_grid,
        "max_grid_factor_kg_co2e_kwh": max_grid,
        "grid_spread_ratio": grid_spread_ratio,
        "total_flagged_data_gaps": total_gaps,
        "comparability_warnings": warnings,
    }


def _call_external_llm(prompt: str) -> Optional[Tuple[str, str]]:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash:generateContent?key={gemini_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 450},
        }
        try:
            resp = requests.post(url, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            if text:
                return text, "gemini-2.0-flash"
        except Exception:
            pass

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        try:
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {openai_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.2,
                    "max_tokens": 450,
                    "messages": [
                        {"role": "system", "content": "You are an ESG and ISO 14040 LCA research analyst. Ground every claim strictly in the provided excerpts with [doc, p.X] citations."},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=15,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            if text:
                return text, "gpt-4o-mini"
        except Exception:
            pass

    return None


def synthesize_answer(
    query: str,
    hits: Sequence[RetrievalHit],
    gap_df: Optional[pd.DataFrame] = None,
    allow_external_llm: bool = True,
) -> Dict[str, object]:
    if not hits:
        return {
            "query": query,
            "engine": "offline-extractive",
            "answer": "No relevant passages were found in the indexed corpus for this query.",
            "citations": [],
        }

    context_blocks = [
        f"[{h.chunk.doc_name}, p.{h.chunk.page_number} | score={h.hybrid_score:.3f}] {h.chunk.text}"
        for h in hits
    ]
    if allow_external_llm:
        prompt = (
            "Answer the ESG/LCA research question concisely using ONLY the retrieved excerpts below. "
            "Cite sources inline as [filename, p.X] and flag any functional-unit, grid-mix, or allocation gaps.\n\n"
            f"Question: {query}\n\nExcerpts:\n" + "\n\n".join(context_blocks)
        )
        llm_out = _call_external_llm(prompt)
        if llm_out is not None:
            answer_text, model_name = llm_out
            return {
                "query": query,
                "engine": model_name,
                "answer": answer_text,
                "citations": [
                    {
                        "document": h.chunk.doc_name,
                        "page": h.chunk.page_number,
                        "hybrid_score": h.hybrid_score,
                        "bm25_score": h.bm25_score,
                        "tfidf_score": h.tfidf_score,
                    }
                    for h in hits
                ],
            }

    q_terms = set(tokenize(query))
    scored_sentences: List[Tuple[float, str, str, int]] = []
    seen_sentences = set()
    for hit in hits:
        sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", hit.chunk.text))
        for sent in sentences:
            cleaned = sent.strip()
            if len(cleaned) < 35 or cleaned in seen_sentences:
                continue
            s_terms = set(tokenize(cleaned))
            overlap = len(q_terms & s_terms)
            numeric_bonus = 0.25 if re.search(r"\d+(?:\.\d+)?", cleaned) else 0.0
            gap_bonus = 0.35 if "data gap" in cleaned.lower() else 0.0
            score = hit.hybrid_score * (1.0 + overlap * 0.65 + numeric_bonus + gap_bonus)
            scored_sentences.append((score, cleaned, hit.chunk.doc_name, hit.chunk.page_number))
            seen_sentences.add(cleaned)

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    selected = scored_sentences[:4]

    bullet_lines = [f"- {sent} [{doc}, p.{page}]" for _, sent, doc, page in selected]

    cited_docs = {h.chunk.doc_name for h in hits}
    methodology_note = ""
    if gap_df is not None and not gap_df.empty:
        sub = gap_df[gap_df["document"].isin(cited_docs)]
        if len(sub) >= 2:
            fus = sub["functional_unit"].nunique()
            allocs = sub["allocation_method"].nunique()
            grids = sub["grid_factor_kg_co2e_kwh"].dropna()
            notes = []
            if fus > 1:
                notes.append(f"{fus} distinct functional units")
            if allocs > 1:
                notes.append(f"{allocs} different allocation rules")
            if len(grids) >= 2 and grids.max() > grids.min():
                notes.append(f"grid assumptions spanning {grids.min():.3f}-{grids.max():.3f} kg CO2e/kWh")
            if notes:
                methodology_note = "\n\nComparability Caution: Retrieved studies differ on " + ", ".join(notes) + "."

    answer = "Grounded Evidence Summary:\n" + "\n".join(bullet_lines) + methodology_note
    return {
        "query": query,
        "engine": "offline-extractive",
        "answer": answer,
        "citations": [
            {
                "document": h.chunk.doc_name,
                "page": h.chunk.page_number,
                "hybrid_score": h.hybrid_score,
                "bm25_score": h.bm25_score,
                "tfidf_score": h.tfidf_score,
            }
            for h in hits
        ],
    }


def ingest_directory(pdf_dir: Path) -> Tuple[Dict[str, List[DocumentPage]], List[TextChunk]]:
    doc_pages: Dict[str, List[DocumentPage]] = {}
    all_chunks: List[TextChunk] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        pages = extract_pdf_pages(pdf_path)
        doc_pages[pdf_path.name] = pages
        all_chunks.extend(chunk_pages(pages))
    return doc_pages, all_chunks
