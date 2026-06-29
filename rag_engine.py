"""
Advanced RAG Engine
===================
Production-grade improvements over basic RAG:

  1. Recursive text splitting   — respects paragraph/sentence boundaries
  2. BGE embeddings             — better retrieval quality than MiniLM
  3. Two-stage retrieval        — FAISS (fast, top-10) → Cross-encoder reranker (precise, top-k)
  4. Source metadata            — track document name + chunk index per chunk
  5. Hybrid scoring             — combine semantic + BM25 keyword scores
"""

import re
import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rank_bm25 import BM25Okapi
from dataclasses import dataclass, field
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1: RECURSIVE TEXT SPLITTER
# ═══════════════════════════════════════════════════════════════════════════
#
# BASIC RAG used fixed word-count windows → cuts sentences mid-way.
# RECURSIVE SPLITTER tries separators in priority order:
#
#   Priority 1: Split on "\n\n"  (paragraph breaks)
#   Priority 2: Split on "\n"    (line breaks)
#   Priority 3: Split on ". "   (sentence boundaries)
#   Priority 4: Split on " "    (words — last resort)
#
# This means chunks almost always end at natural boundaries.
# A chunk about "Constitutional AI" won't be cut in the middle of its definition.
#
# OVERLAP: each chunk shares ~20 words with the next.
# This ensures answers spanning two chunks are still found.

SEPARATORS = ["\n\n", "\n", ". ", " "]


def recursive_split(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    Recursively split text at natural boundaries (paragraphs → sentences → words).
    Returns chunks of roughly chunk_size characters with overlap.
    """
    def _split(text: str, separators: list[str]) -> list[str]:
        if not separators or len(text) <= chunk_size:
            return [text] if text.strip() else []

        sep = separators[0]
        parts = text.split(sep)

        chunks = []
        current = ""

        for part in parts:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                # If this single part is too long, recurse with next separator
                if len(part) > chunk_size:
                    chunks.extend(_split(part, separators[1:]))
                    current = ""
                else:
                    current = part

        if current.strip():
            chunks.append(current.strip())

        return chunks

    raw_chunks = _split(text, SEPARATORS)

    # Add overlap: prepend end of previous chunk to start of current
    overlapped = []
    for i, chunk in enumerate(raw_chunks):
        if i == 0:
            overlapped.append(chunk)
        else:
            prev_words = raw_chunks[i - 1].split()[-overlap:]
            prefix = " ".join(prev_words)
            overlapped.append(prefix + " " + chunk if prefix else chunk)

    return overlapped


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2: SOURCE-AWARE CHUNK
# ═══════════════════════════════════════════════════════════════════════════
#
# In basic RAG, chunks were plain strings — you couldn't tell which
# document they came from.
#
# In production, users upload multiple documents and need to know
# WHERE the answer came from: "From: annual_report_2024.pdf, chunk 7"
#
# We use a dataclass to attach metadata to every chunk.

@dataclass
class Chunk:
    text: str
    source: str          # document filename
    chunk_idx: int       # position within the document
    char_start: int = 0  # character offset in original text


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3: MODELS
# ═══════════════════════════════════════════════════════════════════════════
#
# THREE models work together:
#
# A) BI-ENCODER (BGE-small) — converts text to vectors for FAISS search
#    Fast: encodes each chunk independently
#    Used for: initial retrieval (top-10)
#    Output: 384-dim vectors
#
# B) CROSS-ENCODER (ms-marco-MiniLM) — scores (query, chunk) pairs
#    Slow: looks at query+chunk together (sees the relationship)
#    Used for: reranking top-10 → top-3
#    Output: single relevance score per pair
#
#    WHY IS CROSS-ENCODER BETTER?
#    Bi-encoder: encode query alone + encode chunk alone → compare vectors
#    Cross-encoder: encode "query [SEP] chunk" together → deeper understanding
#    Cross-encoder sees how the query and chunk relate to each other.
#    But it's too slow to run on all 10,000 chunks — so we use it only on top-10.
#
# C) FLAN-T5 — generates natural language answer from context
#    Used for: final answer generation

EMBED_MODEL   = "BAAI/bge-small-en-v1.5"
RERANK_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEN_MODEL     = "google/flan-t5-base"

print(f"Loading bi-encoder ({EMBED_MODEL})...")
bi_encoder = SentenceTransformer(EMBED_MODEL)
print("Bi-encoder ready.")

print(f"Loading cross-encoder reranker ({RERANK_MODEL})...")
cross_encoder = CrossEncoder(RERANK_MODEL, max_length=512)
print("Cross-encoder ready.")

print(f"Loading generator ({GEN_MODEL})...")
gen_tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
gen_model     = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL)
gen_model.eval()
print("Generator ready. All models loaded.\n")


def embed(texts: list[str]) -> np.ndarray:
    """BGE embedding with L2 normalisation for cosine similarity."""
    # BGE models work best with a query instruction prefix
    vectors = bi_encoder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    faiss.normalize_L2(vectors)
    return vectors.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4: ADVANCED VECTOR STORE
# ═══════════════════════════════════════════════════════════════════════════
#
# Improvements over basic VectorStore:
#   - Stores Chunk objects (with metadata) not plain strings
#   - Tracks documents added (so you can list what's indexed)
#   - BM25 index alongside FAISS for hybrid retrieval
#   - Hybrid scoring: 0.7 × semantic_score + 0.3 × bm25_score

class AdvancedVectorStore:

    def __init__(self, dim: int = 384):
        self.dim      = dim
        self.index    = faiss.IndexFlatIP(dim)
        self.chunks   : list[Chunk] = []
        self.docs     : list[str]   = []   # document names added
        self._bm25    : Optional[BM25Okapi] = None

    @property
    def size(self) -> int:
        return self.index.ntotal

    def _rebuild_bm25(self):
        """Rebuild BM25 index whenever chunks change."""
        tokenised = [c.text.lower().split() for c in self.chunks]
        self._bm25 = BM25Okapi(tokenised) if tokenised else None

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Embed and store a list of Chunk objects."""
        texts   = [c.text for c in chunks]
        vectors = embed(texts)
        self.index.add(vectors)
        self.chunks.extend(chunks)
        self._rebuild_bm25()

    def search(self, query: str, top_k: int = 3, fetch_k: int = 10) -> list[dict]:
        """
        Two-stage retrieval:
          Stage 1 — FAISS returns fetch_k candidates (fast bi-encoder)
          Stage 2 — Cross-encoder reranks to top_k (slower but precise)
          Hybrid   — BM25 keyword scores blended with semantic scores

        Returns list of dicts with chunk text, source, scores.
        """
        if self.size == 0:
            return []

        fetch_k = min(fetch_k, self.size)

        # ── Stage 1: FAISS semantic retrieval ─────────────────────────────
        q_vec = embed([f"Represent this sentence for searching relevant passages: {query}"])
        D, I  = self.index.search(q_vec, fetch_k)

        candidates = [
            {"chunk": self.chunks[idx], "semantic_score": float(score)}
            for score, idx in zip(D[0], I[0])
            if idx != -1
        ]

        # ── BM25 keyword scores for the same candidates ───────────────────
        if self._bm25:
            q_tokens = query.lower().split()
            bm25_all = self._bm25.get_scores(q_tokens)
            # Normalise to 0-1
            max_bm25 = max(bm25_all) if max(bm25_all) > 0 else 1.0
            for c in candidates:
                idx = self.chunks.index(c["chunk"])
                c["bm25_score"] = float(bm25_all[idx] / max_bm25)
        else:
            for c in candidates:
                c["bm25_score"] = 0.0

        # ── Stage 2: Cross-encoder reranking ──────────────────────────────
        # Cross-encoder sees query + chunk together → much better relevance
        pairs        = [(query, c["chunk"].text) for c in candidates]
        rerank_scores = cross_encoder.predict(pairs)

        for c, rs in zip(candidates, rerank_scores):
            c["rerank_score"] = float(rs)

        # ── Hybrid final score ────────────────────────────────────────────
        # Normalise rerank scores to 0-1
        if candidates:
            min_r = min(c["rerank_score"] for c in candidates)
            max_r = max(c["rerank_score"] for c in candidates)
            rng   = max_r - min_r if max_r != min_r else 1.0
            for c in candidates:
                c["rerank_score_norm"] = (c["rerank_score"] - min_r) / rng

        # Final score: 60% reranker + 30% semantic + 10% BM25
        for c in candidates:
            c["final_score"] = (
                0.60 * c.get("rerank_score_norm", 0)
                + 0.30 * c["semantic_score"]
                + 0.10 * c["bm25_score"]
            )

        # Sort by final score and return top_k
        candidates.sort(key=lambda x: x["final_score"], reverse=True)
        top = candidates[:top_k]

        return [
            {
                "text":    c["chunk"].text,
                "source":  c["chunk"].source,
                "chunk_idx": c["chunk"].chunk_idx,
                "semantic_score": round(c["semantic_score"], 4),
                "rerank_score":   round(c["rerank_score"], 4),
                "final_score":    round(c["final_score"],  4),
            }
            for c in top
        ]

    def clear(self) -> None:
        self.index  = faiss.IndexFlatIP(self.dim)
        self.chunks.clear()
        self.docs.clear()
        self._bm25 = None


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5: GENERATION
# ═══════════════════════════════════════════════════════════════════════════

def generate_answer(question: str, context_chunks: list[str]) -> str:
    """Generate answer from top retrieved chunks using FLAN-T5."""
    context = "\n---\n".join(context_chunks)
    prompt  = (
        "Answer the question based only on the context below. "
        "Be concise and direct. "
        "If the answer is not in the context, say 'Not found in documents'.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
    )

    inputs = gen_tokenizer(
        prompt,
        return_tensors="pt",
        max_length=600,
        truncation=True,
    )

    with torch.no_grad():
        outputs = gen_model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            num_beams=4,          # beam search → better answers than greedy
            early_stopping=True,
        )

    return gen_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
