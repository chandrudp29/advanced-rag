# Advanced RAG — Production-Grade Document Q&A

Upload any `.txt` or `.pdf` → ask natural language questions → get answers grounded in your document with full source attribution.

**Live demo:** [huggingface.co/spaces/Chandrudp29/advanced-rag](https://huggingface.co/spaces/Chandrudp29/advanced-rag)

## Architecture

```
Document → Recursive Chunker → BGE Embeddings → FAISS Index
                                                      ↓
Question → BGE Embedding → FAISS top-15 → Cross-encoder Reranker → Top-3
                                                                       ↓
                                              FLAN-T5 generates answer from top-3 chunks
```

## Upgrades vs Basic RAG

| | Basic RAG | This Project |
|--|--|--|
| Chunking | Fixed 100-word windows | Recursive (paragraph → sentence → word) |
| Embeddings | all-MiniLM-L6-v2 | BAAI/bge-small-en-v1.5 |
| Retrieval | Top-3 FAISS only | Top-15 FAISS → Cross-encoder → Top-3 |
| Keyword search | None | BM25 hybrid scoring |
| Source tracking | Text only | Filename + chunk index + all 3 scores |
| UI | curl / Swagger | Gradio (live on HuggingFace Spaces) |

## Key Concepts

**Recursive chunking** — splits on `\n\n` → `\n` → `. ` → ` ` in priority order, so chunks never cut mid-sentence.

**BGE embeddings** — better retrieval quality than MiniLM; L2-normalised for cosine similarity in FAISS.

**Cross-encoder reranking** — sees `query [SEP] chunk` together, not separately. Much more precise than bi-encoder alone. Used only on top-15 candidates to keep latency low.

**Hybrid scoring**
```
final = 0.60 × rerank_score + 0.30 × semantic_score + 0.10 × bm25_score
```

## Stack

| Component | Library |
|-----------|---------|
| Embeddings | `sentence-transformers/BAAI/bge-small-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector store | `faiss-cpu` |
| Keyword search | `rank-bm25` |
| Generation | `google/flan-t5-base` |
| UI | `gradio` |
| API | `FastAPI` |

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```
