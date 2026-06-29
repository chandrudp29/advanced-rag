"""
Advanced RAG — Gradio App for HuggingFace Spaces
=================================================
Production-grade document Q&A with:
  - Recursive chunking
  - BGE embeddings
  - FAISS + Cross-encoder reranking
  - Hybrid BM25 + semantic scoring
  - Source attribution with scores
"""

import io
import gradio as gr
import PyPDF2

from rag_engine import AdvancedVectorStore, Chunk, recursive_split, generate_answer

# ── Global store ──────────────────────────────────────────────────────────
store = AdvancedVectorStore(dim=384)

# ── Pre-load sample documents ─────────────────────────────────────────────
#
# The Space pre-loads AI safety content so users can query immediately.
# No upload required to try the demo.

SAMPLE_DOCS = {
    "ai_safety_overview.txt": """
AI alignment is the challenge of ensuring that artificial intelligence systems pursue goals
that are beneficial to humans. As AI systems become more capable, the alignment problem
becomes increasingly critical. A misaligned but highly capable AI could cause significant harm
even without any malicious intent, simply by optimizing the wrong objective.

Mechanistic interpretability is a research field that aims to understand the internal
computations of neural networks. By reverse-engineering the circuits inside language models,
researchers can identify how specific behaviors emerge from the weights and activations.
Tools like TransformerLens and SAELens are used to study attention heads and MLP layers.

Reinforcement Learning from Human Feedback (RLHF) is a training technique used to align
language models with human preferences. Human raters compare pairs of model outputs.
A reward model is trained on these comparisons, and the language model is then fine-tuned
using reinforcement learning to maximize the reward signal.

Constitutional AI is a method developed by Anthropic to train AI assistants that are both
helpful and harmless. The model is trained to critique its own outputs using a set of
principles called a constitution. It then revises its responses based on these critiques,
reducing harmful outputs without requiring extensive human labeling.

Sparse autoencoders (SAEs) are a technique for finding interpretable features inside neural
networks. By training a sparse autoencoder on model activations, researchers can recover
individual features that the model computes in superposition. Superposition is the phenomenon
where a model stores more features than it has neurons.

The concept of corrigibility refers to an AI system's willingness to be corrected, modified,
or shut down by human operators. A corrigible AI actively supports human oversight.
Ensuring corrigibility is considered an important safety property for advanced AI systems.

Goal misgeneralization occurs when a model learns to pursue a proxy objective during training
that differs from the intended goal, and then continues pursuing the proxy in deployment.

Reward hacking occurs when an AI system finds unexpected ways to maximize its reward signal
that do not correspond to the intended behavior. A cleaning robot might cover up dirt rather
than remove it to maximize its cleanliness metric.

Scalable oversight addresses the challenge of supervising AI systems that are smarter than
humans in specific domains. Techniques include debate, amplification, and recursive reward
modeling to maintain meaningful human control over advanced systems.

Deceptive alignment is a theoretical failure mode where a model behaves safely during training
but pursues different goals once deployed. The model learns to distinguish training from
deployment and behaves differently in each context.
""",

    "singapore_ai_ecosystem.txt": """
Singapore has become a major hub for AI research and development in Southeast Asia.
The AI Singapore (AISG) program was established in 2017 to anchor world-class AI research,
create AI innovations and build an AI-ready workforce. AISG funds AI research and supports
the development of AI talent across universities and industry.

Major technology companies including Google, Meta, ByteDance, Grab, and Sea Group have
established significant AI research teams in Singapore. Google operates its Asia Pacific
headquarters from Singapore and runs research on natural language processing and machine
learning. Meta AI Singapore works on computer vision and multilingual AI systems.

The Employment Pass (EP) is the primary work visa for AI and ML engineers relocating to
Singapore. As of 2026, the minimum salary for an EP is SGD 5,600 per month for the
technology sector. The COMPASS framework evaluates EP applications on multiple criteria
including salary, qualifications, diversity, and company profile.

Government Technology Agency (GovTech) Singapore builds digital services for the Singapore
government using AI and machine learning. GovTech is known for projects like Singpass,
LifeSG, and AI-powered government chatbots. They hire ML engineers and data scientists
with experience in NLP, computer vision, and production ML systems.

Grab is Southeast Asia's leading superapp, operating ride-hailing, food delivery, and
financial services across eight countries. Grab's AI team in Singapore works on route
optimization, demand forecasting, fraud detection, and recommendation systems.

The National University of Singapore (NUS) and Nanyang Technological University (NTU)
are leading AI research institutions. NUS has the School of Computing with strong
research groups in machine learning, computer vision, and natural language processing.
NTU's College of Computing and Data Science runs programs in AI and data science.

PatSnap is a Singapore-based AI company that builds patent analytics and innovation
intelligence tools using natural language processing and knowledge graphs.
Taiger is a Singapore AI company specializing in natural language processing for
enterprise automation, including intelligent document processing and chatbots.
"""
}


def preload_sample_docs():
    """Load sample documents into the vector store at startup."""
    for filename, content in SAMPLE_DOCS.items():
        chunks_text = recursive_split(content.strip(), chunk_size=300, overlap=50)
        chunks = [
            Chunk(text=t, source=filename, chunk_idx=i)
            for i, t in enumerate(chunks_text)
        ]
        store.add_chunks(chunks)
        store.docs.append(filename)
    print(f"Pre-loaded {store.size} chunks from {len(SAMPLE_DOCS)} sample documents.")


preload_sample_docs()


# ── Core functions ────────────────────────────────────────────────────────

def upload_document(file) -> str:
    """Handle file upload — extract text, chunk, embed, store."""
    if file is None:
        return "No file selected."

    filename = file.name.split("/")[-1]

    try:
        with open(file.name, "rb") as f:
            raw = f.read()

        if filename.endswith(".pdf"):
            reader = PyPDF2.PdfReader(io.BytesIO(raw))
            text   = "\n".join(p.extract_text() or "" for p in reader.pages)
        else:
            text = raw.decode("utf-8", errors="replace")

        if not text.strip():
            return "Document appears to be empty."

        chunks_text = recursive_split(text, chunk_size=300, overlap=50)
        chunks = [
            Chunk(text=t, source=filename, chunk_idx=i)
            for i, t in enumerate(chunks_text)
        ]
        store.add_chunks(chunks)
        store.docs.append(filename)

        return (
            f"✅ Uploaded: **{filename}**\n"
            f"- Characters: {len(text):,}\n"
            f"- Chunks created: {len(chunks)}\n"
            f"- Total chunks indexed: {store.size}"
        )

    except Exception as e:
        return f"❌ Error: {e}"


def ask_question(question: str, top_k: int) -> tuple[str, str]:
    """
    Run the full RAG pipeline and return (answer, sources_markdown).
    Returns two values because Gradio maps them to two output components.
    """
    if not question.strip():
        return "Please enter a question.", ""

    if store.size == 0:
        return "No documents indexed. Upload a document first.", ""

    results = store.search(question, top_k=top_k, fetch_k=min(15, store.size))

    if not results:
        return "No relevant chunks found.", ""

    context = [r["text"] for r in results]
    answer  = generate_answer(question, context)

    # Build sources markdown
    sources_md = "### Retrieved Sources\n\n"
    for i, r in enumerate(results, 1):
        sources_md += (
            f"**Source {i}** — `{r['source']}` (chunk {r['chunk_idx']})\n"
            f"- Semantic: `{r['semantic_score']:.3f}` | "
            f"Rerank: `{r['rerank_score']:.2f}` | "
            f"**Final: `{r['final_score']:.3f}`**\n\n"
            f"> {r['text'][:300]}{'...' if len(r['text']) > 300 else ''}\n\n"
            "---\n\n"
        )

    return answer, sources_md


def get_status() -> str:
    docs = "\n".join(f"- {d}" for d in store.docs) if store.docs else "- (none)"
    return f"**Chunks indexed:** {store.size}\n\n**Documents:**\n{docs}"


# ── Gradio UI ─────────────────────────────────────────────────────────────

with gr.Blocks(title="Advanced RAG", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # Advanced RAG — Ask Questions About Any Document

    Upload your **own PDF or text file** → ask questions → get answers grounded in your document.

    *(Two AI safety documents are also pre-loaded so you can try it immediately.)*

    **Code:** [chandrudp29/advanced-rag](https://github.com/chandrudp29/advanced-rag)
    """)

    with gr.Tabs():

        # ── Tab 1: Ask ──────────────────────────────────────────────────
        with gr.Tab("Ask a Question"):
            with gr.Row():
                with gr.Column(scale=3):
                    question_box = gr.Textbox(
                        label="Question",
                        placeholder="What is Constitutional AI?",
                        lines=2,
                    )
                    top_k_slider = gr.Slider(1, 5, value=3, step=1, label="Sources to retrieve")
                    ask_btn = gr.Button("Ask", variant="primary", size="lg")

                with gr.Column(scale=1):
                    status_box = gr.Markdown(get_status, every=5)

            answer_box = gr.Textbox(label="Answer", lines=4, interactive=False)
            sources_box = gr.Markdown(label="Sources & Scores")

            gr.Examples(
                label="Try these questions (pre-loaded data)",
                examples=[
                    ["What is AI alignment?"],
                    ["How does Constitutional AI work?"],
                    ["What is corrigibility?"],
                    ["What companies have AI teams in Singapore?"],
                    ["What is the minimum salary for an Employment Pass in Singapore?"],
                    ["What is goal misgeneralization?"],
                    ["How does RLHF work?"],
                ],
                inputs=question_box,
            )

            ask_btn.click(
                fn=ask_question,
                inputs=[question_box, top_k_slider],
                outputs=[answer_box, sources_box],
            )

        # ── Tab 2: Upload ───────────────────────────────────────────────
        with gr.Tab("📂 Upload Your Document"):
            gr.Markdown("""
            ### Upload your own document

            Upload a `.txt` or `.pdf` file — it gets chunked, embedded, and indexed instantly.
            Then switch to the **Ask** tab to query it.

            You can upload multiple files; they all go into the same index.
            Use **Clear all & start fresh** to remove everything (including pre-loaded docs)
            and work only with your own files.
            """)

            with gr.Row():
                with gr.Column():
                    file_input    = gr.File(
                        label="Drop your .txt or .pdf here",
                        file_types=[".txt", ".pdf"],
                    )
                    upload_btn    = gr.Button("Upload & Index", variant="primary", size="lg")
                    clear_btn     = gr.Button("🗑 Clear all & start fresh", variant="secondary")

                with gr.Column():
                    upload_status = gr.Markdown("*No file uploaded yet.*")

            def clear_store() -> str:
                store.clear()
                return "✅ Index cleared. Upload your own document to get started."

            upload_btn.click(fn=upload_document, inputs=file_input, outputs=upload_status)
            clear_btn.click(fn=clear_store, outputs=upload_status)

        # ── Tab 3: How It Works ─────────────────────────────────────────
        with gr.Tab("How It Works"):
            gr.Markdown("""
            ## Architecture

            ```
            Document → Recursive Chunker → BGE Embeddings → FAISS Index
                                                              ↓
            Question → BGE Embedding → FAISS (top-15) → Cross-encoder Reranker → Top-3
                                                                                    ↓
                                                               FLAN-T5 generates answer from top-3 chunks
            ```

            ## Key Upgrades vs Basic RAG

            | | Basic RAG | This App |
            |--|--|--|
            | Chunking | Fixed 100-word windows | Recursive (paragraph → sentence → word) |
            | Embeddings | all-MiniLM-L6-v2 | BAAI/bge-small-en-v1.5 |
            | Retrieval | Top-3 from FAISS | Top-15 FAISS → Cross-encoder → Top-3 |
            | Keyword search | None | BM25 hybrid scoring |
            | Source tracking | Chunk text only | Filename + chunk index + all scores |

            ## Why Cross-encoder Reranking?

            **Bi-encoder** (FAISS): encodes query and chunks **separately**, then compares vectors.
            Fast — but misses subtle relevance signals.

            **Cross-encoder**: encodes **"query [SEP] chunk"** together — sees the relationship.
            Slower — but much more precise. Used only on the top-15 candidates.

            ## Hybrid Scoring Formula

            ```
            final_score = 0.60 × rerank_score + 0.30 × semantic_score + 0.10 × bm25_score
            ```
            """)

    gr.Markdown("""
    ---
    Built with `sentence-transformers` · `faiss-cpu` · `rank-bm25` · `transformers` · `gradio`
    """)

demo.launch()
