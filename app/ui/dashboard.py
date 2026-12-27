"""AI StudyMate — Wix Studio-inspired Editorial Bento Streamlit Dashboard (Mock Mode).

Preserves all five core AI StudyMate requirements in fast mock-data mode while
delivering editorial typography (Plus Jakarta Sans + Inter), asymmetric Bento
grids, a collapsible landing showcase, a sidebar Pomodoro Focus Timer,
expandable highlighted citation snippets, exportable Markdown notes, an
interactive flip-flashcard deck, and three interactive Plotly analytics charts.

Backend packages (``app/processing/``, ``app/retrieval/``, ``app/storage/``)
remain intentionally decoupled for the upcoming RAG sprint.
"""

from __future__ import annotations

from datetime import datetime
import html
import re
import time
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Constants & Mock Study Data
# ---------------------------------------------------------------------------

DEMO_DOCUMENT_NAME = "RAG_Fundamentals_Notes.pdf"

POMODORO_PRESETS: dict[str, int] = {
    "25m Focus": 25 * 60,
    "50m Deep Work": 50 * 60,
    "5m Break": 5 * 60,
}

QUICK_PROMPT_CHIPS: list[str] = [
    "Summarize key concepts",
    "Explain important formulas",
    "Generate 3 exam questions",
]

MOCK_QA_RESPONSES: list[dict[str, Any]] = [
    {
        "keywords": ("summarize key concepts", "key concept", "summary", "overview"),
        "answer": (
            "Here are the **core pillars** synthesized from your study material:\n\n"
            "1. **Page-Aware Chunking:** Split PDFs into ~512-token overlapping segments while "
            "attaching `{filename, page, paragraph}` metadata to every chunk.\n"
            "2. **Semantic Embeddings:** Encode text into dense vectors so conceptually similar "
            "passages cluster together regardless of exact phrasing.\n"
            "3. **Grounded Retrieval & Verification:** Fetch top-`k` passages from the vector "
            "store, verify every cited page against retrieved metadata, and refuse off-topic queries.\n"
            "4. **Active Recall Loop:** Pair instant answers with quizzes, flashcards, and "
            "topic mastery analytics to prioritize weak chapters."
        ),
        "page": "Page 2",
        "paragraph": "Para 3",
        "confidence": "98% Match",
        "snippet": (
            "A reliable RAG study assistant preserves page and paragraph metadata during "
            "chunking (~512 tokens, 64-token overlap), encodes semantic embeddings locally, "
            "and enforces strict grounding by verifying citations before display."
        ),
        "topic": "Fundamentals",
    },
    {
        "keywords": ("explain important formulas", "formula", "equation", "math"),
        "answer": (
            "These **three high-yield formulas** drive retrieval quality and model training:\n\n"
            "- **Cosine Similarity:** `sim(a, b) = (a · b) / (‖a‖ · ‖b‖)` — measures angular "
            "alignment between a query vector and a candidate chunk.\n"
            "- **Gradient Descent Update:** `w := w - η · (∂L / ∂w)` — updates weights opposite "
            "the loss slope with learning rate `η`.\n"
            "- **Reciprocal Rank Fusion (RRF):** `RRF(d) = Σ 1 / (k + rankᵢ(d))` — merges dense "
            "semantic and lexical BM25 rankings cleanly."
        ),
        "page": "Page 6",
        "paragraph": "Para 2",
        "confidence": "97% Match",
        "snippet": (
            "Cosine similarity normalizes vector magnitudes via sim(a, b) = (a · b) / (‖a‖‖b‖), "
            "making ranking invariant to passage length. Hybrid retrieval blends dense and "
            "sparse rankings using RRF(d) = Σ 1 / (k + rank_i(d))."
        ),
        "topic": "Embeddings",
    },
    {
        "keywords": ("generate 3 exam questions", "exam question", "practice question", "mock question"),
        "answer": (
            "Here are **3 grounded exam-style questions** drawn from your notes:\n\n"
            "1. **Short Answer:** Why is ~64 tokens of overlap maintained between adjacent "
            "~512-token chunks prior to vector embedding?\n"
            "2. **Architecture Trade-Off:** Why does **ChromaDB** outperform raw **FAISS** "
            "for metadata-filtered, single-student study workspaces?\n"
            "3. **Grounding Policy:** Suppose top-`k` retrieval yields similarity `< 0.35`. "
            "Describe the exact response a strictly grounded tutor must return."
        ),
        "page": "Page 11",
        "paragraph": "Para 1",
        "confidence": "95% Match",
        "snippet": (
            "Review Checkpoint: Students should justify chunk overlap strategies, contrast "
            "persistent metadata-aware stores (ChromaDB) against raw indexes (FAISS), and "
            "define refusal thresholds when retrieval confidence drops below baseline."
        ),
        "topic": "System Design",
    },
    {
        "keywords": ("neural", "network", "backprop", "gradient", "loss", "weight"),
        "answer": (
            "**Gradient descent** adjusts parameters step-by-step down the loss surface:\n\n"
            "- **Backpropagation** applies the chain rule layer by layer to obtain `∂L / ∂w`.\n"
            "- **Update Rule:** `w := w - η · (∂L / ∂w)` where `η` controls step size.\n"
            "- High `η` overshoots the valley; overly small `η` stalls convergence."
        ),
        "page": "Page 4",
        "paragraph": "Para 2",
        "confidence": "96% Match",
        "snippet": (
            "During backpropagation, partial derivatives propagate backward via the chain rule. "
            "If the learning rate η exceeds the curvature stability limit, parameter updates "
            "oscillate across the loss valley and diverge."
        ),
        "topic": "Fundamentals",
    },
    {
        "keywords": ("big o", "complexity", "time", "space", "algorithm", "sort", "merge", "binary", "hnsw"),
        "answer": (
            "**Time & space complexity** shape both classic algorithms and vector search:\n\n"
            "- **Binary Search:** `O(log n)` time, `O(1)` iterative space (requires sorted input).\n"
            "- **Merge Sort:** Guaranteed `O(n log n)` worst-case time, `O(n)` auxiliary space.\n"
            "- **HNSW Graphs:** Sub-linear approximate nearest neighbor search at high recall."
        ),
        "page": "Page 5",
        "paragraph": "Para 4",
        "confidence": "94% Match",
        "snippet": (
            "Merge Sort guarantees O(n log n) time across all input distributions using O(n) "
            "merge buffers. In high-dimensional retrieval, HNSW graphs approximate nearest "
            "neighbors without scanning all N stored vectors linearly."
        ),
        "topic": "Algorithms",
    },
    {
        "keywords": ("chroma", "faiss", "vector db", "vector database", "metadata", "filter", "index"),
        "answer": (
            "**ChromaDB vs. FAISS** for grounded document Q&A:\n\n"
            "- **ChromaDB:** Native persistence, embedded metadata (`filename`, `page`), "
            "and `where=` filters for per-PDF grounding.\n"
            "- **FAISS:** Blazing-fast raw similarity index, best at massive scale when you "
            "supply custom persistence and metadata lookup."
        ),
        "page": "Page 8",
        "paragraph": "Para 1",
        "confidence": "98% Match",
        "snippet": (
            "ChromaDB persists vectors alongside structured metadata dictionaries, enabling "
            "scoped where={filename: ...} queries out of the box—eliminating manual ID-to-page "
            "mapping required by raw FAISS indexes."
        ),
        "topic": "Vector DBs",
    },
    {
        "keywords": ("embedding", "cosine", "semantic", "minilm", "token", "chunk"),
        "answer": (
            "**Semantic embeddings** encode chunks into fixed-length dense vectors "
            "(e.g., 384-dim `all-MiniLM-L6-v2`) so search captures **meaning**, not just keywords.\n\n"
            "- Optimal chunking: ~512 tokens with ~64-token overlap (~12%).\n"
            "- Ranking metric: Cosine similarity focuses purely on vector direction."
        ),
        "page": "Page 7",
        "paragraph": "Para 2",
        "confidence": "96% Match",
        "snippet": (
            "Local MiniLM embeddings offer zero per-query API cost and strong privacy for "
            "student lecture notes while keeping academic chunk retrieval fast and accurate."
        ),
        "topic": "Embeddings",
    },
    {
        "keywords": ("rag", "retrieval", "ground", "citation", "refusal", "architecture", "system"),
        "answer": (
            "**End-to-End Grounded RAG Architecture:**\n\n"
            "1. Extract per-page text (`PyMuPDF`) preserving exact page numbers.\n"
            "2. Chunk + embed locally (`all-MiniLM-L6-v2`) and persist in `ChromaDB`.\n"
            "3. Retrieve top-`k` chunks scoped to uploaded document metadata.\n"
            "4. Verify citations against chunk metadata; refuse explicitly when unsupported."
        ),
        "page": "Page 10",
        "paragraph": "Para 3",
        "confidence": "99% Match",
        "snippet": (
            "Verification gate: Every filename and page number emitted by the LLM is matched "
            "against the retrieved chunk metadata set. Unverified citations trigger an "
            "explicit refusal message instead of displaying hallucinated references."
        ),
        "topic": "System Design",
    },
]

REFUSAL_KEYWORDS: tuple[str, ...] = (
    "weather",
    "stock",
    "bitcoin",
    "recipe",
    "cooking",
    "football",
    "cricket",
    "movie",
    "celebrity",
    "quantum entanglement",
    "horoscope",
    "flight",
)

SUMMARY_STYLES: list[str] = [
    "Executive Brief",
    "Exam Revision Notes",
    "Formula & Definition Sheet",
]

MOCK_SUMMARIES: dict[str, dict[str, Any]] = {
    "Executive Brief": {
        "lead": (
            "A high-level synthesis of how **AI StudyMate** transforms static academic PDFs "
            "into a strictly grounded, citation-verified learning loop combining retrieval, "
            "active recall, and mastery analytics."
        ),
        "takeaways": [
            ("Page-preserving chunking (~512 tokens, 64 overlap) protects citation accuracy.", "Page 7 · Para 2"),
            ("Local dense embeddings keep semantic search private and zero-cost per query.", "Page 6 · Para 4"),
            ("ChromaDB metadata filters isolate answers to student-selected PDFs.", "Page 8 · Para 1"),
            ("Strict refusal gating prevents unverified or fabricated LLM answers.", "Page 10 · Para 3"),
        ],
        "highlights": [
            ("Primary Architecture", "PyMuPDF → Chunking → MiniLM → ChromaDB → Grounded LLM"),
            ("Citation Contract", "Every answer cites `{filename, page, paragraph}` verified against metadata"),
            ("Retention Loop", "Summaries → Adaptive MCQ Quizzes → Flip Flashcards → Weak-Area Radar"),
        ],
        "checklist": [
            "Confirm document ingestion retains page numbers for multi-column PDFs.",
            "Benchmark retrieval top-k precision on golden Q&A pairs before expanding corpus size.",
            "Pair every weak topic (<60% mastery) with targeted flashcard drills.",
        ],
        "formulas": [
            ("Cosine Similarity", "sim(a, b) = (a · b) / (‖a‖ · ‖b‖)", "Page 6"),
            ("Gradient Descent", "w := w - η · (∂L / ∂w)", "Page 4"),
        ],
    },
    "Exam Revision Notes": {
        "lead": (
            "High-yield revision sheet structured around commonly tested concepts, "
            "comparison tables, and edge-case pitfalls likely to appear in short-answer or MCQ exams."
        ),
        "takeaways": [
            ("Overfitting vs. Underfitting: high variance memorizes noise; high bias misses signal.", "Page 4 · Para 3"),
            ("Merge Sort guarantees O(n log n) worst-case time; Quick Sort degrades to O(n²) worst-case.", "Page 5 · Para 4"),
            ("Chunk overlap prevents definitions spanning page breaks from splitting across vectors.", "Page 7 · Para 2"),
            ("ChromaDB adds persistence + metadata filters over raw FAISS similarity indexes.", "Page 8 · Para 1"),
        ],
        "highlights": [
            ("Bias–Variance Mitigations", "Regularization (L1/L2), dropout, k-fold CV, and larger datasets"),
            ("Ground Truth Refusal", "Refuse off-topic queries with zero invented citations when score < threshold"),
            ("Hybrid Search Advantage", "Dense embeddings + BM25 via RRF improves recall on rare acronyms"),
        ],
        "checklist": [
            "Memorize worst-case vs. average-case runtimes for Binary Search, Merge Sort, and Quick Sort.",
            "Be able to trace one backward-pass step using the chain rule.",
            "Articulate 3 reasons why ChromaDB fits a v1 student RAG prototype better than raw FAISS.",
            "Explain how strict grounding resists adversarial 'ignore instructions' prompts.",
        ],
        "formulas": [
            ("Binary Search Recurrence", "T(n) = T(n/2) + O(1) ⇒ O(log n)", "Page 5"),
            ("Reciprocal Rank Fusion", "RRF(d) = Σ 1 / (k + rankᵢ(d))", "Page 9"),
        ],
    },
    "Formula & Definition Sheet": {
        "lead": (
            "Quick-lookup reference sheet collecting every essential equation, complexity bound, "
            "and precise technical definition cited across the document."
        ),
        "takeaways": [
            ("Chunk: Fixed-token slice (~512 tokens) preserving source filename, page, and paragraph.", "Page 7 · Para 1"),
            ("Embedding: Dense numeric vector encoding semantic similarity of text in ℝᵈ.", "Page 6 · Para 2"),
            ("Strict Grounding: Policy limiting model claims strictly to retrieved document context.", "Page 10 · Para 3"),
            ("Mastery Score: Weighted accuracy metric surfacing weak chapters for revision.", "Page 12 · Para 1"),
        ],
        "highlights": [
            ("Standard Chunk Config", "CHUNK_SIZE = 512 tokens · OVERLAP = 64 tokens · TOP_K = 5"),
            ("Similarity Threshold", "Reject/refuse generation when max similarity < 0.35 (tunable)"),
            ("Embedding Dimension", "all-MiniLM-L6-v2 outputs 384-dimensional normalized vectors"),
        ],
        "checklist": [
            "Cosine value = +1 (identical direction), 0 (orthogonal), -1 (opposite).",
            "Learning rate η > 0 must satisfy stability bound to avoid divergence.",
            "Auxiliary space for standard Merge Sort is O(n); iterative Binary Search is O(1).",
        ],
        "formulas": [
            ("Gradient Descent Update", "w := w - η · (∂L / ∂w)", "Page 4"),
            ("Cosine Similarity", "sim(a, b) = (a · b) / (‖a‖ · ‖b‖)", "Page 6"),
            ("Reciprocal Rank Fusion", "RRF(d) = Σ 1 / (k + rankᵢ(d))", "Page 9"),
            ("Mean Squared Error (MSE)", "MSE = (1/n) · Σ (yᵢ - ŷᵢ)²", "Page 4"),
            ("Binary Search Time", "T(n) = T(n/2) + O(1) ⇒ O(log n)", "Page 5"),
        ],
    },
}

MOCK_QUIZ_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "q1",
        "topic": "Fundamentals",
        "page": "Page 4",
        "paragraph": "Para 2",
        "question": "In gradient descent, what typically happens if the learning rate (η) is set too high?",
        "options": [
            "The model converges instantaneously to the global minimum",
            "Updates may overshoot the minimum and cause loss to diverge",
            "Backpropagation stops computing gradients automatically",
            "The dataset size doubles during each epoch",
        ],
        "correct_index": 1,
        "explanation": (
            "An overly large learning rate takes excessive steps along the gradient, "
            "overshooting the valley and causing oscillations or divergence."
        ),
    },
    {
        "id": "q2",
        "topic": "Algorithms",
        "page": "Page 5",
        "paragraph": "Para 4",
        "question": "What is the guaranteed worst-case time complexity of Merge Sort on an input of size n?",
        "options": ["O(n)", "O(log n)", "O(n log n)", "O(n²)"],
        "correct_index": 2,
        "explanation": (
            "Merge Sort halves the input across log n recursion levels and performs O(n) "
            "linear merge work at each level, guaranteeing O(n log n) worst-case time."
        ),
    },
    {
        "id": "q3",
        "topic": "Vector DBs",
        "page": "Page 8",
        "paragraph": "Para 1",
        "question": "Why is ChromaDB selected over raw FAISS as the default vector store in AI StudyMate v1?",
        "options": [
            "ChromaDB requires zero Python packages",
            "It provides built-in persistence and metadata filtering (filename, page)",
            "It removes the need for an LLM",
            "It performs OCR on scanned images natively",
        ],
        "correct_index": 1,
        "explanation": (
            "ChromaDB natively persists vectors alongside metadata and supports `where=` "
            "filters, whereas raw FAISS requires custom persistence and metadata lookup."
        ),
    },
    {
        "id": "q4",
        "topic": "Embeddings",
        "page": "Page 7",
        "paragraph": "Para 2",
        "question": "Why do RAG pipelines preserve ~64 tokens of overlap between consecutive ~512-token chunks?",
        "options": [
            "To reduce total PDF page count",
            "To avoid splitting key definitions and context across chunk boundaries",
            "To bypass storing page-number metadata",
            "To allow answering off-topic questions from pretraining memory",
        ],
        "correct_index": 1,
        "explanation": (
            "Overlapping adjacent chunks preserves sentences and conceptual links crossing "
            "chunk boundaries so retrieval retains full meaning."
        ),
    },
    {
        "id": "q5",
        "topic": "System Design",
        "page": "Page 10",
        "paragraph": "Para 3",
        "question": "How should a strictly grounded RAG system respond when no relevant chunks are retrieved?",
        "options": [
            "Generate an educated guess from general knowledge",
            "Fabricate a plausible citation from the first PDF",
            "Explicitly refuse and state the topic isn't in the uploaded PDFs",
            "Delete the uploaded PDF from storage",
        ],
        "correct_index": 2,
        "explanation": (
            "Strict grounding prevents hallucinations by returning an explicit refusal "
            "with zero fabricated citations whenever supporting passages are missing."
        ),
    },
]

MOCK_FLASHCARDS: list[dict[str, str]] = [
    {
        "id": "fc1",
        "topic": "Fundamentals",
        "page": "Page 4 · Para 2",
        "front": "What does the learning rate (η) control in gradient descent?",
        "back": "It scales each parameter update step opposite the loss gradient: w := w - η·(∂L/∂w). Too large diverges; too small converges slowly.",
    },
    {
        "id": "fc2",
        "topic": "Algorithms",
        "page": "Page 5 · Para 4",
        "front": "Why does Binary Search require O(log n) time — and what precondition must hold?",
        "back": "It halves the remaining search space on every comparison. Precondition: the input sequence must already be sorted.",
    },
    {
        "id": "fc3",
        "topic": "Vector DBs",
        "page": "Page 8 · Para 1",
        "front": "Name two features ChromaDB gives you out of the box that raw FAISS does not.",
        "back": "1) Built-in disk persistence and 2) structured metadata storage with where= filtering (e.g., per filename or page).",
    },
    {
        "id": "fc4",
        "topic": "Embeddings",
        "page": "Page 6 · Para 2",
        "front": "Why is cosine similarity preferred over Euclidean distance for text embeddings?",
        "back": "Cosine similarity measures the angle between vectors rather than magnitude, making ranking invariant to passage length differences.",
    },
    {
        "id": "fc5",
        "topic": "Embeddings",
        "page": "Page 7 · Para 2",
        "front": "What is the purpose of chunk overlap (~64 of 512 tokens) in RAG ingestion?",
        "back": "Overlap keeps sentences, formulas, and definitions that span chunk boundaries intact in at least one retrieved passage.",
    },
    {
        "id": "fc6",
        "topic": "System Design",
        "page": "Page 10 · Para 3",
        "front": "What are the two layers of Strict Grounding enforcement in AI StudyMate?",
        "back": "1) Prompt-level instruction to use only retrieved context and cite filename:page, and 2) verification checking every citation against chunk metadata.",
    },
]

DEFAULT_TOPIC_MASTERY: dict[str, int] = {
    "Fundamentals": 78,
    "Algorithms": 84,
    "Vector DBs": 56,
    "Embeddings": 72,
    "System Design": 64,
}

DEFAULT_STUDY_BREAKDOWN: dict[str, float] = {
    "Reading PDFs": 4.2,
    "Chat Q&A": 3.5,
    "Summaries": 2.1,
    "Practice Quizzes": 2.8,
}

DEFAULT_WEEKLY_ACTIVITY: dict[str, dict[str, float | int]] = {
    "Mon": {"minutes": 38, "accuracy": 66},
    "Tue": {"minutes": 52, "accuracy": 71},
    "Wed": {"minutes": 29, "accuracy": 68},
    "Thu": {"minutes": 68, "accuracy": 76},
    "Fri": {"minutes": 54, "accuracy": 80},
    "Sat": {"minutes": 86, "accuracy": 84},
    "Sun": {"minutes": 48, "accuracy": 82},
}


# ---------------------------------------------------------------------------
# Wix Studio–Inspired Design System CSS
# ---------------------------------------------------------------------------

def _inject_styles() -> None:
    """Inject editorial Google Fonts, obsidian Bento grid CSS, and micro-animations."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        /* Global Obsidian Typography & Canvas */
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        h1, h2, h3, h4, .sm-heading, .sm-hero-title, .sm-bento-title, .sm-fc-title {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
            letter-spacing: -0.025em;
        }
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 8% 4%, rgba(99, 102, 241, 0.17), transparent 36%),
                radial-gradient(circle at 92% 8%, rgba(6, 182, 212, 0.13), transparent 32%),
                radial-gradient(circle at 50% 96%, rgba(99, 102, 241, 0.08), transparent 40%),
                #0B0F19;
            color: #F1F5F9;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
        }
        /* Hide default Streamlit chrome for standalone SaaS website feel */
        #MainMenu, footer, [data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"] {
            visibility: hidden;
            height: 0;
            display: none !important;
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 3rem;
            max-width: 1340px;
        }

        /* Control Studio Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0E1422 0%, #0B0F19 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        .sm-brand-row {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin-bottom: 0.25rem;
        }
        .sm-brand-mark {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.15rem;
            background: linear-gradient(135deg, #6366F1 0%, #06B6D4 100%);
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.42);
        }
        .sm-brand-name {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.22rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.1;
        }
        .sm-brand-tag {
            font-size: 0.72rem;
            color: #94A3B8;
            letter-spacing: 0.02em;
        }

        /* Wix Editorial Hero Banner */
        .sm-hero {
            position: relative;
            overflow: hidden;
            border-radius: 22px;
            padding: 2.15rem 2.35rem 1.85rem 2.35rem;
            margin-bottom: 1.05rem;
            background:
                radial-gradient(circle at 82% 20%, rgba(6, 182, 212, 0.24), transparent 44%),
                linear-gradient(135deg, rgba(99, 102, 241, 0.22) 0%, #131A2A 55%, rgba(19, 26, 42, 0.96) 100%);
            border: 1px solid rgba(255, 255, 255, 0.09);
            box-shadow: 0 18px 50px rgba(2, 6, 23, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        }
        .sm-hero-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #67E8F9;
            margin-bottom: 0.65rem;
        }
        .sm-hero-title {
            font-size: clamp(1.75rem, 3vw, 2.45rem);
            font-weight: 800;
            line-height: 1.14;
            margin: 0 0 0.65rem 0;
            background: linear-gradient(92deg, #FFFFFF 0%, #E0E7FF 52%, #67E8F9 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            max-width: 780px;
        }
        .sm-hero-sub {
            color: #CBD5E1;
            font-size: 0.99rem;
            line-height: 1.55;
            max-width: 680px;
            margin: 0 0 1.2rem 0;
        }
        .sm-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.52rem;
        }
        .sm-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.3rem 0.78rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: rgba(11, 15, 25, 0.65);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: #E2E8F0;
        }
        .sm-pill-green {
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(52, 211, 153, 0.4);
            color: #6EE7B7;
        }
        .sm-pill-indigo {
            background: rgba(99, 102, 241, 0.2);
            border-color: rgba(129, 140, 248, 0.48);
            color: #C7D2FE;
        }
        .sm-pill-cyan {
            background: rgba(6, 182, 212, 0.16);
            border-color: rgba(34, 211, 238, 0.44);
            color: #67E8F9;
        }

        /* Asymmetric 4-Card Bento Feature Showcase */
        .sm-bento-grid {
            display: grid;
            grid-template-columns: 1.35fr 1fr;
            gap: 0.85rem;
            margin-bottom: 0.85rem;
        }
        .sm-bento-grid-flip {
            display: grid;
            grid-template-columns: 1fr 1.35fr;
            gap: 0.85rem;
            margin-bottom: 1.15rem;
        }
        @media (max-width: 820px) {
            .sm-bento-grid, .sm-bento-grid-flip {
                grid-template-columns: 1fr;
            }
        }
        .sm-bento-card {
            background: #131A2A;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 1.15rem 1.3rem;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .sm-bento-card:hover {
            transform: translateY(-3px);
            border-color: rgba(99, 102, 241, 0.5);
            box-shadow: 0 12px 28px rgba(99, 102, 241, 0.14);
        }
        .sm-bento-accent {
            background: linear-gradient(145deg, rgba(99, 102, 241, 0.16) 0%, #131A2A 65%);
        }
        .sm-bento-cyan {
            background: linear-gradient(145deg, rgba(6, 182, 212, 0.14) 0%, #131A2A 65%);
        }
        .sm-bento-kicker {
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #818CF8;
            margin-bottom: 0.32rem;
        }
        .sm-bento-title {
            font-size: 1.04rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.25rem;
        }
        .sm-bento-desc {
            font-size: 0.84rem;
            color: #94A3B8;
            line-height: 1.48;
            margin: 0;
        }

        /* Elevated KPI Bento Cards */
        [data-testid="stMetric"] {
            background: #131A2A;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.32);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            border-color: rgba(6, 182, 212, 0.5);
            box-shadow: 0 12px 30px rgba(6, 182, 212, 0.12);
        }
        [data-testid="stMetricLabel"] {
            color: #94A3B8 !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
        }
        [data-testid="stMetricValue"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            color: #F8FAFC !important;
            font-weight: 700 !important;
        }

        /* Segmented Rounded Tabs */
        [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: #131A2A;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px;
            padding: 0.36rem;
            margin-bottom: 1.15rem;
        }
        button[data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 0.52rem 1.05rem !important;
            color: #CBD5E1 !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            border: none !important;
            background: transparent !important;
            transition: all 0.18s ease !important;
        }
        button[data-baseweb="tab"]:hover {
            color: #F8FAFC !important;
            background: rgba(99, 102, 241, 0.14) !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #FFFFFF !important;
            background: linear-gradient(135deg, #6366F1 0%, #06B6D4 100%) !important;
            box-shadow: 0 5px 18px rgba(99, 102, 241, 0.42) !important;
        }
        [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Buttons & Download Button */
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            background: #172033 !important;
            color: #E2E8F0 !important;
            font-weight: 600 !important;
            transition: all 0.18s ease !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-1px);
            border-color: rgba(129, 140, 248, 0.65) !important;
            background: #1E293B !important;
            color: #FFFFFF !important;
            box-shadow: 0 6px 18px rgba(99, 102, 241, 0.2) !important;
        }
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
            background: linear-gradient(135deg, #6366F1 0%, #06B6D4 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.16) !important;
            color: #FFFFFF !important;
            box-shadow: 0 6px 22px rgba(99, 102, 241, 0.36) !important;
        }
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
            box-shadow: 0 10px 28px rgba(6, 182, 212, 0.38) !important;
            filter: brightness(1.06);
        }

        /* Wix-style Source Citation Card */
        .sm-cite-card {
            border-radius: 14px;
            padding: 0.85rem 0.92rem;
            background: #131A2A;
            border: 1px solid rgba(99, 102, 241, 0.36);
            border-left: 4px solid #06B6D4;
            box-shadow: 0 8px 24px rgba(6, 182, 212, 0.1);
            margin-bottom: 0.45rem;
        }
        .sm-cite-refusal {
            border-color: rgba(244, 63, 94, 0.42);
            border-left: 4px solid #F43F5E;
            box-shadow: 0 8px 22px rgba(244, 63, 94, 0.1);
        }
        .sm-cite-header {
            font-size: 0.69rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #67E8F9;
            margin-bottom: 0.35rem;
        }
        .sm-cite-refusal .sm-cite-header {
            color: #FDA4AF;
        }
        .sm-cite-doc {
            color: #F1F5F9;
            font-weight: 600;
            font-size: 0.79rem;
            word-break: break-word;
            margin-bottom: 0.48rem;
        }
        .sm-cite-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.32rem;
        }
        .sm-page-badge {
            display: inline-block;
            padding: 0.17rem 0.52rem;
            border-radius: 6px;
            font-size: 0.7rem;
            font-weight: 600;
            background: rgba(99, 102, 241, 0.22);
            border: 1px solid rgba(129, 140, 248, 0.42);
            color: #E0E7FF;
        }
        .sm-conf-badge {
            display: inline-block;
            padding: 0.17rem 0.52rem;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 700;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #6EE7B7;
        }
        .sm-conf-refusal {
            background: rgba(244, 63, 94, 0.18);
            border: 1px solid rgba(251, 113, 133, 0.45);
            color: #FDA4AF;
        }
        .sm-snippet {
            font-size: 0.8rem;
            line-height: 1.5;
            color: #CBD5E1;
            padding: 0.65rem 0.78rem;
            border-radius: 8px;
            background: rgba(11, 15, 25, 0.85);
            border-left: 3px solid #6366F1;
            font-style: italic;
        }

        /* Sidebar File Cards & Pomodoro Widget */
        .sm-file-card {
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 0.62rem 0.78rem;
            margin-bottom: 0.48rem;
            background: #131A2A;
            transition: border-color 0.18s ease;
        }
        .sm-file-card:hover {
            border-color: rgba(6, 182, 212, 0.45);
        }
        .sm-file-name {
            font-weight: 600;
            font-size: 0.83rem;
            color: #F1F5F9;
            word-break: break-word;
            margin-bottom: 0.22rem;
        }
        .sm-file-meta {
            font-size: 0.73rem;
            color: #94A3B8;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .sm-badge-indexed {
            padding: 0.12rem 0.48rem;
            border-radius: 999px;
            font-size: 0.68rem;
            font-weight: 700;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.42);
            color: #6EE7B7;
        }
        .sm-badge-pending {
            padding: 0.12rem 0.48rem;
            border-radius: 999px;
            font-size: 0.68rem;
            font-weight: 600;
            background: rgba(251, 191, 36, 0.14);
            border: 1px solid rgba(251, 191, 36, 0.4);
            color: #FCD34D;
        }
        .sm-pomo-box {
            background: linear-gradient(150deg, rgba(99, 102, 241, 0.14), #131A2A);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 14px;
            padding: 0.85rem 0.95rem;
            text-align: center;
            margin-bottom: 0.5rem;
        }
        .sm-pomo-mode {
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #67E8F9;
            margin-bottom: 0.15rem;
        }
        .sm-pomo-time {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.95rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: 0.04em;
            line-height: 1.15;
        }
        .sm-pomo-state {
            font-size: 0.72rem;
            color: #94A3B8;
            margin-top: 0.18rem;
        }

        /* Editorial Formula, Chart & Flashcard Surfaces */
        .sm-formula {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.89rem;
            color: #E0F2FE;
            padding: 0.65rem 0.85rem;
            border-radius: 10px;
            background: #0B0F19;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-left: 3px solid #06B6D4;
            overflow-x: auto;
        }
        .sm-chart-card {
            border-radius: 16px;
            padding: 0.95rem 1.15rem 0.4rem 1.15rem;
            background: #131A2A;
            border: 1px solid rgba(255, 255, 255, 0.08);
            margin-bottom: 0.5rem;
        }
        .sm-chart-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.98rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
        }
        .sm-chart-sub {
            font-size: 0.78rem;
            color: #94A3B8;
            margin: 0.1rem 0 0.15rem 0;
        }
        .sm-flashcard {
            border-radius: 20px;
            padding: 2rem 2.2rem;
            min-height: 215px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
            margin-bottom: 0.9rem;
        }
        .sm-fc-front {
            background: linear-gradient(145deg, rgba(99, 102, 241, 0.22) 0%, #131A2A 72%);
            border: 1px solid rgba(129, 140, 248, 0.45);
            box-shadow: 0 14px 36px rgba(99, 102, 241, 0.16);
        }
        .sm-fc-back {
            background: linear-gradient(145deg, rgba(6, 182, 212, 0.2) 0%, #131A2A 72%);
            border: 1px solid rgba(34, 211, 238, 0.48);
            box-shadow: 0 14px 36px rgba(6, 182, 212, 0.16);
        }
        .sm-fc-meta {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .sm-fc-side {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #C7D2FE;
        }
        .sm-fc-back .sm-fc-side {
            color: #67E8F9;
        }
        .sm-fc-body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.2rem;
            font-weight: 600;
            line-height: 1.5;
            color: #F8FAFC;
            margin: 1.15rem 0;
        }
        .sm-fc-back .sm-fc-body {
            font-family: 'Inter', sans-serif;
            font-size: 1.02rem;
            font-weight: 500;
            color: #E2E8F0;
        }
        .sm-weak-badge {
            display: inline-block;
            padding: 0.1rem 0.48rem;
            border-radius: 999px;
            font-size: 0.69rem;
            font-weight: 700;
            background: rgba(244, 63, 94, 0.18);
            border: 1px solid rgba(251, 113, 133, 0.42);
            color: #FDA4AF;
            margin-left: 0.35rem;
        }
        .sm-strong-badge {
            display: inline-block;
            padding: 0.1rem 0.48rem;
            border-radius: 999px;
            font-size: 0.69rem;
            font-weight: 700;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.42);
            color: #6EE7B7;
            margin-left: 0.35rem;
        }
        [data-testid="stChatMessage"] {
            background: rgba(19, 26, 42, 0.78);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 16px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.72rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session State & Helpers
# ---------------------------------------------------------------------------

def _format_file_size(num_bytes: int) -> str:
    """Format byte counts into KB or MB strings."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _format_mmss(total_seconds: int) -> str:
    """Format seconds into MM:SS string for the Pomodoro widget."""
    clamped = max(0, int(total_seconds))
    mins, secs = divmod(clamped, 60)
    return f"{mins:02d}:{secs:02d}"


def _init_session_state() -> None:
    """Initialize all persistent ``st.session_state`` keys."""
    defaults: dict[str, Any] = {
        "uploaded_docs": [],
        "indexed_docs": set(),
        "study_goal_min": 60,
        "show_showcase": None,  # None = auto (collapses once user starts studying)
        "pomo_preset": "25m Focus",
        "pomo_running": False,
        "pomo_started_at": None,
        "pomo_remaining_sec": POMODORO_PRESETS["25m Focus"],
        "pomo_sessions_done": 0,
        "questions_asked": 0,
        "summaries": {},
        "quiz_submitted": False,
        "quiz_result": None,
        "quiz_history": [],
        "quiz_version": 0,
        "fc_index": 0,
        "fc_flipped": False,
        "fc_status": {},  # card_id -> "mastered" | "review"
        "topic_mastery": dict(DEFAULT_TOPIC_MASTERY),
        "study_breakdown": dict(DEFAULT_STUDY_BREAKDOWN),
        "weekly_activity": {d: dict(v) for d, v in DEFAULT_WEEKLY_ACTIVITY.items()},
        "chat_history": [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **AI StudyMate**! Upload PDFs in the Control Studio sidebar, "
                    "index them in one click, and ask any question below. Every grounded reply "
                    "pairs a concise explanation with a **Source Citation Box** and expandable "
                    "highlighted PDF snippet.\n\n"
                    "*Try a starter prompt pill below or ask an off-topic question "
                    "(e.g., \"What is the weather today?\") to test strict grounding.*"
                ),
                "page": "Page 1",
                "paragraph": "Para 1",
                "confidence": "99% Match",
                "source_file": DEMO_DOCUMENT_NAME,
                "snippet": (
                    "AI StudyMate grounds answers, summaries, quizzes, and flashcards exclusively "
                    "in student-uploaded PDFs—verifying every page and paragraph reference."
                ),
                "is_refusal": False,
            }
        ],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_session() -> None:
    """Reset interactive mock study state back to defaults."""
    for key in list(st.session_state.keys()):
        if key.startswith(("quiz_v", "prompt_chip_")):
            del st.session_state[key]
    for key in (
        "indexed_docs",
        "show_showcase",
        "pomo_running",
        "pomo_started_at",
        "pomo_remaining_sec",
        "pomo_sessions_done",
        "chat_history",
        "questions_asked",
        "summaries",
        "quiz_submitted",
        "quiz_result",
        "quiz_history",
        "quiz_version",
        "fc_index",
        "fc_flipped",
        "fc_status",
        "topic_mastery",
        "study_breakdown",
        "weekly_activity",
    ):
        if key in st.session_state:
            del st.session_state[key]
    _init_session_state()


def _has_started_studying() -> bool:
    """Return True once the user interacts with chat, summaries, quiz, or flashcards."""
    return bool(
        st.session_state.questions_asked > 0
        or st.session_state.summaries
        or st.session_state.quiz_submitted
        or st.session_state.fc_status
    )


def _bump_activity(minutes: int, category: str, accuracy: int | None = None) -> None:
    """Increment today's study minutes, optional accuracy, and breakdown hours."""
    weekday = datetime.now().strftime("%a")
    if weekday in st.session_state.weekly_activity:
        st.session_state.weekly_activity[weekday]["minutes"] += minutes
        if accuracy is not None:
            st.session_state.weekly_activity[weekday]["accuracy"] = accuracy

    if category in st.session_state.study_breakdown:
        st.session_state.study_breakdown[category] = round(
            st.session_state.study_breakdown[category] + (minutes / 60.0), 2
        )


def _generate_mock_answer(question: str, uploaded_names: list[str]) -> dict[str, Any]:
    """Return a deterministic mock grounded answer with snippet (or strict refusal)."""
    lowered = question.strip().lower()
    active_source = uploaded_names[0] if uploaded_names else DEMO_DOCUMENT_NAME

    if any(term in lowered for term in REFUSAL_KEYWORDS):
        return {
            "role": "assistant",
            "content": (
                "**Not found in your documents.**\n\n"
                "I can only answer from the PDFs you uploaded — this topic isn't supported "
                "by any indexed passage."
            ),
            "page": "No Citation",
            "paragraph": "Refused",
            "confidence": "0% Match",
            "source_file": "Strict Grounding",
            "snippet": "Similarity score below grounding threshold (0.35). No matching passage found in uploaded PDFs.",
            "is_refusal": True,
        }

    for entry in MOCK_QA_RESPONSES:
        if any(kw in lowered for kw in entry["keywords"]):
            if uploaded_names:
                idx = hash(entry["topic"]) % len(uploaded_names)
                active_source = uploaded_names[idx]
            return {
                "role": "assistant",
                "content": entry["answer"],
                "page": entry["page"],
                "paragraph": entry["paragraph"],
                "confidence": entry["confidence"],
                "source_file": active_source,
                "snippet": entry["snippet"],
                "is_refusal": False,
            }

    return {
        "role": "assistant",
        "content": (
            f"Based on your study material in **`{active_source}`**, here is a grounded "
            "mock response addressing your query:\n\n"
            f"> *\"{question.strip()}\"*\n\n"
            "The matched passage introduces the core definition, key assumptions, and worked "
            "examples later in the chapter. Real PyMuPDF + ChromaDB retrieval plugs in during "
            "the upcoming backend RAG sprint."
        ),
        "page": "Page 3",
        "paragraph": "Para 2",
        "confidence": "92% Match",
        "source_file": active_source,
        "snippet": (
            f"Matched section summarizing core principles related to \"{question.strip()}\" "
            "along with supporting definitions and worked examples."
        ),
        "is_refusal": False,
    }


def _submit_chat_prompt(prompt: str, uploaded_names: list[str]) -> None:
    """Append user prompt and mock grounded reply to chat history."""
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    st.session_state.chat_history.append(_generate_mock_answer(prompt, uploaded_names))
    st.session_state.questions_asked += 1
    _bump_activity(4, "Chat Q&A")


def _export_summary_markdown(pdf_name: str, style: str, data: dict[str, Any]) -> str:
    """Build a clean downloadable Markdown document from a generated summary."""
    lines = [
        f"# AI StudyMate — {style}",
        "",
        f"**Source Document:** `{pdf_name}`  ",
        f"**Exported:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Overview",
        data["lead"],
        "",
        "## Key Takeaways",
    ]
    for point, ref in data["takeaways"]:
        lines.append(f"- {point} *({ref})*")

    lines.extend(["", "## Key Concepts & Highlights"])
    for title, desc in data["highlights"]:
        lines.append(f"- **{title}:** {desc}")

    lines.extend(["", "## Formulas & Rules"])
    for title, formula, page_ref in data["formulas"]:
        lines.append(f"- **{title}** *({page_ref})*: `{formula}`")

    lines.extend(["", "## Exam Revision Checklist"])
    for item in data["checklist"]:
        lines.append(f"- [ ] {item}")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------

def _build_radar_chart(topic_mastery: dict[str, int]) -> go.Figure:
    """Dark-themed interactive Topic Mastery Radar / Spider Chart."""
    labels = list(topic_mastery.keys())
    values = list(topic_mastery.values())

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor="rgba(99, 102, 241, 0.28)",
            line={"color": "#818CF8", "width": 2.6},
            marker={"color": "#06B6D4", "size": 8, "line": {"color": "#0B0F19", "width": 1.5}},
            name="Mastery",
            hovertemplate="<b>%{theta}</b><br>Mastery: %{r}%<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 96, "r": 96, "t": 32, "b": 32},
        height=315,
        showlegend=False,
        font={"color": "#CBD5E1", "size": 12, "family": "Inter, sans-serif"},
        polar={
            "bgcolor": "rgba(11, 15, 25, 0.65)",
            "radialaxis": {
                "visible": True,
                "range": [0, 100],
                "tickvals": [25, 50, 75, 100],
                "tickfont": {"color": "#64748B", "size": 10},
                "gridcolor": "rgba(255, 255, 255, 0.08)",
                "linecolor": "rgba(255, 255, 255, 0.1)",
            },
            "angularaxis": {
                "tickfont": {"color": "#E2E8F0", "size": 12},
                "gridcolor": "rgba(255, 255, 255, 0.09)",
                "linecolor": "rgba(255, 255, 255, 0.1)",
            },
        },
    )
    return fig


def _build_donut_chart(study_breakdown: dict[str, float]) -> go.Figure:
    """Dark-themed Study Time Breakdown Donut Chart (hole=0.55)."""
    df = pd.DataFrame(
        {"Activity": list(study_breakdown.keys()), "Hours": list(study_breakdown.values())}
    )
    total_hours = df["Hours"].sum()

    fig = px.pie(
        df,
        names="Activity",
        values="Hours",
        hole=0.55,
        color="Activity",
        color_discrete_map={
            "Reading PDFs": "#6366F1",
            "Chat Q&A": "#06B6D4",
            "Summaries": "#A855F7",
            "Practice Quizzes": "#10B981",
        },
    )
    fig.update_traces(
        textposition="outside",
        textinfo="percent",
        textfont={"color": "#E2E8F0", "size": 12},
        marker={"line": {"color": "#0B0F19", "width": 2.5}},
        hovertemplate="<b>%{label}</b><br>%{value:.1f} hrs (%{percent})<extra></extra>",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 20, "r": 20, "t": 22, "b": 44},
        height=315,
        font={"color": "#CBD5E1", "size": 12, "family": "Inter, sans-serif"},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.05,
            "xanchor": "center",
            "x": 0.5,
            "font": {"color": "#CBD5E1", "size": 11},
        },
        annotations=[
            {
                "text": f"<b>{total_hours:.1f}h</b><br><span style='color:#94A3B8;font-size:11px'>Total</span>",
                "x": 0.5,
                "y": 0.5,
                "font": {"size": 19, "color": "#F8FAFC"},
                "showarrow": False,
            }
        ],
    )
    return fig


def _build_weekly_area_chart(
    weekly_activity: dict[str, dict[str, float | int]],
    daily_goal: int,
) -> go.Figure:
    """Smooth spline Weekly Focus Area Chart with dual-axis accuracy trend & goal line."""
    weekday_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    df = pd.DataFrame(
        [
            {
                "Day": d,
                "Minutes": weekly_activity[d]["minutes"],
                "Accuracy": weekly_activity[d]["accuracy"],
            }
            for d in weekday_order
        ]
    )

    fig = px.area(df, x="Day", y="Minutes", line_shape="spline", markers=True)
    fig.update_traces(
        line={"color": "#06B6D4", "width": 3},
        fillcolor="rgba(6, 182, 212, 0.2)",
        marker={"color": "#818CF8", "size": 7, "line": {"color": "#0B0F19", "width": 1.5}},
        name="Study Minutes",
        hovertemplate="<b>%{x}</b><br>Study Time: %{y} min<extra></extra>",
        showlegend=True,
    )
    fig.add_trace(
        go.Scatter(
            x=df["Day"],
            y=df["Accuracy"],
            mode="lines+markers",
            name="Quiz Accuracy (%)",
            yaxis="y2",
            line={"color": "#34D399", "width": 2.4, "dash": "dot", "shape": "spline"},
            marker={"color": "#34D399", "size": 6},
            hovertemplate="<b>%{x}</b><br>Quiz Accuracy: %{y}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=daily_goal,
        line_dash="dash",
        line_color="rgba(251, 191, 36, 0.7)",
        annotation_text=f"Goal: {daily_goal}m",
        annotation_position="top left",
        annotation_font={"color": "#FCD34D", "size": 11},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 16, "r": 16, "t": 22, "b": 12},
        height=305,
        hovermode="x unified",
        font={"color": "#CBD5E1", "size": 12, "family": "Inter, sans-serif"},
        xaxis={
            "categoryorder": "array",
            "categoryarray": weekday_order,
            "showgrid": False,
            "linecolor": "rgba(255, 255, 255, 0.12)",
            "title": None,
        },
        yaxis={
            "title": "Minutes",
            "gridcolor": "rgba(255, 255, 255, 0.07)",
            "zeroline": False,
            "range": [0, max(100, int(df["Minutes"].max()) + 20, daily_goal + 15)],
        },
        yaxis2={
            "title": "Accuracy (%)",
            "overlaying": "y",
            "side": "right",
            "range": [0, 105],
            "tickvals": [0, 25, 50, 75, 100],
            "showgrid": False,
            "tickfont": {"color": "#6EE7B7"},
            "title_font": {"color": "#6EE7B7"},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "right",
            "x": 1.0,
            "font": {"color": "#CBD5E1", "size": 11},
        },
    )
    return fig


# ---------------------------------------------------------------------------
# UI Components
# ---------------------------------------------------------------------------

def _render_hero_and_bento() -> None:
    """Render editorial Wix-style hero banner + collapsible 4-card Bento showcase."""
    st.markdown(
        """
        <div class="sm-hero">
            <div class="sm-hero-eyebrow">✦ AI StudyMate Studio · Editorial Workspace</div>
            <div class="sm-hero-title">Turn Static PDFs into Your Personal AI Tutor</div>
            <div class="sm-hero-sub">
                Ask citation-backed questions with highlighted source snippets, export
                structured study briefs, drill with flip-flashcards and adaptive quizzes,
                and visualize chapter mastery in real time.
            </div>
            <div class="sm-pill-row">
                <span class="sm-pill sm-pill-green">● Frontend v2.0 Ready</span>
                <span class="sm-pill sm-pill-indigo">⚡ Mock RAG Engine Active</span>
                <span class="sm-pill sm-pill-cyan">📌 Strict Grounding Verified</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    auto_collapse = _has_started_studying()
    show_pref = st.session_state.show_showcase
    should_show = (not auto_collapse) if show_pref is None else bool(show_pref)

    if should_show:
        st.markdown(
            """
            <div class="sm-bento-grid">
                <div class="sm-bento-card sm-bento-accent">
                    <div class="sm-bento-kicker">01 · Verified Q&amp;A</div>
                    <div class="sm-bento-title">Instant Citations &amp; Snippets</div>
                    <p class="sm-bento-desc">
                        Every assistant answer pairs crisp explanations with document name,
                        exact page &amp; paragraph badge, confidence score, and an expandable highlighted snippet.
                    </p>
                </div>
                <div class="sm-bento-card">
                    <div class="sm-bento-kicker">02 · Structured Recall</div>
                    <div class="sm-bento-title">Smart Summaries</div>
                    <p class="sm-bento-desc">
                        Generate Executive Briefs, Exam Revision Notes, or Formula Sheets and export them cleanly as Markdown.
                    </p>
                </div>
            </div>
            <div class="sm-bento-grid-flip">
                <div class="sm-bento-card">
                    <div class="sm-bento-kicker">03 · Active Recall</div>
                    <div class="sm-bento-title">Adaptive Quizzes &amp; Flashcards</div>
                    <p class="sm-bento-desc">
                        Score yourself with live progress MCQs and flip-card decks synced directly to your mastery stats.
                    </p>
                </div>
                <div class="sm-bento-card sm-bento-cyan">
                    <div class="sm-bento-kicker">04 · Live Insights</div>
                    <div class="sm-bento-title">Mastery Analytics</div>
                    <p class="sm-bento-desc">
                        Explore interactive Plotly radar charts, study-time donuts, weekly focus curves, and weak-area signals.
                    </p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([6, 1.35])
        with c2:
            if st.button("Hide Showcase ↑", key="hide_showcase_btn", width="stretch"):
                st.session_state.show_showcase = False
                st.rerun()
    else:
        c1, c2 = st.columns([5.6, 1.6])
        with c1:
            st.caption("✦ Focus mode active — feature showcase collapsed so you have more room to study.")
        with c2:
            if st.button("Show Showcase ↓", key="show_showcase_btn", width="stretch"):
                st.session_state.show_showcase = True
                st.rerun()


def _render_pomodoro_widget() -> None:
    """Render sidebar Pomodoro Focus Timer & Study Goal Tracker."""
    st.markdown("### ⏱️ Focus Timer & Goal")
    preset = st.selectbox(
        "Session preset",
        options=list(POMODORO_PRESETS.keys()),
        index=list(POMODORO_PRESETS.keys()).index(st.session_state.pomo_preset),
        label_visibility="collapsed",
        key="pomo_preset_select",
    )
    if preset != st.session_state.pomo_preset:
        st.session_state.pomo_preset = preset
        st.session_state.pomo_running = False
        st.session_state.pomo_started_at = None
        st.session_state.pomo_remaining_sec = POMODORO_PRESETS[preset]

    total_sec = POMODORO_PRESETS[st.session_state.pomo_preset]
    if st.session_state.pomo_running and st.session_state.pomo_started_at is not None:
        elapsed = int(time.time() - st.session_state.pomo_started_at)
        display_sec = max(0, st.session_state.pomo_remaining_sec - elapsed)
        state_label = "Focus active · refreshes on interaction"
    else:
        display_sec = int(st.session_state.pomo_remaining_sec)
        state_label = "Paused" if display_sec < total_sec else "Ready to focus"

    st.markdown(
        f"""
        <div class="sm-pomo-box">
            <div class="sm-pomo-mode">{html.escape(st.session_state.pomo_preset)}</div>
            <div class="sm-pomo-time">{_format_mmss(display_sec)}</div>
            <div class="sm-pomo-state">{state_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    progress_val = min(1.0, max(0.0, (total_sec - display_sec) / total_sec)) if total_sec else 0.0
    st.progress(progress_val)

    b1, b2, b3 = st.columns(3)
    with b1:
        if not st.session_state.pomo_running:
            if st.button("▶ Start", key="pomo_start", width="stretch"):
                st.session_state.pomo_running = True
                st.session_state.pomo_started_at = time.time()
                st.rerun()
        else:
            if st.button("⏸ Pause", key="pomo_pause", width="stretch"):
                elapsed = int(time.time() - (st.session_state.pomo_started_at or time.time()))
                st.session_state.pomo_remaining_sec = max(0, st.session_state.pomo_remaining_sec - elapsed)
                st.session_state.pomo_running = False
                st.session_state.pomo_started_at = None
                st.rerun()
    with b2:
        if st.button("↺ Reset", key="pomo_reset", width="stretch"):
            st.session_state.pomo_running = False
            st.session_state.pomo_started_at = None
            st.session_state.pomo_remaining_sec = total_sec
            st.rerun()
    with b3:
        if st.button("✓ Log", key="pomo_log", width="stretch", help="Log completed session into today's study time"):
            mins_logged = max(5, total_sec // 60)
            st.session_state.pomo_sessions_done += 1
            st.session_state.pomo_running = False
            st.session_state.pomo_started_at = None
            st.session_state.pomo_remaining_sec = total_sec
            _bump_activity(mins_logged, "Reading PDFs")
            st.toast(f"Logged +{mins_logged} min focus session!", icon="🔥")
            st.rerun()

    st.session_state.study_goal_min = st.slider(
        "Daily Study Goal (min)",
        min_value=15,
        max_value=180,
        value=int(st.session_state.study_goal_min),
        step=15,
        format="%d min",
    )
    today_key = datetime.now().strftime("%a")
    today_mins = int(st.session_state.weekly_activity.get(today_key, {}).get("minutes", 0))
    goal_ratio = min(1.0, today_mins / st.session_state.study_goal_min)
    st.caption(
        f"Today: **{today_mins} / {st.session_state.study_goal_min} min** "
        f"· Sessions logged: **{st.session_state.pomo_sessions_done}**"
    )
    st.progress(goal_ratio)


def _render_sidebar() -> list[str]:
    """Render Control Studio sidebar with PDF library, indexer, Pomodoro, and reset."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sm-brand-row">
                <div class="sm-brand-mark">📚</div>
                <div>
                    <div class="sm-brand-name">AI StudyMate</div>
                    <div class="sm-brand-tag">Control Studio · Mock RAG</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("### 📄 Document Library")
        uploaded_files = st.file_uploader(
            "Drag & drop PDFs here",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload lecture notes, textbooks, or slide exports in PDF format.",
        )

        docs: list[dict[str, Any]] = []
        if uploaded_files:
            for idx, f in enumerate(uploaded_files, start=1):
                est_pages = max(4, min(140, round(f.size / 18_000) or 6))
                docs.append(
                    {
                        "name": f.name,
                        "size": _format_file_size(f.size),
                        "pages": est_pages,
                        "indexed": f.name in st.session_state.indexed_docs,
                        "id": idx,
                    }
                )
        st.session_state.uploaded_docs = docs

        if docs:
            st.caption(f"**{len(docs)} PDF{'s' if len(docs) != 1 else ''}** in workspace")
            for doc in docs:
                safe_name = html.escape(doc["name"])
                pill = (
                    '<span class="sm-badge-indexed">✓ Indexed</span>'
                    if doc["indexed"]
                    else '<span class="sm-badge-pending">● Ready</span>'
                )
                st.markdown(
                    f"""
                    <div class="sm-file-card">
                        <div class="sm-file-name">📄 {safe_name}</div>
                        <div class="sm-file-meta">
                            <span>{doc["size"]} · ~{doc["pages"]} pp</span>
                            {pill}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info(
                f"No PDFs uploaded yet. Explore every tab with `{DEMO_DOCUMENT_NAME}` "
                "or drop your own `.pdf` notes above."
            )

        if st.button("⚡ Index PDFs (Preview)", type="primary", width="stretch"):
            with st.spinner("Chunking & building mock vector index..."):
                time.sleep(0.3)
            target_names = [d["name"] for d in docs] if docs else [DEMO_DOCUMENT_NAME]
            st.session_state.indexed_docs.update(target_names)
            _bump_activity(3, "Reading PDFs")
            st.toast(f"Indexed {len(target_names)} PDF(s) cleanly!", icon="✅")
            st.rerun()

        if st.session_state.indexed_docs:
            cnt = len(st.session_state.indexed_docs)
            st.success(f"✓ {cnt} PDF{'s' if cnt != 1 else ''} indexed in mock store")

        st.divider()
        _render_pomodoro_widget()

        st.divider()
        st.caption(
            "**Mock Data Mode** — Backend RAG (`PyMuPDF`, `ChromaDB`, `SQLite`) connects next sprint."
        )
        if st.button("🔄 Reset Session Data", width="stretch"):
            _reset_session()
            st.rerun()

    return [doc["name"] for doc in docs]


def _render_citation_card(message: dict[str, Any], show_snippet: bool = True) -> None:
    """Render Wix-style Source Citation Box with optional Highlighted Snippet expander."""
    is_refusal = bool(message.get("is_refusal"))
    card_cls = "sm-cite-card sm-cite-refusal" if is_refusal else "sm-cite-card"
    default_header = "🚫 Grounding Refusal" if is_refusal else "📌 Source Citation"
    header = html.escape(str(message.get("header", default_header)))
    doc_name = html.escape(str(message.get("source_file", DEMO_DOCUMENT_NAME)))
    page_label = html.escape(str(message.get("page", "Page 1")))
    para_label = html.escape(str(message.get("paragraph", "Para 1")))
    conf_label = html.escape(str(message.get("confidence", "95% Match")))
    conf_cls = "sm-conf-badge sm-conf-refusal" if is_refusal else "sm-conf-badge"

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="sm-cite-header">{header}</div>
            <div class="sm-cite-doc">📄 {doc_name}</div>
            <div class="sm-cite-badges">
                <span class="sm-page-badge">{page_label} · {para_label}</span>
                <span class="{conf_cls}">{conf_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if show_snippet and message.get("snippet"):
        safe_snippet = html.escape(str(message["snippet"]))
        with st.expander("View Highlighted Snippet"):
            st.markdown(
                f'<div class="sm-snippet">“{safe_snippet}”</div>',
                unsafe_allow_html=True,
            )


def _render_chat_tab(uploaded_names: list[str]) -> None:
    """Render Chat Q&A tab with [4, 1.3] citation card + snippet expander + 3 starter pills."""
    header_col, action_col = st.columns([5.2, 1.15])
    with header_col:
        st.markdown("### Source-Backed Chat Q&A")
        source_note = (
            f"Grounding answers across **{len(uploaded_names)}** uploaded PDF"
            f"{'s' if len(uploaded_names) != 1 else ''}."
            if uploaded_names
            else f"Previewing grounded citations with `{DEMO_DOCUMENT_NAME}`."
        )
        st.caption(f"{source_note} Expand any citation box to inspect the highlighted passage.")
    with action_col:
        if st.button("🗑️ Clear Chat", width="stretch"):
            st.session_state.chat_history = st.session_state.chat_history[:1]
            st.session_state.questions_asked = 0
            st.rerun()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                col_ans, col_cite = st.columns([4, 1.3], gap="medium")
                with col_ans:
                    st.markdown(message["content"])
                with col_cite:
                    _render_citation_card(message, show_snippet=True)
            else:
                st.markdown(message["content"])

    st.markdown("")
    st.caption("⚡ **Starter Prompt Pills** — click to ask instantly:")
    chip_cols = st.columns(3, gap="small")
    for idx, chip_text in enumerate(QUICK_PROMPT_CHIPS):
        with chip_cols[idx]:
            if st.button(f"✨ {chip_text}", key=f"prompt_chip_{idx}", width="stretch"):
                _submit_chat_prompt(chip_text, uploaded_names)
                st.rerun()

    user_prompt = st.chat_input("Ask anything about your uploaded PDFs...")
    if user_prompt:
        _submit_chat_prompt(user_prompt, uploaded_names)
        st.rerun()


def _render_summary_tab(uploaded_names: list[str]) -> None:
    """Render Summary & Key Concepts Bento view with .md export download button."""
    st.markdown("### Summary & Key Concepts")
    st.caption("Switch between Executive Brief, Exam Revision Notes, or Formula Sheet and export to Markdown.")

    pdf_options = uploaded_names if uploaded_names else [DEMO_DOCUMENT_NAME]
    if not uploaded_names:
        st.info(
            f"Upload a PDF in the Control Studio sidebar for custom docs. Previewing with `{DEMO_DOCUMENT_NAME}`."
        )

    c1, c2 = st.columns([3.4, 1.5], vertical_alignment="bottom")
    with c1:
        selected_pdf = st.selectbox("Select Document", options=pdf_options, key="summary_pdf_select")
    with c2:
        generate_clicked = st.button("✨ Generate Summary", type="primary", width="stretch")

    summary_style = st.radio(
        "Summary Style",
        options=SUMMARY_STYLES,
        horizontal=True,
        key="summary_style_radio",
    )

    cache_key = f"{selected_pdf}::{summary_style}"
    if generate_clicked:
        st.session_state.summaries[cache_key] = {
            "pdf": selected_pdf,
            "style": summary_style,
            "generated_at": datetime.now().strftime("%H:%M"),
            "data": MOCK_SUMMARIES[summary_style],
        }
        _bump_activity(6, "Summaries")
        st.success(f"Generated **{summary_style}** for `{selected_pdf}`.")

    entry = st.session_state.summaries.get(cache_key)
    if not entry:
        st.info("Choose a document & style above, then click **Generate Summary** to build your Bento notes.")
        return

    data = entry["data"]
    md_export = _export_summary_markdown(entry["pdf"], entry["style"], data)
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", entry["pdf"].rsplit(".", 1)[0]).strip("_") or "notes"
    style_slug = re.sub(r"[^a-z0-9]+", "_", entry["style"].lower()).strip("_")

    meta_l, meta_r = st.columns([4.2, 1.5], vertical_alignment="center")
    with meta_l:
        st.markdown(
            f"**Document:** `{entry['pdf']}` · **Style:** `{entry['style']}` · **Generated:** `{entry['generated_at']}`"
        )
    with meta_r:
        st.download_button(
            label="⬇ Export Notes (.md)",
            data=md_export,
            file_name=f"{stem}_{style_slug}.md",
            mime="text/markdown",
            width="stretch",
        )

    # Top synthesis Bento card
    st.markdown(
        f"""
        <div class="sm-bento-card sm-bento-accent" style="margin-bottom: 0.9rem;">
            <div class="sm-bento-kicker">{html.escape(entry["style"])} · Overview</div>
            <p class="sm-bento-desc" style="color:#E2E8F0;font-size:0.94rem;">{data["lead"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.25, 1], gap="large")
    with left_col:
        with st.container(border=True):
            st.markdown("#### 🔑 Key Takeaways")
            for point, ref in data["takeaways"]:
                st.markdown(f"- {point} *({ref})*")

        with st.container(border=True):
            st.markdown("#### ✅ Exam Revision Checklist")
            for item in data["checklist"]:
                st.markdown(f"- {item}")

    with right_col:
        with st.container(border=True):
            st.markdown("#### 💡 Concepts & Highlights")
            for title, desc in data["highlights"]:
                st.markdown(f"**{title}**  \n<span style='color:#94A3B8;font-size:0.86rem'>{desc}</span>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("#### 📐 Formulas & Rules")
            for title, formula, page_ref in data["formulas"]:
                st.markdown(f"**{title}** · `{page_ref}`")
                st.markdown(
                    f'<div class="sm-formula" style="margin-bottom:0.55rem">{html.escape(formula)}</div>',
                    unsafe_allow_html=True,
                )


def _render_flashcard_deck() -> None:
    """Render interactive Active-Recall Flip-Flashcard Deck synced with dashboard KPIs."""
    st.markdown("### 🗂️ Active-Recall Flashcard Deck")
    st.caption("Flip each card to test recall, then mark it **Mastered** or **Review Again**.")

    total_cards = len(MOCK_FLASHCARDS)
    mastered_count = sum(1 for v in st.session_state.fc_status.values() if v == "mastered")

    top_l, top_r = st.columns([3.5, 1.5], vertical_alignment="center")
    with top_l:
        deck_filter = st.radio(
            "Filter deck",
            options=["All Cards", "To Review", "Mastered"],
            horizontal=True,
            label_visibility="collapsed",
            key="fc_filter_radio",
        )
    with top_r:
        st.caption(f"**{mastered_count} / {total_cards}** cards mastered")
        st.progress(mastered_count / total_cards if total_cards else 0.0)

    if deck_filter == "Mastered":
        cards = [c for c in MOCK_FLASHCARDS if st.session_state.fc_status.get(c["id"]) == "mastered"]
    elif deck_filter == "To Review":
        cards = [c for c in MOCK_FLASHCARDS if st.session_state.fc_status.get(c["id"]) != "mastered"]
    else:
        cards = MOCK_FLASHCARDS

    if not cards:
        st.info(
            "No flashcards match this filter right now. Switch back to **All Cards** to keep practicing!"
        )
        return

    idx = st.session_state.fc_index % len(cards)
    card = cards[idx]
    status = st.session_state.fc_status.get(card["id"])
    if status == "mastered":
        status_pill = '<span class="sm-badge-indexed">✓ Mastered</span>'
    elif status == "review":
        status_pill = '<span class="sm-badge-pending">↻ Review Again</span>'
    else:
        status_pill = '<span class="sm-pill" style="padding:0.12rem 0.5rem;font-size:0.68rem;">New Card</span>'

    is_flipped = bool(st.session_state.fc_flipped)
    face_cls = "sm-flashcard sm-fc-back" if is_flipped else "sm-flashcard sm-fc-front"
    side_text = "BACK · ANSWER" if is_flipped else "FRONT · QUESTION"
    body_text = html.escape(card["back"] if is_flipped else card["front"])

    st.markdown(
        f"""
        <div class="{face_cls}">
            <div class="sm-fc-meta">
                <span class="sm-fc-side">{side_text} · Card {idx + 1} of {len(cards)}</span>
                <span>{status_pill}</span>
            </div>
            <div class="sm-fc-body">{body_text}</div>
            <div class="sm-fc-meta">
                <span class="sm-page-badge">{html.escape(card["topic"])}</span>
                <span style="color:#94A3B8;font-size:0.78rem;">📌 {html.escape(card["page"])}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_prev, c_flip, c_master, c_review, c_next = st.columns([1, 1.35, 1.35, 1.35, 1])
    with c_prev:
        if st.button("← Prev", key="fc_prev", width="stretch"):
            st.session_state.fc_index = (idx - 1) % len(cards)
            st.session_state.fc_flipped = False
            st.rerun()
    with c_flip:
        if st.button("🔄 Flip Card", type="primary", key="fc_flip", width="stretch"):
            st.session_state.fc_flipped = not is_flipped
            st.rerun()
    with c_master:
        if st.button("✅ Mastered", key="fc_master", width="stretch"):
            st.session_state.fc_status[card["id"]] = "mastered"
            st.session_state.fc_index = (idx + 1) % len(cards)
            st.session_state.fc_flipped = False
            _bump_activity(2, "Practice Quizzes")
            st.rerun()
    with c_review:
        if st.button("🔁 Review Again", key="fc_review", width="stretch"):
            st.session_state.fc_status[card["id"]] = "review"
            st.session_state.fc_index = (idx + 1) % len(cards)
            st.session_state.fc_flipped = False
            st.rerun()
    with c_next:
        if st.button("Next →", key="fc_next", width="stretch"):
            st.session_state.fc_index = (idx + 1) % len(cards)
            st.session_state.fc_flipped = False
            st.rerun()


def _render_quiz_and_flashcards_tab() -> None:
    """Render adaptive MCQ quiz with live progress bar + Active-Recall Flashcard Deck."""
    st.markdown("### Interactive MCQ Self-Assessment")
    st.caption("Answer all 5 questions to update your Topic Mastery Radar and weekly accuracy curve.")

    quiz_version = st.session_state.quiz_version
    total_q = len(MOCK_QUIZ_QUESTIONS)

    if st.session_state.quiz_submitted and st.session_state.quiz_result:
        result = st.session_state.quiz_result
        score = result["score"]
        pct = result["percentage"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Quiz Score", f"{score} / {total_q}")
        m2.metric("Accuracy", f"{pct}%")
        m3.metric("Outcome", "Perfect! 🏆" if pct == 100 else ("Passed 🎉" if pct >= 60 else "Needs Revision 📌"))

        if pct == 100:
            st.success("🏆 **Flawless 100%!** Every concept is mastered.")
        elif pct >= 60:
            st.info("Strong progress! Expand explanations below to lock in the rest.")
        else:
            st.warning("Great warm-up — review the explanations and drill with the Flashcard Deck below.")

        st.markdown("#### Answer Review")
        for idx, item in enumerate(result["details"], start=1):
            icon = "✅" if item["is_correct"] else "❌"
            with st.container(border=True):
                tl, tr = st.columns([4, 1.3], gap="medium")
                with tl:
                    st.markdown(f"{icon} **Q{idx}. {item['question']}**")
                    st.markdown(f"- Your answer: `{item['selected']}`")
                    if not item["is_correct"]:
                        st.markdown(f"- Correct answer: **`{item['correct']}`**")
                with tr:
                    _render_citation_card(
                        {
                            "header": "📌 Source Citation" if item["is_correct"] else "📌 Review Reference",
                            "source_file": DEMO_DOCUMENT_NAME,
                            "page": item["page"],
                            "paragraph": item["paragraph"],
                            "confidence": item["topic"],
                            "is_refusal": not item["is_correct"],
                        },
                        show_snippet=False,
                    )
                with st.expander("View Explanation"):
                    st.markdown(item["explanation"])

        if st.button("🔁 Retake Quiz", type="primary"):
            st.session_state.quiz_submitted = False
            st.session_state.quiz_result = None
            st.session_state.quiz_version += 1
            st.rerun()
    else:
        user_answers: dict[str, int | None] = {}
        for idx, q in enumerate(MOCK_QUIZ_QUESTIONS, start=1):
            with st.container(border=True):
                st.markdown(f"**Q{idx}. {q['question']}**  \n*{q['topic']} · {q['page']}, {q['paragraph']}*")
                choice = st.radio(
                    label=f"Options for Question {idx}",
                    options=q["options"],
                    index=None,
                    key=f"quiz_v{quiz_version}_{q['id']}",
                    label_visibility="collapsed",
                )
                user_answers[q["id"]] = (
                    q["options"].index(choice) if choice is not None else None
                )

        answered = sum(1 for v in user_answers.values() if v is not None)
        p_col, t_col = st.columns([4.2, 1], vertical_alignment="center")
        with p_col:
            st.progress(answered / total_q)
        with t_col:
            st.caption(f"**{answered} / {total_q}** answered")

        if st.button("✅ Submit Quiz", type="primary", width="stretch"):
            unanswered = [
                f"Q{idx}"
                for idx, q in enumerate(MOCK_QUIZ_QUESTIONS, start=1)
                if user_answers.get(q["id"]) is None
            ]
            if unanswered:
                st.warning(f"Please answer remaining questions before submitting: {', '.join(unanswered)}")
            else:
                score = 0
                details: list[dict[str, Any]] = []
                for q in MOCK_QUIZ_QUESTIONS:
                    sel = user_answers[q["id"]]
                    ok = sel == q["correct_index"]
                    if ok:
                        score += 1
                    cur = st.session_state.topic_mastery.get(q["topic"], 60)
                    st.session_state.topic_mastery[q["topic"]] = max(
                        15, min(100, int(round(0.55 * cur + 0.45 * (100 if ok else 30))))
                    )
                    details.append(
                        {
                            "question": q["question"],
                            "topic": q["topic"],
                            "page": q["page"],
                            "paragraph": q["paragraph"],
                            "selected": q["options"][sel],  # type: ignore[index]
                            "correct": q["options"][q["correct_index"]],
                            "is_correct": ok,
                            "explanation": q["explanation"],
                        }
                    )

                pct = round((score / total_q) * 100)
                attempt = {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "score": score,
                    "total": total_q,
                    "percentage": pct,
                    "details": details,
                }
                st.session_state.quiz_result = attempt
                st.session_state.quiz_submitted = True
                st.session_state.quiz_history.append(
                    {
                        "Attempt": len(st.session_state.quiz_history) + 1,
                        "Timestamp": attempt["timestamp"],
                        "Score": f"{score}/{total_q}",
                        "Accuracy (%)": pct,
                    }
                )
                _bump_activity(12, "Practice Quizzes", accuracy=pct)
                if pct == 100:
                    st.session_state.trigger_balloons = True
                st.rerun()

    st.divider()
    _render_flashcard_deck()


def _render_progress_tab(uploaded_names: list[str]) -> None:
    """Render 4 KPI Bento cards and 3 interactive Plotly analytics charts."""
    st.markdown("### Progress & Analytics Dashboard")
    st.caption("Live mastery radar, study time breakdown, weekly focus curve, and flashcard retention.")

    quiz_history = st.session_state.quiz_history
    if quiz_history:
        latest_pct = quiz_history[-1]["Accuracy (%)"]
        quiz_label = f"{latest_pct}%"
        quiz_delta = (
            f"{latest_pct - quiz_history[-2]['Accuracy (%)']:+d}% vs prev"
            if len(quiz_history) >= 2
            else quiz_history[-1]["Score"]
        )
    else:
        quiz_label = "—"
        quiz_delta = "Take quiz"

    total_cards = len(MOCK_FLASHCARDS)
    mastered_cards = sum(1 for v in st.session_state.fc_status.values() if v == "mastered")
    daily_goal = int(st.session_state.study_goal_min)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("PDFs Uploaded", len(uploaded_names))
    k2.metric("Questions Asked", st.session_state.questions_asked)
    k3.metric("Quiz Accuracy", quiz_label, delta=quiz_delta)
    k4.metric(
        "Flashcards Mastered",
        f"{mastered_cards} / {total_cards}",
        delta=f"{round((mastered_cards / total_cards) * 100)}%" if total_cards else None,
    )

    st.markdown("")
    r1_c1, r1_c2 = st.columns([1.05, 1], gap="large")
    with r1_c1:
        st.markdown(
            """
            <div class="sm-chart-card">
                <div class="sm-chart-title">🕸️ Topic Mastery Radar</div>
                <div class="sm-chart-sub">Student mastery across 5 subjects (updates live after quizzes)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _build_radar_chart(st.session_state.topic_mastery),
            width="stretch",
            config={"displayModeBar": False},
        )
    with r1_c2:
        st.markdown(
            """
            <div class="sm-chart-card">
                <div class="sm-chart-title">🍩 Study Time Breakdown</div>
                <div class="sm-chart-sub">Hours invested across learning modes this week</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _build_donut_chart(st.session_state.study_breakdown),
            width="stretch",
            config={"displayModeBar": False},
        )

    st.markdown("")
    st.markdown(
        """
        <div class="sm-chart-card">
            <div class="sm-chart-title">📈 Weekly Focus Area &amp; Quiz Accuracy</div>
            <div class="sm-chart-sub">Daily study minutes (gradient area) overlaid with quiz accuracy trend (%)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        _build_weekly_area_chart(st.session_state.weekly_activity, daily_goal),
        width="stretch",
        config={"displayModeBar": False},
    )

    st.divider()
    st.markdown("#### 🎯 Chapter Mastery Breakdown")
    mastery = st.session_state.topic_mastery
    weak_topics: list[str] = []
    cols = st.columns(2, gap="large")
    for idx, (topic, pct) in enumerate(mastery.items()):
        with cols[idx % 2]:
            if pct < 60:
                badge = '<span class="sm-weak-badge">Weak Area</span>'
                weak_topics.append(topic)
            elif pct >= 80:
                badge = '<span class="sm-strong-badge">Strong</span>'
            else:
                badge = ""
            st.markdown(f"**{topic}** — `{pct}%` {badge}", unsafe_allow_html=True)
            st.progress(pct / 100)

    if weak_topics:
        st.warning(
            f"**Recommended revision:** Prioritize **{', '.join(weak_topics)}** using the "
            "Summary sheet and Flip-Flashcard Deck."
        )

    if quiz_history:
        st.divider()
        st.markdown("#### 🧾 Recent Quiz Attempts")
        rows = [
            "| Attempt | Timestamp | Score | Accuracy (%) |",
            "| :---: | :--- | :---: | :---: |",
        ]
        for entry in quiz_history:
            rows.append(
                f"| {entry['Attempt']} | {entry['Timestamp']} | "
                f"{entry['Score']} | {entry['Accuracy (%)']}% |"
            )
        st.markdown("\n".join(rows))


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def render_app() -> None:
    """Configure and render the complete Wix-inspired AI StudyMate dashboard."""
    st.set_page_config(
        page_title="AI StudyMate — AI RAG Study Studio",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _init_session_state()

    if st.session_state.pop("trigger_balloons", False):
        st.balloons()

    uploaded_names = _render_sidebar()
    _render_hero_and_bento()

    tab_chat, tab_summary, tab_quiz, tab_progress = st.tabs(
        [
            "💬 Chat Q&A",
            "📝 Summary & Notes",
            "🧠 Quiz & Flashcards",
            "📈 Progress & Analytics",
        ]
    )

    with tab_chat:
        _render_chat_tab(uploaded_names)

    with tab_summary:
        _render_summary_tab(uploaded_names)

    with tab_quiz:
        _render_quiz_and_flashcards_tab()

    with tab_progress:
        _render_progress_tab(uploaded_names)
