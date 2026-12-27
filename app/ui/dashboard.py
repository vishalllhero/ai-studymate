"""Streamlit frontend dashboard for AI StudyMate (Modern Dark SaaS UI — Mock Mode).

Implements the modular UI shell and five core frontend components using
``st.session_state``, custom glassmorphism CSS, interactive Plotly charts,
and mock RAG responses while keeping backend packages
(``app/processing/``, ``app/retrieval/``, ``app/storage/``) decoupled for
the upcoming RAG sprint.
"""

from __future__ import annotations

from datetime import datetime
import html
import time
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Mock Study Data (replaced by RAG pipeline + SQLite in upcoming backend sprint)
# ---------------------------------------------------------------------------

DEMO_DOCUMENT_NAME = "RAG_Fundamentals_Notes.pdf"

RADAR_TOPICS: list[str] = [
    "Fundamentals",
    "Algorithms",
    "Vector DBs",
    "Embeddings",
    "System Design",
]

QUICK_PROMPT_CHIPS: list[str] = [
    "Summarize key concepts",
    "Explain important formulas",
    "Generate 3 exam questions",
]

MOCK_QA_RESPONSES: list[dict[str, Any]] = [
    {
        "keywords": ("summarize key concepts", "key concept", "summary", "overview"),
        "answer": (
            "Here are the **core concepts** highlighted across your study notes:\n\n"
            "1. **Document Ingestion & Chunking:** Split PDFs into ~512-token overlapping chunks "
            "while preserving `{filename, page, section}` metadata for traceability.\n"
            "2. **Dense Vector Embeddings:** Convert text chunks into high-dimensional semantic "
            "vectors so conceptually similar passages cluster together.\n"
            "3. **Top-k Retrieval & Grounded Generation:** Fetch the closest chunks from the "
            "vector store and enforce citation-backed answers — refusing off-topic queries.\n"
            "4. **Active Recall Loop:** Reinforce retention with quizzes and weak-area tracking."
        ),
        "page": "Page 2",
        "section": "Sec 1.3",
        "confidence": "98% Match",
        "topic": "Fundamentals",
    },
    {
        "keywords": ("explain important formulas", "formula", "equation", "math"),
        "answer": (
            "Here are the **three highest-yield formulas** referenced in your PDFs:\n\n"
            "- **Cosine Similarity:** `sim(a, b) = (a · b) / (‖a‖ · ‖b‖)` — measures angular "
            "closeness between a query embedding and a document chunk.\n"
            "- **Gradient Descent Update:** `w := w - η · (∂L / ∂w)` — adjusts parameters "
            "opposite the loss gradient with learning rate `η`.\n"
            "- **Reciprocal Rank Fusion (RRF):** `RRF(d) = Σ 1 / (k + rankᵢ(d))` — combines "
            "keyword and dense retrieval rankings robustly."
        ),
        "page": "Page 6",
        "section": "Sec 3.2",
        "confidence": "97% Match",
        "topic": "Embeddings",
    },
    {
        "keywords": ("generate 3 exam questions", "exam question", "practice question", "mock question"),
        "answer": (
            "Here are **3 grounded exam-style questions** from your study material:\n\n"
            "1. **Short Answer:** Why is a ~64-token overlap recommended when chunking long "
            "academic PDFs before embedding?\n"
            "2. **Compare & Contrast:** What trade-offs favor **ChromaDB** over raw **FAISS** "
            "for a single-student metadata-filtered RAG prototype?\n"
            "3. **Scenario:** A chatbot retrieves passages with low cosine similarity (`< 0.35`). "
            "What should a strictly grounded RAG system return, and why?"
        ),
        "page": "Page 11",
        "section": "Sec 5.1",
        "confidence": "95% Match",
        "topic": "System Design",
    },
    {
        "keywords": ("neural", "network", "backprop", "gradient", "loss", "weight"),
        "answer": (
            "**Gradient descent** iteratively updates model weights in the opposite "
            "direction of the loss gradient to minimize prediction error. During "
            "**backpropagation**, the chain rule computes partial derivatives layer "
            "by layer from the output back to the input layer.\n\n"
            "- `w := w - η · (∂L / ∂w)`, where `η` is the learning rate.\n"
            "- Too large `η` causes divergence; too small slows convergence."
        ),
        "page": "Page 4",
        "section": "Sec 2.1",
        "confidence": "96% Match",
        "topic": "Fundamentals",
    },
    {
        "keywords": ("big o", "complexity", "time", "space", "algorithm", "sort", "merge", "binary", "hnsw"),
        "answer": (
            "**Algorithmic complexity** governs both classic sorting/search and modern ANN retrieval:\n\n"
            "- **Binary Search:** `O(log n)` time, `O(1)` iterative space (requires sorted input).\n"
            "- **Merge Sort:** `O(n log n)` guaranteed worst-case time, `O(n)` auxiliary space.\n"
            "- **HNSW Vector Search:** Sub-linear approximate nearest neighbor lookup using multi-layer graphs."
        ),
        "page": "Page 5",
        "section": "Sec 2.4",
        "confidence": "94% Match",
        "topic": "Algorithms",
    },
    {
        "keywords": ("chroma", "faiss", "vector db", "vector database", "metadata", "filter", "index"),
        "answer": (
            "**ChromaDB vs. FAISS** for grounded document Q&A:\n\n"
            "- **ChromaDB:** Built-in disk persistence, metadata storage (`filename`, `page`), "
            "and `where=` filters for per-PDF grounding.\n"
            "- **FAISS:** Ultra-fast raw similarity index, ideal at massive scale when paired "
            "with external metadata/persistence storage."
        ),
        "page": "Page 8",
        "section": "Sec 4.1",
        "confidence": "98% Match",
        "topic": "Vector DBs",
    },
    {
        "keywords": ("embedding", "cosine", "semantic", "minilm", "token", "chunk"),
        "answer": (
            "**Semantic embeddings** map variable-length chunks into fixed-size dense vectors "
            "(e.g., 384-dim with `all-MiniLM-L6-v2`) so search matches **meaning**, not just exact keywords.\n\n"
            "- **Chunking sweet spot:** ~512 tokens with ~64-token overlap (~12%).\n"
            "- **Similarity metric:** Cosine similarity normalizes vector length to focus on direction."
        ),
        "page": "Page 7",
        "section": "Sec 3.4",
        "confidence": "96% Match",
        "topic": "Embeddings",
    },
    {
        "keywords": ("rag", "retrieval", "ground", "citation", "refusal", "architecture", "system"),
        "answer": (
            "**End-to-End Grounded RAG Architecture:**\n\n"
            "1. Extract per-page text (`PyMuPDF`) retaining exact page numbers.\n"
            "2. Chunk + embed locally (`all-MiniLM-L6-v2`) and persist in `ChromaDB`.\n"
            "3. Retrieve top-`k` chunks filtered by uploaded document metadata.\n"
            "4. Verify every LLM citation against retrieved chunk metadata; refuse if unsupported."
        ),
        "page": "Page 10",
        "section": "Sec 4.5",
        "confidence": "99% Match",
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

MOCK_SUMMARIES: dict[str, dict[str, Any]] = {
    "Quick Revision": {
        "takeaways": [
            (
                "Supervised learning maps labeled inputs to outputs by minimizing a loss "
                "function via iterative optimization (gradient descent).",
                "Page 3 · Sec 1.4",
            ),
            (
                "Chunking PDFs into ~512-token segments with 64-token overlap preserves "
                "semantic continuity while keeping exact page and section metadata.",
                "Page 7 · Sec 3.1",
            ),
            (
                "ChromaDB simplifies per-document grounding with native persistence and "
                "metadata filtering (`where=filename`), minimizing hallucinated sources.",
                "Page 8 · Sec 4.1",
            ),
            (
                "Algorithmic trade-offs (time, auxiliary space, recall@k) dictate whether "
                "exact scan or HNSW approximate nearest neighbor search fits best.",
                "Page 5 · Sec 2.4",
            ),
        ],
        "formulas": [
            ("Gradient Descent Update", "w := w - η · (∂L / ∂w)", "Page 4"),
            ("Cosine Similarity", "sim(a, b) = (a · b) / (‖a‖ · ‖b‖)", "Page 6"),
            ("Reciprocal Rank Fusion", "RRF(d) = Σ 1 / (k + rankᵢ(d))", "Page 9"),
            ("Binary Search Complexity", "T(n) = T(n/2) + O(1) ⇒ O(log n)", "Page 5"),
        ],
        "exam_points": [
            "Explain **high bias** (underfitting) vs. **high variance** (overfitting) with one mitigation each.",
            "Compare **ChromaDB** vs. **FAISS** on persistence, metadata filtering, and throughput.",
            "Trace how **chunk overlap** prevents definition loss across page and paragraph boundaries.",
            "Explain why **strict grounding** refuses out-of-document queries instead of guessing.",
            "Compute **cosine similarity** between two unit vectors and interpret values near `1`, `0`, and `-1`.",
        ],
    },
    "Beginner-Friendly": {
        "takeaways": [
            (
                "**Gradient descent** is like walking downhill in fog: feel the slope under "
                "your feet and take a careful step (learning rate) toward the valley floor.",
                "Page 4 · Sec 2.1",
            ),
            (
                "**Embeddings** turn sentences into GPS coordinates for ideas—similar meanings "
                "land right next to each other on the map.",
                "Page 6 · Sec 3.2",
            ),
            (
                "**Vector Databases** act like a lightning-fast librarian who knows which "
                "paragraph holds your answer before reading the whole textbook.",
                "Page 8 · Sec 4.1",
            ),
            (
                "**RAG** gives an AI an open-book exam using *your* notes so every claim "
                "carries a verifiable page badge and confidence score.",
                "Page 10 · Sec 4.5",
            ),
        ],
        "formulas": [
            ("Simple Weight Step", "New Weight = Old Weight - (Step Size × Slope)", "Page 4"),
            ("Meaning Match Score", "Angle Close to 0° ⇒ Similarity ≈ 1.0", "Page 6"),
            ("Chunk Overlap Rule", "Keep ~12% overlap (64 of 512 tokens)", "Page 7"),
            ("Dictionary Search Rule", "Steps ≈ log₂(Number of Items)", "Page 5"),
        ],
        "exam_points": [
            "Use a plain-English analogy to explain **overfitting** (memorizing answers without understanding).",
            "Remember the three-step **RAG** loop: *Chunk → Retrieve → Cite*.",
            "Explain why **Binary Search** fails immediately on an unsorted list.",
            "State what a **refusal policy** protects against (hallucinated, uncited answers).",
        ],
    },
}

MOCK_QUIZ_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "q1",
        "topic": "Fundamentals",
        "page": "Page 4",
        "section": "Sec 2.1",
        "question": "In gradient descent, what typically happens if the learning rate (η) is set too high?",
        "options": [
            "The model converges instantaneously to the global minimum",
            "Updates may overshoot the minimum and cause loss to diverge",
            "Backpropagation stops computing gradients automatically",
            "The dataset size doubles during each epoch",
        ],
        "correct_index": 1,
        "explanation": (
            "An overly large learning rate takes excessive steps along the loss gradient, "
            "overshooting the valley and causing oscillations or divergence."
        ),
    },
    {
        "id": "q2",
        "topic": "Algorithms",
        "page": "Page 5",
        "section": "Sec 2.4",
        "question": "What is the guaranteed worst-case time complexity of Merge Sort on an input of size n?",
        "options": [
            "O(n)",
            "O(log n)",
            "O(n log n)",
            "O(n²)",
        ],
        "correct_index": 2,
        "explanation": (
            "Merge Sort divides the input in half across log n recursion levels and performs "
            "linear O(n) merge work per level, guaranteeing O(n log n) worst-case time."
        ),
    },
    {
        "id": "q3",
        "topic": "Vector DBs",
        "page": "Page 8",
        "section": "Sec 4.1",
        "question": "Why is ChromaDB chosen as the default vector store over raw FAISS in AI StudyMate v1?",
        "options": [
            "ChromaDB requires no Python packages to install",
            "It provides built-in persistence and metadata filtering (filename, page)",
            "It replaces the need for an LLM entirely",
            "It automatically translates scanned images without OCR",
        ],
        "correct_index": 1,
        "explanation": (
            "ChromaDB natively persists vectors with attached metadata and supports `where=` "
            "filters, whereas FAISS is a raw index requiring custom persistence and filtering."
        ),
    },
    {
        "id": "q4",
        "topic": "Embeddings",
        "page": "Page 7",
        "section": "Sec 3.4",
        "question": "Why do RAG pipelines keep ~64 tokens of overlap between consecutive ~512-token chunks?",
        "options": [
            "To reduce the total number of PDF pages",
            "To prevent splitting key definitions and context across chunk boundaries",
            "To eliminate the need for page-number metadata",
            "To allow answering off-topic questions from pretraining memory",
        ],
        "correct_index": 1,
        "explanation": (
            "Overlapping consecutive chunks preserves sentences and conceptual links spanning "
            "chunk boundaries, improving retrieval completeness."
        ),
    },
    {
        "id": "q5",
        "topic": "System Design",
        "page": "Page 10",
        "section": "Sec 4.5",
        "question": "How should a strictly grounded RAG system respond when retrieval returns no relevant chunks?",
        "options": [
            "Generate a plausible guess from general knowledge",
            "Invent a plausible page citation from the first PDF",
            "Explicitly refuse and inform the student the topic isn't in their PDFs",
            "Silently delete the uploaded PDF from storage",
        ],
        "correct_index": 2,
        "explanation": (
            "Strict grounding prevents hallucinations by returning an explicit refusal "
            "with zero fabricated citations whenever supporting context is absent."
        ),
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
# Theme & Glassmorphism Styling
# ---------------------------------------------------------------------------

def _inject_styles() -> None:
    """Inject modern dark glassmorphism SaaS CSS styling."""
    st.markdown(
        """
        <style>
        /* Clean ambient dark background */
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 12% 8%, rgba(99, 102, 241, 0.16), transparent 34%),
                radial-gradient(circle at 88% 12%, rgba(6, 182, 212, 0.12), transparent 32%),
                radial-gradient(circle at 50% 95%, rgba(16, 185, 129, 0.08), transparent 38%),
                #090d16;
            color: #f1f5f9;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        /* Hide default clutter (menu, footer, top rainbow bar, deploy button) */
        #MainMenu, footer, [data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"] {
            visibility: hidden;
            height: 0;
            display: none !important;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.8rem;
            max-width: 1320px;
        }

        /* Sidebar glass surface */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(15, 23, 42, 0.96), rgba(9, 13, 22, 0.98));
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        /* Hero Banner */
        .sm-hero {
            position: relative;
            overflow: hidden;
            border-radius: 18px;
            padding: 1.5rem 1.85rem;
            margin-bottom: 1.25rem;
            background: linear-gradient(135deg, rgba(79, 70, 229, 0.24) 0%, rgba(15, 23, 42, 0.88) 52%, rgba(6, 182, 212, 0.2) 100%);
            border: 1px solid rgba(129, 140, 248, 0.34);
            box-shadow: 0 12px 36px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08);
            backdrop-filter: blur(14px);
        }
        .sm-hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #f8fafc 0%, #c7d2fe 55%, #67e8f9 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }
        .sm-hero-sub {
            color: #cbd5e1;
            font-size: 0.95rem;
            margin: 0 0 0.95rem 0;
        }
        .sm-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .sm-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.26rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: rgba(15, 23, 42, 0.68);
            color: #e2e8f0;
        }
        .sm-pill-ready {
            border-color: rgba(52, 211, 153, 0.45);
            background: rgba(16, 185, 129, 0.14);
            color: #6ee7b7;
        }
        .sm-pill-mock {
            border-color: rgba(99, 102, 241, 0.5);
            background: rgba(99, 102, 241, 0.18);
            color: #c7d2fe;
        }

        /* Glassmorphism KPI Metric Cards */
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(17, 24, 39, 0.76), rgba(30, 41, 59, 0.5));
            border: 1px solid rgba(129, 140, 248, 0.24);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
            backdrop-filter: blur(12px);
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: rgba(103, 232, 249, 0.52);
            box-shadow: 0 12px 30px rgba(56, 189, 248, 0.14);
        }
        [data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
            font-weight: 500;
        }
        [data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-weight: 700;
        }

        /* Rounded SaaS Tabs */
        [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 0.32rem;
            margin-bottom: 1rem;
        }
        button[data-baseweb="tab"] {
            border-radius: 9px !important;
            padding: 0.48rem 1rem !important;
            color: #cbd5e1 !important;
            font-weight: 500 !important;
            border: none !important;
            background: transparent !important;
            transition: all 0.16s ease !important;
        }
        button[data-baseweb="tab"]:hover {
            color: #f8fafc !important;
            background: rgba(99, 102, 241, 0.14) !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #ffffff !important;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.85), rgba(14, 165, 233, 0.75)) !important;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.38) !important;
        }
        [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Modern Buttons */
        .stButton > button, .stFormSubmitButton > button {
            border-radius: 10px !important;
            border: 1px solid rgba(148, 163, 184, 0.24) !important;
            background: rgba(30, 41, 59, 0.72) !important;
            color: #e2e8f0 !important;
            font-weight: 500 !important;
            transition: all 0.16s ease !important;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            border-color: rgba(129, 140, 248, 0.65) !important;
            background: rgba(51, 65, 85, 0.86) !important;
            color: #ffffff !important;
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(99, 102, 241, 0.18) !important;
        }
        .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
            background: linear-gradient(135deg, #6366f1 0%, #0ea5e9 100%) !important;
            border: 1px solid rgba(165, 180, 252, 0.45) !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.35) !important;
        }
        .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
            box-shadow: 0 10px 26px rgba(14, 165, 233, 0.4) !important;
            filter: brightness(1.06);
        }

        /* Chat Citation Card (Glowing Accent Border) */
        .sm-cite-card {
            border-radius: 12px;
            padding: 0.78rem 0.85rem;
            background: linear-gradient(155deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.92));
            border: 1px solid rgba(99, 102, 241, 0.4);
            border-left: 4px solid #38bdf8;
            box-shadow: 0 6px 22px rgba(56, 189, 248, 0.12);
            font-size: 0.82rem;
            line-height: 1.4;
        }
        .sm-cite-refusal {
            border-color: rgba(244, 63, 94, 0.45);
            border-left: 4px solid #f43f5e;
            box-shadow: 0 6px 20px rgba(244, 63, 94, 0.12);
        }
        .sm-cite-header {
            font-size: 0.71rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #7dd3fc;
            margin-bottom: 0.35rem;
        }
        .sm-cite-refusal .sm-cite-header {
            color: #fda4af;
        }
        .sm-cite-doc {
            color: #e2e8f0;
            font-weight: 600;
            font-size: 0.78rem;
            word-break: break-word;
            margin-bottom: 0.45rem;
        }
        .sm-cite-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.32rem;
        }
        .sm-page-badge {
            display: inline-block;
            padding: 0.16rem 0.5rem;
            border-radius: 6px;
            font-size: 0.71rem;
            font-weight: 600;
            background: rgba(99, 102, 241, 0.24);
            border: 1px solid rgba(129, 140, 248, 0.4);
            color: #e0e7ff;
        }
        .sm-conf-badge {
            display: inline-block;
            padding: 0.16rem 0.5rem;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 700;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #6ee7b7;
        }
        .sm-conf-refusal {
            background: rgba(244, 63, 94, 0.18);
            border: 1px solid rgba(251, 113, 133, 0.45);
            color: #fda4af;
        }

        /* Sidebar File Cards */
        .sm-file-card {
            border: 1px solid rgba(129, 140, 248, 0.24);
            border-radius: 11px;
            padding: 0.6rem 0.78rem;
            margin-bottom: 0.5rem;
            background: rgba(30, 41, 59, 0.52);
            transition: border-color 0.16s ease;
        }
        .sm-file-card:hover {
            border-color: rgba(103, 232, 249, 0.48);
        }
        .sm-file-name {
            font-weight: 600;
            font-size: 0.85rem;
            color: #f1f5f9;
            word-break: break-word;
            margin-bottom: 0.24rem;
        }
        .sm-file-meta {
            font-size: 0.74rem;
            color: #94a3b8;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.35rem;
        }
        .sm-badge-indexed {
            display: inline-block;
            padding: 0.12rem 0.48rem;
            border-radius: 999px;
            font-size: 0.69rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.4);
            color: #6ee7b7;
            white-space: nowrap;
        }
        .sm-badge-pending {
            display: inline-block;
            padding: 0.12rem 0.48rem;
            border-radius: 999px;
            font-size: 0.69rem;
            font-weight: 600;
            background: rgba(251, 191, 36, 0.16);
            border: 1px solid rgba(251, 191, 36, 0.4);
            color: #fcd34d;
            white-space: nowrap;
        }

        /* Topic Mastery Status Pills & Formula Cards */
        .sm-weak-badge {
            display: inline-block;
            padding: 0.1rem 0.48rem;
            border-radius: 999px;
            font-size: 0.69rem;
            font-weight: 600;
            background: rgba(244, 63, 94, 0.18);
            border: 1px solid rgba(251, 113, 133, 0.42);
            color: #fda4af;
            margin-left: 0.35rem;
        }
        .sm-strong-badge {
            display: inline-block;
            padding: 0.1rem 0.48rem;
            border-radius: 999px;
            font-size: 0.69rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.42);
            color: #6ee7b7;
            margin-left: 0.35rem;
        }
        .sm-formula {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.88rem;
            color: #e0f2fe;
            padding: 0.6rem 0.82rem;
            border-radius: 8px;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(129, 140, 248, 0.25);
            border-left: 3px solid #38bdf8;
            overflow-x: auto;
        }
        .sm-chart-card {
            border-radius: 14px;
            padding: 0.85rem 1rem 0.35rem 1rem;
            background: linear-gradient(155deg, rgba(17, 24, 39, 0.78), rgba(15, 23, 42, 0.68));
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
            margin-bottom: 0.6rem;
        }
        .sm-chart-title {
            font-size: 0.96rem;
            font-weight: 600;
            color: #f1f5f9;
            margin: 0;
        }
        .sm-chart-sub {
            font-size: 0.78rem;
            color: #94a3b8;
            margin: 0.1rem 0 0.2rem 0;
        }
        /* Subtle chat message bubble refinement */
        [data-testid="stChatMessage"] {
            background: rgba(15, 23, 42, 0.56);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_file_size(num_bytes: int) -> str:
    """Format byte counts into human-readable KB/MB strings."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _init_session_state() -> None:
    """Initialize all persistent ``st.session_state`` keys."""
    if "uploaded_docs" not in st.session_state:
        st.session_state.uploaded_docs = []

    if "indexed_docs" not in st.session_state:
        st.session_state.indexed_docs = set()

    if "study_goal_min" not in st.session_state:
        st.session_state.study_goal_min = 60

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **AI StudyMate**! Upload your study PDFs in the sidebar, "
                    "click **Index PDFs (Preview)**, and ask questions below. Every grounded "
                    "answer includes a glowing **Page Citation Card** with its exact page, "
                    "section, and confidence match score.\n\n"
                    "*Tip: Click one of the Quick Prompt Chips below or ask an off-topic "
                    "question (e.g., \"What is the weather today?\") to test strict grounding.*"
                ),
                "page": "Page 1",
                "section": "Overview",
                "confidence": "99% Match",
                "source_file": DEMO_DOCUMENT_NAME,
                "is_refusal": False,
            }
        ]

    if "questions_asked" not in st.session_state:
        st.session_state.questions_asked = 0

    if "summaries" not in st.session_state:
        st.session_state.summaries = {}

    if "quiz_submitted" not in st.session_state:
        st.session_state.quiz_submitted = False

    if "quiz_result" not in st.session_state:
        st.session_state.quiz_result = None

    if "quiz_history" not in st.session_state:
        st.session_state.quiz_history = []

    if "topic_mastery" not in st.session_state:
        st.session_state.topic_mastery = dict(DEFAULT_TOPIC_MASTERY)

    if "study_breakdown" not in st.session_state:
        st.session_state.study_breakdown = dict(DEFAULT_STUDY_BREAKDOWN)

    if "weekly_activity" not in st.session_state:
        st.session_state.weekly_activity = {
            day: dict(vals) for day, vals in DEFAULT_WEEKLY_ACTIVITY.items()
        }

    if "quiz_version" not in st.session_state:
        st.session_state.quiz_version = 0


def _reset_session() -> None:
    """Reset interactive mock session state back to defaults."""
    for key in (
        "indexed_docs",
        "chat_history",
        "questions_asked",
        "summaries",
        "quiz_submitted",
        "quiz_result",
        "quiz_history",
        "topic_mastery",
        "study_breakdown",
        "weekly_activity",
        "quiz_version",
    ):
        if key in st.session_state:
            del st.session_state[key]
    _init_session_state()


def _generate_mock_answer(question: str, uploaded_names: list[str]) -> dict[str, Any]:
    """Return a deterministic mock grounded answer (or strict refusal)."""
    lowered = question.strip().lower()
    active_source = uploaded_names[0] if uploaded_names else DEMO_DOCUMENT_NAME

    if any(term in lowered for term in REFUSAL_KEYWORDS):
        return {
            "role": "assistant",
            "content": (
                "**Not found in your documents.**\n\n"
                "I can only answer from the PDFs you uploaded — this topic isn't covered "
                "in the indexed passages."
            ),
            "page": "No Citation",
            "section": "Refused",
            "confidence": "0% Match",
            "source_file": "Strict Grounding",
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
                "section": entry["section"],
                "confidence": entry["confidence"],
                "source_file": active_source,
                "is_refusal": False,
            }

    return {
        "role": "assistant",
        "content": (
            f"Based on your study material in **`{active_source}`**, here is a grounded "
            "mock summary addressing your question:\n\n"
            f"> *\"{question.strip()}\"*\n\n"
            "The referenced passage defines the core concept, summarizes its primary "
            "assumptions, and connects it to the worked examples later in the section. "
            "Full semantic chunk retrieval via PyMuPDF + ChromaDB plugs in during the "
            "backend RAG sprint."
        ),
        "page": "Page 3",
        "section": "Sec 1.5",
        "confidence": "92% Match",
        "source_file": active_source,
        "is_refusal": False,
    }


def _bump_activity(minutes: int, category: str, accuracy: int | None = None) -> None:
    """Update today's weekly activity minutes, optional accuracy, and study breakdown."""
    weekday = datetime.now().strftime("%a")
    if weekday in st.session_state.weekly_activity:
        st.session_state.weekly_activity[weekday]["minutes"] += minutes
        if accuracy is not None:
            st.session_state.weekly_activity[weekday]["accuracy"] = accuracy

    if category in st.session_state.study_breakdown:
        st.session_state.study_breakdown[category] = round(
            st.session_state.study_breakdown[category] + (minutes / 60.0), 2
        )


def _submit_chat_prompt(prompt: str, uploaded_names: list[str]) -> None:
    """Append a user prompt and grounded mock reply to chat history."""
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    st.session_state.chat_history.append(_generate_mock_answer(prompt, uploaded_names))
    st.session_state.questions_asked += 1
    _bump_activity(4, "Chat Q&A")


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------

def _build_radar_chart(topic_mastery: dict[str, int]) -> go.Figure:
    """Create dark-themed interactive Topic Mastery Radar / Spider Chart."""
    labels = list(topic_mastery.keys())
    values = list(topic_mastery.values())
    # Close the radar loop cleanly
    labels_closed = labels + [labels[0]]
    values_closed = values + [values[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values_closed,
            theta=labels_closed,
            fill="toself",
            fillcolor="rgba(99, 102, 241, 0.28)",
            line={"color": "#818cf8", "width": 2.5},
            marker={"color": "#22d3ee", "size": 8, "line": {"color": "#090d16", "width": 1.5}},
            name="Mastery",
            hovertemplate="<b>%{theta}</b><br>Mastery: %{r}%<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 78, "r": 78, "t": 30, "b": 30},
        height=310,
        showlegend=False,
        font={"color": "#cbd5e1", "size": 12},
        polar={
            "bgcolor": "rgba(15, 23, 42, 0.55)",
            "radialaxis": {
                "visible": True,
                "range": [0, 100],
                "tickvals": [25, 50, 75, 100],
                "tickfont": {"color": "#64748b", "size": 10},
                "gridcolor": "rgba(148, 163, 184, 0.16)",
                "linecolor": "rgba(148, 163, 184, 0.18)",
            },
            "angularaxis": {
                "tickfont": {"color": "#e2e8f0", "size": 12},
                "gridcolor": "rgba(148, 163, 184, 0.18)",
                "linecolor": "rgba(148, 163, 184, 0.2)",
            },
        },
    )
    return fig


def _build_donut_chart(study_breakdown: dict[str, float]) -> go.Figure:
    """Create dark-themed Study Time Breakdown Donut Chart (hole=0.55)."""
    df = pd.DataFrame(
        {
            "Activity": list(study_breakdown.keys()),
            "Hours": list(study_breakdown.values()),
        }
    )
    total_hours = df["Hours"].sum()

    fig = px.pie(
        df,
        names="Activity",
        values="Hours",
        hole=0.55,
        color="Activity",
        color_discrete_map={
            "Reading PDFs": "#6366f1",
            "Chat Q&A": "#22d3ee",
            "Summaries": "#a855f7",
            "Practice Quizzes": "#10b981",
        },
    )
    fig.update_traces(
        textposition="outside",
        textinfo="percent",
        textfont={"color": "#e2e8f0", "size": 12},
        marker={"line": {"color": "#090d16", "width": 2}},
        hovertemplate="<b>%{label}</b><br>%{value:.1f} hrs (%{percent})<extra></extra>",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 20, "r": 20, "t": 20, "b": 42},
        height=310,
        font={"color": "#cbd5e1", "size": 12},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.05,
            "xanchor": "center",
            "x": 0.5,
            "font": {"color": "#cbd5e1", "size": 11},
        },
        annotations=[
            {
                "text": f"<b>{total_hours:.1f}h</b><br><span style='color:#94a3b8;font-size:11px'>Total</span>",
                "x": 0.5,
                "y": 0.5,
                "font": {"size": 18, "color": "#f8fafc"},
                "showarrow": False,
            }
        ],
    )
    return fig


def _build_weekly_area_chart(
    weekly_activity: dict[str, dict[str, float | int]],
    daily_goal: int,
) -> go.Figure:
    """Create smooth gradient area chart for daily study minutes + quiz accuracy trend."""
    weekday_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    df = pd.DataFrame(
        [
            {
                "Day": day,
                "Minutes": weekly_activity[day]["minutes"],
                "Accuracy": weekly_activity[day]["accuracy"],
            }
            for day in weekday_order
        ]
    )

    fig = px.area(
        df,
        x="Day",
        y="Minutes",
        line_shape="spline",
        markers=True,
    )
    fig.update_traces(
        line={"color": "#38bdf8", "width": 3},
        fillcolor="rgba(56, 189, 248, 0.22)",
        marker={"color": "#818cf8", "size": 7, "line": {"color": "#090d16", "width": 1.5}},
        name="Study Minutes",
        hovertemplate="<b>%{x}</b><br>Study Time: %{y} min<extra></extra>",
        showlegend=True,
    )

    # Overlay quiz accuracy trend line on secondary axis
    fig.add_trace(
        go.Scatter(
            x=df["Day"],
            y=df["Accuracy"],
            mode="lines+markers",
            name="Quiz Accuracy (%)",
            yaxis="y2",
            line={"color": "#34d399", "width": 2.4, "dash": "dot", "shape": "spline"},
            marker={"color": "#34d399", "size": 6},
            hovertemplate="<b>%{x}</b><br>Quiz Accuracy: %{y}%<extra></extra>",
        )
    )

    # Dashed Daily Study Goal reference line
    fig.add_hline(
        y=daily_goal,
        line_dash="dash",
        line_color="rgba(251, 191, 36, 0.65)",
        annotation_text=f"Goal: {daily_goal}m",
        annotation_position="top left",
        annotation_font={"color": "#fcd34d", "size": 11},
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 16, "r": 16, "t": 22, "b": 12},
        height=300,
        hovermode="x unified",
        font={"color": "#cbd5e1", "size": 12},
        xaxis={
            "categoryorder": "array",
            "categoryarray": weekday_order,
            "showgrid": False,
            "linecolor": "rgba(148, 163, 184, 0.2)",
            "title": None,
        },
        yaxis={
            "title": "Minutes",
            "gridcolor": "rgba(148, 163, 184, 0.12)",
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
            "tickfont": {"color": "#6ee7b7"},
            "title_font": {"color": "#6ee7b7"},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "right",
            "x": 1.0,
            "font": {"color": "#cbd5e1", "size": 11},
        },
    )
    return fig


# ---------------------------------------------------------------------------
# UI Components
# ---------------------------------------------------------------------------

def _render_hero_banner() -> None:
    """Render the sleek gradient SaaS hero banner with status pills."""
    st.markdown(
        """
        <div class="sm-hero">
            <div class="sm-hero-title">AI StudyMate — Your Intelligent RAG Study Companion</div>
            <div class="sm-hero-sub">
                Upload PDFs, ask citation-backed questions, generate exam-ready summaries,
                practice with active-recall quizzes, and track mastery across every chapter.
            </div>
            <div class="sm-pill-row">
                <span class="sm-pill sm-pill-ready">● Frontend v1.0 Ready</span>
                <span class="sm-pill sm-pill-mock">⚡ Mock RAG Engine Active</span>
                <span class="sm-pill">📌 Grounded Citations Enabled</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> list[str]:
    """Render sidebar PDF uploader, indexing button, file cards, and study goal slider."""
    with st.sidebar:
        st.markdown("## 📚 AI StudyMate")
        st.caption("Dark SaaS Learning Workspace · Mock Mode")
        st.divider()

        st.markdown("### Upload Study PDFs")
        uploaded_files = st.file_uploader(
            "Choose one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload lecture notes, textbooks, or slide decks exported as PDF.",
        )

        docs: list[dict[str, Any]] = []
        if uploaded_files:
            for idx, f in enumerate(uploaded_files, start=1):
                est_pages = max(4, min(140, round(f.size / 18_000) or 6))
                is_indexed = f.name in st.session_state.indexed_docs
                docs.append(
                    {
                        "name": f.name,
                        "size": _format_file_size(f.size),
                        "pages": est_pages,
                        "indexed": is_indexed,
                        "id": idx,
                    }
                )
        st.session_state.uploaded_docs = docs

        if docs:
            st.markdown(f"**Uploaded Library** · `{len(docs)} PDF{'s' if len(docs) != 1 else ''}`")
            for doc in docs:
                safe_name = html.escape(doc["name"])
                badge_html = (
                    '<span class="sm-badge-indexed">✓ Indexed</span>'
                    if doc["indexed"]
                    else '<span class="sm-badge-pending">● Ready</span>'
                )
                st.markdown(
                    f"""
                    <div class="sm-file-card">
                        <div class="sm-file-name">📄 {safe_name}</div>
                        <div class="sm-file-meta">
                            <span>{doc["size"]} · ~{doc["pages"]} pages</span>
                            {badge_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info(
                "No PDFs uploaded yet. Add `.pdf` notes above or explore all features "
                f"using `{DEMO_DOCUMENT_NAME}`."
            )

        if st.button("⚡ Index PDFs (Preview)", type="primary", width="stretch"):
            with st.spinner("Chunking & simulating vector embeddings..."):
                time.sleep(0.35)
            target_names = [d["name"] for d in docs] if docs else [DEMO_DOCUMENT_NAME]
            st.session_state.indexed_docs.update(target_names)
            _bump_activity(3, "Reading PDFs")
            st.toast(
                f"Indexed {len(target_names)} PDF{'s' if len(target_names) != 1 else ''} into mock vector store!",
                icon="✅",
            )
            st.rerun()

        if st.session_state.indexed_docs:
            idx_count = len(st.session_state.indexed_docs)
            st.success(f"✓ {idx_count} PDF{'s' if idx_count != 1 else ''} indexed in mock store")

        st.divider()
        st.markdown("### 🎯 Daily Study Goal")
        st.session_state.study_goal_min = st.slider(
            "Target minutes per day",
            min_value=15,
            max_value=180,
            value=int(st.session_state.study_goal_min),
            step=15,
            format="%d min",
            help="Updates the goal line and KPI progress in the Progress Dashboard tab.",
        )

        st.divider()
        st.caption(
            "**Mock Data Mode**\n\n"
            "Uses `st.session_state` for instant preview. PyMuPDF, ChromaDB, and SQLite "
            "connect in the upcoming backend RAG sprint."
        )
        if st.button("🔄 Reset Session Data", width="stretch"):
            _reset_session()
            st.rerun()

    return [doc["name"] for doc in docs]


def _render_citation_card(message: dict[str, Any]) -> None:
    """Render glowing custom HTML Page Citation Card with confidence pill."""
    is_refusal = bool(message.get("is_refusal"))
    card_cls = "sm-cite-card sm-cite-refusal" if is_refusal else "sm-cite-card"
    default_header = "🚫 Grounding Refusal" if is_refusal else "📌 Source Citation"
    header = html.escape(str(message.get("header", default_header)))
    doc_name = html.escape(str(message.get("source_file", DEMO_DOCUMENT_NAME)))
    page_label = html.escape(str(message.get("page", "Page 1")))
    section_label = html.escape(str(message.get("section", "Sec 1.1")))
    conf_label = html.escape(str(message.get("confidence", "95% Match")))
    conf_cls = "sm-conf-badge sm-conf-refusal" if is_refusal else "sm-conf-badge"

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="sm-cite-header">{header}</div>
            <div class="sm-cite-doc">📄 {doc_name}</div>
            <div class="sm-cite-badges">
                <span class="sm-page-badge">{page_label} · {section_label}</span>
                <span class="{conf_cls}">{conf_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_assistant_message(message: dict[str, Any]) -> None:
    """Split assistant replies into [4, 1]: answer on left, Citation Card on right."""
    col_answer, col_citation = st.columns([4, 1.15], gap="medium")
    with col_answer:
        st.markdown(message["content"])
    with col_citation:
        _render_citation_card(message)


def _render_chat_tab(uploaded_names: list[str]) -> None:
    """Render Chat Q&A tab with Page Citation Card and 3 Quick Prompt Chips."""
    header_col, action_col = st.columns([5, 1.1])
    with header_col:
        st.markdown("### Source-Backed Chat Q&A")
        source_note = (
            f"Grounding replies across **{len(uploaded_names)}** uploaded PDF"
            f"{'s' if len(uploaded_names) != 1 else ''}."
            if uploaded_names
            else f"Previewing grounded citations with `{DEMO_DOCUMENT_NAME}`."
        )
        st.caption(f"{source_note} Every reply carries an exact page badge & confidence score.")
    with action_col:
        if st.button("🗑️ Clear Chat", width="stretch"):
            st.session_state.chat_history = st.session_state.chat_history[:1]
            st.session_state.questions_asked = 0
            st.rerun()

    # Display persisted chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                _render_assistant_message(message)
            else:
                st.markdown(message["content"])

    # 3 clickable Quick Prompt Chips positioned right above chat input
    st.markdown("")
    st.caption("⚡ **Quick Prompt Chips** — test Q&A with a single click:")
    chip_cols = st.columns(3, gap="small")
    for idx, chip_text in enumerate(QUICK_PROMPT_CHIPS):
        with chip_cols[idx]:
            if st.button(f"✨ {chip_text}", key=f"prompt_chip_{idx}", width="stretch"):
                _submit_chat_prompt(chip_text, uploaded_names)
                st.rerun()

    user_prompt = st.chat_input("Ask a question about your uploaded PDFs...")
    if user_prompt:
        _submit_chat_prompt(user_prompt, uploaded_names)
        st.rerun()


def _render_summary_tab(uploaded_names: list[str]) -> None:
    """Render Summary tab with PDF selector, style toggle, and structured output."""
    st.markdown("### Structured Document Summaries")
    st.caption("Select a PDF and explanation style to generate key takeaways, formulas, and exam revision notes.")

    pdf_options = uploaded_names if uploaded_names else [DEMO_DOCUMENT_NAME]
    if not uploaded_names:
        st.info(
            "Upload a PDF in the sidebar to summarize your own material. "
            f"Previewing with `{DEMO_DOCUMENT_NAME}`."
        )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([3, 2, 1.5], vertical_alignment="bottom")
    with ctrl_col1:
        selected_pdf = st.selectbox(
            "Select PDF to Summarize",
            options=pdf_options,
            key="summary_pdf_select",
        )
    with ctrl_col2:
        summary_style = st.selectbox(
            "Explanation Style",
            options=list(MOCK_SUMMARIES.keys()),
            key="summary_style_select",
        )
    with ctrl_col3:
        generate_clicked = st.button(
            "✨ Generate Summary",
            type="primary",
            width="stretch",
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
        st.success(f"Generated **{summary_style}** summary for `{selected_pdf}`.")

    summary_entry = st.session_state.summaries.get(cache_key)
    if not summary_entry:
        st.markdown("")
        st.info("Choose a PDF and click **Generate Summary** to view structured revision notes.")
        return

    data = summary_entry["data"]
    st.markdown(
        f"**Document:** `{summary_entry['pdf']}` · **Style:** `{summary_entry['style']}` "
        f"· **Generated:** `{summary_entry['generated_at']}`"
    )
    st.divider()

    left_col, right_col = st.columns([1.2, 1], gap="large")
    with left_col:
        st.markdown("#### 🔑 Key Takeaways")
        for point, page_ref in data["takeaways"]:
            st.markdown(f"- {point} *({page_ref})*")

        st.markdown("")
        st.markdown("#### 🎯 Exam-Focused Revision Points")
        for idx, point in enumerate(data["exam_points"], start=1):
            st.markdown(f"{idx}. {point}")

    with right_col:
        st.markdown("#### 📐 Formulas & Rules")
        for title, formula, page_ref in data["formulas"]:
            with st.container(border=True):
                st.markdown(f"**{title}** · `{page_ref}`")
                safe_formula = html.escape(formula)
                st.markdown(f'<div class="sm-formula">{safe_formula}</div>', unsafe_allow_html=True)


def _render_quiz_tab() -> None:
    """Render interactive MCQ quiz with live completion progress bar, balloons, and expanders."""
    st.markdown("### Interactive Self-Assessment Quiz")
    st.caption("Complete all 5 questions to update your Topic Mastery Radar Chart and accuracy trend.")

    quiz_version = st.session_state.quiz_version
    total_q = len(MOCK_QUIZ_QUESTIONS)

    if st.session_state.quiz_submitted and st.session_state.quiz_result:
        result = st.session_state.quiz_result
        score = result["score"]
        pct = result["percentage"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Quiz Score", f"{score} / {total_q}")
        m2.metric("Accuracy", f"{pct}%")
        m3.metric("Status", "Perfect! 🏆" if pct == 100 else ("Passed 🎉" if pct >= 60 else "Needs Revision 📌"))

        if pct == 100:
            st.success("🏆 **Flawless 100%!** Every concept is solidly mastered.")
        elif pct >= 60:
            st.info("Solid progress! Expand the explanations below to polish any missed topics.")
        else:
            st.warning("Great warm-up! Review the explanations below and check your Radar Chart.")

        st.divider()
        st.markdown("#### Answer Review")
        for idx, item in enumerate(result["details"], start=1):
            icon = "✅" if item["is_correct"] else "❌"
            with st.container(border=True):
                top_l, top_r = st.columns([4, 1.2], gap="medium")
                with top_l:
                    st.markdown(f"{icon} **Q{idx}. {item['question']}**")
                    st.markdown(f"- Your answer: `{item['selected']}`")
                    if not item["is_correct"]:
                        st.markdown(f"- Correct answer: **`{item['correct']}`**")
                with top_r:
                    _render_citation_card(
                        {
                            "header": "📌 Source Citation" if item["is_correct"] else "📌 Review Reference",
                            "source_file": DEMO_DOCUMENT_NAME,
                            "page": item["page"],
                            "section": item["section"],
                            "confidence": item["topic"],
                            "is_refusal": not item["is_correct"],
                        }
                    )
                with st.expander("View Explanation"):
                    st.markdown(item["explanation"])

        st.markdown("")
        if st.button("🔁 Retake Quiz", type="primary"):
            st.session_state.quiz_submitted = False
            st.session_state.quiz_result = None
            st.session_state.quiz_version += 1
            st.rerun()
        return

    # Live radio widgets outside form so completion progress bar updates instantaneously
    user_answers: dict[str, int | None] = {}
    for idx, q in enumerate(MOCK_QUIZ_QUESTIONS, start=1):
        with st.container(border=True):
            st.markdown(f"**Q{idx}. {q['question']}**  \n*{q['topic']} · {q['page']}, {q['section']}*")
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

    answered_count = sum(1 for val in user_answers.values() if val is not None)
    st.markdown("")
    prog_col, txt_col = st.columns([4, 1], vertical_alignment="center")
    with prog_col:
        st.progress(answered_count / total_q)
    with txt_col:
        st.caption(f"**{answered_count} / {total_q}** answered")

    if st.button("✅ Submit Quiz", type="primary", width="stretch"):
        unanswered = [
            f"Q{idx}"
            for idx, q in enumerate(MOCK_QUIZ_QUESTIONS, start=1)
            if user_answers.get(q["id"]) is None
        ]
        if unanswered:
            st.warning(f"Please answer all remaining questions before submitting: {', '.join(unanswered)}")
            return

        score = 0
        details: list[dict[str, Any]] = []
        for q in MOCK_QUIZ_QUESTIONS:
            selected_idx = user_answers[q["id"]]
            is_correct = selected_idx == q["correct_index"]
            if is_correct:
                score += 1

            current_mastery = st.session_state.topic_mastery.get(q["topic"], 60)
            target = 100 if is_correct else 30
            updated = int(round(0.55 * current_mastery + 0.45 * target))
            st.session_state.topic_mastery[q["topic"]] = max(15, min(100, updated))

            details.append(
                {
                    "question": q["question"],
                    "topic": q["topic"],
                    "page": q["page"],
                    "section": q["section"],
                    "selected": q["options"][selected_idx],  # type: ignore[index]
                    "correct": q["options"][q["correct_index"]],
                    "is_correct": is_correct,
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


def _render_progress_tab(uploaded_names: list[str]) -> None:
    """Render Progress Dashboard KPIs and 3 interactive Plotly visualizations."""
    st.markdown("### Learning Progress & Analytics")
    st.caption("Interactive mastery radar, study time breakdown, and weekly streak insights.")

    quiz_history = st.session_state.quiz_history
    if quiz_history:
        latest_pct = quiz_history[-1]["Accuracy (%)"]
        latest_label = f"{quiz_history[-1]['Score']} ({latest_pct}%)"
        delta_label = (
            f"{latest_pct - quiz_history[-2]['Accuracy (%)']:+d}% vs prev"
            if len(quiz_history) >= 2
            else "First attempt"
        )
    else:
        latest_label = "—"
        delta_label = "Take quiz"

    today_key = datetime.now().strftime("%a")
    today_mins = int(st.session_state.weekly_activity.get(today_key, {}).get("minutes", 0))
    daily_goal = int(st.session_state.study_goal_min)
    goal_pct = min(100, round((today_mins / daily_goal) * 100)) if daily_goal else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Uploaded PDFs", len(uploaded_names))
    k2.metric("Questions Asked", st.session_state.questions_asked)
    k3.metric("Latest Quiz Score", latest_label, delta=delta_label)
    k4.metric("Daily Goal", f"{goal_pct}%", delta=f"{today_mins} / {daily_goal} min")

    st.markdown("")

    # Row 1: Radar Chart + Donut Chart
    r1_col1, r1_col2 = st.columns([1.05, 1], gap="large")
    with r1_col1:
        st.markdown(
            """
            <div class="sm-chart-card">
                <div class="sm-chart-title">🕸️ Topic Mastery Radar</div>
                <div class="sm-chart-sub">Confidence across 5 core subjects (updates live after quizzes)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _build_radar_chart(st.session_state.topic_mastery),
            width="stretch",
            config={"displayModeBar": False},
        )

    with r1_col2:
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

    # Row 2: Full-width Weekly Study Streak & Focus Area Chart
    st.markdown(
        """
        <div class="sm-chart-card">
            <div class="sm-chart-title">📈 Weekly Study Streak & Focus Area</div>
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

    # Compact Topic Mastery bars & Weak-Area Highlight
    st.markdown("#### 🎯 Chapter Mastery Breakdown")
    mastery = st.session_state.topic_mastery
    weak_topics: list[str] = []
    bar_cols = st.columns(2, gap="large")
    for idx, (topic, pct) in enumerate(mastery.items()):
        with bar_cols[idx % 2]:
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
            f"**Recommended revision:** Focus next on **{', '.join(weak_topics)}** "
            "using the Summary and Quiz tabs."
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
    """Configure and render the complete AI StudyMate Streamlit application."""
    st.set_page_config(
        page_title="AI StudyMate",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _init_session_state()

    if st.session_state.pop("trigger_balloons", False):
        st.balloons()

    uploaded_names = _render_sidebar()
    _render_hero_banner()

    tab_chat, tab_summary, tab_quiz, tab_progress = st.tabs(
        [
            "💬 Chat Q&A",
            "📝 Summary",
            "🧠 Quiz",
            "📈 Progress Dashboard",
        ]
    )

    with tab_chat:
        _render_chat_tab(uploaded_names)

    with tab_summary:
        _render_summary_tab(uploaded_names)

    with tab_quiz:
        _render_quiz_tab()

    with tab_progress:
        _render_progress_tab(uploaded_names)
