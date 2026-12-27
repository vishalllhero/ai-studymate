"""AI StudyMate — Kinetic Hover-Animated AI Studio Experience (Mock Data Mode).

Creative studio-grade Streamlit frontend featuring:
- Interactive HTML5/Canvas2D Neural Core hero banner with mousemove parallax,
  cursor spotlight, Syne 800 kinetic display typography, and CSS marquee ticker.
- Pitch-black (#050507) neon studio palette (#00F5D4 cyan, #7B2CBF ultraviolet,
  #FF007F magenta) with Syne, Space Grotesk, and JetBrains Mono typography.
- Sheen-sweep magnetic buttons, 3D tilt/spotlight hover cards, pulsing
  GROUNDED SOURCE citation cards with animated confidence meter bars, and
  true CSS 3D-flipping Active Recall Flashcards.
- All five core StudyMate modules preserved in fast mock-data mode while
  keeping backend packages (app/processing, app/retrieval, app/storage) untouched.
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
import streamlit.components.v1 as components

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
            "Synthesized **four core architectural pillars** from your indexed study corpus:\n\n"
            "1. **Page-Aware Chunking:** Slice PDFs into ~512-token overlapping segments while "
            "preserving `{filename, page, paragraph}` metadata for exact traceability.\n"
            "2. **Dense Semantic Embeddings:** Map chunks into vector space so conceptually "
            "related passages cluster regardless of wording.\n"
            "3. **Grounded Retrieval & Verification:** Fetch top-`k` passages, validate every "
            "cited page against chunk metadata, and refuse off-topic queries.\n"
            "4. **Active Recall Loop:** Pair instant answers with quizzes, 3D flashcards, and "
            "weak-area mastery analytics."
        ),
        "page": "PAGE 02",
        "paragraph": "PARA 03",
        "confidence": 98.4,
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
            "Three **high-yield mathematical formulations** anchor your notes:\n\n"
            "- **Cosine Similarity:** `sim(a, b) = (a · b) / (‖a‖ · ‖b‖)` — length-invariant "
            "directional match between query and chunk vectors.\n"
            "- **Gradient Descent:** `w := w - η · (∂L / ∂w)` — iterative parameter update "
            "scaled by learning rate `η`.\n"
            "- **Reciprocal Rank Fusion (RRF):** `RRF(d) = Σ 1 / (k + rankᵢ(d))` — blends "
            "dense semantic and sparse keyword rankings."
        ),
        "page": "PAGE 06",
        "paragraph": "PARA 02",
        "confidence": 97.6,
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
            "Here are **3 grounded exam-style prompts** synthesized from your PDFs:\n\n"
            "1. **Short Answer:** Why is ~64 tokens of overlap preserved between adjacent "
            "~512-token chunks before generating embeddings?\n"
            "2. **Trade-Off Analysis:** Why does **ChromaDB** beat raw **FAISS** for a "
            "single-student, metadata-filtered RAG prototype?\n"
            "3. **Grounding Gate:** If top-`k` retrieval yields similarity `< 0.35`, "
            "specify the exact behavior required from a strictly grounded tutor."
        ),
        "page": "PAGE 11",
        "paragraph": "PARA 01",
        "confidence": 95.8,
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
            "**Gradient descent** steers parameters downhill along the loss surface:\n\n"
            "- **Backpropagation** applies the chain rule backward to compute `∂L / ∂w`.\n"
            "- **Update Step:** `w := w - η · (∂L / ∂w)` where `η` sets step magnitude.\n"
            "- Excessive `η` overshoots and diverges; tiny `η` stalls convergence."
        ),
        "page": "PAGE 04",
        "paragraph": "PARA 02",
        "confidence": 96.9,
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
            "**Asymptotic bounds** govern both foundational algorithms and vector search:\n\n"
            "- **Binary Search:** `O(log n)` time, `O(1)` iterative space (sorted input).\n"
            "- **Merge Sort:** Guaranteed `O(n log n)` worst-case time, `O(n)` buffer space.\n"
            "- **HNSW Graphs:** Sub-linear approximate nearest neighbor retrieval at high recall."
        ),
        "page": "PAGE 05",
        "paragraph": "PARA 04",
        "confidence": 94.7,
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
            "- **ChromaDB:** Built-in persistence, structured metadata (`filename`, `page`), "
            "and native `where=` filtering per PDF.\n"
            "- **FAISS:** Ultra-fast raw similarity index best suited for massive corpora "
            "with custom metadata/storage layers."
        ),
        "page": "PAGE 08",
        "paragraph": "PARA 01",
        "confidence": 98.1,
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
            "**Semantic embeddings** encode passages into dense fixed-size vectors "
            "(e.g., 384-dim `all-MiniLM-L6-v2`) matching **meaning** over exact keywords.\n\n"
            "- Recommended chunking: ~512 tokens with ~64-token overlap (~12%).\n"
            "- Distance metric: Cosine similarity focuses strictly on vector orientation."
        ),
        "page": "PAGE 07",
        "paragraph": "PARA 02",
        "confidence": 96.2,
        "snippet": (
            "Local MiniLM embeddings offer zero per-query API cost and strong privacy for "
            "student lecture notes while keeping academic chunk retrieval fast and accurate."
        ),
        "topic": "Embeddings",
    },
    {
        "keywords": ("rag", "retrieval", "ground", "citation", "refusal", "architecture", "system"),
        "answer": (
            "**Grounded RAG Pipeline Architecture:**\n\n"
            "1. Extract per-page text (`PyMuPDF`) retaining exact page numbers.\n"
            "2. Chunk + embed locally (`all-MiniLM-L6-v2`) and persist in `ChromaDB`.\n"
            "3. Retrieve top-`k` chunks scoped to uploaded document metadata.\n"
            "4. Verify every LLM citation against chunk metadata; refuse if unsupported."
        ),
        "page": "PAGE 10",
        "paragraph": "PARA 03",
        "confidence": 99.1,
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

SUMMARY_MODES: list[str] = [
    "Executive Brief",
    "Exam Cheat-Sheet",
    "Key Formulas",
]

MOCK_SUMMARIES: dict[str, dict[str, Any]] = {
    "Executive Brief": {
        "lead": (
            "High-signal synthesis of how AI StudyMate turns static academic PDFs into a "
            "citation-verified neural study loop combining retrieval, active recall, and analytics."
        ),
        "takeaways": [
            ("Page-aware chunking (~512 tokens, 64 overlap) protects citation fidelity.", "PAGE 07 · PARA 02"),
            ("Local dense embeddings keep semantic search private and zero-cost.", "PAGE 06 · PARA 04"),
            ("ChromaDB metadata filters isolate answers to student-selected PDFs.", "PAGE 08 · PARA 01"),
            ("Strict refusal gating blocks unverified or hallucinated claims.", "PAGE 10 · PARA 03"),
        ],
        "highlights": [
            ("Pipeline", "PyMuPDF → Chunking → MiniLM → ChromaDB → Grounded LLM"),
            ("Citation Contract", "Every answer cites {filename, page, paragraph} verified on disk"),
            ("Retention Loop", "Summaries → Quizzes → 3D Flip-Cards → Mastery Radar"),
        ],
        "checklist": [
            "Confirm page numbers survive multi-column textbook extraction.",
            "Benchmark top-k recall against golden Q&A pairs.",
            "Drill weak chapters (<60% mastery) with 3D Active Recall cards.",
        ],
        "formulas": [
            ("Cosine Similarity", "sim(a, b) = (a · b) / (‖a‖ · ‖b‖)", "PAGE 06"),
            ("Gradient Descent", "w := w - η · (∂L / ∂w)", "PAGE 04"),
        ],
    },
    "Exam Cheat-Sheet": {
        "lead": (
            "Rapid-fire exam cheat-sheet distilling high-frequency comparisons, complexity "
            "guarantees, and edge-case traps tested in MCQs and short answers."
        ),
        "takeaways": [
            ("High variance = overfitting (memorizes noise); high bias = underfitting.", "PAGE 04 · PARA 03"),
            ("Merge Sort guarantees O(n log n) worst case; Quick Sort can hit O(n²).", "PAGE 05 · PARA 04"),
            ("Chunk overlap preserves concepts split across page/paragraph edges.", "PAGE 07 · PARA 02"),
            ("ChromaDB adds persistence + metadata filtering over raw FAISS.", "PAGE 08 · PARA 01"),
        ],
        "highlights": [
            ("Regularization Toolkit", "L1/L2 penalty, dropout, k-fold CV, larger datasets"),
            ("Strict Refusal Policy", "Return explicit refusal + 0 citations below threshold"),
            ("Hybrid Retrieval Boost", "Combine dense vectors + BM25 via RRF for rare terms"),
        ],
        "checklist": [
            "Recall worst vs. average runtimes for Binary Search, Merge Sort, Quick Sort.",
            "Trace one backward-pass step using the chain rule.",
            "List 2 advantages of ChromaDB over raw FAISS for v1 single-user RAG.",
            "Explain how refusal holds against adversarial prompt overrides.",
        ],
        "formulas": [
            ("Binary Search", "T(n) = T(n/2) + O(1) ⇒ O(log n)", "PAGE 05"),
            ("Reciprocal Rank Fusion", "RRF(d) = Σ 1 / (k + rankᵢ(d))", "PAGE 09"),
        ],
    },
    "Key Formulas": {
        "lead": (
            "Precision equation and definition sheet collecting every core formula, "
            "hyperparameter rule, and complexity guarantee cited across the corpus."
        ),
        "takeaways": [
            ("Chunk: ~512-token text slice tagged with {filename, page, paragraph}.", "PAGE 07 · PARA 01"),
            ("Embedding: Dense vector encoding semantic meaning inside ℝᵈ.", "PAGE 06 · PARA 02"),
            ("Strict Grounding: Restrict LLM generation strictly to retrieved passages.", "PAGE 10 · PARA 03"),
            ("Mastery Score: Weighted accuracy surfacing weak chapters dynamically.", "PAGE 12 · PARA 01"),
        ],
        "highlights": [
            ("Default RAG Config", "CHUNK_SIZE=512 · OVERLAP=64 · TOP_K=5"),
            ("Grounding Threshold", "Refuse answer when max cosine similarity < 0.35"),
            ("Embedding Spec", "all-MiniLM-L6-v2 outputs 384-dim normalized vectors"),
        ],
        "checklist": [
            "Cosine similarity spans [-1, +1]: +1 aligned, 0 orthogonal, -1 opposite.",
            "Learning rate η > 0 must remain within stability curvature bound.",
            "Iterative Binary Search space is O(1); Merge Sort auxiliary space is O(n).",
        ],
        "formulas": [
            ("Gradient Descent Update", "w := w - η · (∂L / ∂w)", "PAGE 04"),
            ("Cosine Similarity", "sim(a, b) = (a · b) / (‖a‖ · ‖b‖)", "PAGE 06"),
            ("Reciprocal Rank Fusion", "RRF(d) = Σ 1 / (k + rankᵢ(d))", "PAGE 09"),
            ("Mean Squared Error", "MSE = (1/n) · Σ (yᵢ - ŷᵢ)²", "PAGE 04"),
            ("Binary Search Recurrence", "T(n) = T(n/2) + O(1) ⇒ O(log n)", "PAGE 05"),
        ],
    },
}

MOCK_QUIZ_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "q1",
        "topic": "Fundamentals",
        "page": "PAGE 04",
        "paragraph": "PARA 02",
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
        "page": "PAGE 05",
        "paragraph": "PARA 04",
        "question": "What is the guaranteed worst-case time complexity of Merge Sort on an input of size n?",
        "options": ["O(n)", "O(log n)", "O(n log n)", "O(n²)"],
        "correct_index": 2,
        "explanation": (
            "Merge Sort halves the input across log n recursion levels and performs O(n) "
            "merge work per level, guaranteeing O(n log n) worst-case time."
        ),
    },
    {
        "id": "q3",
        "topic": "Vector DBs",
        "page": "PAGE 08",
        "paragraph": "PARA 01",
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
        "page": "PAGE 07",
        "paragraph": "PARA 02",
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
            "chunk boundaries so retrieval retains full context."
        ),
    },
    {
        "id": "q5",
        "topic": "System Design",
        "page": "PAGE 10",
        "paragraph": "PARA 03",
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
        "page": "PAGE 04 · PARA 02",
        "front": "What does the learning rate (η) control in gradient descent?",
        "back": "It scales each weight step opposite the loss gradient: w := w - η·(∂L/∂w). Too large diverges; too small converges slowly.",
    },
    {
        "id": "fc2",
        "topic": "Algorithms",
        "page": "PAGE 05 · PARA 04",
        "front": "Why does Binary Search run in O(log n) — and what precondition must hold?",
        "back": "It eliminates half the remaining search space per comparison. Precondition: the input sequence must already be sorted.",
    },
    {
        "id": "fc3",
        "topic": "Vector DBs",
        "page": "PAGE 08 · PARA 01",
        "front": "Name two features ChromaDB gives you out of the box that raw FAISS does not.",
        "back": "1) Built-in disk persistence and 2) structured metadata storage with native where= filtering per document or page.",
    },
    {
        "id": "fc4",
        "topic": "Embeddings",
        "page": "PAGE 06 · PARA 02",
        "front": "Why is cosine similarity preferred over Euclidean distance for text embeddings?",
        "back": "Cosine similarity measures the angle between vectors rather than magnitude, making retrieval invariant to passage length.",
    },
    {
        "id": "fc5",
        "topic": "Embeddings",
        "page": "PAGE 07 · PARA 02",
        "front": "Why keep ~64 tokens of overlap between consecutive ~512-token chunks?",
        "back": "Overlap keeps sentences, formulas, and definitions that span chunk boundaries intact in at least one retrieved chunk.",
    },
    {
        "id": "fc6",
        "topic": "System Design",
        "page": "PAGE 10 · PARA 03",
        "front": "What are the two enforcement layers of Strict Grounding in AI StudyMate?",
        "back": "1) Prompt-level constraint to cite only retrieved context, and 2) metadata verification gate rejecting unverified citations.",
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
# Interactive Kinetic Neural Hero (HTML5 + Canvas2D + CSS3 Marquee)
# ---------------------------------------------------------------------------

def _render_kinetic_hero() -> None:
    """Embed hardware-accelerated neural orb hero with mousemove parallax & marquee."""
    hero_html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@500;700&family=Syne:wght@700;800&display=swap');
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: transparent;
    overflow: hidden;
    font-family: 'Space Grotesk', system-ui, sans-serif;
    color: #F8FAFC;
  }
  .hero {
    position: relative;
    width: 100%;
    height: 266px;
    border-radius: 22px;
    overflow: hidden;
    background:
      radial-gradient(circle at 75% 42%, rgba(123, 44, 191, 0.24), transparent 52%),
      radial-gradient(circle at 20% 25%, rgba(0, 245, 212, 0.14), transparent 46%),
      #07080D;
    border: 1px solid rgba(0, 245, 212, 0.22);
    box-shadow:
      0 22px 60px rgba(0, 0, 0, 0.72),
      inset 0 1px 0 rgba(255, 255, 255, 0.08);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  canvas#neural {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    opacity: 0.78;
  }
  /* Cursor-following spotlight */
  .spotlight {
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: radial-gradient(
      360px circle at var(--mx, 72%) var(--my, 45%),
      rgba(0, 245, 212, 0.18),
      rgba(255, 0, 127, 0.06) 45%,
      transparent 72%
    );
    transition: opacity 0.3s ease;
  }
  /* Morphing Neural Core Orb */
  .orb-wrap {
    position: absolute;
    right: 6%;
    top: 50%;
    width: 220px;
    height: 220px;
    transform: translate(var(--px, 0px), calc(-50% + var(--py, 0px)));
    transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1);
    pointer-events: none;
  }
  .orb {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    background: conic-gradient(
      from 90deg,
      rgba(0, 245, 212, 0.85),
      rgba(123, 44, 191, 0.9),
      rgba(255, 0, 127, 0.82),
      rgba(0, 245, 212, 0.85)
    );
    filter: blur(26px);
    opacity: 0.72;
    animation: morph 8s ease-in-out infinite alternate, spin 14s linear infinite;
  }
  .orb-ring {
    position: absolute;
    inset: 22px;
    border-radius: 50%;
    border: 1.5px solid rgba(0, 245, 212, 0.55);
    box-shadow: 0 0 28px rgba(0, 245, 212, 0.35), inset 0 0 22px rgba(255, 0, 127, 0.3);
    animation: spin-rev 18s linear infinite;
  }
  .orb-ring::after {
    content: "";
    position: absolute;
    top: -4px;
    left: 50%;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #00F5D4;
    box-shadow: 0 0 14px #00F5D4, 0 0 24px #FF007F;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  @keyframes spin-rev { to { transform: rotate(-360deg); } }
  @keyframes morph {
    0%   { border-radius: 46% 54% 62% 38% / 44% 58% 42% 56%; transform: scale(0.94); }
    50%  { border-radius: 58% 42% 45% 55% / 56% 42% 58% 44%; transform: scale(1.06); }
    100% { border-radius: 42% 58% 54% 46% / 48% 52% 48% 52%; transform: scale(0.98); }
  }
  .content {
    position: relative;
    z-index: 2;
    padding: 26px 34px 10px 34px;
    max-width: 76%;
  }
  .telemetry {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: #00F5D4;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(0, 245, 212, 0.08);
    border: 1px solid rgba(0, 245, 212, 0.34);
    margin-bottom: 14px;
  }
  .pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #00F5D4;
    box-shadow: 0 0 10px #00F5D4;
    animation: pulse 1.6s ease-in-out infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(1.45); }
  }
  h1 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: clamp(24px, 3.6vw, 44px);
    line-height: 1.03;
    letter-spacing: -0.03em;
    text-transform: uppercase;
    background: linear-gradient(92deg, #F8FAFC 0%, #00F5D4 48%, #FF007F 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shine 6s linear infinite;
  }
  @keyframes shine {
    to { background-position: 200% center; }
  }
  .slash {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: clamp(13px, 1.5vw, 16px);
    letter-spacing: 0.16em;
    color: #94A3B8;
    margin-top: 8px;
  }
  .slash span { color: #FF007F; }
  .sub {
    margin-top: 10px;
    font-size: 13.5px;
    line-height: 1.45;
    color: #CBD5E1;
    max-width: 560px;
  }
  /* Seamless infinite CSS marquee */
  .marquee-wrap {
    position: relative;
    z-index: 2;
    overflow: hidden;
    white-space: nowrap;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    background: rgba(5, 5, 7, 0.78);
    padding: 9px 0;
  }
  .marquee-track {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: #E2E8F0;
    animation: marquee 24s linear infinite;
  }
  .marquee-track:hover {
    animation-play-state: paused;
  }
  .dot { color: #00F5D4; margin: 0 12px; }
  .hot { color: #FF007F; }
  @keyframes marquee {
    from { transform: translateX(0); }
    to   { transform: translateX(-50%); }
  }
  @media (max-width: 680px) {
    .content { max-width: 100%; padding: 20px; }
    .orb-wrap { opacity: 0.35; right: -40px; }
  }
</style>
</head>
<body>
  <div class="hero" id="hero">
    <canvas id="neural"></canvas>
    <div class="spotlight" id="spotlight"></div>
    <div class="orb-wrap" id="orb">
      <div class="orb"></div>
      <div class="orb-ring"></div>
    </div>
    <div class="content">
      <div class="telemetry">
        <span class="pulse-dot"></span>
        <span>SYS.ONLINE // NEURAL.RAG.STUDIO // MOCK ENGINE V3</span>
      </div>
      <h1>AI STUDYMATE</h1>
      <div class="slash"><span>//</span> NEURAL WORKSPACE &amp; GROUNDED TUTOR</div>
      <p class="sub">
        Hover-reactive creative study engine built for page-grounded PDF Q&amp;A,
        exportable cheat-sheets, 3D-flipping active recall cards, and live mastery telemetry.
      </p>
    </div>
    <div class="marquee-wrap">
      <div class="marquee-track">
        <span class="dot">•</span> PAGE-GROUNDED RAG
        <span class="dot">•</span> <span class="hot">INSTANT CITATIONS</span>
        <span class="dot">•</span> ADAPTIVE FLASHCARDS
        <span class="dot">•</span> MASTERY ANALYTICS
        <span class="dot">•</span> <span class="hot">3D ACTIVE RECALL</span>
        <span class="dot">•</span> STRICT REFUSAL GUARD
        <span class="dot">•</span> PAGE-GROUNDED RAG
        <span class="dot">•</span> <span class="hot">INSTANT CITATIONS</span>
        <span class="dot">•</span> ADAPTIVE FLASHCARDS
        <span class="dot">•</span> MASTERY ANALYTICS
        <span class="dot">•</span> <span class="hot">3D ACTIVE RECALL</span>
        <span class="dot">•</span> STRICT REFUSAL GUARD
      </div>
    </div>
  </div>
<script>
  const hero = document.getElementById('hero');
  const orb = document.getElementById('orb');
  const canvas = document.getElementById('neural');
  const ctx = canvas.getContext('2d');
  let W = 0, H = 0, mx = 0.72, my = 0.45;

  function resize() {
    const r = hero.getBoundingClientRect();
    W = canvas.width = Math.max(1, r.width);
    H = canvas.height = Math.max(1, r.height);
  }
  resize();
  window.addEventListener('resize', resize);

  hero.addEventListener('mousemove', (e) => {
    const r = hero.getBoundingClientRect();
    mx = (e.clientX - r.left) / r.width;
    my = (e.clientY - r.top) / r.height;
    hero.style.setProperty('--mx', (mx * 100).toFixed(1) + '%');
    hero.style.setProperty('--my', (my * 100).toFixed(1) + '%');
    const px = (mx - 0.5) * -32;
    const py = (my - 0.5) * -22;
    orb.style.setProperty('--px', px.toFixed(1) + 'px');
    orb.style.setProperty('--py', py.toFixed(1) + 'px');
  });

  const nodes = Array.from({ length: 28 }, (_, i) => ({
    x: Math.random() * 1200,
    y: Math.random() * 260,
    vx: (Math.random() - 0.5) * 0.45,
    vy: (Math.random() - 0.5) * 0.45,
    r: 1.4 + Math.random() * 1.6,
    c: i % 3 === 0 ? '#FF007F' : (i % 2 === 0 ? '#00F5D4' : '#7B2CBF')
  }));

  function frame() {
    ctx.clearRect(0, 0, W, H);
    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      n.x += n.vx; n.y += n.vy;
      if (n.x < 0 || n.x > W) n.vx *= -1;
      if (n.y < 0 || n.y > H) n.vy *= -1;
      for (let j = i + 1; j < nodes.length; j++) {
        const m = nodes[j];
        const dx = n.x - m.x, dy = n.y - m.y;
        const d = Math.hypot(dx, dy);
        if (d < 115) {
          ctx.strokeStyle = `rgba(0, 245, 212, ${(1 - d / 115) * 0.28})`;
          ctx.lineWidth = 0.8;
          ctx.beginPath(); ctx.moveTo(n.x, n.y); ctx.lineTo(m.x, m.y); ctx.stroke();
        }
      }
      ctx.fillStyle = n.c;
      ctx.beginPath(); ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2); ctx.fill();
    }
    requestAnimationFrame(frame);
  }
  frame();
</script>
</body>
</html>"""
    if hasattr(st, "iframe"):
        st.iframe(hero_html, height=278)
    else:
        components.html(hero_html, height=278, scrolling=False)


# ---------------------------------------------------------------------------
# Kinetic CSS3 Micro-Interactions, Sheen Buttons, Tilt Cards & 3D Flip Deck
# ---------------------------------------------------------------------------

def _inject_styles() -> None:
    """Inject pitch-black neon studio CSS with spring hovers, light sweeps, and 3D flips."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Space+Grotesk:wght@400;500;600;700&family=Syne:wght@700;800&display=swap');

        :root {
            --bg-void: #050507;
            --card-frost: #0F111A;
            --cyan: #00F5D4;
            --violet: #7B2CBF;
            --magenta: #FF007F;
            --ink: #F8FAFC;
            --ease-spring: cubic-bezier(0.22, 1, 0.36, 1);
        }

        html, body, [class*="css"] {
            font-family: 'Space Grotesk', system-ui, sans-serif;
        }
        h1, h2, h3, .sm-display {
            font-family: 'Syne', 'Space Grotesk', sans-serif !important;
            letter-spacing: -0.02em;
        }
        code, .sm-mono {
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Pitch-black studio canvas with subtle neon atmosphere */
        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 6% 4%, rgba(0, 245, 212, 0.09), transparent 34%),
                radial-gradient(circle at 94% 12%, rgba(123, 44, 191, 0.14), transparent 36%),
                radial-gradient(circle at 50% 98%, rgba(255, 0, 127, 0.08), transparent 40%),
                #050507;
            color: #F8FAFC;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
        }
        #MainMenu, footer, [data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"] {
            visibility: hidden;
            height: 0;
            display: none !important;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 3rem;
            max-width: 1360px;
        }

        /* Sidebar Studio */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090A10 0%, #050507 100%);
            border-right: 1px solid rgba(0, 245, 212, 0.14);
        }
        .sm-brand-card {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.65rem 0.8rem;
            border-radius: 14px;
            background: #0F111A;
            border: 1px solid rgba(0, 245, 212, 0.25);
            box-shadow: 0 0 22px rgba(0, 245, 212, 0.08);
            transition: transform 0.28s var(--ease-spring), border-color 0.28s ease;
        }
        .sm-brand-card:hover {
            transform: translateY(-2px) scale(1.015);
            border-color: rgba(255, 0, 127, 0.55);
        }
        .sm-brand-badge {
            width: 38px;
            height: 38px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: 'Syne', sans-serif;
            font-weight: 800;
            font-size: 0.9rem;
            color: #050507;
            background: linear-gradient(135deg, #00F5D4 0%, #FF007F 100%);
            box-shadow: 0 0 18px rgba(0, 245, 212, 0.42);
            flex-shrink: 0;
        }
        .sm-brand-title {
            font-family: 'Syne', sans-serif;
            font-weight: 800;
            font-size: 1.04rem;
            color: #F8FAFC;
            line-height: 1.1;
        }
        .sm-brand-sub {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.67rem;
            color: #00F5D4;
            letter-spacing: 0.06em;
        }

        /* Magnetic & Light-Sweep Sheen Hover Buttons */
        .stButton > button, .stDownloadButton > button {
            position: relative;
            overflow: hidden;
            border-radius: 11px !important;
            border: 1px solid rgba(255, 255, 255, 0.14) !important;
            background: #0F111A !important;
            color: #F8FAFC !important;
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 600 !important;
            transition: transform 0.28s var(--ease-spring), border-color 0.25s ease, box-shadow 0.25s ease !important;
        }
        .stButton > button::before, .stDownloadButton > button::before {
            content: "";
            position: absolute;
            top: 0;
            left: -130%;
            width: 75%;
            height: 100%;
            background: linear-gradient(120deg, transparent, rgba(0, 245, 212, 0.28), rgba(255, 0, 127, 0.18), transparent);
            transform: skewX(-22deg);
            transition: left 0.55s var(--ease-spring);
            pointer-events: none;
        }
        .stButton > button:hover::before, .stDownloadButton > button:hover::before {
            left: 140%;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-3px) scale(1.02) !important;
            border-color: #00F5D4 !important;
            box-shadow: 0 10px 26px rgba(0, 245, 212, 0.2), 0 0 0 1px rgba(0, 245, 212, 0.28) !important;
        }
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
            background: linear-gradient(135deg, #00F5D4 0%, #7B2CBF 56%, #FF007F 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.22) !important;
            color: #050507 !important;
            font-weight: 700 !important;
            box-shadow: 0 8px 26px rgba(123, 44, 191, 0.4) !important;
        }
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
            color: #FFFFFF !important;
            box-shadow: 0 12px 32px rgba(255, 0, 127, 0.38), 0 0 22px rgba(0, 245, 212, 0.32) !important;
        }

        /* Neon Pill Tabs with Hover Spring */
        [data-baseweb="tab-list"] {
            gap: 0.48rem;
            background: #0F111A;
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 14px;
            padding: 0.36rem;
            margin: 0.35rem 0 1.1rem 0;
        }
        button[data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 0.52rem 1.1rem !important;
            color: #CBD5E1 !important;
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 600 !important;
            border: 1px solid transparent !important;
            background: transparent !important;
            transition: transform 0.25s var(--ease-spring), color 0.2s ease, border-color 0.2s ease !important;
        }
        button[data-baseweb="tab"]:hover {
            color: #00F5D4 !important;
            border-color: rgba(0, 245, 212, 0.35) !important;
            transform: translateY(-2px);
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #050507 !important;
            background: linear-gradient(135deg, #00F5D4 0%, #7B2CBF 100%) !important;
            box-shadow: 0 6px 20px rgba(0, 245, 212, 0.3) !important;
        }
        [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* 3D Tilt & Spotlight KPI Metric Cards */
        [data-testid="stMetric"] {
            position: relative;
            overflow: hidden;
            background: linear-gradient(155deg, rgba(15, 17, 26, 0.94), rgba(10, 11, 18, 0.98));
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 1.08rem 1.2rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
            transition: transform 0.3s var(--ease-spring), border-color 0.25s ease, box-shadow 0.28s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: perspective(700px) rotateX(2deg) rotateY(-2deg) translateY(-5px) scale(1.02);
            border-color: rgba(0, 245, 212, 0.62);
            box-shadow: 0 18px 36px rgba(0, 245, 212, 0.14), 0 0 24px rgba(123, 44, 191, 0.2);
        }
        [data-testid="stMetricLabel"] {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.72rem !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8 !important;
        }
        [data-testid="stMetricValue"] {
            font-family: 'Syne', sans-serif !important;
            font-weight: 800 !important;
            color: #F8FAFC !important;
        }

        /* Hover-Reactive Bento Cards */
        .sm-bento-card {
            background: #0F111A;
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 16px;
            padding: 1.15rem 1.28rem;
            margin-bottom: 0.75rem;
            transition: transform 0.3s var(--ease-spring), border-color 0.26s ease, box-shadow 0.28s ease;
        }
        .sm-bento-card:hover {
            transform: perspective(800px) rotateX(1.5deg) translateY(-4px);
            border-color: rgba(0, 245, 212, 0.5);
            box-shadow: 0 14px 32px rgba(0, 245, 212, 0.12), 0 0 22px rgba(255, 0, 127, 0.08);
        }
        .sm-bento-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #00F5D4;
            margin-bottom: 0.35rem;
        }
        .sm-bento-desc {
            font-size: 0.91rem;
            line-height: 1.52;
            color: #E2E8F0;
            margin: 0;
        }

        /* Animated Pulsing Page Citation Card */
        @keyframes sm-pulse {
            0%, 100% { box-shadow: 0 0 0 0 rgba(0, 245, 212, 0.72); opacity: 1; }
            50% { box-shadow: 0 0 0 6px rgba(0, 245, 212, 0); opacity: 0.7; }
        }
        .sm-cite-card {
            border-radius: 14px;
            padding: 0.88rem 0.95rem;
            background: linear-gradient(155deg, rgba(15, 17, 26, 0.96), rgba(9, 10, 16, 0.98));
            border: 1px solid rgba(0, 245, 212, 0.35);
            border-left: 3px solid #00F5D4;
            margin-bottom: 0.48rem;
            transition: transform 0.28s var(--ease-spring), border-color 0.25s ease, box-shadow 0.25s ease;
        }
        .sm-cite-card:hover {
            transform: translateY(-3px) scale(1.015);
            border-color: #00F5D4;
            box-shadow: 0 12px 28px rgba(0, 245, 212, 0.18);
        }
        .sm-cite-refusal {
            border-color: rgba(255, 0, 127, 0.45);
            border-left: 3px solid #FF007F;
        }
        .sm-cite-refusal:hover {
            border-color: #FF007F;
            box-shadow: 0 12px 28px rgba(255, 0, 127, 0.22);
        }
        .sm-cite-top {
            display: flex;
            align-items: center;
            gap: 0.42rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.64rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #00F5D4;
            margin-bottom: 0.38rem;
        }
        .sm-cite-refusal .sm-cite-top {
            color: #FF5DA2;
        }
        .sm-live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #00F5D4;
            animation: sm-pulse 1.8s infinite;
            flex-shrink: 0;
        }
        .sm-cite-refusal .sm-live-dot {
            background: #FF007F;
            animation: none;
            box-shadow: 0 0 8px #FF007F;
        }
        .sm-cite-doc {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            font-weight: 700;
            color: #F8FAFC;
            word-break: break-word;
            margin-bottom: 0.45rem;
        }
        .sm-page-badge {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            padding: 0.17rem 0.5rem;
            border-radius: 6px;
            font-size: 0.67rem;
            font-weight: 700;
            background: rgba(123, 44, 191, 0.28);
            border: 1px solid rgba(192, 132, 252, 0.45);
            color: #F3E8FF;
            margin-bottom: 0.5rem;
        }
        .sm-meter-label {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            white-space: nowrap;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.62rem;
            color: #94A3B8;
            margin-bottom: 0.24rem;
        }
        .sm-meter-track {
            height: 5px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.08);
            overflow: hidden;
        }
        .sm-meter-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #00F5D4 0%, #7B2CBF 60%, #FF007F 100%);
        }
        .sm-snippet {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            line-height: 1.5;
            color: #CBD5E1;
            padding: 0.65rem 0.78rem;
            border-radius: 8px;
            background: #050507;
            border-left: 3px solid #00F5D4;
        }

        /* Sidebar File Cards & Focus Sprint Timer */
        .sm-file-card {
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 12px;
            padding: 0.6rem 0.75rem;
            margin-bottom: 0.48rem;
            background: #0F111A;
            transition: transform 0.24s var(--ease-spring), border-color 0.22s ease;
        }
        .sm-file-card:hover {
            transform: translateX(3px);
            border-color: rgba(0, 245, 212, 0.5);
        }
        .sm-file-name {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            font-weight: 700;
            color: #F8FAFC;
            word-break: break-word;
            margin-bottom: 0.24rem;
        }
        .sm-file-meta {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.67rem;
            color: #94A3B8;
        }
        .sm-badge-indexed {
            padding: 0.1rem 0.45rem;
            border-radius: 999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.64rem;
            font-weight: 700;
            background: rgba(0, 245, 212, 0.14);
            border: 1px solid rgba(0, 245, 212, 0.5);
            color: #00F5D4;
        }
        .sm-badge-pending {
            padding: 0.1rem 0.45rem;
            border-radius: 999px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.64rem;
            font-weight: 700;
            background: rgba(255, 0, 127, 0.14);
            border: 1px solid rgba(255, 0, 127, 0.45);
            color: #FF5DA2;
        }
        .sm-pomo-box {
            background: linear-gradient(150deg, rgba(123, 44, 191, 0.2), #0F111A);
            border: 1px solid rgba(0, 245, 212, 0.25);
            border-radius: 14px;
            padding: 0.85rem;
            text-align: center;
            margin-bottom: 0.48rem;
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }
        .sm-pomo-box:hover {
            border-color: #00F5D4;
            box-shadow: 0 0 22px rgba(0, 245, 212, 0.15);
        }
        .sm-pomo-mode {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.66rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #00F5D4;
        }
        .sm-pomo-time {
            font-family: 'Syne', sans-serif;
            font-size: 2rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: 0.04em;
            line-height: 1.15;
            margin: 0.1rem 0;
        }
        .sm-pomo-state {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.66rem;
            color: #94A3B8;
        }

        /* TRUE CSS 3D Flip-Flashcards (flip on hover AND on click toggle!) */
        .sm-flip-scene {
            perspective: 1000px;
            width: 100%;
            height: 238px;
            margin-bottom: 1rem;
        }
        .sm-flip-card {
            position: relative;
            width: 100%;
            height: 100%;
            transform-style: preserve-3d;
            transition: transform 0.72s cubic-bezier(0.22, 1, 0.36, 1);
            cursor: pointer;
        }
        .sm-flip-scene:hover .sm-flip-card,
        .sm-flip-card.is-flipped {
            transform: rotateY(180deg);
        }
        .sm-flip-face {
            position: absolute;
            inset: 0;
            backface-visibility: hidden;
            -webkit-backface-visibility: hidden;
            border-radius: 20px;
            padding: 1.7rem 2rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .sm-flip-front {
            background: linear-gradient(145deg, rgba(123, 44, 191, 0.28) 0%, #0F111A 72%);
            border: 1px solid rgba(0, 245, 212, 0.42);
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.55), 0 0 24px rgba(0, 245, 212, 0.08);
        }
        .sm-flip-back {
            background: linear-gradient(145deg, rgba(0, 245, 212, 0.18) 0%, #0F111A 65%, rgba(255, 0, 127, 0.16) 100%);
            border: 1px solid rgba(255, 0, 127, 0.5);
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.55), 0 0 28px rgba(255, 0, 127, 0.14);
            transform: rotateY(180deg);
        }
        .sm-fc-meta {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .sm-fc-side {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #00F5D4;
        }
        .sm-flip-back .sm-fc-side {
            color: #FF5DA2;
        }
        .sm-fc-q {
            font-family: 'Syne', sans-serif;
            font-size: 1.24rem;
            font-weight: 700;
            line-height: 1.4;
            color: #F8FAFC;
        }
        .sm-fc-a {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.02rem;
            font-weight: 500;
            line-height: 1.52;
            color: #F1F5F9;
        }
        .sm-fc-hint {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.67rem;
            color: #94A3B8;
        }

        /* Formula, Chart & Mastery Styling */
        .sm-formula {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.86rem;
            color: #00F5D4;
            padding: 0.65rem 0.85rem;
            border-radius: 10px;
            background: #050507;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-left: 3px solid #FF007F;
            overflow-x: auto;
            margin-bottom: 0.55rem;
        }
        .sm-chart-card {
            border-radius: 16px;
            padding: 0.9rem 1.1rem 0.35rem 1.1rem;
            background: #0F111A;
            border: 1px solid rgba(255, 255, 255, 0.09);
            margin-bottom: 0.45rem;
            transition: border-color 0.25s ease, transform 0.28s var(--ease-spring);
        }
        .sm-chart-card:hover {
            transform: translateY(-2px);
            border-color: rgba(0, 245, 212, 0.45);
        }
        .sm-chart-title {
            font-family: 'Syne', sans-serif;
            font-size: 0.96rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
        }
        .sm-chart-sub {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            color: #94A3B8;
            margin: 0.12rem 0 0.1rem 0;
        }
        .sm-weak-badge {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            padding: 0.1rem 0.48rem;
            border-radius: 999px;
            font-size: 0.65rem;
            font-weight: 700;
            background: rgba(255, 0, 127, 0.18);
            border: 1px solid rgba(255, 0, 127, 0.5);
            color: #FF5DA2;
            margin-left: 0.35rem;
        }
        .sm-strong-badge {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            padding: 0.1rem 0.48rem;
            border-radius: 999px;
            font-size: 0.65rem;
            font-weight: 700;
            background: rgba(0, 245, 212, 0.15);
            border: 1px solid rgba(0, 245, 212, 0.5);
            color: #00F5D4;
            margin-left: 0.35rem;
        }
        [data-testid="stChatMessage"] {
            background: rgba(15, 17, 26, 0.85);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.72rem;
            transition: border-color 0.25s ease;
        }
        [data-testid="stChatMessage"]:hover {
            border-color: rgba(0, 245, 212, 0.28);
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
    """Format seconds into MM:SS string."""
    mins, secs = divmod(max(0, int(total_seconds)), 60)
    return f"{mins:02d}:{secs:02d}"


def _init_session_state() -> None:
    """Initialize all persistent ``st.session_state`` keys."""
    defaults: dict[str, Any] = {
        "uploaded_docs": [],
        "indexed_docs": set(),
        "study_goal_min": 60,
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
        "fc_status": {},
        "topic_mastery": dict(DEFAULT_TOPIC_MASTERY),
        "study_breakdown": dict(DEFAULT_STUDY_BREAKDOWN),
        "weekly_activity": {d: dict(v) for d, v in DEFAULT_WEEKLY_ACTIVITY.items()},
        "chat_history": [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **AI StudyMate Studio**. Upload your study PDFs in the "
                    "sidebar, hit **Index PDFs (Preview)**, and ask anything below. Every "
                    "reply includes a pulsing **GROUNDED SOURCE** citation card with confidence "
                    "meter and expandable snippet preview.\n\n"
                    "*Click a starter prompt pill below or ask an off-topic question "
                    "(e.g., \"What is the weather today?\") to trigger strict grounding refusal.*"
                ),
                "page": "PAGE 01",
                "paragraph": "PARA 01",
                "confidence": 99.2,
                "source_file": DEMO_DOCUMENT_NAME,
                "snippet": (
                    "AI StudyMate grounds answers, cheat-sheets, quizzes, and 3D flashcards "
                    "exclusively in student-uploaded PDFs—verifying every page and paragraph reference."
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
            "page": "NO CITATION",
            "paragraph": "REFUSED",
            "confidence": 0.0,
            "source_file": "STRICT_GROUNDING_GATE",
            "snippet": "Similarity score below grounding threshold (0.35). Zero matching passages in corpus.",
            "is_refusal": True,
        }

    for entry in MOCK_QA_RESPONSES:
        if any(kw in lowered for kw in entry["keywords"]):
            if uploaded_names:
                active_source = uploaded_names[hash(entry["topic"]) % len(uploaded_names)]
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
            "The matched passage introduces the core definition, primary assumptions, and "
            "worked examples later in the chapter. Live PyMuPDF + ChromaDB retrieval connects "
            "during the upcoming backend RAG sprint."
        ),
        "page": "PAGE 03",
        "paragraph": "PARA 02",
        "confidence": 92.6,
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


def _export_summary_markdown(pdf_name: str, mode: str, data: dict[str, Any]) -> str:
    """Build a clean downloadable Markdown document from a generated summary."""
    lines = [
        f"# AI StudyMate — {mode}",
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

    lines.extend(["", "## Core Concepts"])
    for title, desc in data["highlights"]:
        lines.append(f"- **{title}:** {desc}")

    lines.extend(["", "## Formulas & Equations"])
    for title, formula, page_ref in data["formulas"]:
        lines.append(f"- **{title}** *({page_ref})*: `{formula}`")

    lines.extend(["", "## Revision Checklist"])
    for item in data["checklist"]:
        lines.append(f"- [ ] {item}")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dark-Neon Plotly Chart Builders
# ---------------------------------------------------------------------------

def _build_radar_chart(topic_mastery: dict[str, int]) -> go.Figure:
    """Dark-neon Topic Mastery Radar / Spider Chart (Scatterpolar)."""
    labels = list(topic_mastery.keys())
    values = list(topic_mastery.values())

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor="rgba(0, 245, 212, 0.22)",
            line={"color": "#00F5D4", "width": 2.8},
            marker={"color": "#FF007F", "size": 8, "line": {"color": "#050507", "width": 1.6}},
            name="Mastery",
            hovertemplate="<b>%{theta}</b><br>Mastery: %{r}%<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 98, "r": 98, "t": 34, "b": 34},
        height=315,
        showlegend=False,
        font={"color": "#E2E8F0", "size": 12, "family": "Space Grotesk, sans-serif"},
        polar={
            "bgcolor": "rgba(15, 17, 26, 0.72)",
            "radialaxis": {
                "visible": True,
                "range": [0, 100],
                "tickvals": [25, 50, 75, 100],
                "tickfont": {"color": "#64748B", "size": 10},
                "gridcolor": "rgba(255, 255, 255, 0.08)",
                "linecolor": "rgba(255, 255, 255, 0.1)",
            },
            "angularaxis": {
                "tickfont": {"color": "#F8FAFC", "size": 12},
                "gridcolor": "rgba(0, 245, 212, 0.12)",
                "linecolor": "rgba(255, 255, 255, 0.12)",
            },
        },
    )
    return fig


def _build_donut_chart(study_breakdown: dict[str, float]) -> go.Figure:
    """Dark-neon Study Time Breakdown Donut Chart (hole=0.55)."""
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
            "Reading PDFs": "#7B2CBF",
            "Chat Q&A": "#00F5D4",
            "Summaries": "#FF007F",
            "Practice Quizzes": "#38BDF8",
        },
    )
    fig.update_traces(
        textposition="outside",
        textinfo="percent",
        textfont={"color": "#F8FAFC", "size": 12},
        marker={"line": {"color": "#050507", "width": 2.5}},
        hovertemplate="<b>%{label}</b><br>%{value:.1f} hrs (%{percent})<extra></extra>",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 20, "r": 20, "t": 22, "b": 44},
        height=315,
        font={"color": "#CBD5E1", "size": 12, "family": "Space Grotesk, sans-serif"},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.05,
            "xanchor": "center",
            "x": 0.5,
            "font": {"color": "#E2E8F0", "size": 11},
        },
        annotations=[
            {
                "text": f"<b>{total_hours:.1f}h</b><br><span style='color:#00F5D4;font-size:10px'>TOTAL</span>",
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
    """Smooth neon gradient area chart for study minutes + accuracy trend."""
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
        line={"color": "#00F5D4", "width": 3},
        fillcolor="rgba(0, 245, 212, 0.18)",
        marker={"color": "#7B2CBF", "size": 8, "line": {"color": "#00F5D4", "width": 1.5}},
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
            line={"color": "#FF007F", "width": 2.5, "dash": "dot", "shape": "spline"},
            marker={"color": "#FF007F", "size": 7},
            hovertemplate="<b>%{x}</b><br>Quiz Accuracy: %{y}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=daily_goal,
        line_dash="dash",
        line_color="rgba(250, 204, 21, 0.72)",
        annotation_text=f"GOAL {daily_goal}m",
        annotation_position="top left",
        annotation_font={"color": "#FDE047", "size": 10, "family": "JetBrains Mono, monospace"},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 16, "r": 16, "t": 22, "b": 12},
        height=305,
        hovermode="x unified",
        font={"color": "#CBD5E1", "size": 12, "family": "Space Grotesk, sans-serif"},
        xaxis={
            "categoryorder": "array",
            "categoryarray": weekday_order,
            "showgrid": False,
            "linecolor": "rgba(255, 255, 255, 0.12)",
            "title": None,
        },
        yaxis={
            "title": "Minutes",
            "gridcolor": "rgba(255, 255, 255, 0.06)",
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
            "tickfont": {"color": "#FF5DA2"},
            "title_font": {"color": "#FF5DA2"},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "right",
            "x": 1.0,
            "font": {"color": "#E2E8F0", "size": 11},
        },
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar Studio & Focus Sprint
# ---------------------------------------------------------------------------

def _render_focus_sprint() -> None:
    """Render sidebar Focus Sprint Pomodoro timer & Study Goal tracker."""
    st.markdown("### ⏱ Focus Sprint")
    preset = st.selectbox(
        "Preset",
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
        state_txt = "SPRINT ACTIVE"
    else:
        display_sec = int(st.session_state.pomo_remaining_sec)
        state_txt = "PAUSED" if display_sec < total_sec else "READY"

    st.markdown(
        f"""
        <div class="sm-pomo-box">
            <div class="sm-pomo-mode">{html.escape(st.session_state.pomo_preset)}</div>
            <div class="sm-pomo-time">{_format_mmss(display_sec)}</div>
            <div class="sm-pomo-state">● {state_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(1.0, max(0.0, (total_sec - display_sec) / total_sec)) if total_sec else 0.0)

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
        if st.button("✓ Log", key="pomo_log", width="stretch"):
            mins_logged = max(5, total_sec // 60)
            st.session_state.pomo_sessions_done += 1
            st.session_state.pomo_running = False
            st.session_state.pomo_started_at = None
            st.session_state.pomo_remaining_sec = total_sec
            _bump_activity(mins_logged, "Reading PDFs")
            st.toast(f"Logged +{mins_logged} min sprint!", icon="🔥")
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
    st.caption(
        f"`{today_mins} / {st.session_state.study_goal_min} MIN` · "
        f"Sprints: **{st.session_state.pomo_sessions_done}**"
    )
    st.progress(min(1.0, today_mins / st.session_state.study_goal_min))


def _render_sidebar() -> list[str]:
    """Render sidebar brand badge, multi-PDF uploader, status cards, and focus sprint."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sm-brand-card">
                <div class="sm-brand-badge">SM</div>
                <div>
                    <div class="sm-brand-title">AI StudyMate</div>
                    <div class="sm-brand-sub">NEURAL STUDIO // V3</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("### 📄 Corpus Upload")
        uploaded_files = st.file_uploader(
            "Drop study PDFs here",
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
            st.caption(f"`{len(docs)} PDF{'S' if len(docs) != 1 else ''}` IN CORPUS")
            for doc in docs:
                safe_name = html.escape(doc["name"])
                pill = (
                    '<span class="sm-badge-indexed">INDEXED</span>'
                    if doc["indexed"]
                    else '<span class="sm-badge-pending">READY</span>'
                )
                st.markdown(
                    f"""
                    <div class="sm-file-card">
                        <div class="sm-file-name">◈ {safe_name}</div>
                        <div class="sm-file-meta">
                            <span>{doc["size"]} · ~{doc["pages"]}pp</span>
                            {pill}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info(
                f"No PDFs uploaded yet. Explore all modules with `{DEMO_DOCUMENT_NAME}` "
                "or drop your own `.pdf` notes above."
            )

        if st.button("⚡ Index PDFs (Preview)", type="primary", width="stretch"):
            with st.spinner("Chunking & simulating neural index..."):
                time.sleep(0.28)
            target_names = [d["name"] for d in docs] if docs else [DEMO_DOCUMENT_NAME]
            st.session_state.indexed_docs.update(target_names)
            _bump_activity(3, "Reading PDFs")
            st.toast(f"Indexed {len(target_names)} PDF(s)!", icon="✅")
            st.rerun()

        if st.session_state.indexed_docs:
            cnt = len(st.session_state.indexed_docs)
            st.success(f"✓ {cnt} PDF{'s' if cnt != 1 else ''} indexed in mock store")

        st.divider()
        _render_focus_sprint()

        st.divider()
        st.caption("`MODE: MOCK_RAG` · PyMuPDF, ChromaDB & SQLite wire in next sprint.")
        if st.button("↺ Reset Session Data", width="stretch"):
            _reset_session()
            st.rerun()

    return [doc["name"] for doc in docs]


# ---------------------------------------------------------------------------
# Animated Page Citation Card
# ---------------------------------------------------------------------------

def _render_citation_card(message: dict[str, Any], show_snippet: bool = True) -> None:
    """Render pulsing GROUNDED SOURCE citation card with confidence meter bar."""
    is_refusal = bool(message.get("is_refusal"))
    card_cls = "sm-cite-card sm-cite-refusal" if is_refusal else "sm-cite-card"
    default_hdr = "OUT OF CORPUS // REFUSED" if is_refusal else "GROUNDED SOURCE"
    header = html.escape(str(message.get("header", default_hdr)))
    doc_name = html.escape(str(message.get("source_file", DEMO_DOCUMENT_NAME)))
    page_label = html.escape(str(message.get("page", "PAGE 01")))
    para_label = html.escape(str(message.get("paragraph", "PARA 01")))

    raw_conf = message.get("confidence", 95.0)
    if isinstance(raw_conf, (int, float)):
        conf_num = max(0.0, min(100.0, float(raw_conf)))
        conf_text = f"{conf_num:.1f}% Match"
        meter_title = "SEMANTIC"
    else:
        conf_num = 100.0 if not is_refusal else 0.0
        conf_text = str(raw_conf)
        meter_title = "STATUS"

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="sm-cite-top">
                <span class="sm-live-dot"></span>
                <span>{header}</span>
            </div>
            <div class="sm-cite-doc">◈ {doc_name}</div>
            <div><span class="sm-page-badge">{page_label} · {para_label}</span></div>
            <div class="sm-meter-label">
                <span>{meter_title}</span>
                <span style="color:#F8FAFC;font-weight:700;">{html.escape(conf_text)}</span>
            </div>
            <div class="sm-meter-track">
                <div class="sm-meter-fill" style="width: {conf_num:.1f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if show_snippet and message.get("snippet"):
        safe_snippet = html.escape(str(message["snippet"]))
        with st.expander("View Highlighted Snippet"):
            st.markdown(f'<div class="sm-snippet">“{safe_snippet}”</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 1: Chat Q&A
# ---------------------------------------------------------------------------

def _render_chat_tab(uploaded_names: list[str]) -> None:
    """Render Chat Q&A with quick-prompt pills and animated citation cards."""
    h_col, a_col = st.columns([5.2, 1.15])
    with h_col:
        st.markdown("### Source-Backed Chat Q&A")
        src_note = (
            f"Grounding across **{len(uploaded_names)}** uploaded PDF"
            f"{'s' if len(uploaded_names) != 1 else ''}."
            if uploaded_names
            else f"Previewing grounded citations with `{DEMO_DOCUMENT_NAME}`."
        )
        st.caption(f"{src_note} Hover any citation card or expand its highlighted snippet.")
    with a_col:
        if st.button("🗑 Clear Chat", width="stretch"):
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
    st.caption("`QUICK_PROMPTS //` click to trigger grounded Q&A:")
    chip_cols = st.columns(3, gap="small")
    for idx, chip_text in enumerate(QUICK_PROMPT_CHIPS):
        with chip_cols[idx]:
            if st.button(f"⚡ {chip_text}", key=f"prompt_chip_{idx}", width="stretch"):
                _submit_chat_prompt(chip_text, uploaded_names)
                st.rerun()

    user_prompt = st.chat_input("Ask anything about your uploaded PDFs...")
    if user_prompt:
        _submit_chat_prompt(user_prompt, uploaded_names)
        st.rerun()


# ---------------------------------------------------------------------------
# Tab 2: Summary & Cheat-Sheets
# ---------------------------------------------------------------------------

def _render_summary_tab(uploaded_names: list[str]) -> None:
    """Render hover-reactive Bento summaries with .md download export."""
    st.markdown("### Neural Summaries & Cheat-Sheets")
    st.caption("Generate Executive Briefs, Exam Cheat-Sheets, or Key Formulas and export as Markdown.")

    pdf_options = uploaded_names if uploaded_names else [DEMO_DOCUMENT_NAME]
    if not uploaded_names:
        st.info(f"Upload PDFs in the sidebar for custom notes. Previewing `{DEMO_DOCUMENT_NAME}`.")

    c1, c2 = st.columns([3.4, 1.5], vertical_alignment="bottom")
    with c1:
        selected_pdf = st.selectbox("Select Document", options=pdf_options, key="summary_pdf_select")
    with c2:
        gen_clicked = st.button("✨ Generate Summary", type="primary", width="stretch")

    mode = st.radio("Summary Mode", options=SUMMARY_MODES, horizontal=True, key="summary_mode_radio")

    cache_key = f"{selected_pdf}::{mode}"
    if gen_clicked:
        st.session_state.summaries[cache_key] = {
            "pdf": selected_pdf,
            "mode": mode,
            "generated_at": datetime.now().strftime("%H:%M"),
            "data": MOCK_SUMMARIES[mode],
        }
        _bump_activity(6, "Summaries")
        st.success(f"Generated **{mode}** for `{selected_pdf}`.")

    entry = st.session_state.summaries.get(cache_key)
    if not entry:
        st.info("Pick a document & mode above, then click **Generate Summary** to build Bento cards.")
        return

    data = entry["data"]
    md_text = _export_summary_markdown(entry["pdf"], entry["mode"], data)
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", entry["pdf"].rsplit(".", 1)[0]).strip("_") or "notes"
    slug = re.sub(r"[^a-z0-9]+", "_", entry["mode"].lower()).strip("_")

    ml, mr = st.columns([4.2, 1.5], vertical_alignment="center")
    with ml:
        st.caption(f"`DOC: {entry['pdf']}` · `MODE: {entry['mode']}` · `GEN: {entry['generated_at']}`")
    with mr:
        st.download_button(
            "⬇ Export Notes (.md)",
            data=md_text,
            file_name=f"{stem}_{slug}.md",
            mime="text/markdown",
            width="stretch",
        )

    st.markdown(
        f"""
        <div class="sm-bento-card">
            <div class="sm-bento-kicker">{html.escape(entry["mode"])} // Synthesis</div>
            <p class="sm-bento-desc">{html.escape(data["lead"])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.25, 1], gap="large")
    with left_col:
        takeaways_html = "".join(
            f"<li style='margin-bottom:0.42rem'>{html.escape(pt)} "
            f"<span style='color:#00F5D4;font-family:JetBrains Mono,monospace;font-size:0.72rem'>[{html.escape(ref)}]</span></li>"
            for pt, ref in data["takeaways"]
        )
        st.markdown(
            f"""
            <div class="sm-bento-card">
                <div class="sm-bento-kicker">01 // Key Takeaways</div>
                <ul style="margin:0.3rem 0 0 1.1rem;color:#E2E8F0;font-size:0.9rem;line-height:1.5;">
                    {takeaways_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        checklist_html = "".join(
            f"<li style='margin-bottom:0.38rem'>{html.escape(item)}</li>"
            for item in data["checklist"]
        )
        st.markdown(
            f"""
            <div class="sm-bento-card">
                <div class="sm-bento-kicker">02 // Exam Checklist</div>
                <ul style="margin:0.3rem 0 0 1.1rem;color:#CBD5E1;font-size:0.89rem;line-height:1.48;">
                    {checklist_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        highlights_html = "".join(
            f"<div style='margin-bottom:0.65rem'><div style='color:#F8FAFC;font-weight:700;font-size:0.9rem'>{html.escape(t)}</div>"
            f"<div style='color:#94A3B8;font-size:0.83rem'>{html.escape(d)}</div></div>"
            for t, d in data["highlights"]
        )
        st.markdown(
            f"""
            <div class="sm-bento-card">
                <div class="sm-bento-kicker">03 // Concepts &amp; Specs</div>
                {highlights_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        formulas_html = "".join(
            f"<div style='color:#E2E8F0;font-size:0.84rem;font-weight:600;margin-bottom:0.2rem'>"
            f"{html.escape(t)} <span style='color:#FF5DA2;font-family:JetBrains Mono,monospace;font-size:0.68rem'>[{html.escape(p)}]</span></div>"
            f"<div class='sm-formula'>{html.escape(f)}</div>"
            for t, f, p in data["formulas"]
        )
        st.markdown(
            f"""
            <div class="sm-bento-card">
                <div class="sm-bento-kicker">04 // Formula Sheet</div>
                {formulas_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Tab 3: Quiz & CSS 3D Flip-Flashcards
# ---------------------------------------------------------------------------

def _render_flashcard_deck() -> None:
    """Render CSS 3D-flipping Active Recall Flashcards (rotateY(180deg) on hover/click)."""
    st.markdown("### 🗂 3D Active-Recall Flashcards")
    st.caption("Hover any card to peek with a smooth **3D flip**, or click **Flip Card** to lock the answer side.")

    total_cards = len(MOCK_FLASHCARDS)
    mastered_count = sum(1 for v in st.session_state.fc_status.values() if v == "mastered")

    tl, tr = st.columns([3.5, 1.5], vertical_alignment="center")
    with tl:
        deck_filter = st.radio(
            "Deck Filter",
            options=["All Cards", "To Review", "Mastered"],
            horizontal=True,
            label_visibility="collapsed",
            key="fc_filter_radio",
        )
    with tr:
        st.caption(f"`{mastered_count} / {total_cards} MASTERED`")
        st.progress(mastered_count / total_cards if total_cards else 0.0)

    if deck_filter == "Mastered":
        cards = [c for c in MOCK_FLASHCARDS if st.session_state.fc_status.get(c["id"]) == "mastered"]
    elif deck_filter == "To Review":
        cards = [c for c in MOCK_FLASHCARDS if st.session_state.fc_status.get(c["id"]) != "mastered"]
    else:
        cards = MOCK_FLASHCARDS

    if not cards:
        st.info("No cards in this filter right now. Switch back to **All Cards** to keep drilling.")
        return

    idx = st.session_state.fc_index % len(cards)
    card = cards[idx]
    status = st.session_state.fc_status.get(card["id"])
    if status == "mastered":
        pill = '<span class="sm-badge-indexed">MASTERED</span>'
    elif status == "review":
        pill = '<span class="sm-badge-pending">REVIEW</span>'
    else:
        pill = '<span class="sm-page-badge" style="margin:0">NEW</span>'

    flipped_cls = " is-flipped" if st.session_state.fc_flipped else ""
    st.markdown(
        f"""
        <div class="sm-flip-scene">
            <div class="sm-flip-card{flipped_cls}">
                <div class="sm-flip-face sm-flip-front">
                    <div class="sm-fc-meta">
                        <span class="sm-fc-side">FRONT // QUESTION · {idx + 1}/{len(cards)}</span>
                        <span>{pill}</span>
                    </div>
                    <div class="sm-fc-q">{html.escape(card["front"])}</div>
                    <div class="sm-fc-meta">
                        <span class="sm-page-badge" style="margin:0">{html.escape(card["topic"])}</span>
                        <span class="sm-fc-hint">↻ HOVER OR CLICK FLIP // {html.escape(card["page"])}</span>
                    </div>
                </div>
                <div class="sm-flip-face sm-flip-back">
                    <div class="sm-fc-meta">
                        <span class="sm-fc-side">BACK // ANSWER · {idx + 1}/{len(cards)}</span>
                        <span>{pill}</span>
                    </div>
                    <div class="sm-fc-a">{html.escape(card["back"])}</div>
                    <div class="sm-fc-meta">
                        <span class="sm-badge-indexed">{html.escape(card["topic"])}</span>
                        <span class="sm-fc-hint">◈ {html.escape(card["page"])}</span>
                    </div>
                </div>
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
            st.session_state.fc_flipped = not bool(st.session_state.fc_flipped)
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
    """Render MCQ self-assessment quiz + CSS 3D Active Recall Flashcards."""
    st.markdown("### Adaptive MCQ Self-Assessment")
    st.caption("Complete all 5 questions to update your Topic Mastery Radar and weekly accuracy curve.")

    quiz_version = st.session_state.quiz_version
    total_q = len(MOCK_QUIZ_QUESTIONS)

    if st.session_state.quiz_submitted and st.session_state.quiz_result:
        result = st.session_state.quiz_result
        score = result["score"]
        pct = result["percentage"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Quiz Score", f"{score} / {total_q}")
        m2.metric("Accuracy", f"{pct}%")
        m3.metric("Status", "PERFECT 🏆" if pct == 100 else ("PASSED" if pct >= 60 else "REVISE"))

        if pct == 100:
            st.success("🏆 **100% Perfect Score!** Every tested concept is locked in.")
        elif pct >= 60:
            st.info("Solid momentum! Expand explanations below to close any remaining gaps.")
        else:
            st.warning("Great warm-up — drill missed concepts with the 3D Flashcards below.")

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
                            "header": "VERIFIED ANSWER" if item["is_correct"] else "REVIEW REFERENCE",
                            "source_file": DEMO_DOCUMENT_NAME,
                            "page": item["page"],
                            "paragraph": item["paragraph"],
                            "confidence": 98.0 if item["is_correct"] else 30.0,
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
                st.markdown(f"**Q{idx}. {q['question']}**  \n`{q['topic']} · {q['page']}, {q['paragraph']}`")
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
        pc, tc = st.columns([4.2, 1], vertical_alignment="center")
        with pc:
            st.progress(answered / total_q)
        with tc:
            st.caption(f"`{answered} / {total_q}` DONE")

        if st.button("✅ Submit Quiz", type="primary", width="stretch"):
            unanswered = [
                f"Q{idx}"
                for idx, q in enumerate(MOCK_QUIZ_QUESTIONS, start=1)
                if user_answers.get(q["id"]) is None
            ]
            if unanswered:
                st.warning(f"Please answer remaining questions: {', '.join(unanswered)}")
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


# ---------------------------------------------------------------------------
# Tab 4: Progress & Telemetry Dashboard
# ---------------------------------------------------------------------------

def _render_progress_tab(uploaded_names: list[str]) -> None:
    """Render 4 hover-elevating KPI cards and 3 dark-neon Plotly visualizations."""
    st.markdown("### Mastery & Neural Telemetry")
    st.caption("Hover any KPI or chart to explore chapter mastery, study allocation, and accuracy trends.")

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
                <div class="sm-chart-title">🕸 Topic Mastery Radar</div>
                <div class="sm-chart-sub">SCATTERPOLAR // 5 SUBJECT VECTORS</div>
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
                <div class="sm-chart-sub">DONUT // HOURS PER LEARNING MODE</div>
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
            <div class="sm-chart-title">📈 Weekly Focus Area &amp; Accuracy Trend</div>
            <div class="sm-chart-sub">GRADIENT AREA // MINUTES + QUIZ ACCURACY (%)</div>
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
    st.markdown("#### Chapter Mastery Signal")
    mastery = st.session_state.topic_mastery
    weak_topics: list[str] = []
    cols = st.columns(2, gap="large")
    for idx, (topic, pct) in enumerate(mastery.items()):
        with cols[idx % 2]:
            if pct < 60:
                badge = '<span class="sm-weak-badge">WEAK AREA</span>'
                weak_topics.append(topic)
            elif pct >= 80:
                badge = '<span class="sm-strong-badge">STRONG</span>'
            else:
                badge = ""
            st.markdown(f"**{topic}** — `{pct}%` {badge}", unsafe_allow_html=True)
            st.progress(pct / 100)

    if weak_topics:
        st.warning(
            f"**Recommended sprint:** Prioritize **{', '.join(weak_topics)}** using "
            "the Exam Cheat-Sheet and 3D Active Recall cards."
        )

    if quiz_history:
        st.divider()
        st.markdown("#### Recent Quiz Attempts")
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
    """Configure and render the kinetic hover-animated AI StudyMate Studio."""
    st.set_page_config(
        page_title="AI StudyMate // Neural Studio",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _init_session_state()

    if st.session_state.pop("trigger_balloons", False):
        st.balloons()

    uploaded_names = _render_sidebar()
    _render_kinetic_hero()

    tab_chat, tab_summary, tab_quiz, tab_progress = st.tabs(
        [
            "💬 Chat Q&A",
            "📝 Summary",
            "🧠 Quiz & 3D Cards",
            "📈 Progress",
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
