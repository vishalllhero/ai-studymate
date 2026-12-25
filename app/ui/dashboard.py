"""Streamlit frontend dashboard for AI StudyMate (Mock Data Mode).

Implements the modular UI shell and five core frontend components using
``st.session_state`` and mock responses while keeping backend packages
(``app/processing/``, ``app/retrieval/``, ``app/storage/``) decoupled for
the upcoming RAG sprint.
"""

from __future__ import annotations

from datetime import datetime
import html
from typing import Any

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Mock Study Data (replaced by RAG pipeline + SQLite in upcoming backend sprint)
# ---------------------------------------------------------------------------

DEMO_DOCUMENT_NAME = "Sample_Lecture_Notes.pdf (Demo)"

MOCK_QA_RESPONSES: list[dict[str, Any]] = [
    {
        "keywords": ("neural", "network", "backprop", "gradient", "loss", "weight"),
        "answer": (
            "**Gradient descent** iteratively updates model weights in the opposite "
            "direction of the loss gradient to minimize prediction error. During "
            "**backpropagation**, the chain rule computes partial derivatives layer "
            "by layer from the output back to the input layer.\n\n"
            "The standard update rule is:\n"
            "- `w := w - η · (∂L / ∂w)`, where `η` is the learning rate.\n"
            "- Choose `η` carefully: too large causes divergence; too small slows convergence."
        ),
        "page": "Page 4, Para 2",
        "topic": "Neural Networks",
    },
    {
        "keywords": ("normal", "1nf", "2nf", "3nf", "database", "sql", "schema", "key"),
        "answer": (
            "**Database normalization** organizes relational tables to reduce redundancy "
            "and avoid insert, update, and delete anomalies:\n\n"
            "- **1NF:** Every column holds atomic values and each row is unique.\n"
            "- **2NF:** Satisfies 1NF and removes partial dependencies on composite keys.\n"
            "- **3NF:** Satisfies 2NF and removes transitive dependencies between non-key attributes."
        ),
        "page": "Page 7, Para 1",
        "topic": "Database Systems",
    },
    {
        "keywords": ("big o", "complexity", "time", "space", "algorithm", "sort", "merge", "binary"),
        "answer": (
            "**Asymptotic complexity (Big O)** bounds how an algorithm's runtime or memory "
            "grows with input size `n` in the worst case:\n\n"
            "- **Binary Search:** `O(log n)` time, `O(1)` iterative space (requires sorted input).\n"
            "- **Merge Sort:** `O(n log n)` guaranteed time, `O(n)` auxiliary space.\n"
            "- **Quick Sort:** `O(n log n)` average time, `O(n²)` worst case without good pivot selection."
        ),
        "page": "Page 2, Para 4",
        "topic": "Algorithms & Complexity",
    },
    {
        "keywords": ("rag", "retrieval", "embedding", "vector", "chunk", "chroma", "ground"),
        "answer": (
            "**Retrieval-Augmented Generation (RAG)** grounds LLM responses in external "
            "documents before generating an answer:\n\n"
            "1. Extract text with preserved page metadata.\n"
            "2. Split documents into overlapping chunks (~512 tokens, ~64 overlap).\n"
            "3. Embed chunks into vectors and store them in a vector database (e.g., ChromaDB).\n"
            "4. Retrieve the top-k relevant chunks and instruct the LLM to cite exact sources."
        ),
        "page": "Page 9, Para 3",
        "topic": "RAG & Information Retrieval",
    },
    {
        "keywords": ("overfit", "underfit", "bias", "variance", "regulariz", "dropout", "cross"),
        "answer": (
            "The **bias–variance trade-off** balances underfitting and overfitting:\n\n"
            "- **High Bias (Underfitting):** Model is too simple to capture underlying patterns.\n"
            "- **High Variance (Overfitting):** Model memorizes training noise and generalizes poorly.\n"
            "- **Mitigations:** L1/L2 regularization, dropout, more training data, and k-fold cross-validation."
        ),
        "page": "Page 5, Para 2",
        "topic": "Model Evaluation",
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

SAMPLE_QUESTIONS: list[str] = [
    "Explain gradient descent and backpropagation",
    "What is the difference between 1NF, 2NF, and 3NF?",
    "Compare Merge Sort and Binary Search Big O complexity",
    "How does RAG keep answers grounded in PDFs?",
]

MOCK_SUMMARIES: dict[str, dict[str, Any]] = {
    "Quick Revision": {
        "takeaways": [
            (
                "Supervised learning maps labeled inputs to outputs by minimizing a loss "
                "function via iterative optimization (gradient descent).",
                "p. 3–4",
            ),
            (
                "Chunking study documents into ~512-token segments with 64-token overlap "
                "preserves semantic continuity while maintaining exact page metadata.",
                "p. 8–9",
            ),
            (
                "Relational normalization (1NF → 2NF → 3NF) prevents data anomalies by "
                "eliminating repeating groups, partial dependencies, and transitive dependencies.",
                "p. 6–7",
            ),
            (
                "Always validate algorithmic trade-offs across both time and auxiliary space "
                "before choosing a sorting or search strategy.",
                "p. 2",
            ),
        ],
        "formulas": [
            ("Gradient Descent Update", "w := w - η · (∂L / ∂w)", "p. 4"),
            ("Binary Search Complexity", "T(n) = T(n/2) + O(1) ⇒ O(log n)", "p. 2"),
            ("Mean Squared Error (MSE)", "MSE = (1/n) · Σ (yᵢ - ŷᵢ)²", "p. 5"),
            ("Cosine Similarity", "sim(a, b) = (a · b) / (‖a‖ · ‖b‖)", "p. 9"),
        ],
        "exam_points": [
            "Differentiate **high bias** (underfitting) vs. **high variance** (overfitting) with one mitigation each.",
            "Be ready to normalize an unnormalized table through **3NF** and justify every table split.",
            "Trace the **chain rule** through a 2-layer neural network and state what happens if η is too large.",
            "Explain why **strict grounding** refuses out-of-document questions instead of guessing from pretraining.",
            "Recall worst-case vs. average-case runtimes for **Quick Sort**, **Merge Sort**, and **Binary Search**.",
        ],
    },
    "Beginner-Friendly": {
        "takeaways": [
            (
                "Think of **gradient descent** like walking downhill in fog: you check which "
                "direction slopes down and take a careful step (learning rate) toward the bottom.",
                "p. 4",
            ),
            (
                "**Normalization** is like organizing a messy spreadsheet into clean linked tabs "
                "so you only have to update a student's address in one place.",
                "p. 6–7",
            ),
            (
                "**Binary search** works like finding a word in a paper dictionary—open to the "
                "middle and throw away half the pages each step.",
                "p. 2",
            ),
            (
                "**RAG** gives an AI an open-book exam using *your* notes so every answer comes "
                "with a verifiable page citation.",
                "p. 9",
            ),
        ],
        "formulas": [
            ("Simple Weight Step", "New Weight = Old Weight - (Step Size × Slope)", "p. 4"),
            ("Dictionary Search Rule", "Steps ≈ log₂(Number of Items)", "p. 2"),
            ("Prediction Error", "Error = Actual Value - Predicted Value", "p. 5"),
            ("Chunk Overlap Rule", "Keep ~12% overlap (64 of 512 tokens) between chunks", "p. 8"),
        ],
        "exam_points": [
            "Use a plain-English analogy to explain **overfitting** (memorizing exam answers without understanding).",
            "Explain why **Binary Search** fails immediately if the list is unsorted.",
            "Remember the three core steps of **RAG**: *Split → Search → Cite*.",
            "State the primary benefit of **3NF**: zero duplicate facts hidden inside unrelated columns.",
        ],
    },
}

MOCK_QUIZ_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "q1",
        "topic": "Neural Networks",
        "page": "Page 4, Para 2",
        "question": "In gradient descent, what typically happens if the learning rate (η) is set too high?",
        "options": [
            "The model converges instantaneously to the global minimum",
            "Updates may overshoot the minimum and cause loss to diverge",
            "Backpropagation stops computing gradients automatically",
            "The dataset size doubles during each epoch",
        ],
        "correct_index": 1,
        "explanation": (
            "A learning rate that is too large takes excessive steps along the gradient, "
            "overshooting the valley and potentially increasing the loss."
        ),
    },
    {
        "id": "q2",
        "topic": "Algorithms & Complexity",
        "page": "Page 2, Para 4",
        "question": "What is the worst-case time complexity of Merge Sort on an input of size n?",
        "options": [
            "O(n)",
            "O(log n)",
            "O(n log n)",
            "O(n²)",
        ],
        "correct_index": 2,
        "explanation": (
            "Merge Sort always splits the array in half (log n levels) and merges n elements "
            "per level, giving guaranteed O(n log n) worst-case time."
        ),
    },
    {
        "id": "q3",
        "topic": "Database Systems",
        "page": "Page 7, Para 1",
        "question": "Which normal form specifically eliminates transitive dependencies between non-key attributes?",
        "options": [
            "First Normal Form (1NF)",
            "Second Normal Form (2NF)",
            "Third Normal Form (3NF)",
            "Unnormalized Form (0NF)",
        ],
        "correct_index": 2,
        "explanation": (
            "3NF requires 2NF compliance plus ensuring non-key attributes depend solely on "
            "the primary key, removing transitive dependencies."
        ),
    },
    {
        "id": "q4",
        "topic": "RAG & Information Retrieval",
        "page": "Page 9, Para 3",
        "question": "Why does AI StudyMate preserve chunk overlap (~64 tokens) when splitting study PDFs?",
        "options": [
            "To reduce the total number of PDF pages",
            "To prevent splitting key definitions or context cleanly across chunk boundaries",
            "To bypass the need for page-number metadata",
            "To allow the LLM to answer off-topic questions from memory",
        ],
        "correct_index": 1,
        "explanation": (
            "Overlapping consecutive chunks preserves sentences and concepts that span "
            "chunk boundaries so retrieval retains full context."
        ),
    },
    {
        "id": "q5",
        "topic": "Model Evaluation",
        "page": "Page 5, Para 2",
        "question": "A model achieves 98% training accuracy but only 62% validation accuracy. What is this issue called?",
        "options": [
            "Underfitting (high bias)",
            "Overfitting (high variance)",
            "Atomic dependency",
            "Optimal generalization",
        ],
        "correct_index": 1,
        "explanation": (
            "A large gap between high training accuracy and low validation accuracy indicates "
            "overfitting, where the model memorizes training noise."
        ),
    },
]

DEFAULT_TOPIC_MASTERY: dict[str, int] = {
    "Neural Networks": 72,
    "Algorithms & Complexity": 85,
    "Database Systems": 54,
    "RAG & Information Retrieval": 78,
    "Model Evaluation": 48,
}

DEFAULT_WEEKLY_ACTIVITY: dict[str, int] = {
    "Mon": 35,
    "Tue": 50,
    "Wed": 25,
    "Thu": 65,
    "Fri": 45,
    "Sat": 80,
    "Sun": 40,
}


# ---------------------------------------------------------------------------
# Helpers & Styling
# ---------------------------------------------------------------------------

def _inject_styles() -> None:
    """Apply lightweight, theme-friendly CSS polish."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
        }
        .sm-file-card {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 0.6rem;
            padding: 0.55rem 0.75rem;
            margin-bottom: 0.45rem;
            background: rgba(128, 128, 128, 0.06);
        }
        .sm-file-name {
            font-weight: 600;
            font-size: 0.88rem;
            word-break: break-word;
            margin-bottom: 0.2rem;
        }
        .sm-file-meta {
            font-size: 0.76rem;
            opacity: 0.8;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .sm-badge {
            display: inline-block;
            padding: 0.12rem 0.48rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            background: rgba(34, 197, 94, 0.16);
            color: #16a34a;
        }
        .sm-badge-mock {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background: rgba(59, 130, 246, 0.14);
            color: #2563eb;
            margin-left: 0.4rem;
            vertical-align: middle;
        }
        .sm-weak-badge {
            display: inline-block;
            padding: 0.1rem 0.45rem;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 600;
            background: rgba(239, 68, 68, 0.14);
            color: #dc2626;
            margin-left: 0.35rem;
        }
        .sm-strong-badge {
            display: inline-block;
            padding: 0.1rem 0.45rem;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 600;
            background: rgba(34, 197, 94, 0.14);
            color: #16a34a;
            margin-left: 0.35rem;
        }
        .sm-section-card {
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 0.75rem;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
            background: rgba(128, 128, 128, 0.03);
        }
        .sm-formula {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.9rem;
            padding: 0.55rem 0.75rem;
            border-radius: 0.45rem;
            background: rgba(128, 128, 128, 0.1);
            border-left: 3px solid #2563eb;
            overflow-x: auto;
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

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **AI StudyMate**! Upload your study PDFs in the sidebar "
                    "and ask any question below. Every grounded answer displays its "
                    "exact **Page Number Box** on the right.\n\n"
                    "*Tip: Try asking about gradient descent, 3NF normalization, Big O "
                    "complexity, or ask an off-topic question (e.g., \"What is the weather "
                    "today?\") to preview strict grounding refusal.*"
                ),
                "page": "Page 1, Para 1",
                "source_file": DEMO_DOCUMENT_NAME,
                "is_refusal": False,
                "is_welcome": True,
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

    if "weekly_activity" not in st.session_state:
        st.session_state.weekly_activity = dict(DEFAULT_WEEKLY_ACTIVITY)

    if "quiz_version" not in st.session_state:
        st.session_state.quiz_version = 0


def _reset_session() -> None:
    """Reset interactive mock session state back to defaults."""
    for key in (
        "chat_history",
        "questions_asked",
        "summaries",
        "quiz_submitted",
        "quiz_result",
        "quiz_history",
        "topic_mastery",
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
                "I can only answer from the PDFs you uploaded — this topic isn't in them."
            ),
            "page": "No Citation",
            "source_file": "Strict Grounding",
            "is_refusal": True,
        }

    for entry in MOCK_QA_RESPONSES:
        if any(kw in lowered for kw in entry["keywords"]):
            # Pick a deterministic uploaded file when multiple are present
            if uploaded_names:
                idx = hash(entry["topic"]) % len(uploaded_names)
                active_source = uploaded_names[idx]
            return {
                "role": "assistant",
                "content": entry["answer"],
                "page": entry["page"],
                "source_file": active_source,
                "is_refusal": False,
            }

    # Fallback grounded mock reply for general study prompts
    return {
        "role": "assistant",
        "content": (
            f"Based on your study material in **`{active_source}`**, here is a mock "
            "grounded summary addressing your question:\n\n"
            f"> *\"{question.strip()}\"*\n\n"
            "The referenced passage defines the core concept, outlines its primary "
            "assumptions, and connects it to the worked examples later in the chapter. "
            "Full semantic chunk retrieval via PyMuPDF + ChromaDB will be wired in the "
            "upcoming backend RAG sprint."
        ),
        "page": "Page 3, Para 2",
        "source_file": active_source,
        "is_refusal": False,
    }


def _bump_today_activity(minutes: int) -> None:
    """Increment today's mock study minutes in the weekly activity chart."""
    weekday = datetime.now().strftime("%a")
    if weekday in st.session_state.weekly_activity:
        st.session_state.weekly_activity[weekday] += minutes


# ---------------------------------------------------------------------------
# UI Components
# ---------------------------------------------------------------------------

def _render_sidebar() -> list[str]:
    """Render sidebar PDF uploader, uploaded document list, and status badges."""
    with st.sidebar:
        st.title("📚 AI StudyMate")
        st.caption("Source-backed Q&A, summaries & active recall")
        st.divider()

        st.subheader("Upload Study PDFs")
        uploaded_files = st.file_uploader(
            "Choose one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload lecture notes, textbooks, or slide decks exported as PDF.",
        )

        docs: list[dict[str, Any]] = []
        if uploaded_files:
            for idx, f in enumerate(uploaded_files, start=1):
                # Estimate page count purely for mock UI display (no PyMuPDF call)
                est_pages = max(4, min(120, round(f.size / 18_000) or 6))
                docs.append(
                    {
                        "name": f.name,
                        "size": _format_file_size(f.size),
                        "pages": est_pages,
                        "status": "Ready (Mock)",
                        "id": idx,
                    }
                )
        st.session_state.uploaded_docs = docs

        if docs:
            st.markdown(f"**Uploaded Files** · `{len(docs)} PDF{'s' if len(docs) != 1 else ''}`")
            for doc in docs:
                safe_name = html.escape(doc["name"])
                st.markdown(
                    f"""
                    <div class="sm-file-card">
                        <div class="sm-file-name">📄 {safe_name}</div>
                        <div class="sm-file-meta">
                            <span>{doc["size"]} · ~{doc["pages"]} pages</span>
                            <span class="sm-badge">● {doc["status"]}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.success(f"{len(docs)} PDF{'s' if len(docs) != 1 else ''} ready for study!")
        else:
            st.info(
                "No PDFs uploaded yet. Upload one or more `.pdf` files above to "
                "study from your own notes.\n\n"
                "Until then, you can explore every tab using sample mock data."
            )

        st.divider()
        st.caption(
            "**Frontend Mock Mode**\n\n"
            "Uses `st.session_state` and mock responses. Backend PDF extraction "
            "(PyMuPDF), ChromaDB retrieval, and SQLite storage connect in the next sprint."
        )
        if st.button("🔄 Reset Session Data", width="stretch"):
            _reset_session()
            st.rerun()

    return [doc["name"] for doc in docs]


def _render_assistant_message(message: dict[str, Any]) -> None:
    """Render an assistant message split into [4, 1]: answer + Page Number Box."""
    col_answer, col_citation = st.columns([4, 1], gap="medium")
    with col_answer:
        st.markdown(message["content"])
    with col_citation:
        page_label = message.get("page", "Page 1, Para 1")
        source_file = message.get("source_file", DEMO_DOCUMENT_NAME)
        if message.get("is_refusal"):
            st.warning(f"🚫 **Source**\n\n{page_label}\n\n`{source_file}`")
        else:
            st.info(f"📌 **Citation**\n\n**{page_label}**\n\n`{source_file}`")


def _render_chat_tab(uploaded_names: list[str]) -> None:
    """Render Chat Q&A tab with dedicated Page Number Box per assistant reply."""
    header_col, action_col = st.columns([5, 1])
    with header_col:
        st.subheader("Source-Backed Chat Q&A")
        if uploaded_names:
            st.caption(
                f"Grounding replies against **{len(uploaded_names)}** uploaded PDF"
                f"{'s' if len(uploaded_names) != 1 else ''} (mock citation engine)."
            )
        else:
            st.caption(
                f"No PDF uploaded — previewing citations with `{DEMO_DOCUMENT_NAME}`."
            )
    with action_col:
        if st.button("🗑️ Clear Chat", width="stretch"):
            st.session_state.chat_history = st.session_state.chat_history[:1]
            st.session_state.questions_asked = 0
            st.rerun()

    # Render quick-start prompts while conversation only has the welcome message
    if len(st.session_state.chat_history) == 1:
        st.markdown("**Quick sample questions:**")
        q_cols = st.columns(2)
        for i, sample_q in enumerate(SAMPLE_QUESTIONS):
            with q_cols[i % 2]:
                if st.button(f"💬 {sample_q}", key=f"sample_q_{i}", width="stretch"):
                    st.session_state.chat_history.append({"role": "user", "content": sample_q})
                    st.session_state.chat_history.append(
                        _generate_mock_answer(sample_q, uploaded_names)
                    )
                    st.session_state.questions_asked += 1
                    _bump_today_activity(2)
                    st.rerun()
        st.markdown("")

    # Display persisted chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                _render_assistant_message(message)
            else:
                st.markdown(message["content"])

    # Chat input
    user_prompt = st.chat_input("Ask a question about your uploaded PDFs...")
    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        reply = _generate_mock_answer(user_prompt, uploaded_names)
        st.session_state.chat_history.append(reply)
        st.session_state.questions_asked += 1
        _bump_today_activity(3)
        st.rerun()


def _render_summary_tab(uploaded_names: list[str]) -> None:
    """Render Summary tab with PDF selector, style toggle, and structured output."""
    st.subheader("Structured Document Summaries")
    st.caption("Select an uploaded PDF to generate key takeaways, formulas, and exam revision points.")

    if not uploaded_names:
        st.info(
            "Upload a PDF in the sidebar to summarize your own material. "
            "You can still preview the summary layout below using the demo document."
        )
        pdf_options = [DEMO_DOCUMENT_NAME]
    else:
        pdf_options = uploaded_names

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([3, 2, 1.4], vertical_alignment="bottom")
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
        _bump_today_activity(5)
        st.success(f"Generated {summary_style} summary for `{selected_pdf}`.")

    summary_entry = st.session_state.summaries.get(cache_key)
    if not summary_entry:
        st.markdown("")
        st.info("Choose a PDF and click **Generate Summary** to view structured study notes.")
        return

    data = summary_entry["data"]
    st.markdown(
        f"**Summary for:** `{summary_entry['pdf']}` · **Mode:** `{summary_entry['style']}` "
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
                st.markdown(
                    f'<div class="sm-formula">{safe_formula}</div>',
                    unsafe_allow_html=True,
                )


def _render_quiz_tab() -> None:
    """Render interactive MCQ self-assessment quiz with score persistence."""
    st.subheader("Interactive Self-Assessment Quiz")
    st.caption("Test comprehension on key concepts from your study material and track your score.")

    quiz_version = st.session_state.quiz_version

    if st.session_state.quiz_submitted and st.session_state.quiz_result:
        result = st.session_state.quiz_result
        score = result["score"]
        total = result["total"]
        pct = result["percentage"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Quiz Score", f"{score} / {total}")
        m2.metric("Accuracy", f"{pct}%")
        m3.metric("Status", "Passed 🎉" if pct >= 60 else "Needs Revision 📌")

        if pct == 100:
            st.success("Outstanding work! You answered every question correctly.")
        elif pct >= 60:
            st.info("Solid progress! Review the highlighted explanations below to reach 100%.")
        else:
            st.warning("Great practice run — focus on the missed topics in the Progress Dashboard.")

        st.divider()
        st.markdown("#### Answer Review")
        for item in result["details"]:
            icon = "✅" if item["is_correct"] else "❌"
            with st.container(border=True):
                top_l, top_r = st.columns([4, 1])
                with top_l:
                    st.markdown(f"{icon} **{item['question']}**")
                    st.markdown(f"- Your answer: `{item['selected']}`")
                    if not item["is_correct"]:
                        st.markdown(f"- Correct answer: **`{item['correct']}`**")
                    st.caption(f"Explanation: {item['explanation']}")
                with top_r:
                    st.info(f"📌 **{item['page']}**\n\n{item['topic']}")

        if st.button("🔁 Retake Quiz", type="primary"):
            st.session_state.quiz_submitted = False
            st.session_state.quiz_result = None
            st.session_state.quiz_version += 1
            st.rerun()
        return

    with st.form(key=f"quiz_form_{quiz_version}"):
        user_answers: dict[str, int | None] = {}
        for idx, q in enumerate(MOCK_QUIZ_QUESTIONS, start=1):
            with st.container(border=True):
                st.markdown(f"**Q{idx}. {q['question']}**  \n*Topic: {q['topic']} · Ref: {q['page']}*")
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

        submitted = st.form_submit_button("✅ Submit Quiz", type="primary", width="stretch")

    if submitted:
        unanswered = [
            f"Q{idx}"
            for idx, q in enumerate(MOCK_QUIZ_QUESTIONS, start=1)
            if user_answers.get(q["id"]) is None
        ]
        if unanswered:
            st.warning(f"Please answer all questions before submitting (remaining: {', '.join(unanswered)}).")
            return

        score = 0
        details: list[dict[str, Any]] = []
        for q in MOCK_QUIZ_QUESTIONS:
            selected_idx = user_answers[q["id"]]
            is_correct = selected_idx == q["correct_index"]
            if is_correct:
                score += 1

            # Update topic mastery smoothly based on quiz performance
            current_mastery = st.session_state.topic_mastery.get(q["topic"], 60)
            target = 100 if is_correct else 25
            updated = int(round(0.6 * current_mastery + 0.4 * target))
            st.session_state.topic_mastery[q["topic"]] = max(10, min(100, updated))

            details.append(
                {
                    "question": q["question"],
                    "topic": q["topic"],
                    "page": q["page"],
                    "selected": q["options"][selected_idx],  # type: ignore[index]
                    "correct": q["options"][q["correct_index"]],
                    "is_correct": is_correct,
                    "explanation": q["explanation"],
                }
            )

        total = len(MOCK_QUIZ_QUESTIONS)
        pct = round((score / total) * 100)
        attempt = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "score": score,
            "total": total,
            "percentage": pct,
            "details": details,
        }
        st.session_state.quiz_result = attempt
        st.session_state.quiz_submitted = True
        st.session_state.quiz_history.append(
            {
                "Attempt": len(st.session_state.quiz_history) + 1,
                "Timestamp": attempt["timestamp"],
                "Score": f"{score}/{total}",
                "Accuracy (%)": pct,
            }
        )
        _bump_today_activity(10)
        st.rerun()


def _render_progress_tab(uploaded_names: list[str]) -> None:
    """Render Progress Dashboard KPIs, topic mastery bars, and weekly activity chart."""
    st.subheader("Learning Progress & Weak-Area Dashboard")
    st.caption("Monitor study activity, question engagement, and quiz performance across topics.")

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
        latest_label = "No attempts"
        delta_label = None

    k1, k2, k3 = st.columns(3)
    k1.metric(
        label="Uploaded PDFs",
        value=len(uploaded_names),
        help="Total PDF study documents uploaded in the sidebar.",
    )
    k2.metric(
        label="Questions Asked",
        value=st.session_state.questions_asked,
        help="Total questions submitted in the Chat Q&A tab this session.",
    )
    k3.metric(
        label="Latest Quiz Score",
        value=latest_label,
        delta=delta_label,
        help="Calculated and persisted after submitting the Quiz tab.",
    )

    st.divider()

    left_col, right_col = st.columns([1.1, 1], gap="large")
    with left_col:
        st.markdown("#### 🎯 Topic Mastery")
        mastery = st.session_state.topic_mastery
        weak_topics: list[str] = []

        for topic, pct in mastery.items():
            if pct < 60:
                badge = '<span class="sm-weak-badge">Weak Area</span>'
                weak_topics.append(topic)
            elif pct >= 80:
                badge = '<span class="sm-strong-badge">Strong</span>'
            else:
                badge = ""

            st.markdown(
                f"**{topic}** — `{pct}%` {badge}",
                unsafe_allow_html=True,
            )
            st.progress(pct / 100)

        if weak_topics:
            st.warning(
                f"**Recommended revision:** Focus next on **{', '.join(weak_topics)}** "
                "using the Summary and Quiz tabs."
            )

    with right_col:
        st.markdown("#### 📊 Weekly Study Activity (Minutes)")
        activity_df = pd.DataFrame(
            {
                "Day": list(st.session_state.weekly_activity.keys()),
                "Minutes": list(st.session_state.weekly_activity.values()),
            }
        ).set_index("Day")
        # Preserve Mon -> Sun weekday ordering
        weekday_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        activity_df = activity_df.reindex(weekday_order)
        st.bar_chart(activity_df, y="Minutes", sort=False, height=280)

        total_mins = int(activity_df["Minutes"].sum())
        st.caption(f"Total this week: **{total_mins} min** · Daily avg: **{total_mins // 7} min**")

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

    uploaded_names = _render_sidebar()

    st.markdown(
        '## AI StudyMate <span class="sm-badge-mock">Mock UI Prototype</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Upload your study PDFs, ask cited questions, generate exam-focused summaries, "
        "take active-recall quizzes, and track weak areas."
    )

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
