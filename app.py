"""Single-page Streamlit UI for the Offline Campus Exam & Study-Guide Assistant."""

import streamlit as st

from src.rag_pipeline import ask_question, load_resources

# Available local Ollama models (both strictly under 4B parameters).
MODEL_OPTIONS = {
    "qwen2.5:1.5b (Low-Spec Mode)": "qwen2.5:1.5b",
    "qwen2.5:3b (Standard Mode)": "qwen2.5:3b",
}


@st.cache_resource
def get_rag_resources():
    """Load the local FAISS index, chunks, and embedding model once per session."""
    return load_resources()


def main() -> None:
    st.set_page_config(
        page_title="Offline Campus Study Assistant",
        page_icon="📘",
    )

    st.title("Offline Campus Exam & Study-Guide Assistant")
    st.write(
        "Ask questions about **Python for Everybody** (Dr. Charles R. Severance). "
        "Runs 100% locally with zero internet or paid APIs."
    )

    # Sidebar: model selector and quick reminder.
    with st.sidebar:
        st.header("Settings")
        selected_label = st.selectbox(
            "Choose local Ollama model",
            options=list(MODEL_OPTIONS.keys()),
            index=0,
        )
        selected_model = MODEL_OPTIONS[selected_label]
        st.caption("Ollama endpoint: `http://localhost:11434`")
        st.caption("Embedding model: `all-MiniLM-L6-v2` (local cache)")

    # Load index and embedding model once, showing a friendly message if missing.
    try:
        resources = get_rag_resources()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Could not load local resources: {exc}")
        st.stop()

    # Question form (pressing Enter or clicking Ask submits).
    with st.form("question_form"):
        question = st.text_input(
            "Enter your study question:",
            placeholder="e.g., What is the difference between main memory and secondary memory?",
        )
        submitted = st.form_submit_button("Ask")

    if not submitted:
        return

    if not question.strip():
        st.warning("Please type a question first.")
        return

    with st.spinner(f"Searching PDF and thinking locally with {selected_model}..."):
        try:
            result = ask_question(
                question=question,
                model=selected_model,
                resources=resources,
            )
        except (ConnectionError, TimeoutError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
            return

    # 1. Clear answer + latency + cited PDF pages.
    st.subheader("Answer")
    st.write(result["answer"])

    unique_pages = sorted({src["page"] for src in result["sources"]})
    pages_text = ", ".join(str(p) for p in unique_pages) if unique_pages else "None"
    st.caption(
        f"Model: `{result['model']}` | "
        f"Response time: **{result['latency_seconds']:.2f}s** | "
        f"PDF page(s) retrieved: **{pages_text}**"
    )

    # 2. Exact quoted source passages and page numbers.
    with st.expander("Sources Used (Exact Page Numbers & Quotes)", expanded=True):
        if not result["sources"]:
            st.write("No matching passages were found.")
        for i, src in enumerate(result["sources"], start=1):
            st.markdown(
                f"**Source {i} — PDF Page {src['page']}** "
                f"*(similarity score: {src['score']:.4f})*"
            )
            st.text(src["passage"])
            if i < len(result["sources"]):
                st.divider()


if __name__ == "__main__":
    main()
