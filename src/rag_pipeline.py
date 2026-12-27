"""Local RAG pipeline: retrieves matching PDF chunks from vector_store/ and calls
local Ollama (http://localhost:11434) with a strict context-only prompt.
"""

import json
import os
import time
from pathlib import Path

# Keep Hugging Face strictly offline so cached models load instantly with zero network calls.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

# Cross-platform relative paths based on the project root folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"
INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
CHUNKS_PATH = VECTOR_STORE_DIR / "chunks.json"

# Local embedding model & local Ollama endpoint (never exposed on 0.0.0.0).
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:1.5b"

# Retrieval settings (kept identical across Run 1 and Run 2 evaluation).
TOP_K = 4
REFUSAL_MESSAGE = "I could not find this in the document."


def load_resources() -> tuple[faiss.Index, list[dict], SentenceTransformer]:
    """Load the local FAISS index, chunk metadata, and cached embedding model."""
    if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            "Local index not found in vector_store/. "
            "Run 'python src/ingest.py' first to index data/study_guide.pdf."
        )

    index = faiss.read_index(str(INDEX_PATH))
    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    embed_model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    return index, chunks, embed_model


def retrieve_chunks(
    question: str,
    index: faiss.Index,
    chunks: list[dict],
    embed_model: SentenceTransformer,
    top_k: int = TOP_K,
) -> list[dict]:
    """Return the top_k most similar chunks as {page, passage, score} dicts."""
    query_vector = embed_model.encode([question], normalize_embeddings=True)
    query_vector = np.asarray(query_vector, dtype=np.float32)

    scores, indices = index.search(query_vector, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = chunks[idx]
        results.append(
            {
                "page": int(chunk["page"]),
                "passage": chunk["text"],
                "score": round(float(score), 4),
            }
        )
    return results


def build_prompt(question: str, sources: list[dict]) -> str:
    """Build a strict prompt that forces the model to use only retrieved passages."""
    context_blocks = []
    for i, src in enumerate(sources, start=1):
        context_blocks.append(f"[Source {i} | PDF Page {src['page']}]\n{src['passage']}")
    context_text = "\n\n".join(context_blocks)

    return (
        "You are a careful study assistant.\n"
        "Answer the student's question using ONLY the exact facts in the Sources below.\n"
        "Rules:\n"
        "1. Do NOT use outside knowledge, guesses, or assumptions.\n"
        "2. Mention the supporting PDF page number(s) in your answer.\n"
        f'3. If the answer is NOT clearly contained in the Sources below, reply EXACTLY:\n'
        f'"{REFUSAL_MESSAGE}"\n\n'
        f"Sources:\n{context_text}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def call_ollama(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 120) -> str:
    """Send the prompt to local Ollama and return the generated answer text."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": 0.0,
            # Cap response length so a small model cannot loop forever on tricky prompts.
            "num_predict": 300,
        },
    }

    try:
        response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(
            "Could not reach local Ollama at http://localhost:11434. "
            "Make sure Ollama is running (e.g., 'sudo systemctl start ollama' or 'ollama serve')."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise TimeoutError(
            f"Local Ollama took longer than {timeout}s to reply using model '{model}'."
        ) from exc

    if response.status_code == 404:
        raise RuntimeError(
            f"Model '{model}' is not installed in Ollama. Run 'ollama pull {model}' first."
        )
    response.raise_for_status()

    data = response.json()
    return data["message"]["content"].strip()


def ask_question(
    question: str,
    model: str = DEFAULT_MODEL,
    top_k: int = TOP_K,
    resources: tuple[faiss.Index, list[dict], SentenceTransformer] | None = None,
) -> dict:
    """Run the full local RAG flow and return answer, sources, model, and latency."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Please enter a non-empty question.")

    if resources is None:
        resources = load_resources()
    index, chunks, embed_model = resources

    start_time = time.perf_counter()
    sources = retrieve_chunks(cleaned_question, index, chunks, embed_model, top_k=top_k)
    prompt = build_prompt(cleaned_question, sources)
    answer = call_ollama(prompt, model=model)
    latency_seconds = round(time.perf_counter() - start_time, 2)

    return {
        "answer": answer,
        "sources": sources,
        "model": model,
        "latency_seconds": latency_seconds,
    }


def main() -> None:
    """Quick terminal smoke test with 1 answerable and 1 unanswerable question."""
    resources = load_resources()
    test_questions = [
        ("Answerable", "What is the difference between main memory and secondary memory?"),
        ("Unanswerable", "Who won the 2026 FIFA World Cup and what is the capital of Mars?"),
    ]

    for label, question in test_questions:
        print(f"\n=== {label} Test ({DEFAULT_MODEL}) ===")
        print(f"Q: {question}")
        result = ask_question(question, model=DEFAULT_MODEL, resources=resources)
        print(f"A: {result['answer']}")
        print(f"Latency: {result['latency_seconds']}s")
        print("Pages cited:", [src["page"] for src in result["sources"]])


if __name__ == "__main__":
    main()
