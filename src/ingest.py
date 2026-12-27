"""Read data/study_guide.pdf, split into overlapping chunks with page numbers,
embed locally with sentence-transformers, and save a FAISS index to vector_store/.
"""

import json
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Cross-platform relative paths based on the project root folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = PROJECT_ROOT / "data" / "study_guide.pdf"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"
INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"
CHUNKS_PATH = VECTOR_STORE_DIR / "chunks.json"

# Local embedding model (tiny, free, cached on disk after first download).
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Chunking settings (in characters):
# - 1000 chars (~150-200 words) is large enough for a complete explanation.
# - 200 chars overlap prevents cutting an answer in half at a chunk boundary.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def clean_text(text: str) -> str:
    """Trim extra spaces and empty lines while keeping line breaks readable."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def split_into_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single page's text into overlapping chunks without breaking words."""
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # If we're not at the end of the page, break on the last space or newline
        # in the second half of the window so we avoid slicing words in half.
        if end < text_length:
            split_pos = max(
                text.rfind(" ", start + chunk_size // 2, end),
                text.rfind("\n", start + chunk_size // 2, end),
            )
            if split_pos != -1:
                end = split_pos

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Move forward, keeping chunk_overlap characters from the previous chunk.
        start = max(start + 1, end - chunk_overlap)

    return chunks


def extract_chunks_from_pdf(pdf_path: Path) -> tuple[int, list[dict]]:
    """Read the PDF page by page and attach the exact 1-based PDF page number."""
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if not cleaned:
            continue

        page_chunks = split_into_chunks(cleaned, CHUNK_SIZE, CHUNK_OVERLAP)
        for chunk_text in page_chunks:
            chunks.append(
                {
                    "page": page_number,
                    "text": chunk_text,
                }
            )

    return total_pages, chunks


def build_and_save_index(chunks: list[dict]) -> None:
    """Embed all chunks locally and save the FAISS index + chunk metadata."""
    print(f"Loading local embedding model: {EMBEDDING_MODEL} ...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [chunk["text"] for chunk in chunks]
    print(f"Embedding {len(texts)} chunks on CPU (this may take a moment)...")
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Because vectors are normalized to length 1, Inner Product equals Cosine Similarity.
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    with CHUNKS_PATH.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    print(f"Saved FAISS index to: {INDEX_PATH}")
    print(f"Saved chunk metadata to: {CHUNKS_PATH}")


def print_sample_chunks(chunks: list[dict]) -> None:
    """Print 3 sample chunks from different parts of the book to check quality."""
    sample_indices = [0, len(chunks) // 10, len(chunks) // 2]
    print("\n--- Sample Chunks ---")
    for idx in sample_indices:
        if 0 <= idx < len(chunks):
            chunk = chunks[idx]
            preview = chunk["text"][:300].replace("\n", " / ")
            print(f"\n[Chunk #{idx} | PDF Page {chunk['page']}]")
            print(f"{preview}...")


def main() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF not found at {PDF_PATH}. Place your PDF at data/study_guide.pdf first."
        )

    print(f"Reading PDF: {PDF_PATH}")
    total_pages, chunks = extract_chunks_from_pdf(PDF_PATH)
    print(f"Read {total_pages} pages -> created {len(chunks)} chunks.")

    build_and_save_index(chunks)
    print_sample_chunks(chunks)


if __name__ == "__main__":
    main()
