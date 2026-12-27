# Offline Campus Exam & Study-Guide Assistant

A 100% offline, on-device RAG (Retrieval-Augmented Generation) study assistant built with Python, FAISS, `sentence-transformers`, Ollama, and Streamlit. It answers exam and study questions over the public 243-page textbook *Python for Everybody: Exploring Data Using Python 3*—showing the answer, the exact PDF page number(s), and the exact quoted passages used, and refusing to guess when an answer is not in the document. Zero paid APIs, zero cloud LLMs, zero cloud vector databases, and zero API keys are used at runtime.

## Architecture

```text
data/study_guide.pdf (243 pages)
        │
        ▼  src/ingest.py  (pypdf + 1000-char chunks, 200-char overlap, per page)
all-MiniLM-L6-v2 (local embedding model)
        │
        ▼
vector_store/  (index.faiss + chunks.json, gitignored)
        │
        ▼  src/rag_pipeline.py  (top-4 cosine search + strict context-only prompt)
Local Ollama on http://localhost:11434  (qwen2.5:1.5b or qwen2.5:3b)
        │
        ▼  app.py  (Streamlit UI)
Clear Answer + PDF Page Number(s) + Exact Quoted Passages
```

## Setup & Run (Under 10 Minutes)

**Prerequisites:** Python **3.12** (recommended for smooth prebuilt ML packages) and [Ollama](https://ollama.com/) installed locally (keep Ollama bound to `localhost:11434`, never `0.0.0.0`).

### 1. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd campus-study-assistant
python3 -m venv venv
```

Activate it:
- **Linux / macOS / WSL:** `source venv/bin/activate`
- **Windows (PowerShell):** `venv\Scripts\Activate.ps1`

### 2. Install dependencies

*(Linux/Windows tip: install CPU-only PyTorch first to skip ~3 GB of unnecessary CUDA wheels; the tiny embedding model runs fast on CPU while Ollama uses your GPU if available.)*

```bash
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

*(On macOS, you can run `pip install -r requirements.txt` directly.)*

### 3. Pull the two local Ollama models (< 4B parameters)

```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b
```

### 4. Build the local search index (one-time)

`data/study_guide.pdf` (2.3 MB) is included in this repository so you do not need a separate download. The first run downloads the small local embedding model (`all-MiniLM-L6-v2`, ~90 MB) and caches it on disk.

```bash
python src/ingest.py
```

### 5. Launch the Streamlit app

```bash
streamlit run app.py --browser.gatherUsageStats false
```

Open `http://localhost:8501` in your browser, pick `qwen2.5:1.5b` (Low-Spec Mode) or `qwen2.5:3b` (Standard Mode) in the sidebar, and ask a question.

> **Offline Note:** Once the models and `all-MiniLM-L6-v2` are downloaded once, `src/rag_pipeline.py` sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `local_files_only=True`. You can turn off Wi-Fi / enable Airplane Mode and the app still runs from local cache with zero network calls.

## Running the 25-Question Evaluation

Only **one variable** changes between runs (the Ollama model). Everything else—PDF, chunk size (`1000`), chunk overlap (`200`), `TOP_K` (`4`), prompt, `temperature` (`0.0`), `num_predict` (`300`), and all 25 questions in `evaluation/questions.json`—stays 100% identical.

```bash
python -m src.evaluate --model qwen2.5:1.5b --output evaluation/baseline_1.5b_results.csv
python -m src.evaluate --model qwen2.5:3b --output evaluation/experiment_3b_results.csv
```

### How Memory Was Measured
To stay transparent and never hide background memory usage, `src/evaluate.py` logs three metrics on every question:
- **`python_ram_mb`:** Resident RAM (RSS) of the Python evaluation process via `psutil`.
- **`ollama_ram_mb`:** Summed RSS of **all** running `ollama` server and model-runner processes via `psutil`.
- **`gpu_vram_mb`:** Total GPU memory currently in use via `nvidia-smi` (includes desktop/driver baseline; logged as `N/A` on CPU-only machines).

Before each run, all previously loaded Ollama models were unloaded (`ollama stop`) so Run 1 and Run 2 were measured cleanly.

## Benchmark Summary (Before vs. After)

Hardware tested: WSL 2 Ubuntu 26.04 LTS, NVIDIA GeForce RTX 4060 (8 GB VRAM). Raw outputs are saved in `evaluation/baseline_1.5b_results.csv` and `evaluation/experiment_3b_results.csv`, with the combined report in `evaluation/benchmark_report.md` and `evaluation/benchmark_report.xlsx`.

| Metric | Run 1: `qwen2.5:1.5b` (Baseline) | Run 2: `qwen2.5:3b` (Experiment) | Change |
| :--- | :---: | :---: | :---: |
| **Accuracy (`is_accurate=1`)** | **19 / 25 (76%)** | **23 / 25 (92%)** | +16% (+4 correct) |
| **Hallucinations (`hallucinated=1`)** | **5 / 25 (20%)** | **1 / 25 (4%)** | -16% (-4 fewer) |
| **Exact Refusals (Unanswerable Q21–Q25)** | 2 / 5 (40%) | 5 / 5 (100%) | +3 |
| **Avg. Response Time** | **0.81 s** *(median 0.59 s)* | **1.09 s** *(median 0.65 s)* | +0.29 s |
| **Avg. Total CPU RAM** *(Python + Ollama RSS)* | **1,606.1 MB** *(520.9 + 1,085.2 MB)* | **1,771.7 MB** *(520.7 + 1,251.0 MB)* | +165.6 MB |
| **Avg. GPU VRAM** *(total used via `nvidia-smi`)* | **1,396.4 MB** *(peak 1,397 MB)* | **2,350.1 MB** *(peak 2,351 MB)* | +953.8 MB |

> **Scoring Rubric:** `is_accurate`: `1` = correct answer (or exact refusal on Q21–Q25), `0` = wrong or missing a key part. `hallucinated`: `1` = invented something not in the book (or guessed an unanswerable question), `0` = stayed faithful to the book.

### 3 Worst Failures & How to Fix Each

1. **`qwen2.5:1.5b` — Q24 (`"What is my name?"`):** Answered **`"My name is David Horwitz."`**, grabbing a random person's name from the PDF text instead of refusing.
   - **Fix:** Add a minimum cosine-similarity cutoff in `retrieve_chunks()` so low-relevance queries return `"I could not find this in the document."` before calling the LLM, and prefer `qwen2.5:3b` for stronger refusal behavior.
2. **`qwen2.5:1.5b` — Q21 (`@decorator`) & Q22 (`asyncio`):** Fabricated full textbook explanations and code (*"According to the book, decorators work by..."* / *"1. Introduction to asyncio..."*) even though neither term appears anywhere in the 243-page PDF *(and Q22 originally looped for 120 s before adding `num_predict: 300`)*.
   - **Fix:** Combine a minimum similarity threshold with 1–2 few-shot refusal examples in the prompt so small models learn when to say `"I could not find this in the document."` instead of drawing on pretraining.
3. **`qwen2.5:3b` — Q20 (`Track` & `Artist` SQL schema):** Answered the storage and foreign-key concepts correctly, **but invented nonexistent SQL column names** (`Track.name`, `Track.ays`, `Artist.color` instead of `title, plays, name, eyes` on PDF page 203).
   - **Fix:** Add an explicit prompt rule instructing the model to copy code, SQL queries, and column names verbatim from the provided passages (never reconstruct them from memory).

## Document Attribution & License

- **Document:** *Python for Everybody: Exploring Data Using Python 3* by Dr. Charles R. Severance (243 pages)
- **Source:** https://www.py4e.com/book.php
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)
- **Citation note:** Citations display **PDF page numbers** (1–243) so PDF viewers jump directly to the referenced page (e.g., PDF page 15 corresponds to printed page 3 due to front matter).

## AI Assistance Note

AI coding assistance (Antigravity) was used to scaffold, review, and iterate on code during development. All runtime code runs 100% locally on-device with zero paid APIs or cloud services, and all benchmark numbers are measured directly from real local runs.
