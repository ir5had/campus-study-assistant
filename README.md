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

Hardware tested: WSL 2 Ubuntu 26.04 LTS, NVIDIA GeForce RTX 4060 (8 GB VRAM). Raw outputs are saved in `evaluation/baseline_1.5b_results.csv` and `evaluation/experiment_3b_results.csv` with blank `is_accurate` and `hallucinated` columns for honest manual scoring.

| Metric | Run 1: `qwen2.5:1.5b` (Baseline) | Run 2: `qwen2.5:3b` (Experiment) |
| :--- | :---: | :---: |
| Average latency | 0.81s | 1.09s |
| Median latency | 0.59s | 0.65s |
| Peak Python RAM | 524.0 MB | 523.8 MB |
| Peak Ollama RAM | 1444.4 MB | 1699.3 MB |
| Peak GPU VRAM *(total used)* | 1397 MB | 2351 MB |
| Exact refusals (unanswerable) | 2 / 5 | 5 / 5 |
| Manual accuracy (`is_accurate`) | *TBD after manual scoring* | *TBD after manual scoring* |
| Hallucination rate (`hallucinated`) | *TBD after manual scoring* | *TBD after manual scoring* |

### 3 Worst Failures *(fill in / finalize after manual scoring)*
1. *TBD — e.g., review Q21 (`@decorator`), Q22 (`asyncio`), Q24 (`"What is my name?"`) in `evaluation/baseline_1.5b_results.csv`.*
2. *TBD*
3. *TBD*

## Document Attribution & License

- **Document:** *Python for Everybody: Exploring Data Using Python 3* by Dr. Charles R. Severance (243 pages)
- **Source:** https://www.py4e.com/book.php
- **License:** Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)
- **Citation note:** Citations display **PDF page numbers** (1–243) so PDF viewers jump directly to the referenced page (e.g., PDF page 15 corresponds to printed page 3 due to front matter).

## AI Assistance Note

AI coding assistance (Antigravity) was used to scaffold, review, and iterate on code during development. All runtime code runs 100% locally on-device with zero paid APIs or cloud services, and all benchmark numbers are measured directly from real local runs.
