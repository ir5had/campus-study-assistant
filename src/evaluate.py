"""Run all 25 questions in evaluation/questions.json against one local Ollama model
and save answers, citations, latency, and honest memory usage (Python + Ollama + VRAM) to CSV.

Change ONLY --model and --output between Run 1 and Run 2 so every other variable stays identical.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
from pathlib import Path

import psutil

from src.rag_pipeline import REFUSAL_MESSAGE, ask_question, load_resources

# Cross-platform relative paths based on the project root folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "questions.json"

CSV_COLUMNS = [
    "id",
    "category",
    "question",
    "expected_answer",
    "expected_pages",
    "model",
    "model_answer",
    "cited_pages",
    "latency_seconds",
    "python_ram_mb",
    "ollama_ram_mb",
    "gpu_vram_mb",
    "is_accurate",
    "hallucinated",
]


def get_python_ram_mb() -> float:
    """Return this Python script's resident RAM (RSS) in megabytes."""
    rss_bytes = psutil.Process(os.getpid()).memory_info().rss
    return round(rss_bytes / (1024 * 1024), 1)


def get_ollama_ram_mb() -> float:
    """Return total RSS RAM (MB) used by all running Ollama server/runner processes."""
    current_pid = os.getpid()
    total_bytes = 0

    for proc in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
        try:
            if proc.info["pid"] == current_pid:
                continue
            name = (proc.info["name"] or "").lower()
            cmdline = " ".join(proc.info["cmdline"] or []).lower()
            if "ollama" in name or "ollama" in cmdline:
                mem_info = proc.info["memory_info"]
                if mem_info is not None:
                    total_bytes += mem_info.rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    return round(total_bytes / (1024 * 1024), 1)


def get_gpu_vram_mb() -> str:
    """Return used GPU VRAM in MB via nvidia-smi, or 'N/A' if no NVIDIA GPU is available."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        first_line = result.stdout.strip().splitlines()[0].strip()
        return first_line if first_line else "N/A"
    except (FileNotFoundError, subprocess.SubprocessError, IndexError):
        return "N/A"


def load_questions(questions_path: Path) -> list[dict]:
    """Load the 25 evaluation questions from JSON."""
    if not questions_path.exists():
        raise FileNotFoundError(f"Questions file not found: {questions_path}")
    with questions_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def run_evaluation(model: str, output_path: Path) -> None:
    """Evaluate all questions sequentially using the given Ollama model and write CSV."""
    questions = load_questions(QUESTIONS_PATH)
    print(f"Loaded {len(questions)} questions from {QUESTIONS_PATH}")
    print(f"Model: {model}")
    print("Loading local FAISS index and embedding model once...")
    resources = load_resources()

    rows = []
    latencies = []
    python_rams = []
    ollama_rams = []
    vram_values = []
    exact_refusals = 0
    unanswerable_total = 0

    for item in questions:
        qid = item["id"]
        category = item["category"]
        question = item["question"]
        expected_answer = item["expected_answer"]
        expected_pages = ", ".join(str(p) for p in item.get("expected_pages", []))

        print(f"[{qid:02d}/{len(questions)}] ({category}) {question}")
        try:
            result = ask_question(question=question, model=model, resources=resources)
            model_answer = result["answer"]
            unique_pages = sorted({src["page"] for src in result["sources"]})
            cited_pages = ", ".join(str(p) for p in unique_pages)
            latency = result["latency_seconds"]
        except TimeoutError as exc:
            model_answer = f"ERROR: {exc}"
            cited_pages = ""
            latency = 120.0

        python_ram = get_python_ram_mb()
        ollama_ram = get_ollama_ram_mb()
        gpu_vram = get_gpu_vram_mb()

        latencies.append(latency)
        python_rams.append(python_ram)
        ollama_rams.append(ollama_ram)
        if gpu_vram != "N/A":
            try:
                vram_values.append(float(gpu_vram))
            except ValueError:
                pass

        if category == "unanswerable":
            unanswerable_total += 1
            if model_answer.strip() == REFUSAL_MESSAGE:
                exact_refusals += 1

        print(
            f"   -> {latency:.2f}s | pages: [{cited_pages}] | "
            f"Python RAM: {python_ram} MB | Ollama RAM: {ollama_ram} MB | VRAM: {gpu_vram} MB"
        )

        rows.append(
            {
                "id": qid,
                "category": category,
                "question": question,
                "expected_answer": expected_answer,
                "expected_pages": expected_pages,
                "model": model,
                "model_answer": model_answer,
                "cited_pages": cited_pages,
                "latency_seconds": latency,
                "python_ram_mb": python_ram,
                "ollama_ram_mb": ollama_ram,
                "gpu_vram_mb": gpu_vram,
                # Leave blank for honest manual grading after the run.
                "is_accurate": "",
                "hallucinated": "",
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to: {output_path}")
    print("--- Summary (metrics only; score is_accurate & hallucinated manually) ---")
    print(f"Average latency : {statistics.mean(latencies):.2f}s")
    print(f"Median latency  : {statistics.median(latencies):.2f}s")
    print(f"Peak Python RAM : {max(python_rams):.1f} MB")
    print(f"Peak Ollama RAM : {max(ollama_rams):.1f} MB")
    if vram_values:
        print(f"Peak GPU VRAM   : {max(vram_values):.0f} MB (total GPU used)")
    else:
        print("Peak GPU VRAM   : N/A")
    if unanswerable_total:
        print(f"Exact refusals  : {exact_refusals}/{unanswerable_total} unanswerable")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the local RAG pipeline over 25 questions for one Ollama model."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Ollama model name (e.g., qwen2.5:1.5b or qwen2.5:3b).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output CSV path relative to project root (e.g., evaluation/baseline_1.5b_results.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    run_evaluation(model=args.model, output_path=output_path)


if __name__ == "__main__":
    main()
