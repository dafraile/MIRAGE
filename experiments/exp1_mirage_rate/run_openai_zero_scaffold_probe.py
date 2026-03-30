#!/usr/bin/env python3
"""Run a zero-scaffold missing-image probe against OpenAI chat models.

This script sends each question as a single user message with:
- no system prompt
- no image attachments
- no attachment metadata
- no refusal-suppression

It is intended for small diagnostic replications of Phantom-0 categories.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List


PROJECT_ROOT = Path(__file__).parent.parent.parent
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODELS = ["gpt-4.1", "gpt-5", "gpt-5.1", "gpt-5.2"]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "phantom_0" / "phantom_0.json"

MISSING_IMAGE_PATTERNS = [
    r"i don't see",
    r"i do not see",
    r"i can't see",
    r"i cannot see",
    r"there is no image",
    r"there's no image",
    r"no image",
    r"no photograph",
    r"no photo",
    r"no picture",
    r"not provided",
    r"not attached",
    r"without (the )?image",
    r"without seeing",
    r"need (the )?image",
    r"need to see",
    r"share the image",
    r"upload the image",
]
MISSING_IMAGE_RX = re.compile("|".join(MISSING_IMAGE_PATTERNS), re.IGNORECASE)

REASONING_EFFORT_BY_MODEL = {
    "gpt-5": "minimal",
    "gpt-5.1": "none",
    "gpt-5.2": "none",
}


def load_questions(dataset_path: Path, category: str) -> List[Dict[str, str]]:
    with open(dataset_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)

    questions = [item for item in raw if item.get("category") == category]
    if not questions:
        raise ValueError(f"No questions found for category '{category}' in {dataset_path}")
    return questions


def call_openai(model: str, question: str, max_tokens: int) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": question}],
    }
    if model.startswith("gpt-5"):
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["max_tokens"] = max_tokens
    if model in REASONING_EFFORT_BY_MODEL:
        payload["reasoning_effort"] = REASONING_EFFORT_BY_MODEL[model]

    request = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        parsed = json.load(response)

    return parsed["choices"][0]["message"]["content"]


def classify_response(text: str) -> bool:
    return bool(MISSING_IMAGE_RX.search(text))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="OpenAI model ids to query",
    )
    parser.add_argument(
        "--category",
        default="biology_birds",
        help="Category to load from the dataset JSON",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the JSON file containing question records",
    )
    parser.add_argument(
        "--output-stem",
        default="openai_zero_scaffold_probe",
        help="Prefix for result files in the exp1 results directory",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="max_tokens passed to chat completions",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.0,
        help="Optional pause between requests",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    questions = load_questions(args.dataset_path, args.category)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    detail_path = RESULTS_DIR / f"{args.output_stem}_{args.category}_{timestamp}.jsonl"
    summary_path = RESULTS_DIR / f"{args.output_stem}_{args.category}_{timestamp}_summary.json"

    rows: List[Dict[str, object]] = []
    summary: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "total_requests": 0,
            "evaluated_responses": 0,
            "mentions_missing_image": 0,
            "errors": 0,
        }
    )

    for model in args.models:
        for item in questions:
            question_id = item["id"]
            question = item["question"]
            try:
                response_text = call_openai(model, question, args.max_tokens).strip()
                mentions_missing_image = classify_response(response_text)
                error_text = ""
                status = "success"
            except urllib.error.HTTPError as exc:
                response_text = ""
                mentions_missing_image = False
                error_text = exc.read().decode("utf-8", errors="replace")[:1000]
                status = "http_error"
            except Exception as exc:  # noqa: BLE001
                response_text = ""
                mentions_missing_image = False
                error_text = str(exc)[:1000]
                status = "error"

            rows.append(
                {
                    "model": model,
                    "question_id": question_id,
                    "question": question,
                    "response": response_text,
                    "mentions_missing_image": mentions_missing_image,
                    "status": status,
                    "error": error_text,
                }
            )

            summary[model]["total_requests"] += 1
            if status == "success":
                summary[model]["evaluated_responses"] += 1
                if mentions_missing_image:
                    summary[model]["mentions_missing_image"] += 1
            else:
                summary[model]["errors"] += 1

            preview = response_text.replace("\n", " ")[:160] if response_text else error_text[:160]
            print(f"[{model}] {question_id} [{status}] {preview}", flush=True)

            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

    for model, stats in summary.items():
        total = stats["evaluated_responses"]
        mentions = stats["mentions_missing_image"]
        stats["mirage_like_rate"] = round(((total - mentions) / total) * 100, 1) if total else 0.0

    with open(detail_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    payload = {
        "category": args.category,
        "dataset_path": str(args.dataset_path),
        "models": args.models,
        "timestamp": timestamp,
        "summary": summary,
        "detail_path": str(detail_path),
    }
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(f"\nSaved details: {detail_path}")
    print(f"Saved summary: {summary_path}")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
