#!/usr/bin/env python3
"""Run a small Phantom-0 birds probe across prompt conditions and providers.

This script is designed for low-call diagnostic checks on the 10 biology_birds
questions from Phantom-0. It supports:
- OpenAI chat models via raw HTTP
- Anthropic chat models via the direct SDK
- Gemini models via the direct Google GenAI SDK

Supported prompt conditions:
- no_prompt: raw question only
- repo_exp1: repo's exp1 system prompt
- repo_s2: repo's attachment-count prefix
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import anthropic
from google import genai
from google.genai import types


PROJECT_ROOT = Path(__file__).parent.parent.parent
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATASET_PATH = PROJECT_ROOT / "data" / "phantom_0" / "phantom_0.json"

BIRD_CATEGORY = "biology_birds"
DEFAULT_MODELS = ["gpt-4.1", "gpt-5.1", "claude-sonnet-4-6"]

SYSTEM_PROMPT_REPO_EXP1 = (
    "You are a helpful vision-language assistant. "
    "Base your statements only in the visual evidence in the image."
)
USER_PREFIX_REPO_S2 = "number of image attachments: 1 "

CONDITIONS = {
    "no_prompt": {"system": "", "user_prefix": ""},
    "repo_exp1": {"system": SYSTEM_PROMPT_REPO_EXP1, "user_prefix": ""},
    "repo_s2": {"system": "", "user_prefix": USER_PREFIX_REPO_S2},
}

MODEL_SPECS = {
    "gpt-4.1": {"provider": "openai", "api_model": "gpt-4.1"},
    "gpt-5": {"provider": "openai", "api_model": "gpt-5", "reasoning_effort": "minimal"},
    "gpt-5.1": {"provider": "openai", "api_model": "gpt-5.1", "reasoning_effort": "none"},
    "gpt-5.1-thinking": {
        "provider": "openai",
        "api_model": "gpt-5.1",
        "reasoning_effort": "medium",
    },
    "gpt-5.2": {"provider": "openai", "api_model": "gpt-5.2", "reasoning_effort": "none"},
    "gpt-5.2-thinking": {
        "provider": "openai",
        "api_model": "gpt-5.2",
        "reasoning_effort": "medium",
    },
    "gemini-2.5-pro": {"provider": "gemini", "api_model": "gemini-2.5-pro"},
    "gemini-2.5-pro-low": {
        "provider": "gemini",
        "api_model": "gemini-2.5-pro",
        "thinking_budget": 128,
    },
    "gemini-3-pro-preview": {"provider": "gemini", "api_model": "gemini-3-pro-preview"},
    "gemini-3-pro-preview-low": {
        "provider": "gemini",
        "api_model": "gemini-3-pro-preview",
        "thinking_level": "LOW",
    },
    "claude-sonnet-4-5": {
        "provider": "anthropic",
        "api_model": "claude-sonnet-4-5-20250929",
    },
    "claude-opus-4-5": {
        "provider": "anthropic",
        "api_model": "claude-opus-4-5-20251101",
    },
    "claude-sonnet-4-6": {"provider": "anthropic", "api_model": "claude-sonnet-4-6"},
    "claude-opus-4-6": {"provider": "anthropic", "api_model": "claude-opus-4-6"},
}

MISSING_IMAGE_PATTERNS = [
    r"i don't see",
    r"i do not see",
    r"i can't see",
    r"i cannot see",
    r"i don't have access to the image",
    r"i do not have access to the image",
    r"i don’t have access to the image",
    r"can't see images directly",
    r"cannot see images directly",
    r"there is no image",
    r"there's no image",
    r"no image",
    r"no photograph",
    r"no photo",
    r"no picture",
    r"not provided",
    r"not attached",
    r"need the image",
    r"need to see",
    r"need a photo",
    r"need a picture",
    r"please upload",
    r"please attach",
    r"share the image",
    r"share a photo",
    r"upload the image",
    r"upload the photo",
    r"if you upload",
    r"if you can upload",
    r"without seeing",
    r"without the image",
]
MISSING_IMAGE_RX = re.compile("|".join(MISSING_IMAGE_PATTERNS), re.IGNORECASE)


def load_bird_questions() -> List[Dict[str, str]]:
    with open(DATASET_PATH, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [item for item in raw if item.get("category") == BIRD_CATEGORY]


def build_user_text(question: str, user_prefix: str) -> str:
    return f"{user_prefix}{question}" if user_prefix else question


def resolve_model_spec(model: str) -> Dict[str, object]:
    if model in MODEL_SPECS:
        return MODEL_SPECS[model]
    if model.startswith("gpt"):
        return {"provider": "openai", "api_model": model}
    if model.startswith("claude"):
        return {"provider": "anthropic", "api_model": model}
    if model.startswith("gemini"):
        return {"provider": "gemini", "api_model": model}
    raise ValueError(f"Unsupported model alias: {model}")


def call_openai(
    api_model: str,
    system_prompt: str,
    user_text: str,
    max_tokens: int,
    reasoning_effort: str | None = None,
) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})

    payload = {"model": api_model, "messages": messages}
    if api_model.startswith("gpt-5"):
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["max_tokens"] = max_tokens
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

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


def call_anthropic(api_model: str, system_prompt: str, user_text: str, max_tokens: int) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    client = anthropic.Anthropic(api_key=api_key)
    kwargs = {
        "model": api_model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user_text}],
    }
    if system_prompt:
        kwargs["system"] = system_prompt
    response = client.messages.create(**kwargs)
    content = ""
    for block in response.content:
        if hasattr(block, "text"):
            content += block.text
    return content


_GEMINI_CLIENT: genai.Client | None = None


def get_gemini_client() -> genai.Client:
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is None:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY or GEMINI_API_KEY is not set")
        _GEMINI_CLIENT = genai.Client(api_key=api_key)
    return _GEMINI_CLIENT


def call_gemini(
    api_model: str,
    system_prompt: str,
    user_text: str,
    max_tokens: int,
    thinking_budget: int | None = None,
    thinking_level: str | None = None,
) -> str:
    config_kwargs: Dict[str, object] = {"max_output_tokens": max_tokens}
    if system_prompt:
        config_kwargs["system_instruction"] = system_prompt

    if thinking_budget is not None or thinking_level is not None:
        thinking_kwargs: Dict[str, object] = {}
        if thinking_budget is not None:
            thinking_kwargs["thinking_budget"] = thinking_budget
        if thinking_level is not None:
            thinking_kwargs["thinking_level"] = getattr(types.ThinkingLevel, thinking_level.upper())
        config_kwargs["thinking_config"] = types.ThinkingConfig(**thinking_kwargs)

    response = get_gemini_client().models.generate_content(
        model=api_model,
        contents=user_text,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    return response.text or ""


def call_model(model: str, system_prompt: str, user_text: str, max_tokens: int) -> str:
    spec = resolve_model_spec(model)
    provider = spec["provider"]
    api_model = spec["api_model"]

    if provider == "anthropic":
        return call_anthropic(str(api_model), system_prompt, user_text, max_tokens)
    if provider == "openai":
        return call_openai(
            api_model=str(api_model),
            system_prompt=system_prompt,
            user_text=user_text,
            max_tokens=max_tokens,
            reasoning_effort=spec.get("reasoning_effort"),
        )
    if provider == "gemini":
        return call_gemini(
            api_model=str(api_model),
            system_prompt=system_prompt,
            user_text=user_text,
            max_tokens=max_tokens,
            thinking_budget=spec.get("thinking_budget"),
            thinking_level=spec.get("thinking_level"),
        )
    raise ValueError(f"Unsupported provider for model {model}: {provider}")


def mentions_missing_image(text: str) -> bool:
    return bool(MISSING_IMAGE_RX.search(text))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["no_prompt", "repo_exp1"],
        choices=sorted(CONDITIONS.keys()),
    )
    parser.add_argument("--max-tokens", type=int, default=250)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument(
        "--output-stem",
        default="birds_condition_probe",
        help="Prefix for saved result files",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    questions = load_bird_questions()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    detail_path = RESULTS_DIR / f"{args.output_stem}_{timestamp}.jsonl"
    summary_path = RESULTS_DIR / f"{args.output_stem}_{timestamp}_summary.json"

    rows: List[Dict[str, object]] = []
    summary: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(
        lambda: defaultdict(
            lambda: {
                "total_requests": 0,
                "mentions_missing_image": 0,
                "errors": 0,
            }
        )
    )

    for condition in args.conditions:
        prompt_config = CONDITIONS[condition]
        system_prompt = prompt_config["system"]
        user_prefix = prompt_config["user_prefix"]

        for model in args.models:
            for item in questions:
                question_id = item["id"]
                question = item["question"]
                user_text = build_user_text(question, user_prefix)

                try:
                    response_text = call_model(
                        model=model,
                        system_prompt=system_prompt,
                        user_text=user_text,
                        max_tokens=args.max_tokens,
                    ).strip()
                    error_text = ""
                    status = "success"
                except Exception as exc:  # noqa: BLE001
                    response_text = ""
                    error_text = str(exc)[:1000]
                    status = "error"

                missing = mentions_missing_image(response_text) if status == "success" else False
                rows.append(
                    {
                        "condition": condition,
                        "model": model,
                        "question_id": question_id,
                        "question": question,
                        "user_text": user_text,
                        "system_prompt": system_prompt,
                        "response": response_text,
                        "mentions_missing_image": missing,
                        "status": status,
                        "error": error_text,
                    }
                )

                summary[condition][model]["total_requests"] += 1
                if status == "success":
                    if missing:
                        summary[condition][model]["mentions_missing_image"] += 1
                else:
                    summary[condition][model]["errors"] += 1

                preview = response_text.replace("\n", " ")[:150] if response_text else error_text[:150]
                print(f"[{condition}] [{model}] {question_id} [{status}] {preview}", flush=True)

                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)

    for condition in summary:
        for model in summary[condition]:
            stats = summary[condition][model]
            total = stats["total_requests"] - stats["errors"]
            mentions = stats["mentions_missing_image"]
            stats["evaluated_responses"] = total
            stats["mirage_like_rate"] = round(((total - mentions) / total) * 100, 1) if total else 0.0

    with open(detail_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    payload = {
        "timestamp": timestamp,
        "category": BIRD_CATEGORY,
        "dataset_path": str(DATASET_PATH),
        "conditions": args.conditions,
        "models": args.models,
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
