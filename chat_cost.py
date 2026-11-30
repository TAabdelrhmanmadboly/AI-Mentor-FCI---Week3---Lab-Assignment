#!/usr/bin/env python3
"""Call OpenAI chat completions and report tokens + estimated USD cost."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

# USD per 1M tokens. Rates change; treat cost as an estimate.
PRICES_PER_1M = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
}

DEFAULT_SYSTEM = "You are a concise assistant."
DEFAULT_USER = "In one sentence, what is orbital debris?"
DEFAULT_MODEL = "gpt-4o-mini"
API_URL = "https://api.openai.com/v1/chat/completions"


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    rates = PRICES_PER_1M.get(model)
    if rates is None:
        return None
    return (prompt_tokens / 1e6) * rates["input"] + (completion_tokens / 1e6) * rates["output"]


def chat_completion(api_key: str, model: str, system: str, user: str) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"API error {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Request failed: {exc.reason}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI chat call with token/cost report")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="System prompt")
    parser.add_argument("--user", default=DEFAULT_USER, help="User prompt")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY environment variable.")

    data = chat_completion(api_key, args.model, args.system, args.user)

    try:
        answer = data["choices"][0]["message"]["content"]
        usage = data["usage"]
        prompt_tokens = usage["prompt_tokens"]
        completion_tokens = usage["completion_tokens"]
        total_tokens = usage["total_tokens"]
    except (KeyError, IndexError, TypeError) as exc:
        raise SystemExit(f"Unexpected API response: {json.dumps(data, indent=2)}") from exc

    print("Answer:")
    print(answer)
    print()
    print("Tokens:")
    print(f"  prompt:     {prompt_tokens}")
    print(f"  completion: {completion_tokens}")
    print(f"  total:      {total_tokens}")

    cost = estimate_cost(args.model, prompt_tokens, completion_tokens)
    print()
    if cost is None:
        print(f"Estimated cost: unknown (no price entry for model {args.model!r})")
        print("Add rates to PRICES_PER_1M in this script to enable estimates.")
    else:
        print(f"Estimated cost: ${cost:.6f} USD")


if __name__ == "__main__":
    main()
