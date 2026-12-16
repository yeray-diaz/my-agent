#!/usr/bin/env python3
"""
AI PR reviewer for GitHub Actions.

Fetches the current pull request's diff and metadata with the `gh` CLI, asks a
cloud LLM to review it, and posts the result as a PR review comment. Stdlib
only — no third-party dependencies.

Configuration (environment variables):
  REVIEW_PROVIDER   "anthropic", "openai" or "openrouter" (default: anthropic)
  REVIEW_MODEL      model id                        (default depends on provider)
  ANTHROPIC_API_KEY   secret — required if provider=anthropic
  OPENAI_API_KEY      secret — required if provider=openai
  OPENROUTER_API_KEY  secret — required if provider=openrouter
  MAX_DIFF_CHARS    truncate the diff to this many chars (default 60000)
  PR_NUMBER         the pull request number          (set by the workflow)
  GITHUB_REPOSITORY owner/repo                      (provided by Actions)
  GH_TOKEN          token for `gh`                  (provided by Actions)
  DRY_RUN           "1" to print the prompt instead of calling the LLM

If the provider's API key is not set, the script prints a warning and exits 0
(so it doesn't fail PRs before you've configured secrets).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

ANTHROPIC_DEFAULT_MODEL = "claude-sonnet-4-5"
OPENAI_DEFAULT_MODEL = "gpt-4o"
# OpenRouter default: the Qwen4 35B-A3B model (same family as the local model).
OPENROUTER_DEFAULT_MODEL = "qwen/qwen4-35b-a3b"

OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

SYSTEM_INSTRUCTIONS = (
    "You are a meticulous senior software engineer performing a code review. "
    "Review the pull request diff. Focus on real issues: correctness bugs, "
    "security problems, broken edge cases, and significant maintainability "
    "concerns. Be specific and reference files or line numbers where you can. "
    "Do not nitpick style that a linter would catch. If the change looks good, "
    "say so briefly. Format your review in Markdown, starting with a one-line "
    "summary."
)


def run(cmd: list[str]) -> str:
    """Run a command, returning stdout; raise RuntimeError on failure."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{result.stderr.strip()}")
    return result.stdout


def get_pr_context(pr_number: str) -> tuple[str, dict]:
    diff = run(["gh", "pr", "diff", pr_number])
    meta = json.loads(run(["gh", "pr", "view", pr_number, "--json",
                           "title,body,baseRefName,headRefName,author,files"]))
    return diff, meta


def build_prompt(diff: str, meta: dict, max_chars: int) -> str:
    truncated = diff[:max_chars]
    note = "" if len(diff) <= max_chars else f"\n[diff truncated to {max_chars} chars]"
    files = ", ".join(f.get("path", "?") for f in meta.get("files", [])[:60])
    return f"""Pull request title: {meta.get('title', '')}
Author: {(meta.get('author') or {}).get('login', '')}
Base <- head: {meta.get('baseRefName', '')} <- {meta.get('headRefName', '')}
Files changed: {files}

Description:
{meta.get('body') or '(no description provided)'}

Diff:{note}
```diff
{truncated}
```

Please review this pull request."""


def call_anthropic(prompt: str, model: str, api_key: str) -> str:
    body = json.dumps({
        "model": model,
        "max_tokens": 2048,
        "system": SYSTEM_INSTRUCTIONS,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=body,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.load(resp)
    return "".join(b.get("text", "") for b in data.get("content", [])
                   if b.get("type") == "text")


def call_openai_compatible(prompt: str, model: str, api_key: str,
                           base_url: str) -> str:
    """Chat-completions call for OpenAI-compatible APIs (OpenAI, OpenRouter)."""
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": prompt},
        ],
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}",
                 "content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"]


def post_review(pr_number: str, review: str) -> None:
    repo = os.environ["GITHUB_REPOSITORY"]
    payload = {"event": "COMMENT", "body": review}
    path = "review_payload.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    run(["gh", "api", f"repos/{repo}/pulls/{pr_number}/reviews",
         "--method", "POST", "--input", path])


def main() -> int:
    provider = os.environ.get("REVIEW_PROVIDER", "anthropic").lower()
    pr_number = os.environ.get("PR_NUMBER", "")
    max_chars = int(os.environ.get("MAX_DIFF_CHARS", "60000"))

    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        model = os.environ.get("REVIEW_MODEL") or ANTHROPIC_DEFAULT_MODEL
        secret_name = "ANTHROPIC_API_KEY"
    elif provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        model = os.environ.get("REVIEW_MODEL") or OPENAI_DEFAULT_MODEL
        secret_name = "OPENAI_API_KEY"
    elif provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        model = os.environ.get("REVIEW_MODEL") or OPENROUTER_DEFAULT_MODEL
        secret_name = "OPENROUTER_API_KEY"
    else:
        print(f"::error:: unknown REVIEW_PROVIDER '{provider}'", file=sys.stderr)
        return 2

    if not api_key:
        print(f"::warning:: PR reviewer not configured — set the {secret_name} "
              f"secret (and optionally REVIEW_PROVIDER / REVIEW_MODEL repo "
              f"variables) to enable AI reviews. Skipping.")
        return 0

    if not pr_number:
        print("::error:: PR_NUMBER is not set (the workflow should provide it)",
              file=sys.stderr)
        return 2

    try:
        diff, meta = get_pr_context(pr_number)
    except RuntimeError as exc:
        print(f"::error:: could not fetch PR context: {exc}", file=sys.stderr)
        return 1

    if not diff.strip():
        print("::warning:: PR has no diff to review", file=sys.stderr)
        return 0

    prompt = build_prompt(diff, meta, max_chars)

    if os.environ.get("DRY_RUN") == "1":
        print("=== DRY RUN — prompt that would be sent ===")
        print(prompt)
        return 0

    try:
        if provider == "anthropic":
            review = call_anthropic(prompt, model, api_key)
        elif provider == "openai":
            review = call_openai_compatible(prompt, model, api_key, OPENAI_BASE_URL)
        else:  # openrouter
            review = call_openai_compatible(prompt, model, api_key, OPENROUTER_BASE_URL)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        print(f"::error:: LLM call failed ({exc.code}): {detail}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - surface any failure clearly
        print(f"::error:: LLM call failed: {exc}", file=sys.stderr)
        return 1

    if not review.strip():
        print("::warning:: LLM returned an empty review", file=sys.stderr)
        return 0

    try:
        post_review(pr_number, review)
    except RuntimeError as exc:
        print(f"::error:: failed to post review: {exc}", file=sys.stderr)
        return 1

    print(f"Posted an AI review for PR #{pr_number} using {provider}/{model}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())