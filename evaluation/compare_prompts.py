"""Runs prompt versions on the hard-case set and prints a comparison table.

Needs a real model: set OPENAI_API_KEY (or the Azure variables) like the API does.

    python -m evaluation.compare_prompts --versions v1 v2 --out reports/prompt_comparison.md
"""

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

from app.config import Settings
from app.llm import LLMClassifier, LLMError, build_llm_classifier

DEFAULT_CASES = Path(__file__).parent / "hard_cases.jsonl"


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(predictions: list[int | None], labels: list[int]) -> dict:
    """1 = spam, 0 = ham, None = the call failed (counted as wrong)."""
    tp = sum(p == 1 and y == 1 for p, y in zip(predictions, labels, strict=True))
    tn = sum(p == 0 and y == 0 for p, y in zip(predictions, labels, strict=True))
    fp = sum(p == 1 and y == 0 for p, y in zip(predictions, labels, strict=True))
    fn = sum(p == 0 and y == 1 for p, y in zip(predictions, labels, strict=True))
    failed = sum(p is None for p in predictions)
    return {
        "n": len(labels),
        "accuracy": (tp + tn) / len(labels) if labels else 0.0,
        "false_positives": fp,
        "false_negatives": fn,
        "failed": failed,
    }


def describe_error(exc: BaseException) -> str:
    """Exception type and message, from the underlying cause if there is one. Keys are masked."""
    root = exc.__cause__ or exc
    text = f"{type(root).__name__}: {root}"
    return re.sub(r"(sk-|key-)[A-Za-z0-9_*.\-]+", r"\1***", text)[:300]


def build_ollama_classifier(model: str, version: str, host: str) -> LLMClassifier:
    """Ollama serves an OpenAI-compatible API, so the same classifier works against a local model."""
    import openai

    client = openai.OpenAI(base_url=f"{host.rstrip('/')}/v1", api_key="ollama", timeout=120, max_retries=0)
    return LLMClassifier(client, model, prompt_version=version)


def run_version(
    settings: Settings,
    version: str,
    cases: list[dict],
    provider: str = "openai",
    model: str = "llama3.2",
    host: str = "http://localhost:11434",
) -> dict:
    if provider == "ollama":
        llm = build_ollama_classifier(model, version, host)
    else:
        llm = build_llm_classifier(replace(settings, prompt_version=version))
    if llm is None:
        raise SystemExit("No LLM configured: set OPENAI_API_KEY or the Azure variables.")
    preds: list[int | None] = []
    first_error = None
    for case in cases:
        try:
            preds.append(1 if llm.classify(case["subject"], case["body"]).label == "spam" else 0)
        except LLMError as exc:
            first_error = first_error or describe_error(exc)
            preds.append(None)
    result = score(preds, [c["label"] for c in cases])
    result["first_error"] = first_error
    return result


def to_markdown(results: dict[str, dict]) -> str:
    lines = [
        "| Prompt | Accuracy | False positives (ham flagged) | False negatives (spam missed) | Failed |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for version, r in results.items():
        lines.append(
            f"| {version} | {r['accuracy']:.1%} | {r['false_positives']} "
            f"| {r['false_negatives']} | {r['failed']} |"
        )
    n = next(iter(results.values()))["n"]
    return "\n".join(lines) + f"\n\n{n} hand-written borderline emails (`evaluation/hard_cases.jsonl`).\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--versions", nargs="+", default=["v1", "v2"])
    parser.add_argument(
        "--provider",
        choices=["openai", "ollama"],
        default="openai",
        help="openai also covers Azure, as configured by the environment variables",
    )
    parser.add_argument("--model", default="llama3.2", help="Ollama model name")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    settings = Settings.from_env()
    cases = load_cases(args.cases)
    results = {
        v: run_version(settings, v, cases, args.provider, args.model, args.ollama_host) for v in args.versions
    }
    for version, r in results.items():
        if r["first_error"]:
            print(
                f"{version}: {r['failed']} of {r['n']} calls failed. First error: {r['first_error']}",
                file=sys.stderr,
            )
    if all(r["failed"] == r["n"] for r in results.values()):
        raise SystemExit("Every call failed for every version; no table written.")
    table = to_markdown(results)
    print(table)
    if args.out:
        args.out.write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()
