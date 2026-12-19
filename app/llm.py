"""LLM second opinion for emails the model is unsure about.

Works with Azure OpenAI or the OpenAI API. Answers are cached, so the same
email never costs a second call.
"""

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_EMAIL_CHARS = 4000
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_PROMPT_VERSION = "v1"


def load_prompt(version: str = DEFAULT_PROMPT_VERSION) -> str:
    """Reads prompts/<version>.txt. Prompts are versioned files, never edited in place."""
    if not version.replace("-", "").replace("_", "").replace(".", "").isalnum():
        raise ValueError(f"Invalid prompt version: {version!r}")
    path = PROMPTS_DIR / f"{version}.txt"
    if not path.is_file():
        raise ValueError(f"Unknown prompt version {version!r} (no {path})")
    return path.read_text(encoding="utf-8").strip()


SYSTEM_PROMPT = load_prompt()  # v1, kept for the local model and existing imports


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMResult:
    label: str
    reason: str
    prompt_version: str = DEFAULT_PROMPT_VERSION


def parse_response(content: str | None) -> LLMResult:
    try:
        data = json.loads(content or "")
    except json.JSONDecodeError as exc:
        raise LLMError("LLM did not return valid JSON") from exc
    label = str(data.get("label", "")).strip().lower()
    if label not in {"spam", "ham"}:
        raise LLMError(f"LLM returned an unknown label: {label!r}")
    reason = str(data.get("reason", "")).strip()[:300]
    return LLMResult(label=label, reason=reason)


class LLMClassifier:
    def __init__(
        self, client, model: str, cache_size: int = 1024, prompt_version: str = DEFAULT_PROMPT_VERSION
    ):
        self._client = client
        self._model = model
        self.prompt_version = prompt_version
        self._prompt = load_prompt(prompt_version)
        self._cached_classify = lru_cache(maxsize=cache_size)(self._classify_uncached)
        # Running totals for cost tracking (calls that reached the API).
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def classify(self, subject: str, body: str) -> LLMResult:
        return self._cached_classify(subject, body[:MAX_EMAIL_CHARS])

    def _classify_uncached(self, subject: str, body: str) -> LLMResult:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": self._prompt},
                    {"role": "user", "content": f"Subject: {subject}\n\n{body}"},
                ],
            )
        except Exception as exc:
            raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc
        self.usage["calls"] += 1
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            self.usage["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        result = parse_response(response.choices[0].message.content)
        return LLMResult(result.label, result.reason, self.prompt_version)


def build_llm_classifier(settings) -> LLMClassifier | None:
    """Returns None when no LLM is configured; the service then falls back to rules."""
    if settings.llm_provider == "none":
        logger.info("LLM fallback disabled")
        return None

    import openai

    if settings.llm_provider == "azure":
        if not (settings.azure_endpoint and settings.azure_api_key and settings.azure_deployment):
            raise ValueError(
                "Azure needs AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and AZURE_OPENAI_DEPLOYMENT"
            )
        client = openai.AzureOpenAI(
            azure_endpoint=settings.azure_endpoint,
            api_key=settings.azure_api_key,
            api_version=settings.azure_api_version,
            timeout=settings.llm_timeout_seconds,
            max_retries=2,
        )
        model = settings.azure_deployment
    else:
        if not settings.openai_api_key:
            raise ValueError("LLM_PROVIDER=openai needs OPENAI_API_KEY")
        client = openai.OpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=2,
        )
        model = settings.openai_model

    logger.info(
        "LLM fallback enabled (%s, %s, prompt %s)", settings.llm_provider, model, settings.prompt_version
    )
    return LLMClassifier(client, model, prompt_version=settings.prompt_version)
