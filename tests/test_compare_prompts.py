from evaluation.compare_prompts import DEFAULT_CASES, load_cases, score, to_markdown


def test_hard_cases_are_balanced_and_valid():
    cases = load_cases(DEFAULT_CASES)
    assert {c["label"] for c in cases} == {0, 1}
    assert all(c["subject"] and c["body"] for c in cases)


def test_score_counts_errors_and_failures():
    r = score([1, 0, 1, 0, None], [1, 0, 0, 1, 1])
    assert (r["false_positives"], r["false_negatives"], r["failed"]) == (1, 1, 1)
    assert r["accuracy"] == 0.4
    assert "| v1 |" in to_markdown({"v1": r})


def test_describe_error_uses_cause_and_masks_keys():
    from app.llm import LLMError
    from evaluation.compare_prompts import describe_error

    try:
        try:
            raise ValueError("Incorrect API key provided: sk-abc123XYZ")
        except ValueError as inner:
            raise LLMError("LLM request failed: ValueError") from inner
    except LLMError as exc:
        text = describe_error(exc)
    assert text.startswith("ValueError") and "abc123" not in text


def test_ollama_classifier_points_at_local_openai_endpoint():
    from evaluation.compare_prompts import build_ollama_classifier

    clf = build_ollama_classifier("llama3.2", "v2", "http://localhost:11434/")
    assert clf.prompt_version == "v2"
    assert str(clf._client.base_url).rstrip("/") == "http://localhost:11434/v1"
