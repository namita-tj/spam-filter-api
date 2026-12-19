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
