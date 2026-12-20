import pytest

from app.explain import (
    Explanation,
    WordAttribution,
    completeness_error,
    merge_wordpieces,
    pick_baseline,
)


def test_wordpieces_are_joined_and_summed():
    tokens = ["[CLS]", "verif", "##y", "your", "pass", "##word", "[SEP]"]
    scores = [0.5, 0.2, 0.1, -0.05, 0.3, 0.1, 0.9]
    words = merge_wordpieces(tokens, scores)
    assert [w.word for w in words] == ["verify", "your", "password"]
    assert [w.weight for w in words] == pytest.approx([0.3, -0.05, 0.4])


def test_leading_continuation_piece_starts_a_word():
    assert merge_wordpieces(["##ing", "now"], [0.1, 0.2])[0].word == "ing"


def test_length_mismatch_rejected():
    with pytest.raises(ValueError):
        merge_wordpieces(["a"], [0.1, 0.2])


def test_top_sorts_by_absolute_effect():
    explanation = Explanation(
        "integrated_gradients",
        0.9,
        [WordAttribution("hi", 0.01), WordAttribution("meeting", -0.3), WordAttribution("win", 0.2)],
        0.002,
    )
    assert [w.word for w in explanation.top(2)] == ["meeting", "win"]
    data = explanation.to_dict(top_k=1)
    assert data["words"] == [{"word": "meeting", "weight": -0.3}]
    assert data["convergence_delta"] == 0.002


def test_completeness_error_is_relative_to_the_margin_gap():
    # Attributions sum to 9.5 but the margin moved by 10 -> 5% error.
    assert completeness_error([5.0, 4.5], 8.0, -2.0) == pytest.approx(0.05)


def test_completeness_error_on_saturated_probability_scale_would_hide_failure():
    # Regression for the collapsed explanations: weights ~3e-5 against a margin
    # gap of ~9 must register as a ~100% error, not as "converged".
    assert completeness_error([3e-5, -3e-5], 9.0, 0.0) == pytest.approx(1.0, abs=1e-3)


def test_completeness_error_with_no_gap_falls_back_to_absolute():
    assert completeness_error([0.2], 1.0, 1.0) == pytest.approx(0.2)


def test_pick_baseline_prefers_the_least_spammy_one():
    # A baseline that already scores as spam (margin +8) must lose to a neutral one.
    assert pick_baseline([(8.0, "pad"), (-1.0, "mask")])[1] == "mask"
    with pytest.raises(ValueError):
        pick_baseline([])
