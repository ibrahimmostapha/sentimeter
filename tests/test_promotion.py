"""Unit tests for promotion quality gates and retraining rules (pass & fail edge cases)."""
from ml.promotion import evaluate_promotion, should_retrain


def test_promotion_baseline_passes_above_floor():
    ok, reason = evaluate_promotion(candidate_score=0.85, champion_score=None, quality_floor=0.80)
    assert ok is True
    assert "PROMOTED" in reason
def test_promotion_baseline_fails_below_floor():
    ok, reason = evaluate_promotion(candidate_score=0.72, champion_score=None, quality_floor=0.80)
    assert ok is False
    assert "below quality floor" in reason
def test_promotion_candidate_beats_champion_above_delta():
    ok, reason = evaluate_promotion(0.892, 0.861, quality_floor=0.80, min_improvement=0.005)
    assert ok is True
    assert "PROMOTED" in reason
def test_promotion_candidate_rejected_when_improvement_too_small():
    ok, reason = evaluate_promotion(0.863, 0.861, quality_floor=0.80, min_improvement=0.005)
    assert ok is False
    assert "below minimum improvement" in reason
def test_promotion_candidate_rejected_when_below_floor_even_if_better():
    ok, reason = evaluate_promotion(0.79, 0.70, quality_floor=0.80, min_improvement=0.005)
    assert ok is False
    assert "below quality floor" in reason
def test_retrain_decision_rules():
    assert should_retrain(None, None, "data-v1")[0] is True
    assert should_retrain(0.86, "data-v1", "data-v2")[0] is True
    assert should_retrain(0.75, "data-v2", "data-v2", quality_floor=0.80)[0] is True
    assert should_retrain(0.89, "data-v2", "data-v2", quality_floor=0.80)[0] is False