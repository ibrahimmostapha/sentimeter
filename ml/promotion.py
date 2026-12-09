"""Retraining rule and promotion quality gates (primary metric: f1_macro, HIGHER IS BETTER)."""
from typing import Optional, Tuple
PRIMARY_METRIC = "f1_macro"  # Higher is better
QUALITY_FLOOR = 0.80         # Minimum acceptable macro F1 on held-out eval split
MIN_IMPROVEMENT = 0.005      # Candidate must beat champion by at least +0.5% macro F1
def should_retrain(
    champion_score: Optional[float],
    champion_dataset_version: Optional[str],
    target_dataset_version: str,
    quality_floor: float = QUALITY_FLOOR,
) -> Tuple[bool, str]:
    if champion_score is None:
        return True, "No existing champion found: training initial baseline."
    if champion_score < quality_floor:
        return True, (
            f"Champion {PRIMARY_METRIC}={champion_score:.4f} dropped below floor {quality_floor:.4f}."
        )
    if champion_dataset_version != target_dataset_version:
        return True, (
            f"New validated dataset version ({target_dataset_version} != {champion_dataset_version})."
        )
    return False, f"Champion already trained on {target_dataset_version} and above floor."
def evaluate_promotion(
    candidate_score: float,
    champion_score: Optional[float],
    quality_floor: float = QUALITY_FLOOR,
    min_improvement: float = MIN_IMPROVEMENT,
) -> Tuple[bool, str]:
    if candidate_score < quality_floor:
        return False, (
            f"REJECTED: candidate {PRIMARY_METRIC}={candidate_score:.4f} "
            f"is below quality floor {quality_floor:.4f}."
        )
    if champion_score is None:
        return True, (
            f"PROMOTED (baseline): candidate {PRIMARY_METRIC}={candidate_score:.4f} "
            f"meets floor {quality_floor:.4f}."
        )
    delta = candidate_score - champion_score
    if delta >= min_improvement:
        return True, (
            f"PROMOTED: candidate {PRIMARY_METRIC}={candidate_score:.4f} beat champion "
            f"{champion_score:.4f} by +{delta:.4f} (>= +{min_improvement:.4f})."
        )
    return False, (
        f"REJECTED: improvement +{delta:.4f} ({candidate_score:.4f} vs {champion_score:.4f}) "
        f"is below minimum improvement +{min_improvement:.4f}."
    )