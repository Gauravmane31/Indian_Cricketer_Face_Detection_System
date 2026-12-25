"""Gender-aware dataset coverage and evaluation summary generator.

Computes independent metrics for men's, women's, and overall groups without
using gender as a recognition feature or inflating claims when a group has zero
trained identities in the preserved v1 model.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import EVALUATION_DIR, REPORTS_DIR
from src.evaluate_extended import wilson_ci
from src.player_registry import load_registry

OUTPUT_PATH = REPORTS_DIR / "evaluation_extended" / "gender_group_evaluation.json"


def build_gender_evaluation() -> dict:
    registry = load_registry()
    players = registry["players"]
    summary_path = EVALUATION_DIR / "evaluation_summary.json"
    eval_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    v1_metrics = eval_summary.get("metrics", {})

    groups: dict[str, dict] = {}
    for gender in ("men", "women"):
        g_players = [p for p in players if p["gender_category"] == gender]
        trained_players = [p for p in g_players if p["model_inclusion_status"] == "included_v1"]
        has_images = [p for p in g_players if p["raw_image_count"] > 0]
        awaiting = [p for p in g_players if p["model_inclusion_status"] == "awaiting_images"]
        insufficient = [p for p in g_players if p["model_inclusion_status"] == "insufficient_data"]

        if gender == "men" and trained_players:
            known_n = int(v1_metrics.get("test_image_count", 0))
            known_acc = float(v1_metrics.get("accuracy", 0.0))
            unk_n = int(v1_metrics.get("unknown_test_images", 0))
            unk_rej = int(v1_metrics.get("unknown_rejected_count", 0))
            perf = {
                "evaluated": True,
                "known_test_images": known_n,
                "top1_accuracy": wilson_ci(round(known_acc * known_n), known_n),
                "macro_f1": v1_metrics.get("f1_macro"),
                "unknown_test_images": unk_n,
                "unknown_rejection_rate": wilson_ci(unk_rej, unk_n),
                "false_acceptance_rate": wilson_ci(unk_n - unk_rej, unk_n),
                "overall_coverage": wilson_ci(
                    int(v1_metrics.get("overall_coverage_count", 0)),
                    int(v1_metrics.get("overall_sample_count", known_n + unk_n)),
                ),
                "accuracy_among_accepted": wilson_ci(
                    int(v1_metrics.get("correct_accepted_known_count", 0)),
                    int(v1_metrics.get("overall_coverage_count", 0)),
                ),
                "note": "All 5 trained classes and all 10 unknown evaluation identities in v1 are men's players.",
            }
        else:
            perf = {
                "evaluated": False,
                "known_test_images": 0,
                "top1_accuracy": None,
                "macro_f1": None,
                "unknown_test_images": 0,
                "unknown_rejection_rate": None,
                "false_acceptance_rate": None,
                "overall_coverage": None,
                "accuracy_among_accepted": None,
                "note": (
                    "NOT YET EVALUATED: 0 women's identities are included in the preserved v1 model. "
                    "Do NOT assume men's evaluation metrics generalize to women's cricket."
                ),
            }

        groups[gender] = {
            "registered_players": len(g_players),
            "players_with_images": len(has_images),
            "awaiting_images": len(awaiting),
            "insufficient_data": len(insufficient),
            "trained_in_v1_model": len(trained_players),
            "pending_human_review": sum(1 for p in g_players if p["review_status"] == "Pending"),
            "total_raw_images": sum(int(p["raw_image_count"]) for p in g_players),
            "total_unique_images": sum(int(p["unique_image_count"]) for p in g_players),
            "evaluation_v1": perf,
        }

    result = {
        "schema_version": "1.0.0",
        "model_version": eval_summary.get("selected_backend", "facenet_svm"),
        "gender_used_as_model_feature": False,
        "groups": groups,
        "equity_warning": (
            "Severe representation gap in preserved v1 model: 5 trained men's identities vs 0 trained "
            "women's identities, despite 79 women's folders (1,580 raw images) already being present locally. "
            "Women's cricket evaluation requires human label review and retraining with FaceNet weights."
        ),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build_gender_evaluation(), indent=2))
