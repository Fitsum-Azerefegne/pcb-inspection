import csv
from pathlib import Path

import numpy as np

VAL_CSV = Path("results/scores_val.csv")
TEST_CSV = Path("results/scores_test.csv")
TARGET_FARS = (0.01, 0.02, 0.05, 0.10)


def load_raw_scores(csv_path: Path) -> list[dict]:
    """Load image_path, label (int), and raw_score (float) from CSV."""
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return [
            {
                "image_path": row["image_path"],
                "label": int(row["label"]),
                "score": float(row["raw_score"]),
            }
            for row in csv.DictReader(f)
        ]


def evaluate(rows: list[dict], threshold: float) -> dict:
    """Compute confusion matrix, defect recall, and false alarm rate."""
    tp = sum(1 for r in rows if r["label"] == 1 and r["score"] >= threshold)
    fn = sum(1 for r in rows if r["label"] == 1 and r["score"] < threshold)
    fp = sum(1 for r in rows if r["label"] == 0 and r["score"] >= threshold)
    tn = sum(1 for r in rows if r["label"] == 0 and r["score"] < threshold)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "recall": recall, "far": far}


def main() -> None:
    val_rows = load_raw_scores(VAL_CSV)
    test_rows = load_raw_scores(TEST_CSV)

    val_good = [r["score"] for r in val_rows if r["label"] == 0]
    test_good = [r["score"] for r in test_rows if r["label"] == 0]

    header = (
        f"{'Target FAR':>10} | {'Val Thresh':>10} | {'Test FAR':>8} | "
        f"{'Test Recall':>11} | {'TP':>3} {'FP':>3} {'TN':>3} {'FN':>3} | "
        f"{'Best-Case Thresh':>16} | {'Best-Case Recall':>16}"
    )
    print(header)
    print("-" * len(header))

    for target_far in TARGET_FARS:
        q = 1.0 - target_far
        val_thresh = float(np.quantile(val_good, q))
        m = evaluate(test_rows, val_thresh)

        oracle_thresh = float(np.quantile(test_good, q))
        oracle_m = evaluate(test_rows, oracle_thresh)

        print(
            f"{target_far * 100:>9.0f}% | {val_thresh:>10.6f} | {m['far']:>8.4f} | "
            f"{m['recall']:>11.4f} | {m['tp']:>3d} {m['fp']:>3d} {m['tn']:>3d} {m['fn']:>3d} | "
            f"{oracle_thresh:>16.6f} | {oracle_m['recall']:>16.4f}"
        )


if __name__ == "__main__":
    main()
