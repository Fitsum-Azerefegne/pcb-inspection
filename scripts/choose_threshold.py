import argparse
import csv
import shutil
from pathlib import Path

VAL_CSV = Path("results/scores_val.csv")
TEST_CSV = Path("results/scores_test.csv")
ERRORS_CSV = Path("results/errors_test.csv")
MISSED_DIR = Path("results/errors/missed")
FALSE_ALARM_DIR = Path("results/errors/false_alarm")

DEFAULT_FN_COST = 20
FP_COST = 1
COST_RATIOS = (1, 2, 5, 20, 50, 200)
MAX_COPIED_ERRORS = 10


def load_scores(csv_path: Path, column: str = "score") -> list[dict]:
    """Load image_path, label (int), and selected score column (float) from CSV."""
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "image_path": row["image_path"],
                    "label": int(row["label"]),
                    "score": float(row[column]),
                }
            )
    return rows


def evaluate(rows: list[dict], threshold: float, fn_cost: int, fp_cost: int = FP_COST) -> dict:
    """Compute confusion matrix, recall, false alarm rate, and total cost."""
    tp = sum(1 for r in rows if r["label"] == 1 and r["score"] >= threshold)
    fn = sum(1 for r in rows if r["label"] == 1 and r["score"] < threshold)
    fp = sum(1 for r in rows if r["label"] == 0 and r["score"] >= threshold)
    tn = sum(1 for r in rows if r["label"] == 0 and r["score"] < threshold)

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    total_cost = fn * fn_cost + fp * fp_cost

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": recall,
        "false_alarm_rate": false_alarm_rate,
        "total_cost": total_cost,
    }


def pick_threshold(val_rows: list[dict], fn_cost: int, fp_cost: int = FP_COST) -> float:
    """Select the candidate threshold on validation scores with lowest total cost."""
    candidates = sorted({r["score"] for r in val_rows})
    return min(
        candidates,
        key=lambda t: evaluate(val_rows, t, fn_cost=fn_cost, fp_cost=fp_cost)["total_cost"],
    )


def print_metrics(split_name: str, metrics: dict) -> None:
    """Print confusion matrix and summary metrics for a split."""
    print(f"\n[{split_name}]")
    print(
        f"  Confusion Matrix: TP={metrics['tp']}, FP={metrics['fp']}, "
        f"TN={metrics['tn']}, FN={metrics['fn']}"
    )
    print(f"  Defect Recall:    {metrics['recall']:.4f}")
    print(f"  False Alarm Rate: {metrics['false_alarm_rate']:.4f}")
    print(f"  Total Cost:       {metrics['total_cost']}")


def save_and_copy_errors(test_rows: list[dict], threshold: float) -> None:
    """Save test misses and false alarms to CSV and copy up to 10 images of each."""
    missed = [r for r in test_rows if r["label"] == 1 and r["score"] < threshold]
    false_alarms = [r for r in test_rows if r["label"] == 0 and r["score"] >= threshold]

    ERRORS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with ERRORS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["error_type", "image_path", "label", "score"])
        for r in missed:
            writer.writerow(["missed", r["image_path"], r["label"], r["score"]])
        for r in false_alarms:
            writer.writerow(["false_alarm", r["image_path"], r["label"], r["score"]])

    for target_dir, items in ((MISSED_DIR, missed), (FALSE_ALARM_DIR, false_alarms)):
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        for r in items[:MAX_COPIED_ERRORS]:
            src = Path(r["image_path"])
            shutil.copy2(src, target_dir / src.name)

    print(
        f"\nSaved {len(missed)} missed defects and {len(false_alarms)} false alarms "
        f"to {ERRORS_CSV}"
    )
    print(
        f"Copied {min(len(missed), MAX_COPIED_ERRORS)} missed to {MISSED_DIR} and "
        f"{min(len(false_alarms), MAX_COPIED_ERRORS)} false alarms to {FALSE_ALARM_DIR}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cost-based threshold selection")
    parser.add_argument(
        "--column",
        choices=("score", "raw_score"),
        default="raw_score",
        help="Score column to threshold on (default: raw_score)",
    )
    args = parser.parse_args()

    val_rows = load_scores(VAL_CSV, column=args.column)
    test_rows = load_scores(TEST_CSV, column=args.column)

    threshold = pick_threshold(val_rows, fn_cost=DEFAULT_FN_COST, fp_cost=FP_COST)
    print(
        f"Column={args.column} | Chosen threshold "
        f"(FN cost={DEFAULT_FN_COST}, FP cost={FP_COST}): {threshold:.6f}"
    )

    val_metrics = evaluate(val_rows, threshold, fn_cost=DEFAULT_FN_COST, fp_cost=FP_COST)
    test_metrics = evaluate(test_rows, threshold, fn_cost=DEFAULT_FN_COST, fp_cost=FP_COST)
    print_metrics("Validation", val_metrics)
    print_metrics("Test", test_metrics)

    print("\n=== Cost Ratio Sweep (Validation-selected threshold -> Val & Test metrics) ===")
    for ratio in COST_RATIOS:
        t = pick_threshold(val_rows, fn_cost=ratio, fp_cost=FP_COST)
        vm = evaluate(val_rows, t, fn_cost=ratio, fp_cost=FP_COST)
        tm = evaluate(test_rows, t, fn_cost=ratio, fp_cost=FP_COST)
        print(
            f"  Cost ratio {ratio:>3}: threshold={t:.6f} | "
            f"val(FN={vm['fn']}, FP={vm['fp']}, cost={vm['total_cost']}) | "
            f"test_recall={tm['recall']:.4f}, test_false_alarm_rate={tm['false_alarm_rate']:.4f}"
        )

    save_and_copy_errors(test_rows, threshold)


if __name__ == "__main__":
    main()
