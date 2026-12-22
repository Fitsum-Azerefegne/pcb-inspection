import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from anomalib.engine import Engine
from anomalib.models import Patchcore
from sklearn.metrics import roc_auc_score

from make_error_montage import build_montage
from run_experiment import make_data, predict_and_save

CKPT_PATH = Path("models/pcb1_patchcore.ckpt")
FINAL_DIR = Path("results/final")
FN_COST = 20
FP_COST = 1


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Compute confusion matrix, recall, false alarm rate, and total cost."""
    pred_bad = scores >= threshold
    is_bad = labels == 1
    tp = int(np.sum(pred_bad & is_bad))
    fp = int(np.sum(pred_bad & ~is_bad))
    tn = int(np.sum(~pred_bad & ~is_bad))
    fn = int(np.sum(~pred_bad & is_bad))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    total_cost = fn * FN_COST + fp * FP_COST
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": recall,
        "far": far,
        "total_cost": total_cost,
    }


def pick_cost_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Pick the validation raw_score threshold minimizing FN*20 + FP*1."""
    candidates = sorted({float(s) for s in scores})
    return min(candidates, key=lambda t: evaluate(labels, scores, t)["total_cost"])


def load_rows_for_montage(csv_path: Path) -> list[dict]:
    """Load test rows with raw_score as score for montage rendering."""
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return [
            {
                "image_path": row["image_path"],
                "label": int(row["label"]),
                "score": float(row["raw_score"]),
            }
            for row in csv.DictReader(f)
        ]


def plot_test_histogram(
    labels: np.ndarray,
    scores: np.ndarray,
    thresh_far: float,
    thresh_cost: float,
    out_path: Path,
) -> None:
    """Plot test good vs bad raw_score histogram with both operating-point thresholds."""
    good_scores = scores[labels == 0]
    bad_scores = scores[labels == 1]

    bins = np.linspace(float(scores.min()), float(scores.max()), 30)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(good_scores, bins=bins, alpha=0.6, label=f"good (n={len(good_scores)})", color="#2b7bba")
    ax.hist(bad_scores, bins=bins, alpha=0.6, label=f"bad (n={len(bad_scores)})", color="#d95f02")
    ax.axvline(
        thresh_far,
        color="#c0392b",
        linestyle="--",
        linewidth=2,
        label=f"5% FAR threshold ({thresh_far:.4f})",
    )
    ax.axvline(
        thresh_cost,
        color="#27ae60",
        linestyle="-.",
        linewidth=2,
        label=f"Cost 20:1 threshold ({thresh_cost:.4f})",
    )
    ax.set_title("Final Test Raw Score Distribution (E2: wide_resnet50_2)")
    ax.set_xlabel("raw_score")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    val_eval_data = make_data(
        "pcb1_val_final", "train_200/good", "val/bad", "val/good", "masks/val", val_split_mode="none"
    )
    test_eval_data = make_data(
        "pcb1_test_final", "train_200/good", "test/bad", "test/good", "masks/test", val_split_mode="none"
    )

    norm_model = Patchcore.load_from_checkpoint(CKPT_PATH)
    raw_model = Patchcore.load_from_checkpoint(CKPT_PATH, post_processor=False, strict=False)
    pred_engine = Engine(default_root_dir=str(FINAL_DIR))

    val_csv = FINAL_DIR / "scores_val.csv"
    test_csv = FINAL_DIR / "scores_test.csv"

    val_labels, val_raw = predict_and_save(
        pred_engine, raw_model, norm_model.post_processor, val_eval_data, val_csv
    )
    test_labels, test_raw = predict_and_save(
        pred_engine, raw_model, norm_model.post_processor, test_eval_data, test_csv
    )

    thresh_far5 = float(np.quantile(val_raw[val_labels == 0], 0.95))
    thresh_cost20 = pick_cost_threshold(val_labels, val_raw)
    test_auroc = float(roc_auc_score(test_labels, test_raw))

    operating_points = [
        ("5pct_far", thresh_far5),
        ("cost_20_1", thresh_cost20),
    ]

    print(f"\n=== FINAL TEST EVALUATION (E2: {CKPT_PATH}) ===")
    print(f"Test AUROC: {test_auroc:.6f}")

    results_rows = []
    for name, thresh in operating_points:
        m = evaluate(test_labels, test_raw, thresh)
        print(
            f"\nOperating point [{name}]: threshold={thresh:.6f}\n"
            f"  TP={m['tp']}, FP={m['fp']}, TN={m['tn']}, FN={m['fn']}\n"
            f"  Defect Recall={m['recall']:.4f}, False Alarm Rate={m['far']:.4f}, Total Cost={m['total_cost']}"
        )
        results_rows.append(
            [
                name,
                round(thresh, 6),
                round(test_auroc, 6),
                m["tp"],
                m["fp"],
                m["tn"],
                m["fn"],
                round(m["recall"], 6),
                round(m["far"], 6),
                m["total_cost"],
            ]
        )

    final_csv = FINAL_DIR / "final_results.csv"
    with final_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "operating_point",
                "threshold",
                "test_auroc",
                "tp",
                "fp",
                "tn",
                "fn",
                "recall",
                "false_alarm_rate",
                "total_cost",
            ]
        )
        writer.writerows(results_rows)
    print(f"\nSaved final results to {final_csv.resolve()}")

    test_rows = load_rows_for_montage(test_csv)
    missed = sorted(
        ({**r, "error_type": "missed"} for r in test_rows if r["label"] == 1 and r["score"] < thresh_far5),
        key=lambda r: r["score"],
    )
    false_alarms = sorted(
        ({**r, "error_type": "false_alarm"} for r in test_rows if r["label"] == 0 and r["score"] >= thresh_far5),
        key=lambda r: r["score"],
        reverse=True,
    )[:10]
    build_montage(missed + false_alarms, FINAL_DIR / "montage_final.jpg")

    hist_path = FINAL_DIR / "score_hist_test.png"
    plot_test_histogram(test_labels, test_raw, thresh_far5, thresh_cost20, hist_path)
    print(f"Saved test histogram to {hist_path.resolve()}")


if __name__ == "__main__":
    main()
