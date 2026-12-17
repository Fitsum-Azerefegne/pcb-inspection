import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

VAL_CSV = Path("results/scores_val.csv")
TEST_CSV = Path("results/scores_test.csv")
PLOTS_DIR = Path("results/plots")


def load_raw_scores(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load labels and raw_score arrays from CSV."""
    labels, scores = [], []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels.append(int(row["label"]))
            scores.append(float(row["raw_score"]))
    return np.array(labels), np.array(scores)


def plot_histogram(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    title: str,
    out_path: Path,
) -> None:
    """Save overlaid histogram of good vs bad raw_score with a vertical threshold line."""
    good_scores = scores[labels == 0]
    bad_scores = scores[labels == 1]

    bins = np.linspace(float(scores.min()), float(scores.max()), 30)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(good_scores, bins=bins, alpha=0.6, label=f"good (n={len(good_scores)})", color="#2b7bba")
    ax.hist(bad_scores, bins=bins, alpha=0.6, label=f"bad (n={len(bad_scores)})", color="#d95f02")
    ax.axvline(
        threshold,
        color="#c0392b",
        linestyle="--",
        linewidth=2,
        label=f"5% FAR threshold ({threshold:.4f})",
    )
    ax.set_title(title)
    ax.set_xlabel("raw_score")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc(labels: np.ndarray, scores: np.ndarray, out_path: Path) -> float:
    """Save ROC curve for test raw_score with AUROC in the title."""
    fpr, tpr, _ = roc_curve(labels, scores)
    auroc = float(roc_auc_score(labels, scores))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color="#2b7bba", linewidth=2, label=f"PatchCore (AUROC = {auroc:.4f})")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1)
    ax.set_title(f"Test ROC Curve (AUROC = {auroc:.4f})")
    ax.set_xlabel("False Positive Rate (FAR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return auroc


def main() -> None:
    val_labels, val_scores = load_raw_scores(VAL_CSV)
    test_labels, test_scores = load_raw_scores(TEST_CSV)

    thresh_5pct = float(np.quantile(val_scores[val_labels == 0], 0.95))

    val_hist_path = PLOTS_DIR / "score_hist_val.png"
    test_hist_path = PLOTS_DIR / "score_hist_test.png"
    roc_path = PLOTS_DIR / "roc_test.png"

    plot_histogram(val_labels, val_scores, thresh_5pct, "Validation Raw Score Distribution", val_hist_path)
    plot_histogram(test_labels, test_scores, thresh_5pct, "Test Raw Score Distribution", test_hist_path)
    auroc = plot_roc(test_labels, test_scores, roc_path)

    print(f"5% FAR threshold (val 95th percentile): {thresh_5pct:.6f}")
    print(f"Test AUROC: {auroc:.6f}")
    print(f"Saved: {val_hist_path.resolve()}")
    print(f"Saved: {test_hist_path.resolve()}")
    print(f"Saved: {roc_path.resolve()}")


if __name__ == "__main__":
    main()
