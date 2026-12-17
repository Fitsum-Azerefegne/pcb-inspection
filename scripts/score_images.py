import csv
from pathlib import Path

from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore

ROOT = Path("data/processed/pcb1")
CKPT_PATH = Path("results/Patchcore/pcb1_val/v1/weights/lightning/model.ckpt")


def make_data(name: str, abnormal: str, normal_test: str, masks: str) -> Folder:
    """Create a Folder datamodule with all test/val images kept in predict_dataloader."""
    return Folder(
        name=name,
        root=ROOT,
        normal_dir="train_small/good",
        abnormal_dir=abnormal,
        normal_test_dir=normal_test,
        mask_dir=masks,
        val_split_mode="none",
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )


def summarize_scores(split_name: str, rows: list[tuple[str, int, float]]) -> None:
    """Print row count and min/max/mean scores for good and bad images."""
    print(f"\n=== {split_name} ===")
    print(f"Total rows: {len(rows)}")
    for label_val, label_name in ((0, "good"), (1, "bad")):
        scores = [s for _, lbl, s in rows if lbl == label_val]
        if not scores:
            print(f"  {label_name}: count=0")
            continue
        print(
            f"  {label_name}: count={len(scores)}, "
            f"min={min(scores):.6f}, max={max(scores):.6f}, "
            f"mean={sum(scores) / len(scores):.6f}"
        )


def score_split(
    engine: Engine,
    model: Patchcore,
    datamodule: Folder,
    out_csv: Path,
    split_name: str,
) -> None:
    """Run prediction on a datamodule, save scores CSV, and print summary stats."""
    preds = engine.predict(model=model, datamodule=datamodule, ckpt_path=CKPT_PATH)
    rows: list[tuple[str, int, float]] = []
    for batch in preds:
        paths = batch.image_path
        labels = batch.gt_label.detach().cpu().tolist()
        scores = batch.pred_score.detach().cpu().tolist()
        for path, lbl, score in zip(paths, labels, scores):
            rows.append((str(path), int(bool(lbl)), float(score)))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label", "score"])
        writer.writerows(rows)

    summarize_scores(split_name, rows)


def main() -> None:
    model = Patchcore(
        backbone="resnet18",
        layers=("layer2", "layer3"),
        coreset_sampling_ratio=0.01,
    )
    engine = Engine(default_root_dir="results")

    val_data = make_data("pcb1_val", "val/bad", "val/good", "masks/val")
    test_data = make_data("pcb1_test", "test/bad", "test/good", "masks/test")

    score_split(engine, model, val_data, Path("results/scores_val.csv"), "val")
    score_split(engine, model, test_data, Path("results/scores_test.csv"), "test")


if __name__ == "__main__":
    main()
