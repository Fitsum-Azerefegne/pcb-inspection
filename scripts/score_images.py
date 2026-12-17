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


def summarize_scores(split_name: str, rows: list[tuple[str, int, float, float]]) -> None:
    """Print row count and min/max/mean for normalized score and raw_score by label."""
    print(f"\n=== {split_name} ===")
    print(f"Total rows: {len(rows)}")
    for label_val, label_name in ((0, "good"), (1, "bad")):
        sub = [r for r in rows if r[1] == label_val]
        if not sub:
            print(f"  {label_name}: count=0")
            continue
        scores = [r[2] for r in sub]
        raw_scores = [r[3] for r in sub]
        print(
            f"  {label_name} (count={len(sub)}): "
            f"score[min={min(scores):.6f}, max={max(scores):.6f}, mean={sum(scores) / len(scores):.6f}] | "
            f"raw_score[min={min(raw_scores):.6f}, max={max(raw_scores):.6f}, mean={sum(raw_scores) / len(raw_scores):.6f}]"
        )


def score_split(
    engine: Engine,
    raw_model: Patchcore,
    post_processor,
    datamodule: Folder,
    out_csv: Path,
    split_name: str,
) -> None:
    """Run raw prediction, compute normalized scores, save CSV, and print summary."""
    preds = engine.predict(model=raw_model, datamodule=datamodule)
    rows: list[tuple[str, int, float, float]] = []
    for batch in preds:
        paths = batch.image_path
        labels = batch.gt_label.detach().cpu().tolist()
        raw_tensor = batch.pred_score.detach().cpu()
        norm_tensor = post_processor._normalize(
            raw_tensor,
            post_processor.image_min.cpu(),
            post_processor.image_max.cpu(),
            post_processor.image_threshold.cpu(),
        )
        for path, lbl, score, raw_score in zip(
            paths, labels, norm_tensor.tolist(), raw_tensor.tolist()
        ):
            rows.append((str(path), int(bool(lbl)), float(score), float(raw_score)))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label", "score", "raw_score"])
        writer.writerows(rows)

    summarize_scores(split_name, rows)


def main() -> None:
    norm_model = Patchcore.load_from_checkpoint(CKPT_PATH)
    raw_model = Patchcore.load_from_checkpoint(CKPT_PATH, post_processor=False, strict=False)
    engine = Engine(default_root_dir="results")

    val_data = make_data("pcb1_val", "val/bad", "val/good", "masks/val")
    test_data = make_data("pcb1_test", "test/bad", "test/good", "masks/test")

    score_split(
        engine,
        raw_model,
        norm_model.post_processor,
        val_data,
        Path("results/scores_val.csv"),
        "val",
    )
    score_split(
        engine,
        raw_model,
        norm_model.post_processor,
        test_data,
        Path("results/scores_test.csv"),
        "test",
    )


if __name__ == "__main__":
    main()
