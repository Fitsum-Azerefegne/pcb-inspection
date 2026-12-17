import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore
from sklearn.metrics import roc_auc_score

ROOT = Path("data/processed/pcb1")
EXPERIMENTS_CSV = Path("results/experiments.csv")


def ensure_train_subset(n_train: int) -> str:
    """Create train_<n_train>/good from the first n_train sorted train/good images."""
    rel_dir = f"train_{n_train}/good"
    target_dir = ROOT / rel_dir
    if not target_dir.exists() or len(list(target_dir.iterdir())) < n_train:
        target_dir.mkdir(parents=True, exist_ok=True)
        for f in sorted((ROOT / "train/good").iterdir())[:n_train]:
            shutil.copy2(f, target_dir / f.name)
    return rel_dir


def make_data(
    name: str,
    normal_dir: str,
    abnormal: str,
    normal_test: str,
    masks: str,
    val_split_mode: str = "from_test",
) -> Folder:
    """Create a Folder datamodule matching train_baseline.py."""
    return Folder(
        name=name,
        root=ROOT,
        normal_dir=normal_dir,
        abnormal_dir=abnormal,
        normal_test_dir=normal_test,
        mask_dir=masks,
        val_split_mode=val_split_mode,
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )


def predict_and_save(
    engine: Engine,
    raw_model: Patchcore,
    post_processor,
    datamodule: Folder,
    out_csv: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Run raw prediction, compute normalized score, and save scores CSV."""
    preds = engine.predict(model=raw_model, datamodule=datamodule)
    rows: list[tuple[str, int, float, float]] = []
    labels_list: list[int] = []
    raw_list: list[float] = []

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
            lbl_int = int(bool(lbl))
            raw_val = float(raw_score)
            rows.append((str(path), lbl_int, float(score), raw_val))
            labels_list.append(lbl_int)
            raw_list.append(raw_val)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label", "score", "raw_score"])
        writer.writerows(rows)

    return np.array(labels_list), np.array(raw_list)


def append_experiment_row(row: list) -> None:
    """Append one experiment result row to results/experiments.csv."""
    EXPERIMENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not EXPERIMENTS_CSV.exists()
    with EXPERIMENTS_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "name",
                    "n_train",
                    "image_size",
                    "coreset",
                    "backbone",
                    "fit_seconds",
                    "val_auroc",
                    "val_recall_at_5pct_far",
                ]
            )
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a PatchCore experiment")
    parser.add_argument("--name", required=True)
    parser.add_argument("--n_train", type=int, required=True)
    parser.add_argument("--image_size", type=int, required=True)
    parser.add_argument("--coreset", type=float, required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument(
        "--rescore_ckpt",
        default=None,
        help="Optional existing checkpoint path to skip fit and only rescore",
    )
    parser.add_argument("--fit_seconds", type=float, default=None)
    args = parser.parse_args()

    exp_dir = Path("results/experiments") / args.name
    exp_dir.mkdir(parents=True, exist_ok=True)

    normal_dir = ensure_train_subset(args.n_train)
    val_eval_data = make_data(
        f"pcb1_val_eval_{args.name}",
        normal_dir,
        "val/bad",
        "val/good",
        "masks/val",
        val_split_mode="none",
    )
    test_eval_data = make_data(
        f"pcb1_test_eval_{args.name}",
        normal_dir,
        "test/bad",
        "test/good",
        "masks/test",
        val_split_mode="none",
    )

    if args.rescore_ckpt:
        ckpt_path = Path(args.rescore_ckpt)
        fit_seconds = args.fit_seconds or 0.0
    else:
        fit_data = make_data(
            f"pcb1_val_{args.name}",
            normal_dir,
            "val/bad",
            "val/good",
            "masks/val",
            val_split_mode="from_test",
        )
        pre_processor = Patchcore.configure_pre_processor(
            image_size=(args.image_size, args.image_size)
        )
        model = Patchcore(
            backbone=args.backbone,
            layers=("layer2", "layer3"),
            coreset_sampling_ratio=args.coreset,
            pre_processor=pre_processor,
        )
        fit_engine = Engine(default_root_dir=str(exp_dir))
        t0 = time.perf_counter()
        fit_engine.fit(model=model, datamodule=fit_data)
        fit_seconds = time.perf_counter() - t0
        ckpt_path = next(exp_dir.rglob("model.ckpt"))

    # Use a fresh Engine and post_processor=False checkpoint load so Lightning
    # does not run the PostProcessor callback during predict.
    norm_model = Patchcore.load_from_checkpoint(ckpt_path)
    raw_model = Patchcore.load_from_checkpoint(ckpt_path, post_processor=False, strict=False)
    pred_engine = Engine(default_root_dir=str(exp_dir))

    val_labels, val_raw = predict_and_save(
        pred_engine,
        raw_model,
        norm_model.post_processor,
        val_eval_data,
        exp_dir / "scores_val.csv",
    )
    predict_and_save(
        pred_engine,
        raw_model,
        norm_model.post_processor,
        test_eval_data,
        exp_dir / "scores_test.csv",
    )

    val_auroc = float(roc_auc_score(val_labels, val_raw))
    thresh_5pct = float(np.quantile(val_raw[val_labels == 0], 0.95))
    val_recall_5pct = float(np.mean(val_raw[val_labels == 1] >= thresh_5pct))

    append_experiment_row(
        [
            args.name,
            args.n_train,
            args.image_size,
            args.coreset,
            args.backbone,
            round(fit_seconds, 2),
            round(val_auroc, 6),
            round(val_recall_5pct, 6),
        ]
    )

    print(
        f"[{args.name}] fit_seconds={fit_seconds:.2f}s, "
        f"val_auroc={val_auroc:.6f}, val_recall_at_5pct_far={val_recall_5pct:.6f}"
    )


if __name__ == "__main__":
    main()
