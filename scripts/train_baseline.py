import shutil
import time
from pathlib import Path

from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore

ROOT = Path("data/processed/pcb1")

def make_data(name, abnormal, normal_test, masks):
    return Folder(
        name=name,
        root=ROOT,
        normal_dir="train_small/good",
        abnormal_dir=abnormal,
        normal_test_dir=normal_test,
        mask_dir=masks,
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )

def main():
    small_train = ROOT / "train_small/good"
    if not small_train.exists():
        small_train.mkdir(parents=True, exist_ok=True)
        for f in sorted((ROOT / "train/good").iterdir())[:200]:
            shutil.copy2(f, small_train / f.name)

    val_data = make_data("pcb1_val", "val/bad", "val/good", "masks/val")
    test_data = make_data("pcb1_test", "test/bad", "test/good", "masks/test")

    model = Patchcore(
        backbone="resnet18",
        layers=("layer2", "layer3"),
        coreset_sampling_ratio=0.01,
    )
    engine = Engine(default_root_dir="results")

    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=val_data)
    print(f"engine.fit took {time.perf_counter() - t0:.2f}s")
    print("VALIDATION RESULTS")
    engine.test(model=model, datamodule=val_data)
    print("TEST RESULTS")
    engine.test(model=model, datamodule=test_data)

if __name__ == "__main__":
    main()
