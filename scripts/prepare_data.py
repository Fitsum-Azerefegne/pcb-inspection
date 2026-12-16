import random
import shutil
from pathlib import Path

RAW = Path("data/raw/pcb1/Data")
OUT = Path("data/processed/pcb1")

def copy(files, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, folder / f.name)
    print(f"{folder}: {len(files)}")

def shuffled(folder):
    files = sorted(p for p in folder.iterdir() if p.is_file())
    random.Random(42).shuffle(files)
    return files

good = shuffled(RAW / "Images/Normal")
bad = shuffled(RAW / "Images/Anomaly")
if not good or not bad:
    raise SystemExit("No images found. Check data/raw.")

if OUT.exists():
    shutil.rmtree(OUT)

a, b, half = int(len(good) * 0.7), int(len(good) * 0.85), len(bad) // 2

copy(good[:a], OUT / "train/good")
copy(good[a:b], OUT / "val/good")
copy(good[b:], OUT / "test/good")

for split, files in [("val", bad[:half]), ("test", bad[half:])]:
    copy(files, OUT / split / "bad")
    masks = [RAW / "Masks/Anomaly" / f"{f.stem}.png" for f in files]
    copy(masks, OUT / "masks" / split)
