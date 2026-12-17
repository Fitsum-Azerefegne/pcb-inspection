import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ERRORS_CSV = Path("results/errors_test.csv")
MASKS_DIR = Path("data/processed/pcb1/masks/test")
OUT_PATH = Path("results/errors/montage.jpg")

CELL_SIZE = 256
CAPTION_H = 36
PADDING = 10
COLS = 5
MAX_FALSE_ALARMS = 10


def load_error_items(csv_path: Path) -> list[dict]:
    """Load all missed defects followed by the top 10 highest-scoring false alarms."""
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = [
            {
                "error_type": row["error_type"],
                "image_path": row["image_path"],
                "label": int(row["label"]),
                "score": float(row["score"]),
            }
            for row in csv.DictReader(f)
        ]

    missed = [r for r in rows if r["error_type"] == "missed"]
    false_alarms = sorted(
        (r for r in rows if r["error_type"] == "false_alarm"),
        key=lambda r: r["score"],
        reverse=True,
    )[:MAX_FALSE_ALARMS]
    return missed + false_alarms


def resize_with_aspect(img: Image.Image, target: int, resample: int) -> Image.Image:
    """Resize image so its longest side equals target, preserving aspect ratio."""
    w, h = img.size
    scale = target / max(w, h)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return img.resize(new_size, resample=resample)


def overlay_mask_outline(img: Image.Image, mask_path: Path) -> Image.Image:
    """Overlay a red outline of the binary defect mask onto an RGB image."""
    mask = Image.open(mask_path).convert("L")
    mask = mask.resize(img.size, resample=Image.NEAREST)
    dilated = mask.filter(ImageFilter.MaxFilter(5))

    mask_arr = np.array(mask) > 0
    dilated_arr = np.array(dilated) > 0
    outline = dilated_arr & ~mask_arr

    img_arr = np.array(img)
    img_arr[outline] = [255, 0, 0]
    return Image.fromarray(img_arr)


def make_cell(item: dict, font: ImageFont.ImageFont) -> Image.Image:
    """Render one montage cell with resized image, optional red mask outline, and caption."""
    img_path = Path(item["image_path"])
    img = Image.open(img_path).convert("RGB")
    img = resize_with_aspect(img, CELL_SIZE, resample=Image.BILINEAR)

    if item["error_type"] == "missed":
        mask_path = MASKS_DIR / f"{img_path.stem}.png"
        if mask_path.exists():
            img = overlay_mask_outline(img, mask_path)

    cell = Image.new("RGB", (CELL_SIZE, CELL_SIZE + CAPTION_H), color=(24, 24, 24))
    offset_x = (CELL_SIZE - img.width) // 2
    offset_y = (CELL_SIZE - img.height) // 2
    cell.paste(img, (offset_x, offset_y))

    draw = ImageDraw.Draw(cell)
    label_text = "missed" if item["error_type"] == "missed" else "false alarm"
    caption = f"{label_text} | {item['score']:.4f}"
    text_color = (255, 110, 110) if item["error_type"] == "missed" else (255, 210, 110)
    draw.text((8, CELL_SIZE + 10), caption, fill=text_color, font=font)
    return cell


def main() -> None:
    items = load_error_items(ERRORS_CSV)
    if not items:
        raise RuntimeError(f"No error rows found in {ERRORS_CSV}")

    font = ImageFont.load_default()
    rows = math.ceil(len(items) / COLS)
    canvas_w = PADDING + COLS * (CELL_SIZE + PADDING)
    canvas_h = PADDING + rows * (CELL_SIZE + CAPTION_H + PADDING)
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(12, 12, 12))

    for idx, item in enumerate(items):
        r, c = divmod(idx, COLS)
        x = PADDING + c * (CELL_SIZE + PADDING)
        y = PADDING + r * (CELL_SIZE + CAPTION_H + PADDING)
        canvas.paste(make_cell(item, font), (x, y))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PATH, quality=95)

    n_missed = sum(1 for i in items if i["error_type"] == "missed")
    n_fa = sum(1 for i in items if i["error_type"] == "false_alarm")
    print(f"Saved montage ({n_missed} missed, {n_fa} false alarms) to {OUT_PATH.resolve()}")


if __name__ == "__main__":
    main()
