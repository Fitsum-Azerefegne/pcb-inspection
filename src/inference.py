import io
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml
from anomalib.models import Patchcore
from PIL import Image, UnidentifiedImageError


class InvalidImageError(ValueError):
    """Raised when input bytes cannot be decoded as a valid image."""


class InvalidModeError(ValueError):
    """Raised when an unknown threshold operating mode is requested."""


class PcbInspector:
    """CPU PatchCore inspector loading a checkpoint once for single-image inference."""

    def __init__(self, config_path: str | Path = "configs/pcb1.yaml") -> None:
        cfg_path = Path(config_path)
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.checkpoint_path = Path(cfg["checkpoint_path"])
        self.image_size = int(cfg["image_size"])
        self.backbone = str(cfg["backbone"])
        self.default_mode = str(cfg["default_mode"])
        self.thresholds: dict[str, float] = {
            str(k): float(v) for k, v in cfg["thresholds"].items()
        }

        self.model = Patchcore.load_from_checkpoint(
            self.checkpoint_path,
            post_processor=False,
            strict=False,
            map_location="cpu",
        )
        self.model.eval()
        self._cmap = matplotlib.colormaps["jet"]

    def _render_heatmap_overlay(self, orig_img: Image.Image, anomaly_map: torch.Tensor) -> bytes:
        """Normalize raw anomaly map per image for display, resize, and blend onto orig_img."""
        amap = anomaly_map.squeeze().detach().cpu().numpy().astype(np.float32)
        amin, amax = float(amap.min()), float(amap.max())
        if amax > amin:
            norm = (amap - amin) / (amax - amin)
        else:
            norm = np.zeros_like(amap)

        norm_u8 = (norm * 255.0).clip(0, 255).astype(np.uint8)
        resized = Image.fromarray(norm_u8).resize(orig_img.size, resample=Image.BILINEAR)
        heat_rgb = (self._cmap(np.array(resized, dtype=np.float32) / 255.0)[..., :3] * 255.0).astype(
            np.float32
        )
        orig_rgb = np.array(orig_img, dtype=np.float32)
        blended = (0.55 * orig_rgb + 0.45 * heat_rgb).clip(0, 255).astype(np.uint8)

        buf = io.BytesIO()
        Image.fromarray(blended).save(buf, format="PNG")
        return buf.getvalue()

    def predict(self, image_bytes: bytes, mode: str | None = None) -> dict:
        """Run PatchCore inference on raw image bytes and return score, verdict, and PNG overlay."""
        chosen_mode = self.default_mode if mode is None else mode
        if chosen_mode not in self.thresholds:
            valid = ", ".join(sorted(self.thresholds))
            raise InvalidModeError(f"Unknown mode '{chosen_mode}'. Valid modes: {valid}")

        if not image_bytes:
            raise InvalidImageError("Empty image payload.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                opened.load()
                orig_img = opened.convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError("Input bytes are not a valid image.") from exc

        arr = np.array(orig_img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            out = self.model(tensor)

        raw_score = float(out.pred_score.squeeze().item())
        threshold = self.thresholds[chosen_mode]
        verdict = "flag" if raw_score >= threshold else "pass"
        heatmap_png = self._render_heatmap_overlay(orig_img, out.anomaly_map)

        return {
            "raw_score": raw_score,
            "verdict": verdict,
            "threshold": threshold,
            "mode": chosen_mode,
            "heatmap_png": heatmap_png,
        }
