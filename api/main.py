import base64
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from src.inference import InvalidImageError, InvalidModeError, PcbInspector

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

_inspector: PcbInspector | None = None


def get_inspector() -> PcbInspector:
    """Return the singleton PcbInspector instance, loading it on first access if needed."""
    global _inspector
    if _inspector is None:
        _inspector = PcbInspector()
    return _inspector


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_inspector()
    yield


app = FastAPI(title="PCB PatchCore Inspection API", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Report model readiness, default mode, and configured thresholds."""
    inspector = get_inspector()
    return {
        "status": "ok",
        "model_loaded": True,
        "default_mode": inspector.default_mode,
        "thresholds": inspector.thresholds,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    mode: str | None = Query(default=None),
) -> dict:
    """Inspect an uploaded PCB image and return raw score, verdict, latency, and heatmap PNG."""
    inspector = get_inspector()

    chosen_mode = inspector.default_mode if mode is None else mode
    if chosen_mode not in inspector.thresholds:
        valid = ", ".join(sorted(inspector.thresholds))
        raise HTTPException(
            status_code=422,
            detail=f"Invalid mode '{chosen_mode}'. Expected one of: {valid}.",
        )

    if file.content_type and not (
        file.content_type.startswith("image/")
        or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Expected an image.",
        )

    image_bytes = await file.read()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Image exceeds max size of {MAX_IMAGE_BYTES} bytes.",
        )

    t0 = time.perf_counter()
    try:
        result = inspector.predict(image_bytes, mode=chosen_mode)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except InvalidModeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "raw_score": result["raw_score"],
        "verdict": result["verdict"],
        "threshold": result["threshold"],
        "mode": result["mode"],
        "latency_ms": round(latency_ms, 2),
        "heatmap_png_base64": base64.b64encode(result["heatmap_png"]).decode("ascii"),
    }
