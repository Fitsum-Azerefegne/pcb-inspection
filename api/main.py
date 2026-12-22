import base64
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.db import Inspection, get_db, init_db
from src.inference import InvalidImageError, InvalidModeError, PcbInspector

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", "storage"))

_inspector: PcbInspector | None = None


def get_inspector() -> PcbInspector:
    """Return the singleton PcbInspector instance, loading it on first access if needed."""
    global _inspector
    if _inspector is None:
        _inspector = PcbInspector()
    return _inspector


def _ensure_storage_dirs() -> tuple[Path, Path]:
    images_dir = STORAGE_DIR / "images"
    heatmaps_dir = STORAGE_DIR / "heatmaps"
    images_dir.mkdir(parents=True, exist_ok=True)
    heatmaps_dir.mkdir(parents=True, exist_ok=True)
    return images_dir, heatmaps_dir


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    _ensure_storage_dirs()
    get_inspector()
    yield


app = FastAPI(title="PCB PatchCore Inspection API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ReviewRequest(BaseModel):
    decision: Literal["confirmed_defect", "false_alarm"]
    note: str | None = None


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
    db: Session = Depends(get_db),
) -> dict:
    """Inspect an uploaded PCB image, persist artifacts and DB row, and return JSON."""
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
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    images_dir, heatmaps_dir = _ensure_storage_dirs()
    uid = uuid.uuid4().hex
    orig_name = Path(file.filename or "upload.jpg").name
    image_path = images_dir / f"{uid}_{orig_name}"
    heatmap_path = heatmaps_dir / f"{uid}.png"
    image_path.write_bytes(image_bytes)
    heatmap_path.write_bytes(result["heatmap_png"])

    review_status = "pending" if result["verdict"] == "flag" else "not_required"
    row = Inspection(
        filename=orig_name,
        image_path=str(image_path),
        raw_score=result["raw_score"],
        verdict=result["verdict"],
        mode=result["mode"],
        threshold=result["threshold"],
        latency_ms=latency_ms,
        heatmap_path=str(heatmap_path),
        review_status=review_status,
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    return {
        "id": row.id,
        "raw_score": result["raw_score"],
        "verdict": result["verdict"],
        "threshold": result["threshold"],
        "mode": result["mode"],
        "latency_ms": latency_ms,
        "heatmap_png_base64": base64.b64encode(result["heatmap_png"]).decode("ascii"),
    }


@app.get("/inspections")
def list_inspections(
    status: str | None = Query(default=None),
    verdict: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[dict]:
    """List inspection records newest-first without base64 payloads."""
    query = db.query(Inspection)
    if status:
        query = query.filter(Inspection.review_status == status)
    if verdict:
        query = query.filter(Inspection.verdict == verdict)
    rows = query.order_by(Inspection.id.desc()).offset(offset).limit(limit).all()
    return [r.to_dict() for r in rows]


@app.get("/inspections/{inspection_id}")
def get_inspection(inspection_id: int, db: Session = Depends(get_db)) -> dict:
    """Fetch a single inspection record by ID."""
    row = db.get(Inspection, inspection_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return row.to_dict()


@app.get("/inspections/{inspection_id}/image")
def get_inspection_image(inspection_id: int, db: Session = Depends(get_db)):
    """Return the stored original image file for an inspection."""
    row = db.get(Inspection, inspection_id)
    if row is None or not Path(row.image_path).exists():
        raise HTTPException(status_code=404, detail="Inspection image not found.")
    return FileResponse(row.image_path)


@app.get("/inspections/{inspection_id}/heatmap")
def get_inspection_heatmap(inspection_id: int, db: Session = Depends(get_db)):
    """Return the stored heatmap PNG file for an inspection."""
    row = db.get(Inspection, inspection_id)
    if row is None or not Path(row.heatmap_path).exists():
        raise HTTPException(status_code=404, detail="Inspection heatmap not found.")
    return FileResponse(row.heatmap_path, media_type="image/png")


@app.post("/inspections/{inspection_id}/review")
def review_inspection(
    inspection_id: int,
    payload: ReviewRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Submit a human review decision for a pending flagged inspection."""
    row = db.get(Inspection, inspection_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    if row.verdict != "flag" or row.review_status != "pending":
        raise HTTPException(
            status_code=409,
            detail=(
                f"Review only allowed for flagged pending inspections "
                f"(verdict={row.verdict}, review_status={row.review_status})."
            ),
        )

    row.review_status = payload.decision
    row.reviewer_note = payload.note
    row.reviewed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(row)
    return row.to_dict()


@app.get("/stats")
def get_stats(db: Session = Depends(get_db)) -> dict:
    """Return aggregate inspection and review counts plus confirmed false alarm rate."""
    total = db.query(Inspection).count()
    flagged = db.query(Inspection).filter(Inspection.verdict == "flag").count()
    pending_reviews = (
        db.query(Inspection).filter(Inspection.review_status == "pending").count()
    )
    confirmed_defects = (
        db.query(Inspection)
        .filter(Inspection.review_status == "confirmed_defect")
        .count()
    )
    false_alarms = (
        db.query(Inspection).filter(Inspection.review_status == "false_alarm").count()
    )
    denom = confirmed_defects + false_alarms
    confirmed_false_alarm_rate = false_alarms / denom if denom > 0 else 0.0
    return {
        "total": total,
        "flagged": flagged,
        "pending_reviews": pending_reviews,
        "confirmed_defects": confirmed_defects,
        "false_alarms": false_alarms,
        "confirmed_false_alarm_rate": confirmed_false_alarm_rate,
    }
