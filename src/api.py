"""Local FastAPI service for wood-defect inspection and history."""

import base64
import mimetypes
import os
import shutil
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated
from uuid import UUID, uuid4

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import selectinload
from starlette.concurrency import run_in_threadpool
from ultralytics import YOLO

from .database import (
    PROJECT_ROOT,
    SessionLocal,
    check_database_connection,
    engine,
    initialize_database,
)
from .db_models import Detection, Inspection


load_dotenv(PROJECT_ROOT / ".env")
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "runs" / "wood_yolo26n_baseline" / "weights" / "best.pt"
)
configured_model_path = Path(
    os.getenv("WOOD_MODEL_PATH", str(DEFAULT_MODEL_PATH))
).expanduser()
MODEL_PATH = (
    configured_model_path
    if configured_model_path.is_absolute()
    else PROJECT_ROOT / configured_model_path
)
MODEL_VERSION = os.getenv("WOOD_MODEL_VERSION", "wood-yolo26n-baseline")
STORAGE_ROOT = PROJECT_ROOT / "data" / "inspections"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
INFERENCE_LOCK = Lock()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _allowed_origins() -> list[str]:
    configured = os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(_: FastAPI):
    if engine is not None:
        await run_in_threadpool(initialize_database)
    yield


app = FastAPI(
    title="Wood Defect Detection API",
    description="Detects supported wood-defect classes and stores inspection history.",
    version="0.2.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def _load_model() -> YOLO:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model weights not found at {MODEL_PATH}. "
            "Download best.pt from the Colab run to the configured model path."
        )
    return YOLO(str(MODEL_PATH))


def _ensure_database_configured() -> None:
    if SessionLocal is None:
        raise HTTPException(
            status_code=503,
            detail="Database is not configured. Set DATABASE_URL in the project .env file.",
        )


def _require_database():
    _ensure_database_configured()
    return SessionLocal()


def _predict(image: np.ndarray, confidence: float, image_size: int) -> dict:
    model = _load_model()
    with INFERENCE_LOCK:
        result = model.predict(
            source=image,
            imgsz=image_size,
            conf=confidence,
            device="cpu",
            verbose=False,
        )[0]

    height, width = image.shape[:2]
    detections = []
    boxes = result.boxes
    if boxes is not None:
        coordinates = boxes.xyxy.cpu().tolist()
        class_ids = boxes.cls.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        for xyxy, class_id_value, score in zip(coordinates, class_ids, confidences):
            class_id = int(class_id_value)
            x1, y1, x2, y2 = (float(value) for value in xyxy)
            detections.append({
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": float(score),
                "bbox_xyxy": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "bbox_normalized": {
                    "x1": x1 / width,
                    "y1": y1 / height,
                    "x2": x2 / width,
                    "y2": y2 / height,
                },
            })

    annotated = result.plot()
    encoded_ok, encoded_image = cv2.imencode(
        ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    if not encoded_ok:
        raise RuntimeError("Could not encode the annotated image")

    return {
        "image_width": width,
        "image_height": height,
        "inference_ms": float(result.speed.get("inference", 0.0)),
        "detections": detections,
        "annotated_image_bytes": encoded_image.tobytes(),
    }


def _persist_inspection(
    image: np.ndarray,
    original_bytes: bytes,
    original_filename: str,
    content_type: str | None,
    confidence: float,
    image_size: int,
) -> dict:
    if SessionLocal is None:
        raise RuntimeError("DATABASE_URL is not configured")

    prediction = _predict(image, confidence, image_size)
    inspection_id = uuid4()
    inspection_dir = STORAGE_ROOT / str(inspection_id)
    inspection_dir.mkdir(parents=True, exist_ok=False)

    extension = mimetypes.guess_extension(content_type or "")
    if extension == ".jpe":
        extension = ".jpg"
    if extension not in IMAGE_EXTENSIONS:
        extension = Path(original_filename).suffix.lower()
    if extension not in IMAGE_EXTENSIONS:
        extension = ".jpg"

    original_path = inspection_dir / f"original{extension}"
    annotated_path = inspection_dir / "annotated.jpg"
    original_path.write_bytes(original_bytes)
    annotated_path.write_bytes(prediction["annotated_image_bytes"])

    now = datetime.now(timezone.utc)
    record = Inspection(
        id=inspection_id,
        created_at=now,
        original_filename=Path(original_filename or "upload").name[:255],
        original_image_path=str(original_path.relative_to(PROJECT_ROOT)),
        annotated_image_path=str(annotated_path.relative_to(PROJECT_ROOT)),
        model_version=MODEL_VERSION,
        confidence_threshold=confidence,
        image_width=prediction["image_width"],
        image_height=prediction["image_height"],
        inference_ms=prediction["inference_ms"],
        detections=[
            Detection(
                class_id=detection["class_id"],
                class_name=detection["class_name"],
                confidence=detection["confidence"],
                x1=detection["bbox_normalized"]["x1"],
                y1=detection["bbox_normalized"]["y1"],
                x2=detection["bbox_normalized"]["x2"],
                y2=detection["bbox_normalized"]["y2"],
            )
            for detection in prediction["detections"]
        ],
    )

    try:
        with SessionLocal.begin() as session:
            session.add(record)
    except Exception:
        shutil.rmtree(inspection_dir, ignore_errors=True)
        raise

    return {
        "inspection_id": str(inspection_id),
        "created_at": now.isoformat(),
        "image_width": prediction["image_width"],
        "image_height": prediction["image_height"],
        "inference_ms": prediction["inference_ms"],
        "detections": prediction["detections"],
        "annotated_image_base64": base64.b64encode(
            prediction["annotated_image_bytes"]
        ).decode("ascii"),
    }


def _serialize_inspection(inspection: Inspection, include_detections: bool = False) -> dict:
    result = {
        "id": str(inspection.id),
        "created_at": inspection.created_at.isoformat(),
        "original_filename": inspection.original_filename,
        "model_version": inspection.model_version,
        "confidence_threshold": inspection.confidence_threshold,
        "image_width": inspection.image_width,
        "image_height": inspection.image_height,
        "inference_ms": inspection.inference_ms,
        "detection_count": len(inspection.detections),
        "original_image_url": f"/inspections/{inspection.id}/image?kind=original",
        "annotated_image_url": f"/inspections/{inspection.id}/image?kind=annotated",
    }
    if include_detections:
        result["detections"] = [
            {
                "id": detection.id,
                "class_id": detection.class_id,
                "class_name": detection.class_name,
                "confidence": detection.confidence,
                "bbox_normalized": {
                    "x1": detection.x1,
                    "y1": detection.y1,
                    "x2": detection.x2,
                    "y2": detection.y2,
                },
            }
            for detection in inspection.detections
        ]
    return result


@app.get("/health")
def health():
    database_connected = False
    if engine is not None:
        try:
            database_connected = check_database_connection()
        except SQLAlchemyError:
            database_connected = False

    return {
        "status": "ok" if MODEL_PATH.is_file() and database_connected else "degraded",
        "model_path": str(MODEL_PATH),
        "model_file_found": MODEL_PATH.is_file(),
        "model_loaded": _load_model.cache_info().currsize > 0,
        "database_configured": engine is not None,
        "database_connected": database_connected,
    }


@app.post("/predict")
async def predict(
    file: Annotated[UploadFile, File(description="A wood-board image")],
    confidence: Annotated[float, Form(gt=0, lt=1)] = 0.25,
    image_size: Annotated[int, Form(ge=32, le=2048)] = 640,
):
    _ensure_database_configured()

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload must be an image")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB upload limit")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="File is not a readable image")

    try:
        result = await run_in_threadpool(
            _persist_inspection,
            image,
            content,
            file.filename or "upload",
            file.content_type,
            confidence,
            image_size,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except SQLAlchemyError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not save inspection history. Check the PostgreSQL connection.",
        ) from error

    return {
        "filename": Path(file.filename or "upload").name,
        "confidence_threshold": confidence,
        "image_size": image_size,
        **result,
    }


@app.get("/inspections")
def list_inspections(
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    session = _require_database()
    try:
        statement = (
            select(Inspection)
            .options(selectinload(Inspection.detections))
            .order_by(Inspection.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        inspections = session.scalars(statement).all()
        return {
            "items": [_serialize_inspection(item) for item in inspections],
            "limit": limit,
            "offset": offset,
        }
    finally:
        session.close()


@app.get("/inspections/{inspection_id}")
def get_inspection(inspection_id: UUID):
    session = _require_database()
    try:
        statement = (
            select(Inspection)
            .options(selectinload(Inspection.detections))
            .where(Inspection.id == inspection_id)
        )
        inspection = session.scalar(statement)
        if inspection is None:
            raise HTTPException(status_code=404, detail="Inspection not found")
        return _serialize_inspection(inspection, include_detections=True)
    finally:
        session.close()


@app.get("/inspections/{inspection_id}/image")
def get_inspection_image(inspection_id: UUID, kind: str = Query(pattern="^(original|annotated)$")):
    session = _require_database()
    try:
        inspection = session.get(Inspection, inspection_id)
        if inspection is None:
            raise HTTPException(status_code=404, detail="Inspection not found")
        relative_path = (
            inspection.original_image_path
            if kind == "original"
            else inspection.annotated_image_path
        )
    finally:
        session.close()

    image_path = (PROJECT_ROOT / relative_path).resolve()
    if not image_path.is_relative_to(STORAGE_ROOT.resolve()) or not image_path.is_file():
        raise HTTPException(status_code=404, detail="Inspection image not found")
    return FileResponse(image_path, media_type=mimetypes.guess_type(image_path.name)[0])
