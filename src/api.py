"""FastAPI service for wood-defect inspection and history (ONNX Runtime + PyTorch compatible)."""

import base64
import importlib.util
import mimetypes
import os
import shutil
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Annotated, Any
from uuid import UUID, uuid4

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import selectinload
from starlette.concurrency import run_in_threadpool

from .database import (
    PROJECT_ROOT,
    SessionLocal,
    check_database_connection,
    engine,
    initialize_database,
)
from .db_models import Detection, Inspection


load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_PT_MODEL_PATH = (
    PROJECT_ROOT / "runs" / "wood_yolo26n_baseline" / "weights" / "best.pt"
)
DEFAULT_ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "best.onnx"

_raw_model_path = os.getenv("WOOD_MODEL_PATH")
if _raw_model_path:
    _configured = Path(_raw_model_path).expanduser()
    MODEL_PATH = _configured if _configured.is_absolute() else PROJECT_ROOT / _configured
else:
    _has_ultralytics = importlib.util.find_spec("ultralytics") is not None
    MODEL_PATH = (
        DEFAULT_PT_MODEL_PATH
        if (_has_ultralytics and DEFAULT_PT_MODEL_PATH.is_file())
        else DEFAULT_ONNX_MODEL_PATH
    )

MODEL_VERSION = os.getenv("WOOD_MODEL_VERSION", "wood-yolo26n-baseline")
STORAGE_ROOT = PROJECT_ROOT / "data" / "inspections"
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "sample_images"
AUTO_SEED_SAMPLE_DATA = os.getenv("AUTO_SEED_SAMPLE_DATA", "false").lower() == "true"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
INFERENCE_LOCK = Lock()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES: dict[int, str] = {
    0: "dry_knot",
    1: "edge_knot",
    2: "small_knot",
    3: "sound_knot",
    4: "split",
    5: "wave",
}

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "dry_knot": (180, 83, 9),
    "edge_knot": (194, 65, 12),
    "small_knot": (21, 128, 61),
    "sound_knot": (3, 105, 161),
    "split": (185, 28, 28),
    "wave": (109, 40, 217),
}


def _allowed_origins() -> list[str]:
    configured = os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def _load_model() -> tuple[str, Any]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model weights not found at {MODEL_PATH}. "
            "Ensure models/best.onnx or configured best.pt exists."
        )
    if MODEL_PATH.suffix.lower() == ".onnx":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(MODEL_PATH),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        return ("onnx", session)

    from ultralytics import YOLO

    return ("pt", YOLO(str(MODEL_PATH)))


def _seed_sample_inspections_if_empty() -> int:
    if SessionLocal is None or not SAMPLE_IMAGES_DIR.is_dir() or not MODEL_PATH.is_file():
        return 0

    with SessionLocal() as session:
        existing = session.scalar(select(func.count()).select_from(Inspection))
        if existing and existing > 0:
            return 0

    sample_files = sorted(SAMPLE_IMAGES_DIR.glob("*.jpg"))[:6]
    inserted = 0
    for idx, sample_path in enumerate(sample_files):
        raw_bytes = sample_path.read_bytes()
        with Image.open(BytesIO(raw_bytes)) as pil_img:
            rgb_img = pil_img.convert("RGB")
        short_label = f"[Sample] wood_board_{idx + 1}.jpg"
        created_at = datetime.now(timezone.utc) - timedelta(days=5 - idx, hours=idx + 1)
        _persist_inspection(
            image=rgb_img,
            original_bytes=raw_bytes,
            original_filename=short_label,
            content_type="image/jpeg",
            confidence=0.25,
            image_size=640,
            is_sample=True,
            created_at_override=created_at,
        )
        inserted += 1
    return inserted


@asynccontextmanager
async def lifespan(_: FastAPI):
    STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
    if engine is not None:
        await run_in_threadpool(initialize_database)
    if MODEL_PATH.is_file():
        await run_in_threadpool(_load_model)
    if AUTO_SEED_SAMPLE_DATA and engine is not None and MODEL_PATH.is_file():
        await run_in_threadpool(_seed_sample_inspections_if_empty)
    yield


app = FastAPI(
    title="Wood Defect Detection API",
    description="Detects supported wood-defect classes and stores inspection history.",
    version="0.3.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _ensure_database_configured() -> None:
    if SessionLocal is None:
        raise HTTPException(
            status_code=503,
            detail="Database is not configured. Set DATABASE_URL in environment variables.",
        )


def _require_database():
    _ensure_database_configured()
    return SessionLocal()


def _letterbox(image: Image.Image, target_size: int) -> tuple[np.ndarray, float, float, float]:
    orig_w, orig_h = image.size
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - new_w) / 2.0
    pad_y = (target_size - new_h) / 2.0
    canvas.paste(resized, (int(round(pad_x)), int(round(pad_y))))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return arr, scale, pad_x, pad_y


def _nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.45,
) -> list[int]:
    if len(boxes) == 0:
        return []

    kept: list[int] = []
    for cls in np.unique(class_ids):
        cls_indices = np.where(class_ids == cls)[0]
        order = cls_indices[np.argsort(-scores[cls_indices])]
        while order.size > 0:
            i = int(order[0])
            kept.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = max(0.0, (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]))
            area_r = np.maximum(
                0.0, (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
            )
            iou = inter / (area_i + area_r - inter + 1e-6)
            order = rest[iou <= iou_threshold]

    kept.sort(key=lambda idx: float(scores[idx]), reverse=True)
    return kept


def _encode_annotated_jpeg(image: Image.Image, detections: list[dict]) -> bytes:
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    for det in detections:
        bbox = det["bbox_xyxy"]
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        color = CLASS_COLORS.get(det["class_name"], (30, 64, 175))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        tb = draw.textbbox((x1, y1), label, font=font)
        tw = tb[2] - tb[0] + 6
        th = tb[3] - tb[1] + 4
        ly = max(0.0, y1 - th)
        draw.rectangle([x1, ly, x1 + tw, ly + th], fill=color)
        draw.text((x1 + 3, ly + 2), label, fill=(255, 255, 255), font=font)

    out_buf = BytesIO()
    annotated.save(out_buf, format="JPEG", quality=90)
    return out_buf.getvalue()


def _predict(image: Image.Image, confidence: float, image_size: int) -> dict:
    backend_kind, model_obj = _load_model()
    width, height = image.size

    if backend_kind == "pt":
        np_rgb = np.asarray(image)
        np_bgr = np_rgb[:, :, ::-1]
        with INFERENCE_LOCK:
            result = model_obj.predict(
                source=np_bgr,
                imgsz=image_size,
                conf=confidence,
                device="cpu",
                verbose=False,
            )[0]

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
                    "class_name": model_obj.names[class_id],
                    "confidence": float(score),
                    "bbox_xyxy": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "bbox_normalized": {
                        "x1": x1 / width,
                        "y1": y1 / height,
                        "x2": x2 / width,
                        "y2": y2 / height,
                    },
                })

        annotated_bgr = result.plot()
        annotated_rgb = Image.fromarray(annotated_bgr[:, :, ::-1])
        buf = BytesIO()
        annotated_rgb.save(buf, format="JPEG", quality=90)
        return {
            "image_width": width,
            "image_height": height,
            "inference_ms": float(result.speed.get("inference", 0.0)),
            "detections": detections,
            "annotated_image_bytes": buf.getvalue(),
        }

    # ONNX Runtime inference path
    t0 = time.perf_counter()
    input_meta = model_obj.get_inputs()[0]
    target_size = (
        int(input_meta.shape[2])
        if len(input_meta.shape) >= 4 and isinstance(input_meta.shape[2], int)
        else 640
    )
    blob, scale, pad_x, pad_y = _letterbox(image, target_size)

    with INFERENCE_LOCK:
        outputs = model_obj.run(None, {input_meta.name: blob})

    inference_ms = (time.perf_counter() - t0) * 1000.0
    preds = np.squeeze(outputs[0], axis=0).T
    class_scores = preds[:, 4:]
    class_ids_arr = np.argmax(class_scores, axis=1)
    confidences_arr = class_scores[np.arange(len(preds)), class_ids_arr]

    mask = confidences_arr >= confidence
    filtered_preds = preds[mask]
    filtered_scores = confidences_arr[mask]
    filtered_classes = class_ids_arr[mask]

    detections = []
    if len(filtered_preds) > 0:
        cx, cy, bw, bh = (
            filtered_preds[:, 0],
            filtered_preds[:, 1],
            filtered_preds[:, 2],
            filtered_preds[:, 3],
        )
        x1 = np.clip((cx - bw / 2.0 - pad_x) / scale, 0.0, float(width))
        y1 = np.clip((cy - bh / 2.0 - pad_y) / scale, 0.0, float(height))
        x2 = np.clip((cx + bw / 2.0 - pad_x) / scale, 0.0, float(width))
        y2 = np.clip((cy + bh / 2.0 - pad_y) / scale, 0.0, float(height))
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        for idx in _nms_boxes(boxes_xyxy, filtered_scores, filtered_classes, iou_threshold=0.45):
            cid = int(filtered_classes[idx])
            score = float(filtered_scores[idx])
            bx1, by1, bx2, by2 = (float(v) for v in boxes_xyxy[idx].tolist())
            detections.append({
                "class_id": cid,
                "class_name": CLASS_NAMES.get(cid, str(cid)),
                "confidence": score,
                "bbox_xyxy": {"x1": bx1, "y1": by1, "x2": bx2, "y2": by2},
                "bbox_normalized": {
                    "x1": bx1 / width,
                    "y1": by1 / height,
                    "x2": bx2 / width,
                    "y2": by2 / height,
                },
            })

    annotated_bytes = _encode_annotated_jpeg(image, detections)
    return {
        "image_width": width,
        "image_height": height,
        "inference_ms": round(inference_ms, 2),
        "detections": detections,
        "annotated_image_bytes": annotated_bytes,
    }


def _persist_inspection(
    image: Image.Image,
    original_bytes: bytes,
    original_filename: str,
    content_type: str | None,
    confidence: float,
    image_size: int,
    is_sample: bool = False,
    created_at_override: datetime | None = None,
) -> dict:
    if SessionLocal is None:
        raise RuntimeError("DATABASE_URL is not configured")

    prediction = _predict(image, confidence, image_size)
    inspection_id = uuid4()
    inspection_dir = STORAGE_ROOT / str(inspection_id)
    inspection_dir.mkdir(parents=True, exist_ok=True)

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

    now = created_at_override or datetime.now(timezone.utc)
    record = Inspection(
        id=inspection_id,
        created_at=now,
        original_filename=Path(original_filename or "upload").name[:255],
        original_image_path=str(original_path.relative_to(PROJECT_ROOT)),
        annotated_image_path=str(annotated_path.relative_to(PROJECT_ROOT)),
        original_image_bytes=original_bytes,
        annotated_image_bytes=prediction["annotated_image_bytes"],
        is_sample=is_sample,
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
        "is_sample": inspection.is_sample,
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

    try:
        with Image.open(BytesIO(content)) as pil_img:
            image = pil_img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="File is not a readable image") from exc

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
        raw_bytes = (
            inspection.original_image_bytes
            if kind == "original"
            else inspection.annotated_image_bytes
        )
    finally:
        session.close()

    image_path = (PROJECT_ROOT / relative_path).resolve()
    if image_path.is_relative_to(STORAGE_ROOT.resolve()) and image_path.is_file():
        return FileResponse(image_path, media_type=mimetypes.guess_type(image_path.name)[0])

    if not raw_bytes:
        raise HTTPException(status_code=404, detail="Inspection image not found")

    if image_path.is_relative_to(STORAGE_ROOT.resolve()):
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(raw_bytes)
    media_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    return Response(content=raw_bytes, media_type=media_type)
