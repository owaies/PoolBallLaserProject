import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, status, Body, Form
from pydantic import BaseModel
from backend.app.services.yolo_service import yolo_service
from backend.app.services.restoration_service import restoration_service
from backend.app.core.config import settings
from backend.app.services.image_validation import (
    ImageTooLargeError,
    InvalidImageError,
    UploadTooLargeError,
    inspect_image_bytes,
    read_limited_upload,
)

router = APIRouter(prefix="/snooker", tags=["Snooker"])
logger = logging.getLogger("backend_logger")

class BallStateSchema(BaseModel):
    id: str
    class_id: int
    class_name: str
    x: float
    y: float
    norm_x: float
    norm_y: float
    confidence: float
    color: Optional[str] = "#FFFFFF"

class TableComparePayload(BaseModel):
    before_balls: List[BallStateSchema]
    after_balls: List[BallStateSchema]
    threshold_norm: Optional[float] = 0.003

@router.post("/detect")
async def detect_snooker_photo(
    file: UploadFile = File(...),
    confidence: float = Form(0.65),
    iou: float = Form(0.45)
):
    """
    Runs YOLO inference on uploaded photo using Snooker V1 model (models/snooker/best.pt).
    """
    if not (0.10 <= confidence <= 0.95):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Confidence threshold must be between 0.10 and 0.95"
        )
    if not (0.10 <= iou <= 0.95):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="IoU threshold must be between 0.10 and 0.95"
        )

    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if ext not in valid_exts:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported file format '{ext}'. Allowed: {', '.join(valid_exts)}"
        )

    try:
        content = await read_limited_upload(file, settings.MAX_UPLOAD_SIZE)
    except UploadTooLargeError as error:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum upload size of {settings.MAX_UPLOAD_SIZE / (1024*1024):.1f}MB"
        ) from error
    except Exception as error:
        logger.error("Failed to read Snooker upload: %s", error, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error reading uploaded file contents"
        ) from error

    try:
        width, height = inspect_image_bytes(content, settings.MAX_IMAGE_PIXELS)
    except ImageTooLargeError as error:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image dimensions exceed the configured processing limit."
        ) from error
    except InvalidImageError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded file is not a valid supported image."
        ) from error

    try:
        # Temporarily ensure Snooker model is loaded
        from backend.app.core.game_manager import game_manager
        game_manager.select_game("snooker")
        yolo_service.initialize()

        detections, all_detections, annotated_url, debug_annotated_url, proc_time = yolo_service.predict_image(
            content, filename, confidence, iou
        )

        return {
            "success": True,
            "game_id": "snooker",
            "model_path": "models/snooker/best.pt",
            "image_width": width,
            "image_height": height,
            "processing_time": round(proc_time, 4),
            "detections": detections,
            "all_detections": all_detections,
            "annotated_image_url": annotated_url,
            "total_detected": len(detections)
        }
    except Exception as e:
        logger.error(f"Snooker detection failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Snooker detection failed. Please try again later."
        ) from e

@router.post("/compare-states")
def compare_table_states(payload: TableComparePayload):
    """
    Compares 'Before Shot' and 'After Shot' table states to determine displaced balls & restoration queue.
    """
    try:
        before_list = [b.dict() for b in payload.before_balls]
        after_list = [a.dict() for a in payload.after_balls]

        matched_pairs = restoration_service.spatial_match_balls(before_list, after_list)
        displaced_balls = restoration_service.detect_displaced_balls(matched_pairs, payload.threshold_norm or 0.003)
        restoration_queue = restoration_service.create_restoration_queue(displaced_balls)

        return {
            "success": True,
            "matched_pairs_count": len(matched_pairs),
            "displaced_count": len(displaced_balls),
            "restoration_queue": restoration_queue
        }
    except Exception as e:
        logger.error(f"Table state comparison failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Table state comparison failed. Please try again later."
        )
