import base64
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.segmentation import segment_road_damage

router = APIRouter(prefix="/api", tags=["segmentation"])

ALLOWED_TYPES = {"image/jpeg", "image/png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def _to_base64_png(image: np.ndarray) -> str:
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise HTTPException(status_code=500, detail="Could not encode result image.")
    return base64.b64encode(buffer).decode("ascii")


@router.post("/segment")
def segment(file: Annotated[UploadFile, File()]):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415, detail="Only JPEG and PNG images are supported."
        )

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB.")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="File is not a valid image.")

    result = segment_road_damage(image)
    return {
        "crack_percent": round(result.crack_percent, 2),
        "pothole_percent": round(result.pothole_percent, 2),
        "overlay_png_base64": _to_base64_png(result.overlay),
    }
