from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image
import io

from app.modules.he.calibration import detect_scale_bar

router = APIRouter()


@router.post("/detect-scale-bar")
async def detect(file: UploadFile = File(...)):
    """Suggest scale-bar candidates (original pixel coordinates). The user confirms."""
    data = await file.read()
    try:
        width, height = Image.open(io.BytesIO(data)).size
        return {"width": width, "height": height, "candidates": detect_scale_bar(data)}
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not analyse image: {exc}")
