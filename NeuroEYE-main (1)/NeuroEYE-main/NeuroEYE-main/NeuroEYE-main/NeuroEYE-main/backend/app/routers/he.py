import io

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image

from app.modules.he.stain import DEFAULT_BG_OD, analyze_image

router = APIRouter()


@router.post("/stain-analyze")
def stain_analyze(
    file: UploadFile = File(...),
    um_per_px: float | None = Form(None),
    bg_od_threshold: float = Form(DEFAULT_BG_OD),
    previews: bool = Form(True),
    normalize: str = Form("none"),
):
    """H&E stain intensity (hematoxylin / eosin OD, integrated OD, gray level)
    over tissue pixels. Metrics are always measured on the raw image."""
    if normalize not in ("none", "macenko"):
        raise HTTPException(status_code=422, detail="normalize must be 'none' or 'macenko'")
    if not 0.01 <= bg_od_threshold <= 1.5:
        raise HTTPException(status_code=422, detail="bg_od_threshold out of range (0.01-1.5)")
    if um_per_px is not None and um_per_px <= 0:
        raise HTTPException(status_code=422, detail="um_per_px must be > 0")
    data = file.file.read()
    try:
        img = Image.open(io.BytesIO(data))
        return analyze_image(img, um_per_px, bg_od_threshold, previews, normalize)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not analyse image: {exc}")
