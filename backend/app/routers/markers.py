import io
import json

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image

from app.modules import fluo, ihc
from app.modules.he.regions import roi_mask

router = APIRouter()
MAX_PIXELS = 25_000_000


@router.post("/analyze")
def analyze(file: UploadFile = File(...), module: str = Form(...), um_per_px: float = Form(..., gt=0),
            params: str = Form("{}"), rois: str = Form("[]")):
    if module not in ("ihc", "fluo"):
        raise HTTPException(400, "module must be ihc or fluo")
    try:
        im = Image.open(io.BytesIO(file.file.read()))
        if im.width * im.height > MAX_PIXELS:
            raise HTTPException(413, "Image is too large")
        if module == "ihc" or im.mode in ("RGBA", "P"):
            im = im.convert("RGB")
        img = np.asarray(im)
        p, outlines = json.loads(params), json.loads(rois)
    except (OSError, ValueError) as e:
        raise HTTPException(400, f"Cannot read input: {e}")
    shape = img.shape[:2]
    regions = [(r["label"], roi_mask(shape, 1, 1, r["points"])) for r in outlines] or [("Whole image", np.ones(shape, bool))]
    fn = ihc.analyze if module == "ihc" else fluo.analyze
    return {"rows": [{"region": label, **fn(img, mask, um_per_px, p)} for label, mask in regions]}
