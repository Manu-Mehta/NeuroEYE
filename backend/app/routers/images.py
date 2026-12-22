from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile

from app.io_utils import inspect_image, make_preview

router = APIRouter()


@router.post("/inspect")
async def inspect(file: UploadFile = File(...)):
    """Read an image (incl. TIFF, which browsers cannot display) and return
    its pixel dimensions plus a small PNG thumbnail."""
    data = await file.read()
    try:
        return inspect_image(data)
    except Exception as exc:  # unreadable / unsupported / too large
        raise HTTPException(status_code=422, detail=f"Could not read image: {exc}")


@router.post("/preview")
async def preview(file: UploadFile = File(...), max_size: int = Form(2000)):
    """Browser-displayable PNG preview; original size is returned in headers."""
    data = await file.read()
    try:
        png, width, height = make_preview(data, max(256, min(max_size, 4000)))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not read image: {exc}")
    return Response(
        content=png,
        media_type="image/png",
        headers={"X-Original-Width": str(width), "X-Original-Height": str(height)},
    )
