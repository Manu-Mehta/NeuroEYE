from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.modules import validation as V

router = APIRouter()


class Pairs(BaseModel):
    auto: list[float] = Field(max_length=1000)
    manual: list[float] = Field(max_length=1000)


class Detection(BaseModel):
    file_name: str
    auto: list[tuple[float, float]] = Field(max_length=10_000)
    manual: list[tuple[float, float]] = Field(max_length=10_000)
    max_dist_px: float = Field(gt=0)


class ValidationRequest(BaseModel):
    metrics: dict[str, Pairs] = {}
    detection: list[Detection] = Field(default=[], max_length=200)


@router.post("/analyze")
def analyze(req: ValidationRequest):
    per_image = [{"file_name": d.file_name, **V.match_points(d.auto, d.manual, d.max_dist_px)} for d in req.detection]
    overall = V.scores(*(sum(r[k] for r in per_image) for k in ("tp", "fp", "fn"))) if per_image else None
    return {"agreement": {k: V.agreement(p.auto, p.manual) for k, p in req.metrics.items()},
            "detection": {"overall": overall, "per_image": per_image}}
