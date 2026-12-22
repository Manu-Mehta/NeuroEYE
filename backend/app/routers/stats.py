"""Step 11: group statistics API. Pure computation on tidy ROI results (no images)."""
from typing import Literal

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.modules.stats import tests as T

router = APIRouter()

MAX_ROWS = 100_000
MAX_PARAMETERS = 200


class Override(BaseModel):
    region: str
    parameter: str
    test: Literal["student", "welch", "mannwhitney", "anova", "welch_anova", "kruskal"]


class StatsRequest(BaseModel):
    rows: list[dict] = Field(max_length=MAX_ROWS)       # one per ROI: group, animal, region + parameter columns
    parameters: list[str] = Field(min_length=1, max_length=MAX_PARAMETERS)
    groups: list[str] | None = None                      # None = every group present
    correction: Literal["holm", "bonferroni"] = "holm"
    overrides: list[Override] = []
    group_col: str = "group"
    animal_col: str = "animal"
    region_col: str = "region"


@router.get("/info")
def info():
    return {"tests": T.TEST_LABELS, "two_group_tests": sorted(T.TESTS_2), "multi_group_tests": sorted(T.TESTS_K),
            "corrections": ["holm", "bonferroni"], "alpha": T.ALPHA}


@router.post("/analyze")
def analyze(req: StatsRequest):
    """Average each animal's ROIs first (animal = unit of replication), then compare groups,
    separately for every parameter and every region."""
    if not req.rows:
        raise HTTPException(status_code=422, detail="no data rows")
    df = pd.DataFrame(req.rows)
    for col in (req.group_col, req.animal_col):
        if col not in df.columns:
            raise HTTPException(status_code=422, detail=f"column '{col}' is missing")
    missing = [p for p in req.parameters if p not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"unknown parameter column(s): {', '.join(missing[:5])}")
    region_col = req.region_col if req.region_col in df.columns else None
    for p in req.parameters:
        df[p] = pd.to_numeric(df[p], errors="coerce")
    df[req.animal_col] = df[req.animal_col].astype(str).str.strip()
    dropped = int((df[req.animal_col] == "").sum())
    df = df[df[req.animal_col] != ""]
    if df.empty:
        raise HTTPException(status_code=422, detail="no rows have an animal ID")

    overrides = {(o.region, o.parameter): o.test for o in req.overrides}
    try:
        animals = T.animal_level(df, req.parameters, req.animal_col, req.group_col, region_col)
        details, table = T.analyze_report(df, req.parameters, req.group_col, req.animal_col, region_col,
                                          req.groups, overrides, req.correction)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return T.json_safe({
        "details": details,
        "results": table,
        "animal_level": animals.rename(columns={req.group_col: "group", req.animal_col: "animal"}
                                       | ({region_col: "region"} if region_col else {})),
        "n_rows": len(df), "n_animals": int(animals[req.animal_col].nunique()) if len(animals) else 0,
        "rows_without_animal": dropped, "correction": req.correction,
    })
