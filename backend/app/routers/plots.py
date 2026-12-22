"""Step 12: figure rendering API. Draws with matplotlib and returns the image as base64 (PNG / SVG / PDF)."""
import base64
import re
from typing import Literal

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.modules.plots import figures as F
from app.modules.stats import tests as T

router = APIRouter()

MAX_ROWS = 100_000
MAX_NUCLEI = 300_000
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
REGION_ORDER = ["Cortex", "Hippocampus", "Hippocampus – CA1", "Hippocampus – CA2", "Hippocampus – CA3", "Hippocampus – DG", "PFC", "Other"]
MIME = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf"}


class RenderRequest(BaseModel):
    kind: Literal["box", "bar", "violin", "histogram", "pie", "heatmap"]
    fmt: Literal["png", "svg", "pdf"] = "png"
    dpi: int = Field(110, ge=50, le=600)
    # ROI-level rows (box / bar / violin / heatmap): group, animal, region + parameter columns
    rows: list[dict] = Field(default=[], max_length=MAX_ROWS)
    # nucleus-level rows (histogram / pie): group, animal, region, value (histogram) or pyknotic (pie)
    nuclei: list[dict] = Field(default=[], max_length=MAX_NUCLEI)
    parameter: str = "value"
    region: str | None = None                 # None = all regions (animal average across regions)
    groups: list[str] | None = None           # order of the groups on the plot
    colors: dict[str, str] = {}
    title: str = Field("", max_length=200)
    xlabel: str = Field("", max_length=120)
    ylabel: str = Field("", max_length=120)
    font_size: int = Field(12, ge=6, le=32)
    width_in: float = Field(6.0, ge=2, le=20)
    height_in: float = Field(5.0, ge=2, le=20)
    brackets: bool = True
    show_ns: bool = False
    test: Literal["student", "welch", "mannwhitney", "anova", "welch_anova", "kruskal"] | None = None
    correction: Literal["holm", "bonferroni"] = "holm"
    bins: int = Field(30, ge=5, le=200)


def _style(req: RenderRequest) -> F.PlotStyle:
    return F.PlotStyle(title=req.title, xlabel=req.xlabel, ylabel=req.ylabel, font_size=req.font_size,
                       colors={k: v for k, v in req.colors.items() if HEX.match(v)},
                       figsize=(req.width_in, req.height_in), show_ns=req.show_ns)


def _frame(rows: list[dict], need: list[str], what: str) -> pd.DataFrame:
    if not rows:
        raise HTTPException(status_code=422, detail=f"no {what} given")
    df = pd.DataFrame(rows)
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"missing column(s): {', '.join(missing)}")
    return df


def _prepare(req: RenderRequest) -> pd.DataFrame:
    """ROI rows with numeric parameter and a clean animal ID (rows without an animal are dropped)."""
    df = _frame(req.rows, ["group", "animal", req.parameter], "rows")
    df[req.parameter] = pd.to_numeric(df[req.parameter], errors="coerce")
    df["animal"] = df["animal"].astype(str).str.strip()
    df = df[df["animal"] != ""]
    if df.empty:
        raise HTTPException(status_code=422, detail="no rows have an animal ID")
    return df


def _animal_level(req: RenderRequest, df: pd.DataFrame) -> pd.DataFrame:
    """One value per animal, restricted to the chosen region (the heatmap keeps the region axis)."""
    has_region = "region" in df.columns
    if req.region is not None and has_region:
        df = df[df["region"] == req.region]
    if df.empty:
        raise HTTPException(status_code=422, detail="no rows for this region")
    keep = req.kind == "heatmap" and has_region
    return T.animal_level(df, [req.parameter], "animal", "group", "region" if keep else None)


@router.post("/render")
def render(req: RenderRequest):
    style = _style(req)
    info: dict = {"kind": req.kind, "warnings": []}
    try:
        if req.kind in ("box", "bar", "violin"):
            base = _prepare(req)
            data = _animal_level(req, base)
            groups = [g for g in (req.groups or list(pd.unique(data["group"]))) if g in set(data["group"])]
            pairwise = None
            if req.brackets and len(groups) >= 2:
                try:
                    r = T.analyze_parameter(base, req.parameter, "group", "animal",
                                            "region" if "region" in base.columns else None,
                                            req.region, groups, req.test, req.correction)
                    pairwise = r["pairwise"]
                    info.update(test=r["test_label"], reason=r["reason"], p=r["p"], stars=r["stars"],
                                n_per_group=r["n_per_group"], overridden=r["overridden"])
                    if r["warning"]:
                        info["warnings"].append(r["warning"])
                except ValueError as exc:
                    info["warnings"].append(f"No significance brackets: {exc}")
            fn = {"box": F.boxplot, "bar": F.barplot, "violin": F.violinplot}[req.kind]
            fig = fn(data, req.parameter, "group", groups, pairwise, style=style)
        elif req.kind == "histogram":
            df = _frame(req.nuclei, ["group", "value"], "nuclei")
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            if req.region is not None and "region" in df.columns:
                df = df[df["region"] == req.region]
            if df["value"].notna().sum() == 0:
                raise HTTPException(status_code=422, detail="no nuclei with a value for this selection")
            info["warnings"].append("Nuclei are pooled across animals: use this plot to describe distributions, not for tests.")
            fig = F.histogram_kde(df, "value", "group", req.groups, req.bins, style=style)
        elif req.kind == "pie":
            df = _frame(req.nuclei, ["group", "pyknotic"], "nuclei")
            if req.region is not None and "region" in df.columns:
                df = df[df["region"] == req.region]
            if df.empty:
                raise HTTPException(status_code=422, detail="no evaluated nuclei for this selection")
            fig = F.pie_normal_vs_pyknotic(df, "group", "pyknotic", req.groups, style=style)
        else:  # heatmap
            data = _animal_level(req, _prepare(req))
            if "region" not in data.columns:
                raise HTTPException(status_code=422, detail="the heatmap needs a 'region' column")
            fig = F.heatmap_region_group(data, req.parameter, "group", "region", req.groups, REGION_ORDER, style=style)
        raw = F.figure_to_bytes(fig, req.fmt, req.dpi)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return T.json_safe({
        "mime": MIME[req.fmt], "fmt": req.fmt, "dpi": req.dpi, "bytes": len(raw),
        "data_base64": base64.b64encode(raw).decode("ascii"), "info": info,
    })


@router.get("/info")
def info():
    return {"kinds": list(F.PLOT_KINDS), "formats": sorted(MIME), "default_colors": F.DEFAULT_COLORS}
