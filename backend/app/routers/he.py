import base64
import io
import json
import os
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from app.modules.he import morphology, neurons, pipeline, pyknosis, regions, segmentation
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


# ----------------------------------------------------------------- Step 5
def _seg_params(engine, diameter_um, threshold_scale, cellprob_threshold, min_area_um2,
                max_area_um2, split_touching, adaptive, bg_od_threshold, normalize):
    try:
        return segmentation.SegParams(
            engine=engine, diameter_um=diameter_um, threshold_scale=threshold_scale,
            cellprob_threshold=cellprob_threshold, min_area_um2=min_area_um2,
            max_area_um2=max_area_um2, split_touching=split_touching, adaptive=adaptive,
            bg_od_threshold=bg_od_threshold, normalize=normalize,
        ).validate()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


def _run(fn, *args):
    try:
        return fn(*args)
    except (ValueError, OSError) as exc:      # bad parameters / unreadable image
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {exc}")


@router.get("/segmentation-engines")
def segmentation_engines():
    """Which segmentation engines this server can run."""
    cp = segmentation.cellpose_available()
    return {"classical": True, "cellpose": cp, "default": "cellpose" if cp else "classical"}


@router.post("/segment")
def segment(
    file: UploadFile = File(...),
    um_per_px: float = Form(...),                       # required: uncalibrated images are blocked
    engine: str = Form("auto"),
    diameter_um: float = Form(8.0),
    threshold_scale: float = Form(1.0),
    cellprob_threshold: float = Form(0.0),
    min_area_um2: float = Form(10.0),
    max_area_um2: float = Form(350.0),
    split_touching: bool = Form(True),
    adaptive: bool = Form(False),
    bg_od_threshold: float = Form(DEFAULT_BG_OD),
    normalize: str = Form("none"),
):
    """Segment nuclei: returns one record per nucleus (centroid, area um2, perimeter,
    equivalent diameter, mean H OD, outline) plus the total count and density."""
    p = _seg_params(engine, diameter_um, threshold_scale, cellprob_threshold, min_area_um2,
                    max_area_um2, split_touching, adaptive, bg_od_threshold, normalize)
    return _run(segmentation.segment_image, file.file.read(), um_per_px, p)


@router.post("/nucleus-at")
def nucleus_at(
    file: UploadFile = File(...),
    x: float = Form(...),                               # click position, ORIGINAL image pixels
    y: float = Form(...),
    um_per_px: float = Form(...),
    diameter_um: float = Form(8.0),
    split_touching: bool = Form(True),
):
    """Outline one nucleus at a click (manual addition of a missed nucleus)."""
    p = _seg_params("classical", diameter_um, 1.0, 0.0, 1.0, 5000.0, split_touching, False,
                    DEFAULT_BG_OD, "none")
    return _run(segmentation.nucleus_at, file.file.read(), x, y, um_per_px, p)


# ----------------------------------------------------------------- Step 6
MAX_NUCLEI = 20000
Feat = dict[str, float | None]


class NucRow(BaseModel):
    id: int
    features: Feat


class TrainRow(BaseModel):
    features: Feat
    label: Literal["neuron", "non_neuron"]


class ClassifyReq(BaseModel):
    mode: Literal["rules", "model"]
    nuclei: list[NucRow] = Field(max_length=MAX_NUCLEI)
    rules: dict | None = None                                   # mode "rules": thresholds
    training: list[TrainRow] | None = Field(default=None, max_length=MAX_NUCLEI)   # mode "model": labelled cells


class EvalReq(BaseModel):
    training: list[TrainRow] = Field(max_length=MAX_NUCLEI)
    test_fraction: float = 0.25
    seed: int = 0


@router.post("/neuron/features")
def neuron_features(
    file: UploadFile = File(...),
    um_per_px: float = Form(...),
    nuclei: str = Form(...),                  # JSON: [{id, contour: [[x, y], ...] (original px), area_um2?}]
    ring_um: float = Form(3.0),
    bg_od_threshold: float = Form(DEFAULT_BG_OD),
):
    """Per-nucleus size, stain, texture, nucleolus, shape and cytoplasm-rim features
    (all measured on the raw image)."""
    try:
        items = json.loads(nuclei)
        if not isinstance(items, list) or len(items) > MAX_NUCLEI or not all(
                isinstance(i, dict) and "id" in i and isinstance(i.get("contour", []), list) for i in items):
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=422, detail=f"nuclei must be a JSON list (max {MAX_NUCLEI}) of {{id, contour}}")
    rows, ref, warnings = _run(neurons.compute_features, file.file.read(), um_per_px, items, ring_um, bg_od_threshold)
    return {"features": rows, "ref": ref, "warnings": warnings}


@router.post("/neuron/classify")
def neuron_classify(req: ClassifyReq):
    """Classify nuclei as neuron / non_neuron by adjustable rules, or with a random forest
    trained (deterministically, on every call) from the user's labelled cells."""
    rows = [{"id": n.id, "features": n.features} for n in req.nuclei]
    if req.mode == "rules":
        def go():
            return neurons.classify_rules(rows, neurons.NeuronRules.from_dict(req.rules))
    else:
        if not req.training:
            raise HTTPException(status_code=422, detail="mode 'model' needs labelled training cells")

        def go():
            return neurons.classify_model(rows, [t.model_dump() for t in req.training])
    classes = _run(go)
    return {"mode": req.mode, "classes": classes,
            "summary": neurons.neuron_summary(classes, None)}


@router.post("/neuron/evaluate")
def neuron_evaluate(req: EvalReq):
    """Train a random forest on the labelled cells and report held-out accuracy."""
    return _run(neurons.evaluate_model, [t.model_dump() for t in req.training], req.test_fraction, req.seed)


# ----------------------------------------------------------------- Step 7
class PykRow(BaseModel):
    id: int
    features: Feat
    touches_border: bool = False


class PykReq(BaseModel):
    nuclei: list[PykRow] = Field(max_length=MAX_NUCLEI)
    rules: dict | None = None


@router.post("/pyknosis/classify")
def pyknosis_classify(req: PykReq):
    """Flag pyknotic nuclei (small + hyperchromatic + round/dense [+ hypereosinophilic cytoplasm])
    from per-nucleus features (POST /he/neuron/features). Thresholds are user-adjustable."""
    rows = [{"id": n.id, "features": n.features, "touches_border": n.touches_border} for n in req.nuclei]
    results = _run(lambda: pyknosis.classify(rows, pyknosis.PyknosisRules.from_dict(req.rules)))
    return {"results": results}


# ----------------------------------------------------------------- Step 8
class MorphRow(BaseModel):
    id: int
    cx: float                         # centroid, ORIGINAL pixels
    cy: float
    touches_border: bool = False
    area_um2: float | None = None
    perimeter_um: float | None = None
    circularity: float | None = None
    solidity: float | None = None
    aspect_ratio: float | None = None
    eccentricity: float | None = None


class MorphReq(BaseModel):
    um_per_px: float
    tissue_area_mm2: float | None = None
    exclude_border: bool = True
    nuclei: list[MorphRow] = Field(max_length=MAX_NUCLEI)


class LayerReq(BaseModel):
    points: list[list[float]] = Field(max_length=5000)      # polygon, ORIGINAL pixels
    um_per_px: float


@router.post("/morphology/summary")
def morphology_summary(req: MorphReq):
    """Nuclear shape statistics, nuclear-to-total-area ratio, nearest-neighbour crowding (Clark-Evans R)
    and fixed-bin distribution tables for histograms."""
    rows = [n.model_dump() for n in req.nuclei]
    return _run(morphology.morphology_summary, rows, req.um_per_px, req.tissue_area_mm2, req.exclude_border)


@router.post("/morphology/cell-free")
def morphology_cell_free(
    file: UploadFile = File(...),
    um_per_px: float = Form(...),
    empty_od_threshold: float = Form(DEFAULT_BG_OD),
    min_vacuole_um2: float = Form(10.0),
    max_vacuole_um2: float = Form(3000.0),
):
    """Cell-free (vacuolated / empty) area % = pale holes completely enclosed by tissue."""
    return _run(morphology.cell_free_from_bytes, file.file.read(), um_per_px, empty_od_threshold,
                min_vacuole_um2, max_vacuole_um2)


@router.post("/morphology/layer-thickness")
def morphology_layer_thickness(req: LayerReq):
    """Thickness of a hippocampal pyramidal / granule layer the user outlined (polygon in original pixels)."""
    return _run(morphology.layer_thickness, req.points, req.um_per_px)


# ----------------------------------------------------------------- Step 9
@router.post("/roi/analyze")
def roi_analyze(
    file: UploadFile = File(...),
    um_per_px: float = Form(...),
    rois: str = Form(...),                         # JSON: [{id, label, points: [[x, y], ...] (original px), whole_image?}]
    nuclei: str = Form("[]"),                      # JSON: per-nucleus rows (see regions.analyze_rois)
    bg_od_threshold: float = Form(DEFAULT_BG_OD),
    empty_od_threshold: float = Form(DEFAULT_BG_OD),
    min_vacuole_um2: float = Form(10.0),
    max_vacuole_um2: float = Form(3000.0),
    exclude_border: bool = Form(True),
):
    """Run the pipeline inside each ROI only: ROI area (mm²), tissue, stain intensity, cell-free area,
    and the count / neuron / pyknosis / morphology parameters of the nuclei whose centroid is in the ROI.
    Returns one flat, tidy row of parameters per ROI."""
    data = file.file.read()

    def go():
        return regions.analyze_rois(
            data, um_per_px, regions.parse_json_list(rois, "rois", regions.MAX_ROIS), regions.parse_nuclei(nuclei),
            bg_od_threshold, empty_od_threshold, min_vacuole_um2, max_vacuole_um2, exclude_border)

    return _run(go)


# ---------------------------------------------------------------- Step 10
def _output_dir() -> str | None:
    """Where QC images (qc/) and cached results (cache/) are written; NEUROEYE_SAVE_FILES=0 turns it off."""
    if os.environ.get("NEUROEYE_SAVE_FILES", "1") == "0":
        return None
    return os.environ.get("NEUROEYE_OUTPUT_DIR", "outputs")


@router.get("/pipeline/info")
def pipeline_info():
    """Pipeline version and code hash (recorded with results for reproducibility) and where files are saved."""
    return {"pipeline_version": pipeline.PIPELINE_VERSION, "code_hash": pipeline.CODE_HASH, "output_dir": _output_dir()}


@router.post("/pipeline/run")
def pipeline_run(
    file: UploadFile = File(...),
    um_per_px: float = Form(...),
    metadata: str = Form("{}"),               # JSON: {file_name, image_id, group, animal_id, region, magnification}
    rois: str = Form("[]"),                   # JSON: [{id, label, points: [[x, y], ...] (original px)}]; empty = whole image
    params: str = Form("{}"),                 # JSON: the pipeline parameter set (see modules/he/pipeline.py)
    include_qc: bool = Form(True),
    qc_max_side: int = Form(1600),
    use_cache: bool = Form(True),
):
    """Run the whole H&E pipeline on one image with one parameter set: per-nucleus results, per-ROI summary,
    whole-image morphology and cell-free area, and a QC overlay image (also saved to outputs/qc/)."""
    data = file.file.read()

    def go():
        try:
            meta, roi_list, par = json.loads(metadata), json.loads(rois), json.loads(params)
        except ValueError:
            raise ValueError("metadata, rois and params must be valid JSON")
        if not isinstance(meta, dict) or not isinstance(par, dict) or not isinstance(roi_list, list):
            raise ValueError("metadata and params must be JSON objects and rois a JSON list")
        res = pipeline.run_pipeline_full(data, meta, um_per_px, roi_list, par, include_qc=include_qc, qc_max_side=qc_max_side,
                                         out_dir=_output_dir(), use_cache=use_cache)
        qc = res.pop("qc_png")
        res["qc_png_base64"] = base64.b64encode(qc).decode() if qc else None
        return res

    return _run(go)
