"""Step 10: the batch pipeline of the H&E module.

`run_pipeline(image, metadata, calibration, rois, params)` runs every analysis step on one image with ONE
parameter set and returns (a) a per-nucleus table and (b) a per-ROI summary table:

    segmentation (Step 5)  ->  nuclear features (Steps 6-8)  ->  neuron classification (Step 6)
    ->  pyknosis (Step 7)  ->  ROI analysis: area, stain, cell-free area, counts, neurons, pyknosis,
        morphology and crowding inside each ROI (Steps 8-9)  ->  QC overlay image

Identical parameters give identical results, so every image of a comparison can be analysed with the
same settings. Results can be cached on disk (keyed by the image, calibration, ROIs, every parameter and
a hash of the analysis code, so a changed setting or a code update never returns a stale result), and a
QC overlay PNG (nuclei coloured by class, pyknotic nuclei in red, ROI outlines) is written to
`<out_dir>/qc/`. `run_pipeline_full` returns everything (including outlines and the QC image).

The JSON layout of the parameter set is the one the web app stores:
    {"seg": {...}, "neuron": {"method": "rules"|"model", "rules": {...}}, "pyknosis": {...},
     "morph": {"exclude_border", "empty_od_threshold", "min_vacuole_um2", "max_vacuole_um2", "ring_um"},
     "use_whole_image": true, "training": [{"features": {...}, "label": "neuron"|"non_neuron"}]}
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.modules.he import morphology, neurons, pyknosis, regions, stain
from app.modules.he import segmentation as seg

PIPELINE_VERSION = "1.0"
_CODE_FILES = ("stain.py", "segmentation.py", "neurons.py", "pyknosis.py", "morphology.py", "regions.py", "pipeline.py")
CACHE_MAX_FILES = 40
MAX_TRAINING = 20000

QC_COLORS = {"neuron": (255, 138, 76), "non_neuron": (76, 201, 240), "unclassified": (63, 185, 80), "pyknotic": (248, 81, 73)}
ROI_RGB = {"Cortex": "#4cc9f0", "Hippocampus – CA1": "#f6ad55", "Hippocampus – CA2": "#ed8936", "Hippocampus – CA3": "#dd6b20",
           "Hippocampus – DG": "#f687b3", "PFC": "#68d391", "Other": "#b794f4"}


def _code_hash() -> str:
    """Short hash of the analysis code: part of every cache key, so a code change invalidates cached results."""
    h = hashlib.sha256()
    for name in _CODE_FILES:
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:12]


CODE_HASH = _code_hash()


# --------------------------------------------------------------- parameters
@dataclass
class PipelineParams:
    seg: seg.SegParams = field(default_factory=seg.SegParams)
    neuron_method: str = "rules"                                   # rules | model
    neuron_rules: neurons.NeuronRules = field(default_factory=neurons.NeuronRules)
    pyknosis: pyknosis.PyknosisRules = field(default_factory=pyknosis.PyknosisRules)
    exclude_border: bool = True                                    # morphology: leave edge-cut nuclei out of shape statistics
    empty_od_threshold: float = stain.DEFAULT_BG_OD
    min_vacuole_um2: float = 10.0
    max_vacuole_um2: float = 3000.0
    ring_um: float = 3.0                                           # cytoplasm rim width for the neuron features
    use_whole_image: bool = True                                   # analyse the whole image when no ROI is given
    training: list[dict] | None = None                             # labelled cells for neuron_method == "model"

    def validate(self) -> "PipelineParams":
        self.seg.validate()
        self.neuron_rules.validate()
        self.pyknosis.validate()
        if self.neuron_method not in ("rules", "model"):
            raise ValueError("neuron method must be 'rules' or 'model'")
        if self.neuron_method == "model" and not self.training:
            raise ValueError("neuron method 'model' needs labelled training cells")
        if self.training is not None and len(self.training) > MAX_TRAINING:
            raise ValueError(f"too many training cells (max {MAX_TRAINING})")
        if not 0.01 <= self.empty_od_threshold <= 1.5:
            raise ValueError("empty_od_threshold out of range (0.01-1.5)")
        if not 0 < self.min_vacuole_um2 < self.max_vacuole_um2 <= 1e6:
            raise ValueError("need 0 < min_vacuole_um2 < max_vacuole_um2")
        if not 0.5 <= self.ring_um <= 10:
            raise ValueError("ring_um out of range (0.5-10)")
        return self

    def to_dict(self, with_training: bool = True) -> dict:
        from dataclasses import asdict
        d = {
            "seg": asdict(self.seg),
            "neuron": {"method": self.neuron_method, "rules": asdict(self.neuron_rules)},
            "pyknosis": asdict(self.pyknosis),
            "morph": {"exclude_border": self.exclude_border, "empty_od_threshold": self.empty_od_threshold,
                      "min_vacuole_um2": self.min_vacuole_um2, "max_vacuole_um2": self.max_vacuole_um2, "ring_um": self.ring_um},
            "use_whole_image": self.use_whole_image,
        }
        if with_training and self.training:
            d["training"] = self.training
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "PipelineParams":
        d = d or {}
        neuron, morph = d.get("neuron") or {}, d.get("morph") or {}
        base = cls()
        return cls(
            seg=seg.SegParams.from_dict(d.get("seg") or {}),
            neuron_method=neuron.get("method", "rules"),
            neuron_rules=neurons.NeuronRules.from_dict(neuron.get("rules")),
            pyknosis=pyknosis.PyknosisRules.from_dict(d.get("pyknosis")),
            exclude_border=bool(morph.get("exclude_border", base.exclude_border)),
            empty_od_threshold=float(morph.get("empty_od_threshold", base.empty_od_threshold)),
            min_vacuole_um2=float(morph.get("min_vacuole_um2", base.min_vacuole_um2)),
            max_vacuole_um2=float(morph.get("max_vacuole_um2", base.max_vacuole_um2)),
            ring_um=float(morph.get("ring_um", base.ring_um)),
            use_whole_image=bool(d.get("use_whole_image", True)),
            training=d.get("training"),
        ).validate()


# ------------------------------------------------------------------ inputs
def _as_bytes(image) -> bytes:
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if isinstance(image, (str, Path)):
        return Path(image).read_bytes()
    if isinstance(image, Image.Image):
        buf = io.BytesIO()
        image.save(buf, "PNG")
        return buf.getvalue()
    raise ValueError("image must be bytes, a file path or a PIL image")


def _um_per_px(calibration) -> float:
    um = calibration.get("um_per_px") if isinstance(calibration, dict) else calibration
    if not isinstance(um, (int, float)) or isinstance(um, bool) or not um or um <= 0 or not math.isfinite(um):
        raise ValueError("calibration must give um_per_px > 0 (calibrate the image first)")
    return float(um)


def _clean_meta(m: dict | None) -> dict:
    m = m or {}
    out = {k: str(m.get(k, "") or "")[:200] for k in ("file_name", "image_id", "group", "animal_id", "region", "magnification")}
    out["file_name"] = out["file_name"] or "image"
    return out


def _clean_rois(rois) -> list[dict]:
    out = []
    for r in rois or []:
        out.append({"id": r["id"], "label": str(r.get("label", ""))[:80], "points": [[float(x), float(y)] for x, y in r["points"]],
                    "whole_image": bool(r.get("whole_image", False))})
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def cache_key(data: bytes, um_per_px: float, rois: list[dict], params: PipelineParams) -> str:
    """Everything that can change the result: image, calibration, ROIs, every parameter, the analysis code."""
    h = hashlib.sha256()
    h.update(hashlib.sha256(data).digest())
    h.update(json.dumps({"um": um_per_px, "rois": rois, "params": params.to_dict(), "code": CODE_HASH, "v": PIPELINE_VERSION},
                        sort_keys=True, default=_json_default).encode())
    return h.hexdigest()[:32]


# -------------------------------------------------------------------- cache
def _cache_get(cache_dir: Path, key: str) -> dict | None:
    f = cache_dir / f"{key}.json"
    if not f.exists():
        return None
    try:
        f.touch()
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _cache_put(cache_dir: Path, key: str, result: dict) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{key}.json").write_text(json.dumps(result, default=_json_default), encoding="utf-8")
        files = sorted(cache_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[CACHE_MAX_FILES:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass                                    # a full or read-only disk must never break an analysis


# ---------------------------------------------------------------- the analysis
def _region_label(region: str) -> str:
    return region if region in regions.REGION_LABELS else "Other"


def _compute(data: bytes, um: float, meta: dict, rois: list[dict], p: PipelineParams) -> dict:
    timings: dict[str, float] = {}
    t = time.perf_counter()

    def tick(name: str):
        nonlocal t
        now = time.perf_counter()
        timings[name] = round(now - t, 3)
        t = now

    # Step 5: nuclei
    s = seg.segment_image(data, um, p.seg)
    nuclei = s["nuclei"]
    tick("segmentation")

    # Steps 6-8: features measured on the raw image
    frows, fref, fwarn = neurons.compute_features(
        data, um, [{"id": n["id"], "contour": n["contour"], "area_um2": n["area_um2"]} for n in nuclei], p.ring_um, p.seg.bg_od_threshold)
    feats = [{k: v for k, v in r.items() if k != "id"} for r in frows]
    tick("features")

    # Step 6: neurons
    crow = [{"id": n["id"], "features": f} for n, f in zip(nuclei, feats)]
    if p.neuron_method == "rules":
        cls = neurons.classify_rules(crow, p.neuron_rules)
    else:
        cls = neurons.classify_model(crow, p.training or [])
    cls_by = {c["id"]: c for c in cls}
    tick("neurons")

    # Step 7: pyknosis
    pk = pyknosis.classify([{"id": n["id"], "features": f, "touches_border": n["touches_border"]} for n, f in zip(nuclei, feats)], p.pyknosis)
    pk_by = {c["id"]: c for c in pk}
    tick("pyknosis")

    # one record per nucleus, and the rows the ROI / morphology code reads
    records, rrows = [], []
    for n, f in zip(nuclei, feats):
        c, k = cls_by[n["id"]], pk_by[n["id"]]
        records.append({
            **n, "features": f,
            "cls": c["cls"], "cls_score": c["score"], "cls_why": ", ".join(c["passed"]),
            "pyk": k["status"], "pyk_why": ", ".join(k["passed"]),
        })
        rrows.append({
            "id": n["id"], "cx": n["cx"], "cy": n["cy"], "touches_border": n["touches_border"],
            "area_um2": f.get("area_um2") or n["area_um2"], "perimeter_um": f.get("perimeter_um") or n["perimeter_um"],
            "circularity": f.get("circularity"), "solidity": f.get("solidity"), "aspect_ratio": f.get("aspect_ratio"),
            "eccentricity": f.get("eccentricity"), "cls": c["cls"], "pyk": k["status"],
        })

    # Step 9: ROIs (the whole image when none is given)
    if rois:
        roi_defs = rois
    elif p.use_whole_image:
        roi_defs = [{"id": 0, "label": _region_label(meta["region"]), "whole_image": True,
                     "points": regions.rect_points(0, 0, s["width"], s["height"])}]
    else:
        raise ValueError("no ROI given (draw a region, or set use_whole_image to analyse the whole image)")
    roi_out = regions.analyze_rois(data, um, roi_defs, rrows, p.seg.bg_od_threshold, p.empty_od_threshold,
                                   p.min_vacuole_um2, p.max_vacuole_um2, p.exclude_border)
    member: dict[int, list[int]] = {n["id"]: [] for n in nuclei}
    for rd in roi_defs:
        for r, ok in zip(rrows, regions.nuclei_inside(rrows, rd["points"])):
            if ok:
                member[r["id"]].append(rd["id"])
    for rec in records:
        rec["rois"] = member[rec["id"]]
    tick("rois")

    # whole-image morphology and cell-free area (the same numbers as the Morphology page)
    morph = morphology.morphology_summary(rrows, um, s["tissue_area_mm2"], p.exclude_border)
    rgb, ow, oh = seg.load_analysis_rgb(data)
    sx, sy = ow / rgb.shape[1], oh / rgb.shape[0]
    cell_free = morphology.cell_free_area(rgb, um * sx, sx, sy, p.empty_od_threshold, p.min_vacuole_um2, p.max_vacuole_um2)
    tick("morphology")

    warnings = list(dict.fromkeys([*s["warnings"], *fwarn, *[w for r in roi_out["rois"] for w in r["warnings"]]]))
    params_record = p.to_dict(with_training=False)
    params_record["neuron"]["training_cells"] = len(p.training or [])
    return {
        "pipeline_version": PIPELINE_VERSION, "code_hash": CODE_HASH,
        "calibration": {"um_per_px": um}, "width": s["width"], "height": s["height"],
        "engine_used": s["engine_used"], "tissue_area_mm2": s["tissue_area_mm2"], "params": params_record,
        "nuclei": records, "rois": roi_out["rois"], "roi_defs": roi_defs,
        "image_morphology": morph, "cell_free": cell_free,
        "feature_ref": fref, "feature_warnings": fwarn, "warnings": warnings, "timings": timings,
    }


# ----------------------------------------------------------------- QC overlay
def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                   # very old Pillow
        return ImageFont.load_default()


_ASCII = {"–": "-", "—": "-", "µ": "u", "μ": "u", "²": "2", "·": "|", "×": "x", "≥": ">=", "≤": "<="}


def _ascii(text: str) -> str:
    """The built-in drawing font has no glyphs for en dashes, micro signs or superscripts: QC text is plain ASCII
    so it looks the same on every machine."""
    for a, b in _ASCII.items():
        text = text.replace(a, b)
    return text.encode("ascii", "replace").decode()


def render_qc(data: bytes, result: dict, max_side: int = 1600) -> bytes:
    """QC overlay PNG: nuclei outlined by class (orange = neuron, cyan = non-neuronal, green = not classified),
    pyknotic nuclei in thick red, ROI outlines with their region and area, and a legend with the counts."""
    rgb, ow, oh = seg.load_analysis_rgb(data, max_side)
    img = Image.fromarray(rgb).convert("RGB")
    sx, sy = ow / img.width, oh / img.height
    d = ImageDraw.Draw(img)
    lw = max(1, round(img.width / 1100))
    fnt = _font(max(12, img.width // 85))

    def px(points):
        return [(x / sx, y / sy) for x, y in points]

    for n in result["nuclei"]:
        pts = px(n["contour"])
        if len(pts) < 2:
            continue
        if n.get("pyk") == "pyknotic":
            color, w = QC_COLORS["pyknotic"], lw + 2
        else:
            color, w = QC_COLORS.get(n.get("cls") or "unclassified", QC_COLORS["unclassified"]), lw
        d.line(pts + [pts[0]], fill=color, width=w, joint="curve")
    area_by_id = {r["roi_id"]: r["roi_area_mm2"] for r in result["rois"]}
    for roi in result["roi_defs"]:
        pts = px(roi["points"])
        color = ROI_RGB.get(roi["label"], "#b794f4")
        d.line(pts + [pts[0]], fill=color, width=lw + 2, joint="curve")
        a = area_by_id.get(roi["id"])
        d.text((pts[0][0] + 6, pts[0][1] + 4), _ascii(f'{roi["label"]}{f" | {a:.3f} mm2" if a else ""}'), fill=color, font=fnt, stroke_width=2, stroke_fill=(0, 0, 0))

    nuc = result["nuclei"]
    n_neu = sum(n.get("cls") == "neuron" for n in nuc)
    n_non = sum(n.get("cls") == "non_neuron" for n in nuc)
    n_pyk = sum(n.get("pyk") == "pyknotic" for n in nuc)
    lines = [_ascii(f'{result.get("meta", {}).get("file_name", "")}   {len(nuc)} nuclei   {result["calibration"]["um_per_px"]:.4g} um/px'),
             _ascii(f"neurons {n_neu}   non-neuronal {n_non}   pyknotic {n_pyk}   engine {result['engine_used']}")]
    pad = max(6, fnt.size // 2 if hasattr(fnt, "size") else 8)
    bbox = [d.textbbox((0, 0), ln, font=fnt) for ln in lines]
    bw = max(b[2] - b[0] for b in bbox) + 2 * pad
    lh = max(b[3] - b[1] for b in bbox) + pad // 2
    bh = lh * len(lines) + 2 * pad
    y0 = img.height - bh - pad
    d.rectangle([pad, y0, pad + bw, y0 + bh], fill=(0, 0, 0))
    for i, ln in enumerate(lines):
        d.text((2 * pad, y0 + pad + i * lh), ln, fill=(255, 255, 255), font=fnt)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _safe_stem(meta: dict) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(meta["file_name"]).stem)[:80] or "image"
    return f'{stem}_{re.sub(r"[^A-Za-z0-9]+", "", meta["image_id"])[:12]}' if meta.get("image_id") else stem


# ---------------------------------------------------------------- entry points
def run_pipeline_full(image, metadata: dict | None, calibration, rois: list[dict] | None, params, *,
                      include_qc: bool = True, qc_max_side: int = 1600, out_dir: str | Path | None = None,
                      use_cache: bool = True) -> dict:
    """Run the whole pipeline on one image. With `out_dir`, the QC image goes to <out_dir>/qc/ and (if use_cache)
    results are cached in <out_dir>/cache/."""
    p = params if isinstance(params, PipelineParams) else PipelineParams.from_dict(params)
    p.validate()
    meta = _clean_meta(metadata)
    data = _as_bytes(image)
    um = _um_per_px(calibration)
    roi_list = _clean_rois(rois)
    try:
        seg.load_analysis_rgb(data)                         # decoded once here (and cached for the steps below)
    except Exception as exc:
        raise ValueError(f"could not read the image: {exc}")
    if not 64 <= qc_max_side <= 6000:
        raise ValueError("qc_max_side out of range (64-6000)")

    key = cache_key(data, um, roi_list, p)
    cache_dir = Path(out_dir) / "cache" if out_dir else None
    res = _cache_get(cache_dir, key) if (cache_dir and use_cache) else None
    cached = res is not None
    if res is None:
        res = _compute(data, um, meta, roi_list, p)
        if cache_dir and use_cache:
            _cache_put(cache_dir, key, res)
    res = dict(res)
    res.update({"meta": meta, "cached": cached, "cache_key": key, "qc_png": None, "qc_path": None})
    if include_qc:
        t = time.perf_counter()
        res["qc_png"] = render_qc(data, res, qc_max_side)
        res["timings"] = {**res["timings"], "qc": round(time.perf_counter() - t, 3)}
        if out_dir:
            f = Path(out_dir) / "qc" / f"{_safe_stem(meta)}_qc.png"
            try:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(res["qc_png"])
                res["qc_path"] = str(f)
            except OSError:
                pass
    return res


def nuclei_table(res: dict) -> list[dict]:
    """Flat per-nucleus table (no outlines): image metadata, size/shape/stain, features, class, pyknosis, regions."""
    m = res["meta"]
    label = {r["id"]: r["label"] for r in res["roi_defs"]}
    out = []
    for n in res["nuclei"]:
        out.append({
            "file_name": m["file_name"], "group": m["group"], "animal_id": m["animal_id"], "region": m["region"], "magnification": m["magnification"],
            "nucleus_id": n["id"], "cx_px": n["cx"], "cy_px": n["cy"], "area_um2": n["area_um2"], "perimeter_um": n["perimeter_um"],
            "equiv_diameter_um": n["equiv_diameter_um"], "mean_h_od": n["mean_h_od"], "touches_border": n["touches_border"],
            **{k: n["features"].get(k) for k in neurons.FEATURE_KEYS},
            "class": n["cls"], "class_score": n["cls_score"], "criteria_neuron": n["cls_why"],
            "pyknosis": n["pyk"], "criteria_pyknosis": n["pyk_why"],
            "rois": "; ".join(label[i] for i in n["rois"]),
        })
    return out


def roi_table(res: dict) -> list[dict]:
    """Per-ROI summary table (one row per region of the image)."""
    m = res["meta"]
    out = []
    for r in res["rois"]:
        row = {k: v for k, v in r.items() if k != "warnings"}
        out.append({"file_name": m["file_name"], "group": m["group"], "animal_id": m["animal_id"], "image_region": m["region"],
                    "magnification": m["magnification"], "um_per_px": res["calibration"]["um_per_px"], **row,
                    "warnings": " | ".join(r["warnings"])})
    return out


def run_pipeline(image, metadata: dict | None, calibration, rois: list[dict] | None, params, **kw) -> tuple[list[dict], list[dict]]:
    """(per-nucleus table, per-ROI summary table) for one image analysed with one parameter set."""
    res = run_pipeline_full(image, metadata, calibration, rois, params, **{"include_qc": False, **kw})
    return nuclei_table(res), roi_table(res)
