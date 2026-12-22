"""Step 6: neuron vs. non-neuronal classification (H&E).

Two ways to classify, both working on per-nucleus FEATURES:

1. Rule-based first pass (user-adjustable thresholds). Neurons are larger,
   paler (vesicular) nuclei with a visible nucleolus and a stained cytoplasmic
   rim; glia are smaller, darker, uniform, round nuclei. Each enabled criterion
   votes; a nucleus is a neuron if the weighted share of passed criteria reaches
   `score_threshold`.
2. Random forest trained on cells the user labelled by clicking (~50 per class),
   with a held-out accuracy report.

The backend is stateless: the model is re-trained (deterministically, fixed
seed) from the labelled cells sent with each request, so nothing is pickled or
stored on the server.

Features are measured on the RAW image (never on normalised images).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np
from scipy import ndimage as ndi
from skimage import draw, measure
from skimage import segmentation as skseg

from app.modules.he import segmentation as seg
from app.modules.he import stain

CLASSES = ("neuron", "non_neuron")
MIN_PER_CLASS = 5
RECOMMENDED_PER_CLASS = 50

FEATURE_KEYS = [
    "area_um2", "h_mean_od", "h_rel", "h_cv", "nucleolus_ratio",
    "circularity", "solidity", "eccentricity",
    "ring_e_od", "ring_h_od", "ring_e_rel", "ring_h_rel",
    # added in Step 7 (pyknosis): peak/spread of hematoxylin OD and raw grayscale intensity (0-255, dark = low)
    "h_max_od", "h_std_od", "gray_mean", "gray_min", "gray_std",
    # added in Step 8 (morphology)
    "perimeter_um", "aspect_ratio",
]
GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], np.float32)
# columns the random forest sees (ring OD absolutes are left out: they depend on staining batch)
MODEL_FEATURES = [
    "area_um2", "h_mean_od", "h_rel", "h_cv", "nucleolus_ratio",
    "circularity", "solidity", "eccentricity", "ring_e_rel", "ring_h_rel",
]


def _num(x, nd=4):
    """JSON-safe number: NaN / inf / None -> None."""
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


# ----------------------------------------------------------------- features
def features_from_array(rgb: np.ndarray, eff_um: float, sx: float, sy: float, nuclei: list[dict],
                        ring_um: float = 3.0, bg_od_threshold: float = stain.DEFAULT_BG_OD
                        ) -> tuple[list[dict], dict, list[str]]:
    """Measure every nucleus. `nuclei`: [{id, contour (original px), area_um2?}].

    Per nucleus (all from the raw image):
      area_um2          nuclear area (the Step 5 value if supplied)
      h_mean_od         mean hematoxylin OD inside the nucleus
      h_rel             h_mean_od / median h_mean_od of all nuclei sent (image-relative paleness)
      h_cv              std/mean of H OD inside (texture)
      nucleolus_ratio   brightest H spot in the nuclear interior / median H of the nucleus
      circularity, solidity, eccentricity   shape (1 = perfect circle / convex)
      ring_e_od/ring_h_od   eosin / hematoxylin OD in a rim around the nucleus (cytoplasm)
      ring_e_rel/ring_h_rel  the same relative to nucleus-free tissue
      h_max_od, h_std_od   darkest point and spread (texture) of hematoxylin OD inside the nucleus
      gray_mean, gray_min, gray_std   raw grayscale intensity inside the nucleus (0-255, dark = low)
      perimeter_um, aspect_ratio   outline length and major/minor axis ratio (>= 1; 1 = round)
    Returns (rows, reference values, warnings)."""
    warnings: list[str] = []
    ih, iw = rgb.shape[:2]
    n = len(nuclei)
    od = stain.rgb_to_od(rgb)
    inv = stain._INV.astype(np.float32)
    hc = np.clip(od @ inv[:, 0], 0, None)
    ec = np.clip(od @ inv[:, 1], 0, None)
    del od
    tissue = stain.tissue_mask(rgb, bg_od_threshold)

    # rasterise the outlines (original px -> analysis px) into a label image: label k = nuclei[k-1]
    labels = np.zeros((ih, iw), np.int32)
    for k, nu in enumerate(nuclei, 1):
        c = np.asarray(nu.get("contour") or [], float)
        filled = False
        if len(c) >= 3:
            rr, cc = draw.polygon(c[:, 1] / sy - 0.5, c[:, 0] / sx - 0.5, shape=(ih, iw))
            labels[rr, cc] = k
            filled = len(rr) > 0
        if not filled and "cx" in nu and "cy" in nu:       # tiny/degenerate outline: mark its centre pixel
            y, x = int(nu["cy"] / sy), int(nu["cx"] / sx)
            if 0 <= y < ih and 0 <= x < iw:
                labels[y, x] = k

    # cytoplasmic rim: from `gap` to `ring_um` outside each nucleus (the gap skips optical blur of the nucleus)
    gap_px = max(1, round(0.6 / eff_um))
    ring_px = max(gap_px + 2, round(ring_um / eff_um))
    inner = skseg.expand_labels(labels, distance=gap_px)
    outer = skseg.expand_labels(labels, distance=ring_px)
    ring_lab = np.where((inner == 0) & (outer > 0) & tissue, outer, 0)
    far = tissue & (outer == 0)                       # tissue away from every nucleus
    if far.sum() < 500:
        far = tissue & (labels == 0)
        warnings.append("Tissue is crowded with nuclei; the cytoplasm reference is less reliable.")
    bg_e = float(np.median(ec[far])) if far.any() else float("nan")
    bg_h = float(np.median(hc[far])) if far.any() else float("nan")
    idx = np.arange(1, n + 1)
    ring_n = np.bincount(ring_lab.ravel(), minlength=n + 1)[1:]
    ring_e = ndi.mean(ec, ring_lab, idx) if n else np.array([])
    ring_h = ndi.mean(hc, ring_lab, idx) if n else np.array([])

    hs = ndi.gaussian_filter(hc, max(0.6, 0.4 / eff_um))
    erode = max(1, round(0.8 / eff_um))
    props = {r.label: r for r in measure.regionprops(labels)}
    rows: list[dict] = []
    for k, nu in enumerate(nuclei, 1):
        row = {key: None for key in FEATURE_KEYS}
        row["id"] = nu["id"]
        r = props.get(k)
        if r is not None:
            hv = hc[r.slice][r.image]
            h_mean, h_med = float(hv.mean()), float(np.median(hv))
            interior = ndi.binary_erosion(np.pad(r.image, 1), iterations=erode)[1:-1, 1:-1]
            if interior.sum() < 3:
                interior = r.image
            raster_um2 = float(r.area) * eff_um ** 2
            perim_um = float(r.perimeter) * eff_um
            gv = rgb[r.slice][r.image].astype(np.float32) @ GRAY_WEIGHTS
            row.update({
                "h_max_od": _num(hv.max()), "h_std_od": _num(hv.std()),
                "gray_mean": _num(gv.mean(), 2), "gray_min": _num(gv.min(), 2), "gray_std": _num(gv.std(), 2),
                "area_um2": _num(nu.get("area_um2") or raster_um2, 3),
                "h_mean_od": _num(h_mean),
                "h_cv": _num(hv.std() / h_mean) if h_mean > 0 else None,
                "nucleolus_ratio": _num(hs[r.slice][interior].max() / h_med) if h_med > 0 else None,
                "perimeter_um": _num(perim_um, 3),
                "aspect_ratio": _num(r.major_axis_length / r.minor_axis_length) if r.minor_axis_length > 0 else None,
                "circularity": _num(min(1.0, 4 * math.pi * raster_um2 / perim_um ** 2)) if perim_um > 0 else None,
                "solidity": _num(r.solidity),
                "eccentricity": _num(r.eccentricity),
            })
            if ring_n[k - 1] >= 8:
                row["ring_e_od"], row["ring_h_od"] = _num(ring_e[k - 1]), _num(ring_h[k - 1])
                if bg_e > 0:
                    row["ring_e_rel"] = _num(ring_e[k - 1] / bg_e)
                row["ring_h_rel"] = _num(ring_h[k - 1] / max(bg_h, 0.02)) if math.isfinite(bg_h) else None
        rows.append(row)

    hs_valid = [r["h_mean_od"] for r in rows if r["h_mean_od"] is not None]
    h_ref = float(np.median(hs_valid)) if hs_valid else float("nan")
    if len(hs_valid) < 5:
        warnings.append("Fewer than 5 nuclei: relative paleness (h_rel) is unreliable.")
    for r in rows:
        if r["h_mean_od"] is not None and h_ref > 0:
            r["h_rel"] = _num(r["h_mean_od"] / h_ref)
    d_px = float(np.median([2 * math.sqrt(p.area / math.pi) for p in props.values()])) if props else 0.0
    if props and d_px < 10:
        warnings.append(f"Nuclei are only ~{d_px:.0f} px wide: nucleolus/texture features are unreliable at this "
                        "resolution; consider switching the nucleolus rule off.")
    ref = {"h_ref": _num(h_ref), "bg_e": _num(bg_e), "bg_h": _num(bg_h), "n": n, "ring_um": ring_um}
    return rows, ref, warnings


def compute_features(data: bytes, um_per_px: float, nuclei: list[dict], ring_um: float = 3.0,
                     bg_od_threshold: float = stain.DEFAULT_BG_OD, max_side: int = stain.ANALYSIS_MAX_SIDE):
    if not um_per_px or um_per_px <= 0:
        raise ValueError("um_per_px must be > 0 (calibrate the image first)")
    if not 0.5 <= ring_um <= 10:
        raise ValueError("ring_um out of range (0.5-10)")
    rgb, ow, oh = seg.load_analysis_rgb(data, max_side)
    sx, sy = ow / rgb.shape[1], oh / rgb.shape[0]
    return features_from_array(rgb, um_per_px * sx, sx, sy, nuclei, ring_um, bg_od_threshold)


# -------------------------------------------------------------------- rules
WEIGHTS = {"area": 2.0, "pale": 2.0, "nucleolus": 1.0, "cytoplasm": 1.0}


@dataclass
class NeuronRules:
    use_area: bool = True
    min_area_um2: float = 45.0            # neurons: larger nuclei
    use_pale: bool = True
    max_h_rel: float = 0.95               # neurons: paler than the image's typical nucleus (h_rel <= this)
    use_nucleolus: bool = True
    min_nucleolus_ratio: float = 1.5      # neurons: visible nucleolus / heterogeneous chromatin
    use_cytoplasm: bool = True
    min_ring_rel: float = 1.15            # neurons: stained cytoplasmic rim (eosinophilic or basophilic)
    score_threshold: float = 0.6          # share of (weighted) criteria that must pass

    def validate(self) -> "NeuronRules":
        if not (self.use_area or self.use_pale or self.use_nucleolus or self.use_cytoplasm):
            raise ValueError("enable at least one criterion")
        if not 1 <= self.min_area_um2 <= 2000:
            raise ValueError("min_area_um2 out of range (1-2000)")
        if not 0.1 <= self.max_h_rel <= 3:
            raise ValueError("max_h_rel out of range (0.1-3)")
        if not 0.5 <= self.min_nucleolus_ratio <= 10:
            raise ValueError("min_nucleolus_ratio out of range (0.5-10)")
        if not 0.1 <= self.min_ring_rel <= 10:
            raise ValueError("min_ring_rel out of range (0.1-10)")
        if not 0.05 <= self.score_threshold <= 1:
            raise ValueError("score_threshold out of range (0.05-1)")
        return self

    @classmethod
    def from_dict(cls, d: dict | None) -> "NeuronRules":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known}).validate()


def _ge(v, t):
    return v is not None and v >= t


def classify_rules(rows: list[dict], rules: NeuronRules) -> list[dict]:
    """rows: [{id, features:{...}}] -> [{id, cls, score, passed}]. Missing features fail their criterion."""
    rules.validate()
    out = []
    for row in rows:
        f = row["features"]
        crit: dict[str, bool] = {}
        if rules.use_area:
            crit["area"] = _ge(f.get("area_um2"), rules.min_area_um2)
        if rules.use_pale:
            v = f.get("h_rel")
            crit["pale"] = v is not None and v <= rules.max_h_rel
        if rules.use_nucleolus:
            crit["nucleolus"] = _ge(f.get("nucleolus_ratio"), rules.min_nucleolus_ratio)
        if rules.use_cytoplasm:
            vals = [f.get(k) for k in ("ring_e_rel", "ring_h_rel") if f.get(k) is not None]
            crit["cytoplasm"] = bool(vals) and max(vals) >= rules.min_ring_rel
        total = sum(WEIGHTS[c] for c in crit)
        score = sum(WEIGHTS[c] for c, ok in crit.items() if ok) / total
        out.append({
            "id": row["id"],
            "cls": "neuron" if score >= rules.score_threshold - 1e-9 else "non_neuron",
            "score": round(score, 3),
            "passed": [c for c, ok in crit.items() if ok],
        })
    return out


# ------------------------------------------------------------ random forest
def _check_training(training: list[dict]) -> np.ndarray:
    y = np.array([t["label"] for t in training])
    counts = {c: int((y == c).sum()) for c in CLASSES}
    low = [c for c, k in counts.items() if k < MIN_PER_CLASS]
    if low:
        raise ValueError(f"need at least {MIN_PER_CLASS} labelled cells per class "
                         f"(about {RECOMMENDED_PER_CLASS} recommended); have {counts}")
    return y


def _matrix(rows: list[dict]) -> np.ndarray:
    return np.array([[np.nan if r.get(k) is None else r[k] for k in MODEL_FEATURES] for r in rows], float)


def _pipeline():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0, n_jobs=1)),
    ])


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def evaluate_model(training: list[dict], test_fraction: float = 0.25, seed: int = 0) -> dict:
    """Held-out evaluation. training: [{features:{...}, label}]. A stratified share of the
    labelled cells is kept out of training and used only for the accuracy figures."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

    if not 0.1 <= test_fraction <= 0.5:
        raise ValueError("test_fraction out of range (0.1-0.5)")
    y = _check_training(training)
    X = _matrix([t["features"] for t in training])
    counts = {c: int((y == c).sum()) for c in CLASSES}
    try:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_fraction, stratify=y, random_state=seed)
    except ValueError as exc:
        raise ValueError(f"not enough labelled cells for a held-out split: {exc}")
    model = _pipeline().fit(Xtr, ytr)
    pred = model.predict(Xte)
    correct = int((pred == yte).sum())
    lo, hi = _wilson(correct, len(yte))
    prec, rec, f1, sup = precision_recall_fscore_support(yte, pred, labels=list(CLASSES), zero_division=0)

    folds = min(5, min(counts.values()))
    cv = cross_val_score(_pipeline(), X, y, scoring="accuracy",
                         cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    final = _pipeline().fit(X, y)
    imp = final.named_steps["rf"].feature_importances_
    warnings = []
    if min(counts.values()) < RECOMMENDED_PER_CLASS:
        warnings.append(f"Fewer than {RECOMMENDED_PER_CLASS} labelled cells in a class: the estimate is rough.")
    if len(yte) < 20:
        warnings.append("The held-out set has fewer than 20 cells: see the wide confidence interval.")
    if max(counts.values()) > 3 * min(counts.values()):
        warnings.append("The classes are very unbalanced; check balanced accuracy and per-class recall.")
    warnings.append("Held-out cells come from the same images as the training cells, so the figure is optimistic; "
                    "label cells from several animals and groups.")
    return {
        "n_labelled": counts,
        "n_train": len(ytr), "n_test": len(yte),
        "holdout": {
            "accuracy": round(correct / len(yte), 4),
            "accuracy_ci95": [round(lo, 4), round(hi, 4)],
            "balanced_accuracy": round(float(balanced_accuracy_score(yte, pred)), 4),
            "majority_baseline": round(float(max((yte == c).mean() for c in CLASSES)), 4),
            "per_class": {c: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4),
                              "f1": round(float(f1[i]), 4), "n": int(sup[i])} for i, c in enumerate(CLASSES)},
            "confusion": confusion_matrix(yte, pred, labels=list(CLASSES)).tolist(),   # rows = truth, cols = predicted
            "labels": list(CLASSES),
        },
        "cross_val": {"folds": folds, "accuracy_mean": round(float(cv.mean()), 4), "accuracy_sd": round(float(cv.std()), 4)},
        "feature_importance": sorted(
            [{"feature": k, "importance": round(float(v), 4)} for k, v in zip(MODEL_FEATURES, imp)],
            key=lambda d: -d["importance"]),
        "warnings": warnings,
    }


def classify_model(rows: list[dict], training: list[dict]) -> list[dict]:
    """Train on ALL labelled cells and classify `rows`. score = P(neuron)."""
    y = _check_training(training)
    model = _pipeline().fit(_matrix([t["features"] for t in training]), y)
    if not rows:
        return []
    proba = model.predict_proba(_matrix([r["features"] for r in rows]))
    ni = list(model.classes_).index("neuron")
    return [{"id": r["id"], "cls": "neuron" if p[ni] >= 0.5 else "non_neuron",
             "score": round(float(p[ni]), 3), "passed": []} for r, p in zip(rows, proba)]


# ------------------------------------------------------------------ summary
def neuron_summary(classes: list[dict], tissue_area_mm2: float | None) -> dict:
    """Neuron count and neuronal density (neurons per mm² of tissue)."""
    n_neu = sum(c["cls"] == "neuron" for c in classes)
    n_non = sum(c["cls"] == "non_neuron" for c in classes)
    total = n_neu + n_non
    return {
        "neuron_count": n_neu, "non_neuron_count": n_non,
        "percent_neurons": (100.0 * n_neu / total) if total else None,
        "neuronal_density_per_mm2": (n_neu / tissue_area_mm2) if tissue_area_mm2 else None,
    }
