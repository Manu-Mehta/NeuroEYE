"""Step 7: pyknotic nuclei detection and percentage (H&E).

A pyknotic nucleus is shrunken, dense, round and hyperchromatic (very dark). The
detector is rule-based with user-adjustable thresholds; every enabled criterion is
checked on the per-nucleus FEATURES measured by neurons.compute_features (raw image):

  area         small:            area_um2 <= max_area_um2
  hyper        hyperchromatic:   h_rel >= min_h_rel   (hematoxylin relative to the image's median nucleus)
                                 or h_mean_od >= min_h_od (absolute OD; use for one stain batch)
  shape        round and dense:  circularity >= min_circularity and solidity >= min_solidity
  eosin        (optional) hypereosinophilic cytoplasm: ring_e_rel >= min_ring_e_rel

By default all enabled criteria must pass (or "at least N"). Nuclei cut by the image
edge cannot be judged (their size and shape are artefacts) and are reported as
"not_evaluated"; they are left out of the percentage.

Per image: pyknotic count, % pyknotic (of evaluated nuclei), pyknotic density
(per mm² of tissue) and the mean size and shape of the pyknotic nuclei.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

STATUSES = ("pyknotic", "normal", "not_evaluated")
CRITERIA = ("area", "hyper", "shape", "eosin")


@dataclass
class PyknosisRules:
    use_area: bool = True
    max_area_um2: float = 30.0          # shrunken nucleus
    use_hyper: bool = True
    hyper_basis: str = "relative"       # relative | absolute
    min_h_rel: float = 1.25             # relative: >= 1.25 x the image's median nuclear H OD
    min_h_od: float = 0.6               # absolute: mean H OD (same stain batch only)
    use_shape: bool = True
    min_circularity: float = 0.85       # round ...
    min_solidity: float = 0.9           # ... and convex (no lobes/irregular outline)
    use_eosin: bool = False             # optional: hypereosinophilic cytoplasm
    min_ring_e_rel: float = 1.3
    require_all: bool = True            # every enabled criterion, or at least `min_passed` of them
    min_passed: int = 2
    exclude_border: bool = True         # nuclei cut by the image edge are not judged

    def validate(self) -> "PyknosisRules":
        enabled = [self.use_area, self.use_hyper, self.use_shape, self.use_eosin]
        if not any(enabled):
            raise ValueError("enable at least one criterion")
        if not 1 <= self.max_area_um2 <= 500:
            raise ValueError("max_area_um2 out of range (1-500)")
        if self.hyper_basis not in ("relative", "absolute"):
            raise ValueError("hyper_basis must be 'relative' or 'absolute'")
        if not 0.5 <= self.min_h_rel <= 5:
            raise ValueError("min_h_rel out of range (0.5-5)")
        if not 0.05 <= self.min_h_od <= 3:
            raise ValueError("min_h_od out of range (0.05-3)")
        if not 0.3 <= self.min_circularity <= 1:
            raise ValueError("min_circularity out of range (0.3-1)")
        if not 0.3 <= self.min_solidity <= 1:
            raise ValueError("min_solidity out of range (0.3-1)")
        if not 0.5 <= self.min_ring_e_rel <= 10:
            raise ValueError("min_ring_e_rel out of range (0.5-10)")
        if not 1 <= self.min_passed <= sum(enabled):
            raise ValueError(f"min_passed must be between 1 and the number of enabled criteria ({sum(enabled)})")
        return self

    @classmethod
    def from_dict(cls, d: dict | None) -> "PyknosisRules":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known}).validate()


def _ge(v, t) -> bool:
    return v is not None and v >= t


def classify(rows: list[dict], rules: PyknosisRules) -> list[dict]:
    """rows: [{id, features:{...}, touches_border?}] -> [{id, status, passed, failed}].
    A missing feature fails its criterion (never flags a nucleus as pyknotic on missing data)."""
    rules.validate()
    out = []
    for row in rows:
        if rules.exclude_border and row.get("touches_border"):
            out.append({"id": row["id"], "status": "not_evaluated", "passed": [], "failed": []})
            continue
        f = row["features"]
        crit: dict[str, bool] = {}
        if rules.use_area:
            v = f.get("area_um2")
            crit["area"] = v is not None and v <= rules.max_area_um2
        if rules.use_hyper:
            crit["hyper"] = (_ge(f.get("h_rel"), rules.min_h_rel) if rules.hyper_basis == "relative"
                             else _ge(f.get("h_mean_od"), rules.min_h_od))
        if rules.use_shape:
            crit["shape"] = _ge(f.get("circularity"), rules.min_circularity) and _ge(f.get("solidity"), rules.min_solidity)
        if rules.use_eosin:
            crit["eosin"] = _ge(f.get("ring_e_rel"), rules.min_ring_e_rel)
        n_pass = sum(crit.values())
        need = len(crit) if rules.require_all else rules.min_passed
        out.append({
            "id": row["id"],
            "status": "pyknotic" if n_pass >= need else "normal",
            "passed": [c for c, ok in crit.items() if ok],
            "failed": [c for c, ok in crit.items() if not ok],
        })
    return out


def _mean(vals: list[float]) -> float | None:
    return float(np.mean(vals)) if vals else None


def summarize(statuses: list[str], features: list[dict], tissue_area_mm2: float | None) -> dict:
    """Per-image (later per-ROI) pyknosis summary. `statuses[i]` is the FINAL status (after any manual
    correction) of the nucleus whose features are `features[i]`."""
    pyk = [f for s, f in zip(statuses, features) if s == "pyknotic"]
    norm = [f for s, f in zip(statuses, features) if s == "normal"]
    evaluated = len(pyk) + len(norm)

    def col(rows, key):
        return _mean([r[key] for r in rows if r.get(key) is not None])

    return {
        "total": len(statuses), "evaluated": evaluated,
        "pyknotic_count": len(pyk), "normal_count": len(norm),
        "not_evaluated": len(statuses) - evaluated,
        "pyknotic_percent": (100.0 * len(pyk) / evaluated) if evaluated else None,
        "pyknotic_density_per_mm2": (len(pyk) / tissue_area_mm2) if tissue_area_mm2 else None,
        "pyknotic_mean_area_um2": col(pyk, "area_um2"),
        "pyknotic_mean_circularity": col(pyk, "circularity"),
        "pyknotic_mean_solidity": col(pyk, "solidity"),
        "pyknotic_mean_eccentricity": col(pyk, "eccentricity"),
        "normal_mean_area_um2": col(norm, "area_um2"),
    }
