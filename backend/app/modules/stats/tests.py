"""Step 11: group statistics.

The ANIMAL (not the cell or the image) is the unit of replication: fields/images are
averaged per animal first (``animal_level``), then groups are compared.

Test selection (``choose_test``), all overridable by the user:
  2 groups : Student t-test (normal + equal variance) / Welch t-test (normal, unequal
             variance) / Mann-Whitney U (non-normal)
  3+ groups: one-way ANOVA + Tukey / Welch ANOVA + Games-Howell / Kruskal-Wallis + Dunn
             (Holm or Bonferroni correction)

Only numpy, pandas and scipy are required.
"""
from __future__ import annotations

import itertools
import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05

TESTS_2 = {"student", "welch", "mannwhitney"}
TESTS_K = {"anova", "welch_anova", "kruskal"}
ALL_TESTS = TESTS_2 | TESTS_K

TEST_LABELS = {
    "student": "Unpaired t-test",
    "welch": "Welch t-test",
    "mannwhitney": "Mann-Whitney U",
    "anova": "One-way ANOVA + Tukey HSD",
    "welch_anova": "Welch ANOVA + Games-Howell",
    "kruskal": "Kruskal-Wallis + Dunn",
}


# --------------------------------------------------------------------------- helpers
def p_to_stars(p: float) -> str:
    """ns p>0.05, * <0.05, ** <0.01, *** <0.001, **** <0.0001."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "ns"
    if p < 0.0001:
        return "****"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def adjust_pvalues(pvals: Iterable[float], method: str = "holm") -> np.ndarray:
    """Holm (step-down) or Bonferroni adjustment; returns adjusted p in input order."""
    p = np.asarray(list(pvals), dtype=float)
    m = len(p)
    if m == 0:
        return p
    method = method.lower()
    if method == "bonferroni":
        return np.minimum(p * m, 1.0)
    if method == "holm":
        order = np.argsort(p)
        adj = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, (m - rank) * p[idx])
            adj[idx] = min(running, 1.0)
        return adj
    raise ValueError(f"unknown correction '{method}' (use 'holm' or 'bonferroni')")


def _clean(groups: dict) -> dict[str, np.ndarray]:
    out = {}
    for name, vals in groups.items():
        arr = np.asarray(list(vals), dtype=float)
        arr = arr[~np.isnan(arr)]
        out[str(name)] = arr
    return out


# --------------------------------------------------------------------------- animal level
def animal_level(
    df: pd.DataFrame,
    parameters: list[str],
    animal_col: str = "animal",
    group_col: str = "group",
    region_col: str | None = "region",
) -> pd.DataFrame:
    """Average all images/fields of one animal (per region) -> one row per animal."""
    keys = [group_col, animal_col] + ([region_col] if region_col and region_col in df.columns else [])
    return df.groupby(keys, dropna=False, as_index=False)[parameters].mean(numeric_only=True)


# --------------------------------------------------------------------------- descriptives
def descriptives(groups: dict) -> pd.DataFrame:
    """n, mean, SD, SEM, median, IQR per group."""
    rows = []
    for name, x in _clean(groups).items():
        n = len(x)
        sd = float(np.std(x, ddof=1)) if n > 1 else float("nan")
        q1, q3 = (np.percentile(x, [25, 75]) if n else (np.nan, np.nan))
        rows.append({
            "group": name,
            "n": n,
            "mean": float(np.mean(x)) if n else float("nan"),
            "sd": sd,
            "sem": sd / math.sqrt(n) if n > 1 else float("nan"),
            "median": float(np.median(x)) if n else float("nan"),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(q3 - q1),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- assumptions
def check_assumptions(groups: dict, alpha: float = ALPHA) -> dict:
    """Shapiro-Wilk per group and Levene (Brown-Forsythe, median-centred) across groups."""
    g = _clean(groups)
    shapiro = {}
    for name, x in g.items():
        if len(x) < 3:
            shapiro[name] = {"W": None, "p": None, "normal": None, "note": "n<3, cannot test"}
        elif np.ptp(x) == 0:
            shapiro[name] = {"W": None, "p": None, "normal": True, "note": "constant values"}
        else:
            w, p = stats.shapiro(x)
            shapiro[name] = {"W": float(w), "p": float(p), "normal": bool(p > alpha), "note": ""}
    # A group that cannot be tested (n<3) is treated as normal; the test choice notes this.
    normal = all(v["normal"] is not False for v in shapiro.values())

    arrays = [x for x in g.values() if len(x) >= 2]
    levene = {"W": None, "p": None, "equal_var": True}
    if len(arrays) >= 2 and any(np.ptp(x) > 0 for x in arrays):
        w, p = stats.levene(*arrays, center="median")
        levene = {"W": float(w), "p": float(p), "equal_var": bool(p > alpha)}
    return {"shapiro": shapiro, "normal": normal, "levene": levene, "equal_var": levene["equal_var"]}


def choose_test(groups: dict, assumptions: dict | None = None, alpha: float = ALPHA) -> tuple[str, str]:
    """Return (test_key, human-readable reason)."""
    g = _clean(groups)
    k = len(g)
    if k < 2:
        raise ValueError("need at least two groups")
    a = assumptions or check_assumptions(g, alpha)
    small = [n for n, x in g.items() if len(x) < 3]
    note = f" (n<3 in {', '.join(small)}: normality could not be verified, so interpret with caution)" if small else ""
    lev = a["levene"]["p"]
    lev_txt = "equal variances" if a["equal_var"] else "unequal variances"
    lev_p = "" if lev is None else f" (Levene p={lev:.3g})"
    if not a["normal"]:
        bad = [n for n, v in a["shapiro"].items() if v["normal"] is False]
        why = f"Shapiro-Wilk rejected normality in {', '.join(bad)}"
        if k == 2:
            return "mannwhitney", f"{why}; using the non-parametric Mann-Whitney U test." + note
        return "kruskal", f"{why}; using Kruskal-Wallis with Dunn post-hoc (Holm correction)." + note
    if k == 2:
        if a["equal_var"]:
            return "student", f"Data look normal with {lev_txt}{lev_p}; using the unpaired t-test." + note
        return "welch", f"Data look normal but with {lev_txt}{lev_p}; using Welch's t-test." + note
    if a["equal_var"]:
        return "anova", f"Data look normal with {lev_txt}{lev_p}; using one-way ANOVA with Tukey HSD." + note
    return "welch_anova", f"Data look normal but with {lev_txt}{lev_p}; using Welch ANOVA with Games-Howell." + note


# --------------------------------------------------------------------------- effect sizes / CIs
def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sp = math.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / sp) if sp > 0 else float("nan")


def _mean_diff_ci(a, b, equal_var: bool, conf: float = 0.95) -> tuple[float, float]:
    na, nb = len(a), len(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    diff = float(np.mean(a) - np.mean(b))
    if equal_var:
        df = na + nb - 2
        se = math.sqrt(((na - 1) * va + (nb - 1) * vb) / df * (1 / na + 1 / nb))
    else:
        se = math.sqrt(va / na + vb / nb)
        denom = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
        df = (va / na + vb / nb) ** 2 / denom if denom > 0 else na + nb - 2
    t = stats.t.ppf(0.5 + conf / 2, df)
    return diff - t * se, diff + t * se


def eta_squared_anova(arrays: list[np.ndarray]) -> float:
    allv = np.concatenate(arrays)
    grand = allv.mean()
    ss_b = sum(len(x) * (x.mean() - grand) ** 2 for x in arrays)
    ss_t = float(((allv - grand) ** 2).sum())
    return float(ss_b / ss_t) if ss_t > 0 else float("nan")


# --------------------------------------------------------------------------- post-hoc tests
def _pairs(names):
    return list(itertools.combinations(names, 2))


def posthoc_tukey(g: dict[str, np.ndarray], conf: float = 0.95) -> pd.DataFrame:
    names = list(g)
    res = stats.tukey_hsd(*[g[n] for n in names])
    ci = res.confidence_interval(confidence_level=conf)
    rows = []
    for i, j in _pairs(range(len(names))):
        rows.append({
            "group1": names[i], "group2": names[j],
            "mean_diff": float(np.mean(g[names[i]]) - np.mean(g[names[j]])),
            "p": float(res.pvalue[i, j]), "p_adj": float(res.pvalue[i, j]),  # Tukey is already family-wise
            "ci_low": float(ci.low[i, j]), "ci_high": float(ci.high[i, j]),
            "method": "Tukey HSD",
        })
    return pd.DataFrame(rows)


def posthoc_games_howell(g: dict[str, np.ndarray], conf: float = 0.95) -> pd.DataFrame:
    names = list(g)
    k = len(names)
    rows = []
    for a, b in _pairs(names):
        x, y = g[a], g[b]
        na, nb = len(x), len(y)
        va, vb = np.var(x, ddof=1), np.var(y, ddof=1)
        se2 = va / na + vb / nb
        diff = float(np.mean(x) - np.mean(y))
        if se2 <= 0:
            rows.append({"group1": a, "group2": b, "mean_diff": diff, "p": float("nan"), "p_adj": float("nan"),
                         "ci_low": float("nan"), "ci_high": float("nan"), "method": "Games-Howell"})
            continue
        df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        q = abs(diff) / math.sqrt(se2 / 2)
        p = float(stats.studentized_range.sf(q, k, df))
        q_crit = stats.studentized_range.ppf(conf, k, df)
        half = q_crit * math.sqrt(se2 / 2)
        rows.append({"group1": a, "group2": b, "mean_diff": diff, "p": p, "p_adj": p,
                     "ci_low": diff - half, "ci_high": diff + half, "method": "Games-Howell"})
    return pd.DataFrame(rows)


def posthoc_dunn(g: dict[str, np.ndarray], correction: str = "holm") -> pd.DataFrame:
    """Dunn's test on pooled ranks (with tie correction), Holm/Bonferroni adjusted."""
    names = list(g)
    allv = np.concatenate([g[n] for n in names])
    N = len(allv)
    ranks = stats.rankdata(allv)
    mean_rank, sizes, start = {}, {}, 0
    for n in names:
        m = len(g[n])
        mean_rank[n] = ranks[start:start + m].mean()
        sizes[n] = m
        start += m
    _, counts = np.unique(allv, return_counts=True)
    tie = (counts ** 3 - counts).sum() / (12 * (N - 1))
    base = N * (N + 1) / 12 - tie
    rows = []
    for a, b in _pairs(names):
        se = math.sqrt(max(base, 0) * (1 / sizes[a] + 1 / sizes[b]))
        z = (mean_rank[a] - mean_rank[b]) / se if se > 0 else float("nan")
        rows.append({"group1": a, "group2": b,
                     "mean_diff": float(np.mean(g[a]) - np.mean(g[b])),
                     "p": float(2 * stats.norm.sf(abs(z))) if not math.isnan(z) else float("nan"),
                     "ci_low": float("nan"), "ci_high": float("nan"),
                     "method": f"Dunn ({correction.capitalize()})"})
    df = pd.DataFrame(rows)
    df["p_adj"] = adjust_pvalues(df["p"].fillna(1.0), correction)
    return df


# --------------------------------------------------------------------------- main entry points
def compare_groups(
    groups: dict,
    test: str | None = None,
    alpha: float = ALPHA,
    correction: str = "holm",
) -> dict:
    """Compare groups of animal-level values.

    ``test=None`` lets the assumptions decide; pass one of ALL_TESTS to override.
    Returns a dict with the chosen test, reason, statistics, effect size, CI and pairwise table.
    """
    g = _clean(groups)
    g = {n: x for n, x in g.items() if len(x) > 0}
    k = len(g)
    if k < 2:
        raise ValueError("need at least two non-empty groups")
    too_small = [n for n, x in g.items() if len(x) < 2]
    desc = descriptives(g)
    assumptions = check_assumptions(g, alpha)

    auto_test, auto_reason = choose_test(g, assumptions, alpha)
    overridden = test is not None and test != auto_test
    chosen = test or auto_test
    if chosen not in ALL_TESTS:
        raise ValueError(f"unknown test '{chosen}'. Options: {sorted(ALL_TESTS)}")
    if (k == 2) != (chosen in TESTS_2):
        raise ValueError(f"test '{chosen}' cannot be used with {k} groups")
    reason = auto_reason if not overridden else f"User override: {TEST_LABELS[chosen]} (automatic choice was {TEST_LABELS[auto_test]}: {auto_reason})"

    result = {
        "test": chosen, "test_label": TEST_LABELS[chosen], "reason": reason, "overridden": overridden,
        "k": k, "n_total": int(sum(len(x) for x in g.values())), "n_per_group": {n: len(x) for n, x in g.items()},
        "descriptives": desc, "assumptions": assumptions,
        "statistic": float("nan"), "p": float("nan"), "df": None,
        "effect_size": float("nan"), "effect_size_name": "", "ci_low": float("nan"), "ci_high": float("nan"),
        "ci_note": "", "stars": "ns", "pairwise": pd.DataFrame(), "warning": "",
    }
    if too_small:
        result["warning"] = f"Group(s) {', '.join(too_small)} have n<2; no test could be run."
        return result

    names = list(g)
    arrs = [g[n] for n in names]

    if chosen in TESTS_2:
        a, b = arrs
        if chosen in ("student", "welch"):
            eq = chosen == "student"
            t, p = stats.ttest_ind(a, b, equal_var=eq)
            lo, hi = _mean_diff_ci(a, b, eq)
            result.update(statistic=float(t), p=float(p), effect_size=cohens_d(a, b), effect_size_name="Cohen's d",
                          ci_low=lo, ci_high=hi, ci_note=f"95% CI of mean difference ({names[0]} - {names[1]})")
        else:
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rbc = 2 * u / (len(a) * len(b)) - 1  # rank-biserial; + means the first group tends to be larger
            diffs = np.subtract.outer(a, b).ravel()
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            result.update(statistic=float(u), p=float(p), effect_size=float(rbc), effect_size_name="rank-biserial r",
                          ci_low=float(lo), ci_high=float(hi),
                          ci_note="2.5-97.5 percentile range of pairwise differences (descriptive, not a formal CI)")
        result["pairwise"] = pd.DataFrame([{
            "group1": names[0], "group2": names[1], "mean_diff": float(np.mean(a) - np.mean(b)),
            "p": result["p"], "p_adj": result["p"], "ci_low": result["ci_low"], "ci_high": result["ci_high"],
            "method": TEST_LABELS[chosen],
        }])
    elif chosen == "anova":
        f, p = stats.f_oneway(*arrs)
        result.update(statistic=float(f), p=float(p), df=(k - 1, result["n_total"] - k),
                      effect_size=eta_squared_anova(arrs), effect_size_name="eta squared",
                      ci_note="95% CIs are given per pairwise comparison (Tukey)")
        result["pairwise"] = posthoc_tukey(g)
    elif chosen == "welch_anova":
        f, p, df1, df2 = _welch_anova(arrs)
        result.update(statistic=f, p=p, df=(df1, df2), effect_size=eta_squared_anova(arrs),
                      effect_size_name="eta squared", ci_note="95% CIs are given per pairwise comparison (Games-Howell)")
        result["pairwise"] = posthoc_games_howell(g)
    else:  # kruskal
        h, p = stats.kruskal(*arrs)
        n = result["n_total"]
        eta_h = (h - k + 1) / (n - k) if n > k else float("nan")
        result.update(statistic=float(h), p=float(p), df=(k - 1,), effect_size=float(max(eta_h, 0.0)),
                      effect_size_name="eta squared (H)", ci_note="no CI for rank-based omnibus test")
        result["pairwise"] = posthoc_dunn(g, correction)

    result["stars"] = p_to_stars(result["p"])
    if not result["pairwise"].empty:
        result["pairwise"]["stars"] = result["pairwise"]["p_adj"].map(p_to_stars)
    return result


def _welch_anova(arrs: list[np.ndarray]) -> tuple[float, float, float, float]:
    k = len(arrs)
    n = np.array([len(x) for x in arrs], dtype=float)
    m = np.array([x.mean() for x in arrs])
    v = np.array([x.var(ddof=1) for x in arrs])
    if np.any(v == 0):
        return float("nan"), float("nan"), k - 1, float("nan")
    w = n / v
    mw = (w * m).sum() / w.sum()
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp
    f = a / b
    df2 = (k ** 2 - 1) / (3 * tmp)
    return float(f), float(stats.f.sf(f, k - 1, df2)), k - 1, float(df2)


def analyze_parameter(
    df: pd.DataFrame,
    parameter: str,
    group_col: str = "group",
    animal_col: str = "animal",
    region_col: str | None = "region",
    region: str | None = None,
    groups: list[str] | None = None,
    test: str | None = None,
    correction: str = "holm",
    already_animal_level: bool = False,
) -> dict:
    """One parameter (optionally one region): animal-average first, then compare groups."""
    d = df
    if region is not None and region_col and region_col in d.columns:
        d = d[d[region_col] == region]
    if not already_animal_level:
        d = animal_level(d, [parameter], animal_col, group_col, None)
    if groups:
        d = d[d[group_col].isin(groups)]
    order = groups or list(pd.unique(d[group_col]))
    data = {gname: d.loc[d[group_col] == gname, parameter].dropna().to_numpy() for gname in order}
    res = compare_groups(data, test=test, correction=correction)
    res.update(parameter=parameter, region=region if region is not None else "All")
    return res


def json_safe(obj):
    """Recursively turn numpy / pandas / NaN values into plain JSON types (NaN -> None)."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return json_safe(obj.to_dict("records"))
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def allowed_tests(k: int) -> list[str]:
    return sorted(TESTS_2) if k == 2 else sorted(TESTS_K)


def analyze_report(
    df: pd.DataFrame,
    parameters: list[str],
    group_col: str = "group",
    animal_col: str = "animal",
    region_col: str | None = "region",
    groups: list[str] | None = None,
    overrides: dict | None = None,
    correction: str = "holm",
) -> tuple[list[dict], pd.DataFrame]:
    """Every parameter, separately for every region.

    Returns (details, table):
      details - one JSON-safe dict per (region, parameter): chosen test, reason, descriptives,
                assumptions, pairwise comparisons, warnings, tests the user may switch to;
      table   - the tidy stats_results table (one row per comparison).
    ``overrides`` maps parameter or (region, parameter) -> test key.
    """
    overrides = overrides or {}
    has_region = bool(region_col and region_col in df.columns)
    regions = list(pd.unique(df[region_col].dropna())) if has_region else [None]
    details, rows = [], []
    for region in regions:
        for par in parameters:
            test = overrides.get((region, par), overrides.get(par))
            base = {"region": region if region is not None else "All", "parameter": par}
            try:
                r = analyze_parameter(df, par, group_col, animal_col, region_col, region, groups, test, correction)
            except ValueError as e:
                details.append({**base, "error": str(e), "allowed_tests": []})
                rows.append({**base, "comparison": "", "test": "", "reason": str(e)})
                continue
            npg = "; ".join(f"{k}={v}" for k, v in r["n_per_group"].items())
            pw = r["pairwise"]
            if pw.empty:
                rows.append(_row(region, par, "overall", r, r["p"], r["p"], r["ci_low"], r["ci_high"], npg))
            elif r["k"] == 2:
                x = next(pw.itertuples())
                rows.append(_row(region, par, f"{x.group1} vs {x.group2}", r, x.p, x.p_adj, x.ci_low, x.ci_high, npg))
            else:
                rows.append(_row(region, par, "omnibus", r, r["p"], r["p"], float("nan"), float("nan"), npg))
                for x in pw.itertuples():
                    rows.append(_row(region, par, f"{x.group1} vs {x.group2}", r, x.p, x.p_adj, x.ci_low, x.ci_high, npg,
                                     pairwise=True))
            details.append(json_safe({
                **base, "test": r["test"], "test_label": r["test_label"], "reason": r["reason"],
                "overridden": r["overridden"], "k": r["k"], "n_total": r["n_total"], "n_per_group": r["n_per_group"],
                "statistic": r["statistic"], "df": r["df"], "p": r["p"], "stars": r["stars"],
                "effect_size": r["effect_size"], "effect_size_name": r["effect_size_name"],
                "ci_low": r["ci_low"], "ci_high": r["ci_high"], "ci_note": r["ci_note"], "warning": r["warning"],
                "descriptives": r["descriptives"], "assumptions": r["assumptions"], "pairwise": r["pairwise"],
                "allowed_tests": allowed_tests(r["k"]),
            }))
    return details, pd.DataFrame(rows)


def analyze_all(*args, **kwargs) -> pd.DataFrame:
    """Same arguments as ``analyze_report``; returns only the tidy stats_results table.

    Columns: region, parameter, comparison, test, statistic, p, p_adj, stars,
    effect_size, effect_size_name, ci_low, ci_high, n, n_per_group, reason.
    """
    return analyze_report(*args, **kwargs)[1]


def _row(region, par, comp, r, p, padj, lo, hi, npg, pairwise=False):
    return {
        "region": region if region is not None else "All", "parameter": par, "comparison": comp,
        "test": r["test_label"], "statistic": None if pairwise else r["statistic"],
        "p": p, "p_adj": padj, "stars": p_to_stars(padj),
        "effect_size": None if pairwise else r["effect_size"], "effect_size_name": r["effect_size_name"],
        "ci_low": lo, "ci_high": hi, "n": r["n_total"], "n_per_group": npg, "reason": r["reason"],
    }
