import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from app.modules.stats import tests as T


def rng_groups(seed=0, means=(10, 10, 10), sds=(1, 1, 1), n=8):
    """Deterministic, perfectly normal-looking samples (normal quantiles) so tests never flake.
    Groups with equal mean/sd get a tiny shift so they are not identical."""
    q = stats.norm.ppf((np.arange(n) + 0.5) / n)
    return {f"G{i}": m + 0.01 * i + s * np.roll(q, i) for i, (m, s) in enumerate(zip(means, sds))}


def test_p_to_stars_thresholds():
    assert [T.p_to_stars(p) for p in (0.5, 0.05, 0.03, 0.005, 0.0005, 0.00001)] == ["ns", "ns", "*", "**", "***", "****"]


def test_holm_and_bonferroni_known_values():
    assert np.allclose(T.adjust_pvalues([0.01, 0.04, 0.03], "bonferroni"), [0.03, 0.12, 0.09])
    assert np.allclose(T.adjust_pvalues([0.01, 0.04, 0.03], "holm"), [0.03, 0.06, 0.06])


def test_descriptives_known_values():
    d = T.descriptives({"A": [1, 2, 3, 4, 5]}).iloc[0]
    assert d.n == 5 and d["mean"] == 3 and d["median"] == 3
    assert math.isclose(d["sd"], math.sqrt(2.5)) and math.isclose(d["sem"], math.sqrt(2.5) / math.sqrt(5))
    assert d["iqr"] == 2


def test_animal_is_unit_of_replication():
    df = pd.DataFrame({"group": ["C"] * 4 + ["T"] * 4, "animal": ["a1", "a1", "a2", "a2", "b1", "b1", "b2", "b2"],
                       "region": ["CA1"] * 8, "x": [1, 3, 5, 7, 2, 4, 6, 8]})
    out = T.animal_level(df, ["x"])
    assert len(out) == 4 and sorted(out["x"]) == [2, 3, 6, 7]


def test_two_group_normal_picks_ttest_and_matches_scipy():
    g = rng_groups(means=(10, 14), sds=(1, 1))
    r = T.compare_groups(g)
    assert r["test"] == "student"
    t, p = stats.ttest_ind(g["G0"], g["G1"])
    assert math.isclose(r["p"], p) and math.isclose(r["statistic"], t)
    assert r["ci_low"] < (g["G0"].mean() - g["G1"].mean()) < r["ci_high"]
    assert r["stars"] in {"***", "****"} and r["effect_size_name"] == "Cohen's d"


def test_unequal_variance_picks_welch():
    g = rng_groups(means=(10, 12), sds=(0.3, 6))
    assert T.compare_groups(g)["test"] == "welch"


def test_non_normal_picks_mannwhitney():
    r = np.random.default_rng(1)
    g = {"A": r.exponential(1, 30) ** 3, "B": r.exponential(1, 30) ** 3 + 5}
    res = T.compare_groups(g)
    assert res["test"] == "mannwhitney" and "normality" in res["reason"]


def test_three_groups_anova_tukey():
    g = rng_groups(means=(10, 10, 15))
    r = T.compare_groups(g)
    assert r["test"] == "anova"
    assert math.isclose(r["p"], stats.f_oneway(*g.values()).pvalue)
    pw = r["pairwise"].set_index(["group1", "group2"])
    assert pw.loc[("G0", "G2"), "p_adj"] < 0.001 and pw.loc[("G0", "G1"), "p_adj"] > 0.05
    assert 0 < r["effect_size"] < 1


def test_games_howell_for_unequal_variances():
    g = rng_groups(seed=5, means=(10, 10, 20), sds=(0.4, 3, 8), n=10)
    r = T.compare_groups(g)
    assert r["test"] == "welch_anova"
    assert (r["pairwise"]["method"] == "Games-Howell").all() and r["p"] < 0.05


def test_kruskal_dunn_holm():
    r_ = np.random.default_rng(2)
    g = {"A": r_.exponential(1, 25) ** 3, "B": r_.exponential(1, 25) ** 3, "C": r_.exponential(1, 25) ** 3 + 30}
    r = T.compare_groups(g)
    assert r["test"] == "kruskal"
    pw = r["pairwise"].set_index(["group1", "group2"])
    assert (pw["p_adj"] >= pw["p"] - 1e-12).all()
    assert pw.loc[("A", "C"), "p_adj"] < 0.001


def test_user_override_is_reported():
    g = rng_groups(means=(10, 14))
    r = T.compare_groups(g, test="mannwhitney")
    assert r["test"] == "mannwhitney" and r["overridden"] and "override" in r["reason"].lower()


def test_wrong_test_for_group_count_rejected():
    with pytest.raises(ValueError):
        T.compare_groups(rng_groups(), test="student")


def test_tiny_groups_do_not_crash():
    r = T.compare_groups({"A": [1.0], "B": [2.0, 3.0]})
    assert math.isnan(r["p"]) and r["warning"]


def test_analyze_all_per_region_and_parameter():
    q = stats.norm.ppf((np.arange(5) + 0.5) / 5)
    rows = []
    for region in ("CA1", "Cortex"):
        for grp, shift in (("Control", 0), ("Test 1", 5)):
            for an in range(5):
                for field in range(3):
                    rows.append({"group": grp, "animal": f"{grp}-{an}", "region": region,
                                 "pyknotic_percent": 10 + shift + q[an] + 0.1 * (field - 1),
                                 "nuclei_count": 100 + 5 * q[(an + (grp == "Test 1")) % 5]})
    out = T.analyze_all(pd.DataFrame(rows), ["pyknotic_percent", "nuclei_count"])
    assert set(out["region"]) == {"CA1", "Cortex"} and set(out["parameter"]) == {"pyknotic_percent", "nuclei_count"}
    sig = out[(out.parameter == "pyknotic_percent")]
    assert (sig["p_adj"] < 0.001).all()   # shift of 5 SD, n=5 per group
    assert (out["n"] == 10).all()   # 10 animals, not 30 fields
    assert {"test", "statistic", "p", "p_adj", "effect_size", "ci_low", "ci_high", "n"} <= set(out.columns)
