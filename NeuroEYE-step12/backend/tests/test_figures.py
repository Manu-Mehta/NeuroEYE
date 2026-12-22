import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy import stats

from app.modules.plots import figures as F
from app.modules.stats.tests import compare_groups

Q = stats.norm.ppf((np.arange(8) + 0.5) / 8)


@pytest.fixture
def df():
    rows = []
    for g, shift in (("Control", 0), ("Test 1", 3), ("Test 2", 6)):
        for region in ("CA1", "Cortex"):
            for i in range(8):
                rows.append({"group": g, "region": region, "value": 10 + shift + Q[i],
                             "pyknotic": i < 1 + shift // 2})
    return pd.DataFrame(rows)


def _pw(d):
    return compare_groups({g: x.value.values for g, x in d.groupby("group")})["pairwise"]


def _stars(fig):
    return [t.get_text() for t in fig.axes[0].texts if t.get_text() and set(t.get_text()) <= {"*"}]


@pytest.mark.parametrize("fn", [F.boxplot, F.barplot, F.violinplot])
def test_group_plots_draw_brackets_and_labels(df, fn):
    d = df[df.region == "CA1"]
    fig = fn(d, "value", pairwise=_pw(d), style=F.PlotStyle(title="T", ylabel="Area (µm²)"))
    assert len(_stars(fig)) == 3 and fig.axes[0].get_ylabel() == "Area (µm²)" and fig.axes[0].get_title() == "T"


def test_ns_brackets_hidden_unless_requested(df):
    d = df[df.region == "CA1"]
    pw = [("Control", "Test 1", 0.5), ("Control", "Test 2", 0.0005)]
    fig = F.boxplot(d, "value", pairwise=pw)
    assert [t.get_text() for t in fig.axes[0].texts] == ["***"]
    fig2 = F.boxplot(d, "value", pairwise=pw, style=F.PlotStyle(show_ns=True))
    assert sorted(t.get_text() for t in fig2.axes[0].texts) == ["***", "ns"]


def test_renamed_groups_and_custom_colours(df):
    d = df[df.region == "CA1"].assign(group=lambda x: x.group.replace({"Control": "Vehicle"}))
    fig = F.boxplot(d, "value", style=F.PlotStyle(colors={"Vehicle": "#ff0000", "Test 1": "bad-colour"}))
    assert "Vehicle" in [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert any(np.allclose(c.get_facecolor()[0][:3], (1, 0, 0)) for c in fig.axes[0].collections)


def test_group_order_follows_request(df):
    fig = F.boxplot(df[df.region == "CA1"], "value", groups=["Test 2", "Control"])
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["Test 2", "Control"]


def test_font_size_applies(df):
    fig = F.boxplot(df[df.region == "CA1"], "value", style=F.PlotStyle(title="T", font_size=20))
    assert fig.axes[0].title.get_fontsize() == 22


def test_histogram_pie_heatmap(df):
    assert F.histogram_kde(df, "value") is not None
    assert len(F.pie_normal_vs_pyknotic(df).axes) == 3
    fig = F.heatmap_region_group(df, "value")
    assert len([t for t in fig.axes[0].texts]) == 6          # 2 regions x 3 groups annotated


def test_degenerate_data_does_not_crash():
    d = pd.DataFrame({"group": ["A", "A", "B"], "value": [1.0, 1.0, np.nan]})
    for fn in (F.boxplot, F.barplot, F.violinplot, F.histogram_kde):
        assert fn(d, "value") is not None
    assert F.pie_normal_vs_pyknotic(pd.DataFrame({"group": ["A"], "pyknotic": [False]})) is not None


@pytest.mark.parametrize("fmt,magic", [("png", b"\x89PNG"), ("svg", b"<?xml"), ("pdf", b"%PDF")])
def test_export_formats(df, fmt, magic):
    data = F.figure_to_bytes(F.boxplot(df[df.region == "CA1"], "value"), fmt)
    assert data.startswith(magic)


def test_png_300_dpi(df):
    fig = F.boxplot(df[df.region == "CA1"], "value", style=F.PlotStyle(figsize=(4, 3)))
    img = Image.open(io.BytesIO(F.figure_to_bytes(fig, "png", 300)))
    assert img.size[0] >= 1100 and round(img.info["dpi"][0]) == 300


def test_bad_format_rejected(df):
    with pytest.raises(ValueError):
        F.figure_to_bytes(F.boxplot(df, "value"), "gif")
