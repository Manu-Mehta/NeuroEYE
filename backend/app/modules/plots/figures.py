"""Step 12: publication figures (matplotlib, headless) with significance brackets.

Every plot function returns a matplotlib ``Figure`` and takes a ``PlotStyle`` (title, axis labels with
units, font size, per-group colours, size). Group names are whatever labels are in the data, so renamed
groups flow through automatically. ``figure_to_bytes`` exports PNG (300 dpi), SVG or PDF.

Thread safety: matplotlib's global style state is changed only inside ``_styled`` under a lock, and no
pyplot figure registry is used, so concurrent web requests cannot interfere.
"""
from __future__ import annotations

import functools
import io
import re
import threading
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (only for rc_context / colour maps; no pyplot figures are created)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from scipy import stats  # noqa: E402

from app.modules.stats.tests import p_to_stars  # noqa: E402

DEFAULT_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D", "#BAB0AC"]
NORMAL_COLOR, PYKNOTIC_COLOR = "#54A24B", "#E45756"
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
_LOCK = threading.RLock()


@dataclass
class PlotStyle:
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""             # include units, e.g. "Nuclear area (µm²)"
    font_size: int = 12
    colors: dict = field(default_factory=dict)   # group -> "#rrggbb"; missing groups use the default cycle
    figsize: tuple = (6.0, 5.0)
    show_ns: bool = False        # also draw "ns" brackets

    def rc(self) -> dict:
        return {"font.size": self.font_size, "axes.titlesize": self.font_size + 2, "axes.labelsize": self.font_size,
                "xtick.labelsize": self.font_size, "ytick.labelsize": self.font_size, "legend.fontsize": self.font_size - 1,
                "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": True}


def _styled(fn):
    @functools.wraps(fn)
    def wrapper(*args, style: PlotStyle | None = None, **kwargs):
        style = style or PlotStyle()
        with _LOCK, plt.rc_context(style.rc()):
            return fn(*args, style=style, **kwargs)
    return wrapper


def _groups(df, group_col, groups):
    present = list(pd.unique(df[group_col].dropna()))
    if groups:
        return [g for g in groups if g in present] or list(groups)
    return present


def _color_map(order, style):
    out = {}
    for i, g in enumerate(order):
        c = style.colors.get(g)
        out[g] = c if isinstance(c, str) and _HEX.match(c) else DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
    return out


def _axes(style):
    fig = Figure(figsize=style.figsize)
    ax = fig.subplots()
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def _finish(fig, ax, style, default_x="", default_y=""):
    ax.set_title(style.title)
    ax.set_xlabel(style.xlabel or default_x)
    ax.set_ylabel(style.ylabel or default_y)
    fig.tight_layout()
    return fig


def _values(df, value_col, group_col, order):
    return {g: df.loc[df[group_col] == g, value_col].dropna().to_numpy(dtype=float) for g in order}


def _pairs_from(pairwise):
    """A DataFrame/records with group1, group2, p_adj (or p), or a list of (g1, g2, p) tuples."""
    if pairwise is None:
        return []
    if isinstance(pairwise, pd.DataFrame):
        pairwise = pairwise.to_dict("records")
    out = []
    for r in pairwise:
        if isinstance(r, dict):
            p = r.get("p_adj", r.get("p"))
            out.append((r["group1"], r["group2"], p))
        else:
            out.append(tuple(r))
    return [(a, b, p) for a, b, p in out if p is not None and not (isinstance(p, float) and np.isnan(p))]


def add_significance_brackets(ax, order, pairs, data_max, style: PlotStyle | None = None, step=0.08):
    """Stars between compared groups. ``pairs``: (group1, group2, p). 'ns' brackets only if style.show_ns."""
    show_ns = bool(style and style.show_ns)
    pos = {g: i for i, g in enumerate(order)}
    y0, y1 = ax.get_ylim()
    span = (data_max - min(y0, 0)) or 1.0
    h, gap = span * 0.02, span * step
    y = data_max + gap
    kept = []
    for g1, g2, p in pairs:
        if g1 not in pos or g2 not in pos:
            continue
        stars = p_to_stars(p)
        if stars == "ns" and not show_ns:
            continue
        kept.append((abs(pos[g1] - pos[g2]), min(pos[g1], pos[g2]), max(pos[g1], pos[g2]), stars))
    kept.sort()      # narrow brackets low, wide brackets high, so they never overlap
    fs = matplotlib.rcParams["font.size"]
    for _, a, b, stars in kept:
        ax.plot([a, a, b, b], [y, y + h, y + h, y], lw=1.2, c="black", clip_on=False)
        ax.text((a + b) / 2, y + (h * 0.5 if stars == "ns" else h * 0.1), stars, ha="center", va="bottom",
                fontsize=fs if stars == "ns" else fs + 2)
        y += gap
    ax.set_ylim(y0, max(y1, y + gap * 0.3))


def _scatter_points(ax, vals, order, colors, size=28):
    rng = np.random.default_rng(0)
    for i, g in enumerate(order):
        v = vals[g]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=size, color=colors[g], edgecolor="black", lw=0.6, zorder=3)


def _top(vals, extra=()):
    tops = [v.max() for v in vals.values() if len(v)] + list(extra)
    return max(tops) if tops else 1.0


# --------------------------------------------------------------------------- group plots
@_styled
def boxplot(df, value_col, group_col="group", groups=None, pairwise=None, *, style: PlotStyle):
    """Box-and-whisker + individual points + significance brackets (main plot per parameter)."""
    order = _groups(df, group_col, groups)
    colors = _color_map(order, style)
    vals = _values(df, value_col, group_col, order)
    fig, ax = _axes(style)
    usable = [i for i, g in enumerate(order) if len(vals[g])]
    if usable:
        bp = ax.boxplot([vals[order[i]] for i in usable], positions=usable, widths=0.55, patch_artist=True,
                        showfliers=False, medianprops={"color": "black", "lw": 1.5})
        for patch, i in zip(bp["boxes"], usable):
            patch.set_facecolor(colors[order[i]]); patch.set_alpha(0.45); patch.set_edgecolor("black")
    _scatter_points(ax, vals, order, colors)
    ax.set_xticks(range(len(order)), order)
    add_significance_brackets(ax, order, _pairs_from(pairwise), _top(vals), style)
    return _finish(fig, ax, style, default_y=value_col)


@_styled
def barplot(df, value_col, group_col="group", groups=None, pairwise=None, *, style: PlotStyle):
    """Mean ± SEM bars with individual dots."""
    order = _groups(df, group_col, groups)
    colors = _color_map(order, style)
    vals = _values(df, value_col, group_col, order)
    fig, ax = _axes(style)
    means = [v.mean() if len(v) else np.nan for v in vals.values()]
    sems = [stats.sem(v) if len(v) > 1 else 0 for v in vals.values()]
    ax.bar(range(len(order)), means, yerr=sems, capsize=5, color=[colors[g] for g in order], alpha=0.6,
           edgecolor="black", width=0.6)
    _scatter_points(ax, vals, order, colors)
    ax.set_xticks(range(len(order)), order)
    extra = [m + s for m, s in zip(means, sems) if not np.isnan(m)]
    add_significance_brackets(ax, order, _pairs_from(pairwise), _top(vals, extra), style)
    return _finish(fig, ax, style, default_y=f"{value_col} (mean ± SEM)")


@_styled
def violinplot(df, value_col, group_col="group", groups=None, pairwise=None, *, style: PlotStyle):
    order = _groups(df, group_col, groups)
    colors = _color_map(order, style)
    vals = _values(df, value_col, group_col, order)
    fig, ax = _axes(style)
    usable = [i for i, g in enumerate(order) if len(vals[g]) > 1 and np.ptp(vals[g]) > 0]
    if usable:
        parts = ax.violinplot([vals[order[i]] for i in usable], positions=usable, showmedians=True, widths=0.8)
        for body, i in zip(parts["bodies"], usable):
            body.set_facecolor(colors[order[i]]); body.set_alpha(0.5); body.set_edgecolor("black")
        for key in ("cbars", "cmins", "cmaxes", "cmedians"):
            parts[key].set_color("black")
    _scatter_points(ax, vals, order, colors, size=22)
    ax.set_xticks(range(len(order)), order)
    add_significance_brackets(ax, order, _pairs_from(pairwise), _top(vals), style)
    return _finish(fig, ax, style, default_y=value_col)


# --------------------------------------------------------------------------- distributions
@_styled
def histogram_kde(df, value_col, group_col="group", groups=None, bins=30, *, style: PlotStyle):
    """Overlaid density histograms + KDE curve per group (e.g. nuclear area or intensity)."""
    order = _groups(df, group_col, groups)
    colors = _color_map(order, style)
    vals = _values(df, value_col, group_col, order)
    fig, ax = _axes(style)
    pooled = [v for v in vals.values() if len(v)]
    allv = np.concatenate(pooled) if pooled else np.array([0.0, 1.0])
    if np.ptp(allv) == 0:
        allv = np.array([allv[0] - 0.5, allv[0] + 0.5])
    # clip the display range to the 0.5-99.5 percentiles so a few outliers do not squash the plot
    lo, hi = np.percentile(allv, [0.5, 99.5]) if len(allv) > 20 else (allv.min(), allv.max())
    edges = np.linspace(lo, hi, int(bins) + 1)
    xs = np.linspace(lo, hi, 300)
    for g in order:
        v = vals[g]
        if len(v) == 0:
            continue
        ax.hist(np.clip(v, lo, hi), bins=edges, density=True, alpha=0.3, color=colors[g], label=f"{g} (n={len(v)})")
        if len(v) > 2 and np.ptp(v) > 0:
            try:
                ax.plot(xs, stats.gaussian_kde(v)(xs), color=colors[g], lw=2)
            except np.linalg.LinAlgError:
                pass
    ax.legend(frameon=False)
    return _finish(fig, ax, style, default_x=value_col, default_y="Density")


@_styled
def pie_normal_vs_pyknotic(df, group_col="group", pyknotic_col="pyknotic", groups=None, *, style: PlotStyle):
    """One pie per group: normal vs pyknotic nuclei (``pyknotic_col`` is a bool per nucleus)."""
    order = _groups(df, group_col, groups)
    n = max(len(order), 1)
    w, h = style.figsize
    fig = Figure(figsize=(max(w, 3.2 * n), h))
    axes = np.atleast_1d(fig.subplots(1, n, squeeze=False)[0])
    for ax, g in zip(axes, order):
        flag = df.loc[df[group_col] == g, pyknotic_col].astype(bool)
        npk, nnorm = int(flag.sum()), int((~flag).sum())
        if npk + nnorm == 0:
            ax.axis("off"); ax.set_title(f"{g}\n(no nuclei)"); continue
        ax.pie([nnorm, npk], labels=["Normal", "Pyknotic"], colors=[NORMAL_COLOR, PYKNOTIC_COLOR], autopct="%1.1f%%",
               startangle=90, counterclock=False, wedgeprops={"edgecolor": "white"})
        ax.set_title(f"{g}\n(n={npk + nnorm})")
    if style.title:
        fig.suptitle(style.title)
    fig.tight_layout()
    return fig


@_styled
def heatmap_region_group(df, value_col, group_col="group", region_col="region", groups=None, region_order=None,
                         *, style: PlotStyle, cmap="viridis", annotate=True):
    """Region x group heatmap of the mean of ``value_col`` (e.g. % pyknotic); pass animal-level data."""
    order = _groups(df, group_col, groups)
    pivot = df.pivot_table(index=region_col, columns=group_col, values=value_col, aggfunc="mean").reindex(columns=order)
    if region_order:
        pivot = pivot.reindex([r for r in region_order if r in pivot.index] + [r for r in pivot.index if r not in region_order])
    fig, ax = _axes(style)
    ax.spines[["left", "bottom"]].set_visible(False)
    data = pivot.to_numpy(dtype=float)
    im = ax.imshow(data, aspect="auto", cmap=cmap)
    ax.set_xticks(range(pivot.shape[1]), pivot.columns)
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    if annotate and data.size and not np.all(np.isnan(data)):
        lo, hi = np.nanmin(data), np.nanmax(data)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                if not np.isnan(v):
                    dark = (v - lo) / (hi - lo) < 0.55 if hi > lo else True
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if dark else "black")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(style.ylabel or value_col)
    ax.set_title(style.title)
    ax.set_xlabel(style.xlabel)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- export
def figure_to_bytes(fig, fmt: str = "png", dpi: int = 300) -> bytes:
    """Serialise a figure as PNG (default 300 dpi), SVG or PDF."""
    fmt = fmt.lower()
    if fmt not in {"png", "svg", "pdf"}:
        raise ValueError("fmt must be 'png', 'svg' or 'pdf'")
    buf = io.BytesIO()
    with _LOCK, plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


PLOT_KINDS = ("box", "bar", "violin", "histogram", "pie", "heatmap")
