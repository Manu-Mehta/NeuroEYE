"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { roiTidyRecords } from "@/lib/regions";
import {
  DEFAULT_COLORS, ImageFmt, KINDS, NEEDS_NUCLEI, NucleusRow, PlotKind, RenderBody, RenderInfo, loadNucleiRows, renderPlot, safeName, suggestLabel,
} from "@/lib/graphs";
import { Correction, RegionLevel, TEST_LABELS, buildStatsRows } from "@/lib/stats";
import { useProject } from "@/lib/store";
import { downloadBlob } from "@/lib/zip";

const TWO = ["student", "welch", "mannwhitney"];
const MULTI = ["anova", "welch_anova", "kruskal"];

export default function GraphsPage() {
  const { ready, groups, images, roiResults, rois } = useProject();
  const [kind, setKind] = useState<PlotKind>("box");
  const [level, setLevel] = useState<RegionLevel>("region");
  const [parameter, setParameter] = useState("");
  const [feature, setFeature] = useState("area_um2");
  const [region, setRegion] = useState("all");
  const [excluded, setExcluded] = useState<Set<string>>(new Set());
  const [colors, setColors] = useState<Record<string, string>>({});
  const [title, setTitle] = useState("");
  const [xlabel, setXlabel] = useState("");
  const [ylabel, setYlabel] = useState("");
  const [fontSize, setFontSize] = useState(12);
  const [width, setWidth] = useState(6);
  const [height, setHeight] = useState(5);
  const [bins, setBins] = useState(30);
  const [brackets, setBrackets] = useState(true);
  const [showNs, setShowNs] = useState(false);
  const [test, setTest] = useState("");
  const [correction, setCorrection] = useState<Correction>("holm");
  const [nuclei, setNuclei] = useState<{ rows: NucleusRow[]; features: string[]; images: number; level: RegionLevel } | null>(null);
  const [loadingNuclei, setLoadingNuclei] = useState(false);
  const [preview, setPreview] = useState<{ url: string; info: RenderInfo } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState("");
  const urlRef = useRef<string | null>(null);

  const groupName = (id: string) => groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const tidy = useMemo(() => roiTidyRecords(images, roiResults, groupName), [images, roiResults, groups]); // eslint-disable-line react-hooks/exhaustive-deps
  const { rows, parameters } = useMemo(() => buildStatsRows(tidy, level), [tidy, level]);
  const nucleiOk = nuclei && nuclei.level === level ? nuclei : null;   // region labels depend on the level: reload when it changes

  const needsNuclei = NEEDS_NUCLEI(kind);
  const sourceRows = needsNuclei ? nucleiOk?.rows ?? [] : rows;
  const groupNames = useMemo(() => groups.map((g) => g.name).filter((n) => sourceRows.some((r) => r.group === n)), [groups, sourceRows]);
  const activeGroups = groupNames.filter((n) => !excluded.has(n));
  const regionsInData = useMemo(() => [...new Set(sourceRows.map((r) => String(r.region)))].sort(), [sourceRows]);
  const colorOf = (n: string) => colors[n] ?? DEFAULT_COLORS[groups.findIndex((g) => g.name === n) % DEFAULT_COLORS.length];
  const nGroups = activeGroups.length;
  const param = kind === "histogram" ? feature : parameter || parameters[0] || "";

  useEffect(() => { if (!parameter && parameters.length) setParameter(parameters.find((p) => p === "pyknotic_percent") ?? parameters[0]); }, [parameters, parameter]);
  useEffect(() => { if (region !== "all" && !regionsInData.includes(region)) setRegion("all"); }, [regionsInData, region]);

  function buildBody(fmt: ImageFmt, dpi: number): RenderBody | null {
    if (nGroups < 1) return null;
    const colorMap = Object.fromEntries(activeGroups.map((g) => [g, colorOf(g)]));
    const common = {
      kind, fmt, dpi, region: region === "all" ? null : region, groups: activeGroups, colors: colorMap, title, font_size: fontSize,
      width_in: width, height_in: height, brackets, show_ns: showNs, test: test || null, correction, bins,
    };
    if (kind === "histogram") {
      if (!nucleiOk) return null;
      const data = nucleiOk.rows.filter((r) => r.group && typeof r[feature] === "number").map((r) => ({ group: r.group, animal: r.animal, region: r.region, value: r[feature] }));
      return { ...common, nuclei: data, xlabel: xlabel || suggestLabel(feature), ylabel };
    }
    if (kind === "pie") {
      if (!nucleiOk) return null;
      const data = nucleiOk.rows.filter((r) => r.pyknotic !== null).map((r) => ({ group: r.group, animal: r.animal, region: r.region, pyknotic: r.pyknotic }));
      return { ...common, nuclei: data, xlabel, ylabel };
    }
    if (!param) return null;
    const data = rows.map((r) => ({ group: r.group, animal: r.animal, region: r.region, [param]: r[param] ?? null }));
    return { ...common, rows: data, parameter: param, xlabel, ylabel: ylabel || suggestLabel(param) };
  }

  // Live preview (PNG, screen resolution), debounced.
  const previewKey = JSON.stringify([kind, level, param, region, activeGroups, activeGroups.map(colorOf), title, xlabel, ylabel, fontSize, width, height, bins, brackets, showNs, test, correction,
    sourceRows.length, needsNuclei ? nucleiOk?.rows.length : 0]);
  useEffect(() => {
    const body = buildBody("png", 110);
    if (!body) { setPreview(null); return; }
    const ac = new AbortController();
    const t = setTimeout(async () => {
      setBusy(true); setError("");
      try {
        const { blob, info } = await renderPlot(body, ac.signal);
        if (urlRef.current) URL.revokeObjectURL(urlRef.current);
        urlRef.current = URL.createObjectURL(blob);
        setPreview({ url: urlRef.current, info });
      } catch (e) {
        if ((e as Error).name !== "AbortError") { setError(e instanceof Error ? e.message : String(e)); setPreview(null); }
      } finally { setBusy(false); }
    }, 400);
    return () => { clearTimeout(t); ac.abort(); };
  }, [previewKey]); // eslint-disable-line react-hooks/exhaustive-deps

  async function loadNuclei() {
    setLoadingNuclei(true); setError("");
    try {
      const r = await loadNucleiRows(images, rois, groupName, level);
      setNuclei({ ...r, level });
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setLoadingNuclei(false); }
  }

  async function download(fmt: ImageFmt) {
    const body = buildBody(fmt, 300);
    if (!body) return;
    setSaving(fmt);
    try {
      const { blob } = await renderPlot(body);
      downloadBlob(`${kind}_${safeName(kind === "histogram" ? feature : kind === "pie" ? "pyknotic" : param)}_${safeName(region)}.${fmt}`, blob);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setSaving(""); }
  }

  const toggle = (n: string) => { const s = new Set(excluded); s.has(n) ? s.delete(n) : s.add(n); setExcluded(s); };
  const testOptions = nGroups === 2 ? TWO : nGroups > 2 ? MULTI : [];
  const hasStats = kind === "box" || kind === "bar" || kind === "violin";
  const kindInfo = KINDS.find((k) => k.id === kind)!;

  if (!ready) return <p className="sub">Loading project…</p>;

  return (
    <>
      <h1>Graphs</h1>
      <p className="sub">Figures for every parameter, region and group. Group names follow the names set in Project Setup. Download PNG (300 dpi), SVG or PDF.</p>

      <div className="tabs" style={{ flexWrap: "wrap" }}>
        {KINDS.map((k) => <button key={k.id} className={`tab ${kind === k.id ? "on" : ""}`} onClick={() => setKind(k.id)}>{k.label}</button>)}
      </div>
      <p className="sub" style={{ fontSize: 12, margin: "0 0 12px" }}>{kindInfo.help}</p>

      {!needsNuclei && rows.length === 0 && (
        <div className="card pending">No ROI results yet. Run the batch pipeline (Step 10) or the ROI analysis (Step 4 · Regions); the graphs use that table.</div>
      )}
      {needsNuclei && !nucleiOk && (
        <div className="card">
          <p style={{ margin: "0 0 8px" }}>This plot uses the nuclei of every segmented image{kind === "pie" ? " (Step 7 pyknosis must have been run)" : ""}. They are stored in this browser.</p>
          <button onClick={loadNuclei} disabled={loadingNuclei || images.length === 0}>{loadingNuclei ? "Loading…" : "Load nuclei data"}</button>
          {images.length === 0 && <span className="badge bad" style={{ marginLeft: 8 }}>no images</span>}
        </div>
      )}
      {needsNuclei && nucleiOk && nucleiOk.rows.length === 0 && (
        <div className="card warn" style={{ marginTop: 8 }}>No nuclei found. Segment images (Step 5) and give each an animal ID, then reload.</div>
      )}

      {(needsNuclei ? !!nucleiOk && nucleiOk.rows.length > 0 : rows.length > 0) && (
        <>
          <div className="card" style={{ marginTop: needsNuclei ? 16 : 0 }}>
            <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
              {kind === "histogram" ? (
                <label className="chk">Nuclear feature:&nbsp;
                  <select value={feature} onChange={(e) => setFeature(e.target.value)}>
                    {(nucleiOk?.features ?? []).map((f) => <option key={f} value={f}>{f}</option>)}
                  </select>
                </label>
              ) : kind !== "pie" && (
                <label className="chk">Parameter:&nbsp;
                  <select value={param} onChange={(e) => setParameter(e.target.value)}>
                    {parameters.map((p) => <option key={p} value={p}>{p}</option>)}
                  </select>
                </label>
              )}
              {kind !== "heatmap" && (
                <label className="chk">Region:&nbsp;
                  <select value={region} onChange={(e) => setRegion(e.target.value)}>
                    <option value="all">all regions</option>
                    {regionsInData.map((r) => <option key={r} value={r}>{r}</option>)}
                  </select>
                </label>
              )}
              <label className="chk">Region level:&nbsp;
                <select value={level} onChange={(e) => setLevel(e.target.value as RegionLevel)}>
                  <option value="region">each ROI label</option>
                  <option value="region_group">pooled (Hippocampus)</option>
                </select>
              </label>
              {needsNuclei && nucleiOk && <span className="badge">{nucleiOk.rows.length} nuclei · {nucleiOk.images} images <button className="ghost" style={{ color: "var(--text)", padding: "0 6px", marginLeft: 4 }} onClick={loadNuclei}>reload</button></span>}
            </div>

            <div style={{ marginTop: 6 }}>
              <b style={{ fontSize: 13 }}>Groups and colours</b>
              <div className="row" style={{ flexWrap: "wrap", margin: "6px 0 0", gap: 14 }}>
                {groupNames.map((n) => (
                  <span key={n} className="chk">
                    <input type="checkbox" checked={!excluded.has(n)} onChange={() => toggle(n)} />
                    <input type="color" value={colorOf(n)} onChange={(e) => setColors({ ...colors, [n]: e.target.value })} disabled={kind === "pie" || kind === "heatmap"}
                      style={{ width: 26, height: 22, padding: 0, border: "1px solid var(--line)", background: "none" }} />
                    {n}
                  </span>
                ))}
              </div>
              {(kind === "pie" || kind === "heatmap") && <p className="sub" style={{ fontSize: 12, margin: "4px 0 0" }}>Pie charts use fixed normal/pyknotic colours and the heatmap a colour scale, so group colours are not used.</p>}
            </div>

            <div className="row" style={{ flexWrap: "wrap", marginTop: 12, gap: 10 }}>
              <input type="text" placeholder="title" value={title} onChange={(e) => setTitle(e.target.value)} style={{ minWidth: 200 }} />
              <input type="text" placeholder={`x axis label${kind === "histogram" ? ` (auto: ${suggestLabel(feature)})` : ""}`} value={xlabel} onChange={(e) => setXlabel(e.target.value)} style={{ minWidth: 180 }} />
              <input type="text" placeholder={`y axis label (with units)${kind === "histogram" || kind === "pie" ? "" : ` (auto: ${suggestLabel(param)})`}`} value={ylabel} onChange={(e) => setYlabel(e.target.value)} style={{ minWidth: 220 }} />
            </div>
            <div className="row" style={{ flexWrap: "wrap", gap: 18 }}>
              <label className="chk">Font size <input type="number" min={6} max={32} value={fontSize} onChange={(e) => setFontSize(Math.min(32, Math.max(6, Number(e.target.value) || 12)))} style={{ width: 56 }} /></label>
              <label className="chk">Width (in) <input type="number" min={2} max={20} step={0.5} value={width} onChange={(e) => setWidth(Math.min(20, Math.max(2, Number(e.target.value) || 6)))} style={{ width: 60 }} /></label>
              <label className="chk">Height (in) <input type="number" min={2} max={20} step={0.5} value={height} onChange={(e) => setHeight(Math.min(20, Math.max(2, Number(e.target.value) || 5)))} style={{ width: 60 }} /></label>
              {kind === "histogram" && <label className="chk">Bins <input type="number" min={5} max={200} value={bins} onChange={(e) => setBins(Math.min(200, Math.max(5, Number(e.target.value) || 30)))} style={{ width: 60 }} /></label>}
            </div>

            {hasStats && (
              <div className="row" style={{ flexWrap: "wrap", gap: 16 }}>
                <label className="chk"><input type="checkbox" checked={brackets} onChange={(e) => setBrackets(e.target.checked)} /> significance brackets</label>
                <label className="chk"><input type="checkbox" checked={showNs} onChange={(e) => setShowNs(e.target.checked)} disabled={!brackets} /> also show “ns”</label>
                <label className="chk">Test:&nbsp;
                  <select value={testOptions.includes(test) ? test : ""} onChange={(e) => setTest(e.target.value)} disabled={!brackets || nGroups < 2}>
                    <option value="">automatic</option>
                    {testOptions.map((t) => <option key={t} value={t}>{TEST_LABELS[t]}</option>)}
                  </select>
                </label>
                <label className="chk">Correction:&nbsp;
                  <select value={correction} onChange={(e) => setCorrection(e.target.value as Correction)} disabled={!brackets}>
                    <option value="holm">Holm</option><option value="bonferroni">Bonferroni</option>
                  </select>
                </label>
              </div>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <b>Preview {busy && <span className="badge">drawing…</span>}</b>
              <span className="row" style={{ gap: 8, margin: 0 }}>
                {(["png", "svg", "pdf"] as ImageFmt[]).map((f) => (
                  <button key={f} className="ghost" style={{ color: "var(--text)" }} disabled={!preview || !!saving} onClick={() => download(f)}>
                    {saving === f ? "Preparing…" : f === "png" ? "Download PNG (300 dpi)" : `Download ${f.toUpperCase()}`}
                  </button>
                ))}
              </span>
            </div>
            {error && <div className="card warn" style={{ margin: "8px 0" }}>{error}</div>}
            {nGroups < 1 && <p className="sub">Select at least one group.</p>}
            {preview && (
              <>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={preview.url} alt="figure preview" style={{ maxWidth: "100%", background: "#fff", borderRadius: 8, marginTop: 8 }} />
                {preview.info.test && (
                  <p className="sub" style={{ fontSize: 12, margin: "8px 0 0" }}>
                    <b>{preview.info.test}</b>{preview.info.overridden ? " (chosen by you)" : ""}: {preview.info.reason}
                    {" "}Brackets show {correction === "holm" ? "Holm" : "Bonferroni"}-adjusted p where a post-hoc test was used. Stars: ns p&gt;0.05, * &lt;0.05, ** &lt;0.01, *** &lt;0.001, **** &lt;0.0001. Each dot is one animal (ROIs averaged).
                  </p>
                )}
                {preview.info.warnings.map((w, i) => <div key={i} className="card warn" style={{ marginTop: 8 }}>{w}</div>)}
              </>
            )}
          </div>
        </>
      )}
    </>
  );
}
