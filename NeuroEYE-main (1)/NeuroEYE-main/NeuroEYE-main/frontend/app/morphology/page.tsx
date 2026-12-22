"use client";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import NucleiCanvas, { Mode, Overlay, OutlineStyle } from "@/components/NucleiCanvas";
import { downloadCsv } from "@/lib/csv";
import { idbGet } from "@/lib/imageDb";
import {
  DEFAULT_MORPH_PARAMS, HIST_FEATURES, LAYER_COLORS, LAYER_LABELS, MORPH_FEATURES, computeCellFree, computeLayer, computeNuclear,
  emptyMorphology, hasMorphFeatures, nucleiSignature, sameCellFreeParams,
} from "@/lib/morphology";
import { fetchFeatures, liveNuclei } from "@/lib/neurons";
import { loadSeg, makeSummary, saveSeg } from "@/lib/segmentation";
import { useProject } from "@/lib/store";
import type { Distribution, SegData } from "@/lib/types";

const f = (v: number | null | undefined, d = 2) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(d));
const neutral = (): OutlineStyle => ({ stroke: "#8aa0b3", width: 1 });

function Histogram({ dist, label, unit }: { dist: Distribution | undefined; label: string; unit: string }) {
  const W = 520, H = 220, L = 44, B = 34, T = 10, R = 10;
  if (!dist || dist.n === 0) return <div className="sub" style={{ fontSize: 12 }}>No data for this feature yet.</div>;
  const max = Math.max(...dist.counts, 1);
  const lo = dist.edges[0], hi = dist.edges[dist.edges.length - 1];
  const X = (v: number) => L + ((v - lo) / (hi - lo)) * (W - L - R);
  const Y = (v: number) => H - B - (v / max) * (H - B - T);
  const ticks = [0, 1, 2, 3, 4, 5].map((i) => lo + ((hi - lo) * i) / 5);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", maxWidth: W }}>
      {[0, 0.5, 1].map((q) => <g key={q}><line x1={L} x2={W - R} y1={Y(max * q)} y2={Y(max * q)} stroke="#8884" strokeWidth={0.5} />
        <text x={L - 5} y={Y(max * q) + 3} fontSize={10} textAnchor="end" fill="currentColor">{Math.round(max * q)}</text></g>)}
      {dist.counts.map((c, i) => (
        <rect key={i} x={X(dist.edges[i]) + 0.5} y={Y(c)} width={Math.max(1, X(dist.edges[i + 1]) - X(dist.edges[i]) - 1)} height={H - B - Y(c)} fill="#4cc9f0" fillOpacity={0.8} />
      ))}
      {ticks.map((t) => <text key={t} x={X(t)} y={H - B + 14} fontSize={10} textAnchor="middle" fill="currentColor">{Number(t.toFixed(2))}</text>)}
      <text x={(L + W - R) / 2} y={H - 4} fontSize={11} textAnchor="middle" fill="currentColor">{label}{unit ? ` (${unit})` : ""}</text>
      <text x={12} y={(H - B + T) / 2} fontSize={11} textAnchor="middle" fill="currentColor" transform={`rotate(-90 12 ${(H - B + T) / 2})`}>count</text>
    </svg>
  );
}

export default function MorphologyPage() {
  const { ready, groups, images, segSummaries, setSegSummary, morphParams: P, setMorphParams } = useProject();
  const [selId, setSelId] = useState("");
  const selRef = useRef("");
  const [blob, setBlob] = useState<Blob | null>(null);
  const [data, setData] = useState<SegData | null>(null);
  const dataRef = useRef<SegData | null>(null);
  dataRef.current = data;
  const [busy, setBusy] = useState<string | null>(null);
  const [errors, setErrors] = useState<string[]>([]);
  const [notice, setNotice] = useState("");
  const [showVacuoles, setShowVacuoles] = useState(true);
  const [histKey, setHistKey] = useState("area_um2");
  const [drawing, setDrawing] = useState(false);
  const [draft, setDraft] = useState<[number, number][]>([]);
  const [layerLabel, setLayerLabel] = useState(LAYER_LABELS[0]);
  const [includeCellFree, setIncludeCellFree] = useState(true);

  useEffect(() => {
    selRef.current = selId;
    setBlob(null); setData(null); setNotice(""); setDrawing(false); setDraft([]);
    if (!selId) return;
    let alive = true;
    idbGet<Blob>("images", selId).then((b) => { if (alive) setBlob(b ?? null); }).catch(() => {});
    loadSeg(selId).then((d) => { if (alive && d) setData(d); }).catch(() => {});
    return () => { alive = false; };
  }, [selId]);

  async function store(id: string, d: SegData) {
    await saveSeg(id, d);
    setSegSummary(id, makeSummary(d, segSummaries[id]?.ranAt));
    if (selRef.current === id) { dataRef.current = d; setData(d); }
  }

  // Nuclear statistics are instant: keep them current for the open image (also after edits made in Step 5).
  useEffect(() => {
    if (!selId) return;
    const d = dataRef.current;
    if (!d || !hasMorphFeatures(d)) return;
    const cur = d.morphology?.nuclear;
    if (cur && cur.signature === nucleiSignature(d) && cur.excludeBorder === P.exclude_border) return;
    const t = setTimeout(async () => {
      const c = dataRef.current;
      if (!c || selRef.current !== selId) return;
      try {
        const nuclear = await computeNuclear(c, P);
        await store(selId, { ...c, morphology: { ...(c.morphology ?? emptyMorphology()), nuclear } });
      } catch (e) { setErrors([e instanceof Error ? e.message : "failed"]); }
    }, 250);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [P.exclude_border, selId, data]);

  const colorOf = useCallback(() => neutral(), []);
  const m = data?.morphology;
  const nu = m?.nuclear;
  const cf = m?.cellFree;

  const overlays = useMemo<Overlay[]>(() => {
    const out: Overlay[] = [];
    if (showVacuoles && cf) cf.vacuoles.forEach((v) => out.push({ points: v.contour, stroke: "#ffc800", fill: "rgba(255,200,0,0.35)", width: 1 }));
    (m?.layers ?? []).forEach((l) => {
      const c = LAYER_COLORS[Math.max(0, LAYER_LABELS.indexOf(l.label)) % LAYER_COLORS.length];
      out.push({ points: l.points, stroke: c, fill: "rgba(76,201,240,0.10)", width: 2.5, label: l.label.replace(" layer", "") });
    });
    if (draft.length) out.push({ points: draft, stroke: "#ffd43b", closed: false, vertices: true, width: 2, dash: "5 3" });
    return out;
  }, [showVacuoles, cf, m?.layers, draft]);

  if (!ready) return null;

  const segmented = images.filter((i) => segSummaries[i.id]);
  const groupName = (id: string) => groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const img = images.find((i) => i.id === selId);
  const live = liveNuclei(data);
  const needFeatures = data ? live.filter((n) => !n.features || !("aspect_ratio" in n.features)).length : 0;
  const rows = segmented.filter((i) => segSummaries[i.id].morphology);
  const nuStale = !!nu && !!data && nu.signature !== nucleiSignature(data);

  async function measureFeatures() {
    if (!selId || !data || !img) return;
    setErrors([]); setBusy("Measuring nuclei…");
    try {
      const b = blob ?? (await idbGet<Blob>("images", selId));
      if (!b) throw new Error("image file missing from browser storage");
      await store(selId, await fetchFeatures(b, img.fileName, data));
    } catch (e) { setErrors([e instanceof Error ? e.message : "failed"]); }
    setBusy(null);
  }

  async function measureCellFree() {
    if (!selId || !data || !img) return;
    setErrors([]); setBusy("Measuring cell-free area…");
    try {
      const b = blob ?? (await idbGet<Blob>("images", selId));
      if (!b) throw new Error("image file missing from browser storage");
      const cellFree = await computeCellFree(b, img.fileName, data.umPerPx, P);
      await store(selId, { ...data, morphology: { ...(data.morphology ?? emptyMorphology()), cellFree } });
    } catch (e) { setErrors([e instanceof Error ? e.message : "failed"]); }
    setBusy(null);
  }

  async function computeAll() {
    setErrors([]); setNotice("");
    const errs: string[] = [];
    for (let k = 0; k < segmented.length; k++) {
      const im = segmented[k];
      setBusy(`Image ${k + 1} / ${segmented.length}…`);
      try {
        let d = im.id === selRef.current && dataRef.current ? dataRef.current : await loadSeg(im.id);
        if (!d) throw new Error("not segmented");
        const b = await idbGet<Blob>("images", im.id);
        if (!b) throw new Error("image file missing from browser storage");
        if (!hasMorphFeatures(d)) d = await fetchFeatures(b, im.fileName, d);
        const nuclear = await computeNuclear(d, P);
        const cellFree = includeCellFree ? await computeCellFree(b, im.fileName, d.umPerPx, P) : d.morphology?.cellFree;
        await store(im.id, { ...d, morphology: { ...(d.morphology ?? emptyMorphology()), nuclear, cellFree } });
      } catch (e) { errs.push(`${im.fileName}: ${e instanceof Error ? e.message : "failed"}`); }
    }
    setErrors(errs); setBusy(null);
  }

  // ---- layer drawing -------------------------------------------------------
  function onPoint(x: number, y: number) {
    if (!drawing || busy) return;
    setDraft((d) => [...d, [Math.round(x * 10) / 10, Math.round(y * 10) / 10]]);
  }

  async function finishLayer() {
    if (!data || draft.length < 3) { setNotice("A layer needs at least 3 points."); return; }
    setBusy("Measuring thickness…"); setNotice("");
    try {
      const result = await computeLayer(draft, data.umPerPx);
      const mm = data.morphology ?? emptyMorphology();
      const layer = { id: mm.nextLayerId, label: layerLabel, points: draft, umPerPx: data.umPerPx, computedAt: new Date().toISOString(), result };
      await store(selId, { ...data, morphology: { ...mm, layers: [...mm.layers, layer], nextLayerId: mm.nextLayerId + 1 } });
      setDraft([]); setDrawing(false);
    } catch (e) { setNotice(e instanceof Error ? e.message : "could not measure the layer"); }
    setBusy(null);
  }

  async function deleteLayer(id: number) {
    if (!data?.morphology) return;
    await store(selId, { ...data, morphology: { ...data.morphology, layers: data.morphology.layers.filter((l) => l.id !== id) } });
  }

  // ---- export --------------------------------------------------------------
  const meta = (i: (typeof images)[number]) => ({
    file_name: i.fileName, group: groupName(i.groupId), animal_id: i.animalId, region: i.region, magnification: i.magnification,
  });

  function exportSummary() {
    downloadCsv("neuroeye_morphology_summary.csv", rows.map((i) => {
      const s = segSummaries[i.id]; const mo = s.morphology!;
      const cols: Record<string, string | number | boolean | null> = {
        ...meta(i), tissue_area_mm2: s.tissueAreaMm2, nuclei_total: mo.nTotal, nuclei_used_for_shape: mo.nUsed, edge_nuclei_excluded: mo.excludeBorder,
      };
      MORPH_FEATURES.forEach((ft) => {
        const st = mo.stats[ft.key];
        cols[`${ft.key}_mean`] = st?.mean ?? ""; cols[`${ft.key}_median`] = st?.median ?? ""; cols[`${ft.key}_sd`] = st?.sd ?? "";
      });
      Object.assign(cols, {
        nuclear_area_ratio_pct: mo.nuclearAreaRatioPct, nn_distance_mean_um: mo.nnMeanUm, nn_distance_median_um: mo.nnMedianUm, clark_evans_r: mo.clarkEvansR,
        cell_free_area_pct: mo.cellFree?.percent ?? "", vacuole_count: mo.cellFree?.vacuoleCount ?? "", vacuole_mean_um2: mo.cellFree?.meanVacuoleUm2 ?? "",
        empty_od_threshold: mo.cellFree?.params.empty_od_threshold ?? "", min_vacuole_um2: mo.cellFree?.params.min_vacuole_um2 ?? "",
        max_vacuole_um2: mo.cellFree?.params.max_vacuole_um2 ?? "", layers_drawn: mo.layers.length,
      });
      return cols;
    }));
  }

  async function exportNuclei() {
    const out: Record<string, string | number | boolean | null>[] = [];
    for (const i of rows) {
      const d = await loadSeg(i.id);
      if (!d) continue;
      for (const n of liveNuclei(d)) {
        out.push({
          ...meta(i), nucleus_id: n.id, source: n.source, touches_border: n.touches_border,
          area_um2: n.features?.area_um2 ?? n.area_um2, perimeter_um: n.features?.perimeter_um ?? n.perimeter_um,
          circularity: n.features?.circularity ?? "", solidity: n.features?.solidity ?? "", aspect_ratio: n.features?.aspect_ratio ?? "",
          eccentricity: n.features?.eccentricity ?? "", nn_distance_um: d.morphology?.nuclear?.nn_by_id[String(n.id)] ?? "",
        });
      }
    }
    downloadCsv("neuroeye_morphology_nuclei_level.csv", out);
  }

  async function exportDistributions() {
    const out: Record<string, string | number>[] = [];
    for (const i of rows) {
      const d = await loadSeg(i.id);
      const dists = d?.morphology?.nuclear?.distributions;
      if (!dists) continue;
      for (const ft of HIST_FEATURES) {
        const h = dists[ft.key];
        if (!h) continue;
        h.counts.forEach((c, k) => out.push({
          ...meta(i), feature: ft.key, bin_low: h.edges[k], bin_high: h.edges[k + 1], count: c, fraction: h.n ? c / h.n : 0,
        }));
      }
    }
    downloadCsv("neuroeye_morphology_distributions.csv", out);
  }

  async function exportLayers() {
    const out: Record<string, string | number | null>[] = [];
    for (const i of rows) {
      const d = await loadSeg(i.id);
      for (const l of d?.morphology?.layers ?? []) {
        out.push({
          ...meta(i), layer: l.label, thickness_mean_um: l.result.thickness_mean_um, thickness_median_um: l.result.thickness_median_um,
          thickness_sd_um: l.result.thickness_sd_um, thickness_p10_um: l.result.thickness_p10_um, thickness_p90_um: l.result.thickness_p90_um,
          thickness_min_um: l.result.thickness_min_um, thickness_max_um: l.result.thickness_max_um, layer_area_um2: l.result.area_um2,
          layer_length_um: l.result.length_um, n_samples: l.result.n_samples,
        });
      }
    }
    downloadCsv("neuroeye_layer_thickness.csv", out);
  }

  const cfStale = !!cf && !sameCellFreeParams(cf.params, P);
  const crR = nu?.nn?.clark_evans_r;

  return (
    <>
      <h1>Morphology</h1>
      <p className="sub">
        H&amp;E module, Step 8. Describes <b>nuclear shape</b> (area, perimeter, circularity, solidity, aspect ratio, eccentricity), the
        <b> nuclear-to-total-area ratio</b>, <b>crowding</b> (nearest-neighbour distance), the <b>cell-free (vacuolated) area</b> and the
        <b> thickness of a hippocampal layer</b> that you outline. Histogram tables are ready for the graphs in Step 12.
      </p>

      {segmented.length === 0 && (
        <div className="card pending">Segment nuclei first: <Link href="/segmentation" style={{ color: "var(--accent)" }}>Step 5 · Nuclei Segmentation</Link>.</div>
      )}

      {segmented.length > 0 && (
        <>
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>Settings (same for every image in the project)</strong>
              <button className="ghost" style={{ color: "var(--text)" }} onClick={() => setMorphParams(DEFAULT_MORPH_PARAMS)}>Reset to defaults</button>
            </div>
            <label className="chk" style={{ marginTop: 8 }}>
              <input type="checkbox" checked={P.exclude_border} onChange={(e) => setMorphParams({ exclude_border: e.target.checked })} />
              Leave nuclei cut by the image edge out of the shape and crowding statistics
            </label>
            <p className="sub" style={{ fontSize: 12, margin: "2px 0 6px" }}>
              Edge-cut nuclei look smaller and have missing neighbours. They still count as neighbours of other nuclei and in the nuclear-to-total-area ratio.
            </p>
            <div className="seg-field">
              <label>Empty-space threshold (OD sum)</label>
              <input type="range" min={0.05} max={0.4} step={0.01} value={P.empty_od_threshold} onChange={(e) => setMorphParams({ empty_od_threshold: Number(e.target.value) })} />
              <span className="badge">{P.empty_od_threshold}</span>
              <span className="sub" style={{ margin: 0, fontSize: 12 }}>pixels paler than this are empty (glass or vacuole)</span>
            </div>
            <div className="seg-field">
              <label>Smallest vacuole</label>
              <input type="range" min={1} max={200} step={1} value={P.min_vacuole_um2} onChange={(e) => setMorphParams({ min_vacuole_um2: Number(e.target.value) })} />
              <span className="badge">{P.min_vacuole_um2} µm²</span>
              <span className="sub" style={{ margin: 0, fontSize: 12 }}>smaller holes are pores and count as tissue</span>
            </div>
            <div className="seg-field">
              <label>Largest vacuole</label>
              <input type="range" min={100} max={20000} step={100} value={P.max_vacuole_um2} onChange={(e) => setMorphParams({ max_vacuole_um2: Number(e.target.value) })} />
              <span className="badge">{P.max_vacuole_um2} µm²</span>
              <span className="sub" style={{ margin: 0, fontSize: 12 }}>larger holes (tears, ventricles) are left out</span>
            </div>
            {P.min_vacuole_um2 >= P.max_vacuole_um2 && <div className="card warn">The smallest vacuole must be smaller than the largest.</div>}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <strong>Measure and check one image</strong>
            <div className="row" style={{ marginTop: 10, flexWrap: "wrap" }}>
              <select value={selId} onChange={(e) => setSelId(e.target.value)} style={{ maxWidth: 360 }}>
                <option value="">Select an image…</option>
                {segmented.map((i) => <option key={i.id} value={i.id}>{i.fileName}</option>)}
              </select>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!selId || !data || !!busy} onClick={measureFeatures}>
                {data && needFeatures === 0 ? "Re-measure features" : "Measure nuclear features"}
              </button>
              <button disabled={!selId || !data || !!busy || P.min_vacuole_um2 >= P.max_vacuole_um2} onClick={measureCellFree}>
                {cf ? "Re-measure cell-free area" : "Measure cell-free area"}
              </button>
              {cf && <label className="chk"><input type="checkbox" checked={showVacuoles} onChange={(e) => setShowVacuoles(e.target.checked)} /> show vacuoles</label>}
              {busy && <span className="badge">{busy}</span>}
            </div>
            {data && needFeatures > 0 && (
              <div className="card warn" style={{ marginTop: 6 }}>
                {needFeatures} nuclei lack the shape features used here (perimeter, aspect ratio, ...). Press “Measure nuclear features”; this also refreshes the
                features from Steps 6 and 7.
              </div>
            )}
            {nuStale && <div className="card warn" style={{ marginTop: 6 }}>Nuclei were edited after these statistics were computed; they refresh automatically once features are measured.</div>}
            {cfStale && <div className="card warn" style={{ marginTop: 6 }}>The cell-free area was measured with other settings. Press “Re-measure cell-free area”.</div>}
            {cf?.warnings.map((w, i) => <div key={i} className="card warn" style={{ marginTop: 6 }}>{w}</div>)}
            {errors.length > 0 && <div className="card warn" style={{ marginTop: 6 }}>{errors.map((e, i) => <div key={i}>{e}</div>)}</div>}

            {data && (
              <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
                <span className="sub" style={{ margin: 0 }}>Layer thickness</span>
                <select value={layerLabel} onChange={(e) => setLayerLabel(e.target.value)} disabled={drawing}>
                  {LAYER_LABELS.map((l) => <option key={l}>{l}</option>)}
                </select>
                {!drawing ? (
                  <button className="ghost" style={{ color: "var(--text)" }} disabled={!!busy} onClick={() => { setDrawing(true); setDraft([]); setNotice(""); }}>Draw layer outline</button>
                ) : (
                  <>
                    <button disabled={draft.length < 3 || !!busy} onClick={finishLayer}>Finish and measure ({draft.length} points)</button>
                    <button className="ghost" style={{ color: "var(--text)" }} disabled={!draft.length} onClick={() => setDraft((d) => d.slice(0, -1))}>Undo point</button>
                    <button className="ghost" onClick={() => { setDrawing(false); setDraft([]); }}>Cancel</button>
                  </>
                )}
              </div>
            )}
            {drawing && <p className="sub" style={{ fontSize: 12, margin: "4px 0" }}>Click around the whole layer (both its inner and outer edge) to make a closed outline, then press “Finish and measure”.</p>}
            {notice && <div className="card warn" style={{ margin: "6px 0" }}>{notice}</div>}

            {selId && (
              <NucleiCanvas
                source={blob} nuclei={data?.nuclei ?? []} showDeleted={false} mode={(drawing ? "draw" : "inspect") as Mode} busy={!!busy}
                onPoint={onPoint} colorOf={colorOf} overlays={overlays}
                legend={
                  <>
                    <span className="legend"><i style={{ background: "#8aa0b3" }} /> nuclei</span>
                    <span className="legend"><i style={{ background: "#ffc800" }} /> vacuoles (cell-free)</span>
                    <span className="legend"><i style={{ background: "#4cc9f0" }} /> layers you drew</span>
                  </>
                }
              />
            )}

            {nu && (
              <>
                <div className="sub" style={{ margin: "12px 0 4px", fontSize: 13 }}>
                  Nuclear shape: {nu.n_used} of {nu.n_total} nuclei{nu.n_excluded_border ? ` (${nu.n_excluded_border} cut by the image edge left out)` : ""}
                </div>
                <div style={{ overflowX: "auto" }}>
                  <table className="tbl">
                    <thead><tr><th>Feature</th><th>n</th><th>Mean</th><th>Median</th><th>SD</th><th>Min</th><th>Max</th></tr></thead>
                    <tbody>
                      {MORPH_FEATURES.map((ft) => {
                        const st = nu.stats[ft.key];
                        return (
                          <tr key={ft.key}>
                            <td>{ft.label}{ft.unit ? ` (${ft.unit})` : ""}</td><td>{st?.n ?? 0}</td><td><b>{f(st?.mean, ft.dec)}</b></td><td>{f(st?.median, ft.dec)}</td>
                            <td>{f(st?.sd, ft.dec)}</td><td>{f(st?.min, ft.dec)}</td><td>{f(st?.max, ft.dec)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <table className="tbl small" style={{ marginTop: 12 }}>
                  <tbody>
                    <tr><td>Nuclear-to-total-area ratio</td><td><b>{f(nu.nuclear_area_ratio_pct, 2)}%</b> of the tissue area is nucleus ({f(nu.nuclear_area_um2, 0)} µm²)</td></tr>
                    <tr><td>Nearest-neighbour distance</td><td>mean <b>{f(nu.nn?.mean, 1)}</b> µm · median {f(nu.nn?.median, 1)} µm · SD {f(nu.nn?.sd, 1)} µm</td></tr>
                    <tr><td>Crowding (Clark–Evans R)</td><td><b>{f(crR, 2)}</b> {crR === null || crR === undefined ? "" : crR < 0.8 ? "(clustered / crowded)" : crR > 1.2 ? "(evenly spaced)" : "(close to random)"} <span className="sub" style={{ margin: 0, fontSize: 12 }}>R &lt; 1 clustered, 1 random, &gt; 1 evenly spaced</span></td></tr>
                    <tr><td>Nuclear density</td><td>{f(nu.nn?.density_per_mm2, 0)} nuclei/mm² of tissue</td></tr>
                    {cf && <tr><td>Cell-free (vacuolated) area</td><td><b>{f(cf.cell_free_percent, 2)}%</b> of the tissue region · {cf.vacuole_count} vacuoles · mean {f(cf.vacuole_mean_um2, 1)} µm²</td></tr>}
                  </tbody>
                </table>

                <div className="row" style={{ marginTop: 12, flexWrap: "wrap" }}>
                  <span className="sub" style={{ margin: 0 }}>Histogram of</span>
                  <select value={histKey} onChange={(e) => setHistKey(e.target.value)}>
                    {HIST_FEATURES.map((ft) => <option key={ft.key} value={ft.key}>{ft.label}</option>)}
                  </select>
                  {nu.distributions[histKey]?.n_clipped ? <span className="sub" style={{ margin: 0, fontSize: 12 }}>{nu.distributions[histKey].n_clipped} values outside the range are shown in the outer bins</span> : null}
                </div>
                <Histogram dist={nu.distributions[histKey]} label={HIST_FEATURES.find((x) => x.key === histKey)!.label} unit={HIST_FEATURES.find((x) => x.key === histKey)!.unit} />
              </>
            )}

            {(m?.layers.length ?? 0) > 0 && (
              <div style={{ marginTop: 12 }}>
                <div className="sub" style={{ margin: "0 0 4px", fontSize: 13 }}>Layer thickness</div>
                <div style={{ overflowX: "auto" }}>
                  <table className="tbl">
                    <thead><tr><th>Layer</th><th>Mean µm</th><th>SD</th><th>Median</th><th>10–90%</th><th>Area µm²</th><th>Length µm</th><th></th></tr></thead>
                    <tbody>
                      {m!.layers.map((l) => (
                        <tr key={l.id}>
                          <td>{l.label}</td><td><b>{f(l.result.thickness_mean_um, 1)}</b></td><td>{f(l.result.thickness_sd_um, 1)}</td><td>{f(l.result.thickness_median_um, 1)}</td>
                          <td>{f(l.result.thickness_p10_um, 1)} – {f(l.result.thickness_p90_um, 1)}</td><td>{f(l.result.area_um2, 0)}</td><td>{f(l.result.length_um, 0)}</td>
                          <td><button className="ghost" onClick={() => deleteLayer(l.id)}>Delete</button></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="sub" style={{ fontSize: 12, margin: "6px 0 0" }}>
                  Thickness = width of the outline along its centre line (accurate to about one pixel plus a few percent on test shapes). Outline the layer
                  consistently across animals and groups, and blind to group.
                </p>
              </div>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>All images</strong>
              <span className="badge">{rows.length} / {segmented.length} measured</span>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button disabled={!!busy || P.min_vacuole_um2 >= P.max_vacuole_um2} onClick={computeAll}>Measure all images</button>
              <label className="chk"><input type="checkbox" checked={includeCellFree} onChange={(e) => setIncludeCellFree(e.target.checked)} /> include cell-free area (slower)</label>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportSummary}>Download summary CSV</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportNuclei}>Download nuclei CSV</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportDistributions}>Download distribution tables CSV</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.some((i) => segSummaries[i.id].morphology!.layers.length)} onClick={exportLayers}>Download layer thickness CSV</button>
            </div>
            {rows.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>File</th><th>Group</th><th>Animal</th><th>Region</th><th>Nuclei</th><th>Mean area µm²</th><th>Mean circ.</th><th>Nuclear/total area %</th><th>NN µm</th><th>Clark–Evans R</th><th>Cell-free %</th><th>Layers</th><th></th></tr></thead>
                  <tbody>
                    {rows.map((i) => {
                      const s = segSummaries[i.id].morphology!;
                      return (
                        <tr key={i.id}>
                          <td><div className="fname" title={i.fileName}>{i.fileName}</div></td>
                          <td>{groupName(i.groupId)}</td><td>{i.animalId || "–"}</td><td>{i.region || "–"}</td>
                          <td>{s.nUsed}</td><td>{f(s.stats.area_um2?.mean, 1)}</td><td>{f(s.stats.circularity?.mean, 3)}</td><td>{f(s.nuclearAreaRatioPct, 2)}</td>
                          <td>{f(s.nnMeanUm, 1)}</td><td>{f(s.clarkEvansR, 2)}</td><td>{f(s.cellFree?.percent, 2)}</td>
                          <td>{s.layers.map((l) => `${l.label.split(" ")[0]} ${f(l.meanUm, 0)} µm`).join(", ") || "–"}</td>
                          <td>
                            {s.excludeBorder !== P.exclude_border && <span className="badge bad">other settings</span>}{" "}
                            {s.cellFree && !sameCellFreeParams(s.cellFree.params, P) && <span className="badge bad">other cell-free settings</span>}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            <p className="sub" style={{ fontSize: 12, margin: "10px 0 0" }}>
              The cell-free area counts only pale holes completely enclosed by tissue; open gaps at the section edge and glass are not counted, and
              holes outside the size limits are treated as pores or tears. Clark–Evans R has no edge correction, so compare images of similar size.
              Density-type measures become per-ROI in Step 9. For statistics the <b>animal</b> is the unit (Step 11).
            </p>
          </div>
        </>
      )}
    </>
  );
}
