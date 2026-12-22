"use client";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import NucleiCanvas, { Mode, OutlineStyle } from "@/components/NucleiCanvas";
import { downloadCsv } from "@/lib/csv";
import { idbGet } from "@/lib/imageDb";
import { fetchFeatures, liveNuclei } from "@/lib/neurons";
import {
  DEFAULT_PYK_RULES, PYK_COLOR, PYK_LABEL, detectPyknosis, finalStatus, hasPykFeatures, pykSummary, sameRules,
} from "@/lib/pyknosis";
import { hitTest, loadSeg, makeSummary, saveSeg } from "@/lib/segmentation";
import { useProject } from "@/lib/store";
import type { Nucleus, PykStatus, PyknosisRules, SegData } from "@/lib/types";

const f = (v: number | null | undefined, d = 2) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(d));
type Tool = "view" | "pyknotic" | "normal" | "clear";
const FEATURE_COLS = ["area_um2", "circularity", "solidity", "eccentricity", "h_mean_od", "h_max_od", "h_rel", "h_std_od",
  "gray_mean", "gray_min", "gray_std", "ring_e_rel"];

function Criterion({ on, onToggle, label, children, hint }: {
  on: boolean; onToggle: (v: boolean) => void; label: string; children: React.ReactNode; hint: string;
}) {
  return (
    <div className="seg-field" style={{ opacity: on ? 1 : 0.55 }}>
      <label className="chk" style={{ minWidth: 230 }}>
        <input type="checkbox" checked={on} onChange={(e) => onToggle(e.target.checked)} /> {label}
      </label>
      {children}
      <span className="sub" style={{ margin: 0, fontSize: 12 }}>{hint}</span>
    </div>
  );
}

function Range({ value, min, max, step, disabled, onChange, unit }: {
  value: number; min: number; max: number; step: number; disabled?: boolean; unit?: string; onChange: (v: number) => void;
}) {
  return (
    <>
      <input type="range" min={min} max={max} step={step} value={value} disabled={disabled} onChange={(e) => onChange(Number(e.target.value))} />
      <span className="badge">{value}{unit ? ` ${unit}` : ""}</span>
    </>
  );
}

/** Area vs. darkness of every nucleus, with the current thresholds, to help tune the criteria. */
function Scatter({ pts, xMark, yMark, yLabel }: {
  pts: { x: number; y: number; s?: PykStatus }[]; xMark: number | null; yMark: number | null; yLabel: string;
}) {
  const W = 520, H = 250, L = 46, B = 34, T = 10, R = 12;
  if (!pts.length) return null;
  const xs = pts.map((p) => p.x).sort((a, b) => a - b);
  const xMax = Math.max(xs[Math.floor(xs.length * 0.98)] * 1.1, (xMark ?? 0) * 1.4, 10);
  const yMax = Math.max(...pts.map((p) => p.y), yMark ?? 0, 0.5) * 1.1;
  const X = (v: number) => L + (Math.min(v, xMax) / xMax) * (W - L - R);
  const Y = (v: number) => H - B - (v / yMax) * (H - B - T);
  const ticks = (m: number) => [0, 1, 2, 3, 4].map((i) => (m * i) / 4);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", maxWidth: W, background: "var(--panel, transparent)" }}>
      {ticks(xMax).map((t) => <g key={`x${t}`}><line x1={X(t)} x2={X(t)} y1={T} y2={H - B} stroke="#8884" strokeWidth={0.5} /><text x={X(t)} y={H - B + 14} fontSize={10} textAnchor="middle" fill="currentColor">{t.toFixed(0)}</text></g>)}
      {ticks(yMax).map((t) => <g key={`y${t}`}><line x1={L} x2={W - R} y1={Y(t)} y2={Y(t)} stroke="#8884" strokeWidth={0.5} /><text x={L - 5} y={Y(t) + 3} fontSize={10} textAnchor="end" fill="currentColor">{t.toFixed(1)}</text></g>)}
      <text x={(L + W - R) / 2} y={H - 4} fontSize={11} textAnchor="middle" fill="currentColor">nuclear area (µm²)</text>
      <text x={12} y={(H - B + T) / 2} fontSize={11} textAnchor="middle" fill="currentColor" transform={`rotate(-90 12 ${(H - B + T) / 2})`}>{yLabel}</text>
      {xMark !== null && <line x1={X(xMark)} x2={X(xMark)} y1={T} y2={H - B} stroke="#f85149" strokeDasharray="4 3" />}
      {yMark !== null && <line x1={L} x2={W - R} y1={Y(yMark)} y2={Y(yMark)} stroke="#f85149" strokeDasharray="4 3" />}
      {pts.map((p, i) => <circle key={i} cx={X(p.x)} cy={Y(p.y)} r={3} fill={PYK_COLOR[p.s ?? "not_evaluated"]} fillOpacity={0.8} />)}
    </svg>
  );
}

export default function PyknosisPage() {
  const { ready, groups, images, segSummaries, setSegSummary, pyknosisRules: R, setPyknosisRules } = useProject();
  const [selId, setSelId] = useState("");
  const selRef = useRef("");
  const [blob, setBlob] = useState<Blob | null>(null);
  const [data, setData] = useState<SegData | null>(null);
  const dataRef = useRef<SegData | null>(null);
  dataRef.current = data;
  const [tool, setTool] = useState<Tool>("view");
  const [busy, setBusy] = useState<string | null>(null);
  const [errors, setErrors] = useState<string[]>([]);
  const [notice, setNotice] = useState("");

  useEffect(() => {
    selRef.current = selId;
    setBlob(null); setData(null); setNotice(""); setTool("view");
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

  // The rules are cheap: re-detect on the open image shortly after a threshold changes.
  useEffect(() => {
    if (!selId) return;
    const d = dataRef.current;
    if (!d || !hasPykFeatures(d)) return;
    const upToDate = d.pyknosis && sameRules(d.pyknosis.rules, R) && d.nuclei.every((n) => n.deleted || n.pyk);
    if (upToDate) return;
    const t = setTimeout(async () => {
      const cur = dataRef.current;
      if (!cur || selRef.current !== selId) return;
      try { await store(selId, await detectPyknosis(cur, R)); }
      catch (e) { setErrors([e instanceof Error ? e.message : "detection failed"]); }
    }, 300);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [R, selId, data?.neuron?.featuresAt]);

  const colorOf = useCallback((n: Nucleus): OutlineStyle => {
    const s = finalStatus(n);
    return { stroke: s ? PYK_COLOR[s] : "#9aa7b4", width: n.pykUser ? 3.5 : 1.5 };
  }, []);

  const live = useMemo(() => liveNuclei(data), [data]);
  const ps = data ? pykSummary(data) : undefined;
  const scatter = useMemo(() => live.filter((n) => n.features).map((n) => ({
    x: (n.features!.area_um2 ?? n.area_um2) as number,
    y: ((R.hyper_basis === "relative" ? n.features!.h_rel : n.features!.h_mean_od) ?? 0) as number,
    s: finalStatus(n),
  })), [live, R.hyper_basis]);

  if (!ready) return null;

  const segmented = images.filter((i) => segSummaries[i.id]);
  const groupName = (id: string) => groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const img = images.find((i) => i.id === selId);
  const needFeatures = data ? live.filter((n) => !n.features || !("gray_mean" in n.features)).length : 0;
  const setRules = (p: Partial<PyknosisRules>) => setPyknosisRules(p);
  const enabled = [R.use_area, R.use_hyper, R.use_shape, R.use_eosin].filter(Boolean).length;

  async function measure() {
    if (!selId || !data || !img) return;
    setErrors([]); setNotice(""); setBusy("Measuring nuclei…");
    try {
      const b = blob ?? (await idbGet<Blob>("images", selId));
      if (!b) throw new Error("image file missing from browser storage");
      await store(selId, await fetchFeatures(b, img.fileName, data));
    } catch (e) { setErrors([e instanceof Error ? e.message : "failed"]); }
    setBusy(null);
  }

  async function detectAll() {
    setErrors([]); setNotice("");
    const errs: string[] = [];
    for (let k = 0; k < segmented.length; k++) {
      const im = segmented[k];
      setBusy(`Detecting ${k + 1} / ${segmented.length}…`);
      try {
        let d = im.id === selRef.current && dataRef.current ? dataRef.current : await loadSeg(im.id);
        if (!d) throw new Error("not segmented");
        if (!hasPykFeatures(d)) {
          const b = await idbGet<Blob>("images", im.id);
          if (!b) throw new Error("image file missing from browser storage");
          d = await fetchFeatures(b, im.fileName, d);
        }
        await store(im.id, await detectPyknosis(d, R));
      } catch (e) { errs.push(`${im.fileName}: ${e instanceof Error ? e.message : "failed"}`); }
    }
    setErrors(errs); setBusy(null);
  }

  async function onPoint(x: number, y: number) {
    if (!data || busy || tool === "view") return;
    setNotice("");
    const hit = hitTest(data.nuclei, x, y, data.umPerPx);
    if (!hit) { setNotice("No nucleus under that click."); return; }
    const user = tool === "clear" ? undefined : tool;
    await store(selId, {
      ...data,
      nuclei: data.nuclei.map((n) => {
        if (n.id !== hit.id) return n;
        if (user) return { ...n, pykUser: user };
        const { pykUser: _u, ...rest } = n; void _u;
        return rest;
      }),
      pyknosis: data.pyknosis ?? { classifiedAt: new Date().toISOString(), rules: { ...R } },
    });
  }

  async function clearCorrections() {
    if (!data || !window.confirm("Remove all your manual corrections on this image?")) return;
    await store(selId, { ...data, nuclei: data.nuclei.map((n) => { const { pykUser: _u, ...rest } = n; void _u; return rest; }) });
  }

  // ---- export -------------------------------------------------------------
  const rows = segmented.filter((i) => segSummaries[i.id].pyknosis);

  function exportSummary() {
    downloadCsv("neuroeye_pyknosis_counts.csv", rows.map((i) => {
      const s = segSummaries[i.id]; const p = s.pyknosis!;
      return {
        file_name: i.fileName, group: groupName(i.groupId), animal_id: i.animalId, region: i.region, magnification: i.magnification,
        tissue_area_mm2: s.tissueAreaMm2, total_nuclei: p.total, evaluated_nuclei: p.evaluated, pyknotic: p.pyknotic, normal: p.normal,
        not_evaluated_edge: p.notEvaluated, percent_pyknotic: p.percent, pyknotic_per_mm2_tissue: p.densityPerMm2,
        pyknotic_mean_area_um2: p.meanAreaUm2, pyknotic_mean_circularity: p.meanCircularity, pyknotic_mean_solidity: p.meanSolidity,
        pyknotic_mean_eccentricity: p.meanEccentricity, normal_mean_area_um2: p.normalMeanAreaUm2, manually_corrected: p.overridden,
        max_area_um2: p.rules.use_area ? p.rules.max_area_um2 : "",
        hyper_basis: p.rules.use_hyper ? p.rules.hyper_basis : "",
        min_h_rel: p.rules.use_hyper && p.rules.hyper_basis === "relative" ? p.rules.min_h_rel : "",
        min_h_od: p.rules.use_hyper && p.rules.hyper_basis === "absolute" ? p.rules.min_h_od : "",
        min_circularity: p.rules.use_shape ? p.rules.min_circularity : "", min_solidity: p.rules.use_shape ? p.rules.min_solidity : "",
        min_ring_e_rel: p.rules.use_eosin ? p.rules.min_ring_e_rel : "",
        criteria_required: p.rules.require_all ? "all enabled" : `at least ${p.rules.min_passed}`,
        exclude_edge_nuclei: p.rules.exclude_border,
      };
    }));
  }

  async function exportNuclei() {
    const out: Record<string, string | number | boolean | null>[] = [];
    for (const i of rows) {
      const d = await loadSeg(i.id);
      if (!d) continue;
      for (const n of liveNuclei(d)) {
        out.push({
          file_name: i.fileName, group: groupName(i.groupId), animal_id: i.animalId, region: i.region, nucleus_id: n.id, source: n.source,
          status_final: finalStatus(n) ?? "", status_automatic: n.pyk ?? "", status_manual: n.pykUser ?? "", criteria_passed: n.pykWhy ?? "",
          touches_border: n.touches_border, ...Object.fromEntries(FEATURE_COLS.map((k) => [k, n.features?.[k] ?? ""])),
        });
      }
    }
    downloadCsv("neuroeye_pyknosis_nuclei_level.csv", out);
  }

  const toolBtn = (t: Tool, label: string, color?: string) => (
    <button className={`tab ${tool === t ? "on" : ""}`} disabled={!data || !!busy} onClick={() => setTool(t)}
            style={color && tool === t ? { borderColor: color, color } : undefined}>{label}</button>
  );
  const mode: Mode = tool === "view" ? "inspect" : "label";
  const sortedRows = [...live].sort((a, b) => {
    const rank = (n: Nucleus) => (finalStatus(n) === "pyknotic" ? 0 : 1);
    return rank(a) - rank(b) || a.id - b.id;
  });

  return (
    <>
      <h1>Pyknosis</h1>
      <p className="sub">
        H&amp;E module, Step 7. Flags <b>pyknotic nuclei</b> (shrunken, dense, round and very dark) among the nuclei from Step 5, gives the
        <b> percentage</b> and <b>density</b> of pyknotic nuclei and their size and shape, and lets you correct the result by clicking.
      </p>

      {segmented.length === 0 && (
        <div className="card pending">Segment nuclei first: <Link href="/segmentation" style={{ color: "var(--accent)" }}>Step 5 · Nuclei Segmentation</Link>.</div>
      )}

      {segmented.length > 0 && (
        <>
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>Criteria (same for every image in the project)</strong>
              <button className="ghost" style={{ color: "var(--text)" }} onClick={() => setRules(DEFAULT_PYK_RULES)}>Reset to defaults</button>
            </div>
            <p className="sub" style={{ fontSize: 12, margin: "4px 0 6px" }}>
              Defaults are a starting point for rodent brain at 20–40x. Tune them on a few images you know well. The plot below shows every
              nucleus with the current thresholds as dashed lines. Results update live for the open image.
            </p>

            <Criterion on={R.use_area} onToggle={(v) => setRules({ use_area: v })} label="Small (shrunken): area ≤" hint="pyknosis shrinks the nucleus">
              <Range value={R.max_area_um2} min={5} max={100} step={1} unit="µm²" disabled={!R.use_area} onChange={(v) => setRules({ max_area_um2: v })} />
            </Criterion>

            <Criterion on={R.use_hyper} onToggle={(v) => setRules({ use_hyper: v })} label="Hyperchromatic (very dark): H ≥"
                       hint={R.hyper_basis === "relative" ? "× the image’s median nucleus; assumes most nuclei are normal" : "absolute hematoxylin OD; same stain batch only"}>
              <select value={R.hyper_basis} disabled={!R.use_hyper} onChange={(e) => setRules({ hyper_basis: e.target.value as PyknosisRules["hyper_basis"] })}>
                <option value="relative">relative to image</option>
                <option value="absolute">absolute OD</option>
              </select>
              {R.hyper_basis === "relative"
                ? <Range value={R.min_h_rel} min={0.8} max={3} step={0.05} unit="×" disabled={!R.use_hyper} onChange={(v) => setRules({ min_h_rel: v })} />
                : <Range value={R.min_h_od} min={0.1} max={2} step={0.05} disabled={!R.use_hyper} onChange={(v) => setRules({ min_h_od: v })} />}
            </Criterion>

            <Criterion on={R.use_shape} onToggle={(v) => setRules({ use_shape: v })} label="Round and dense: circularity ≥" hint="excludes elongated or irregular dark nuclei">
              <Range value={R.min_circularity} min={0.5} max={1} step={0.01} disabled={!R.use_shape} onChange={(v) => setRules({ min_circularity: v })} />
              <span className="sub" style={{ margin: 0, fontSize: 12 }}>and solidity ≥</span>
              <Range value={R.min_solidity} min={0.5} max={1} step={0.01} disabled={!R.use_shape} onChange={(v) => setRules({ min_solidity: v })} />
            </Criterion>

            <Criterion on={R.use_eosin} onToggle={(v) => setRules({ use_eosin: v })} label="Hypereosinophilic cytoplasm (optional) ≥" hint="eosin around the nucleus vs. bare tissue (× background)">
              <Range value={R.min_ring_e_rel} min={1} max={3} step={0.05} unit="×" disabled={!R.use_eosin} onChange={(v) => setRules({ min_ring_e_rel: v })} />
            </Criterion>

            <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
              <span className="sub" style={{ margin: 0 }}>A nucleus is pyknotic if</span>
              <select value={R.require_all ? "all" : "some"} onChange={(e) => setRules({ require_all: e.target.value === "all" })}>
                <option value="all">all enabled criteria pass</option>
                <option value="some">at least N enabled criteria pass</option>
              </select>
              {!R.require_all && (
                <>
                  <span className="sub" style={{ margin: 0 }}>N =</span>
                  <select value={Math.min(R.min_passed, Math.max(enabled, 1))} onChange={(e) => setRules({ min_passed: Number(e.target.value) })}>
                    {Array.from({ length: Math.max(enabled, 1) }, (_, i) => i + 1).map((k) => <option key={k} value={k}>{k}</option>)}
                  </select>
                </>
              )}
              <label className="chk"><input type="checkbox" checked={R.exclude_border} onChange={(e) => setRules({ exclude_border: e.target.checked })} /> Do not judge nuclei cut by the image edge</label>
            </div>
            {enabled === 0 && <div className="card warn" style={{ marginTop: 6 }}>Tick at least one criterion.</div>}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <strong>Check and correct one image</strong>
            <div className="row" style={{ marginTop: 10, flexWrap: "wrap" }}>
              <select value={selId} onChange={(e) => setSelId(e.target.value)} style={{ maxWidth: 360 }}>
                <option value="">Select an image…</option>
                {segmented.map((i) => <option key={i.id} value={i.id}>{i.fileName}{segSummaries[i.id].pyknosis ? `  (${segSummaries[i.id].pyknosis!.pyknotic} pyknotic)` : ""}</option>)}
              </select>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!selId || !data || !!busy} onClick={measure}>
                {data && needFeatures === 0 ? "Re-measure features" : "Measure nuclear features"}
              </button>
              {busy && <span className="badge">{busy}</span>}
            </div>
            {data && needFeatures > 0 && (
              <div className="card warn" style={{ marginTop: 6 }}>
                {needFeatures} nuclei lack the features used here (size, darkness, shape, texture). Press “Measure nuclear features”
                (this also refreshes features measured in Step 6).
              </div>
            )}
            {data?.neuron?.featureWarnings?.map((w, i) => <div key={i} className="card warn" style={{ marginTop: 6 }}>{w}</div>)}
            {errors.length > 0 && <div className="card warn" style={{ marginTop: 6 }}>{errors.map((e, i) => <div key={i}>{e}</div>)}</div>}

            {data && (
              <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
                <span className="sub" style={{ margin: 0 }}>Click mode</span>
                {toolBtn("view", "View")}
                {toolBtn("pyknotic", "Mark pyknotic", PYK_COLOR.pyknotic)}
                {toolBtn("normal", "Mark normal", PYK_COLOR.normal)}
                {toolBtn("clear", "Remove correction")}
                {(ps?.overridden ?? 0) > 0 && <button className="ghost" disabled={!!busy} onClick={clearCorrections}>Remove all {ps!.overridden} corrections</button>}
              </div>
            )}
            {notice && <div className="card warn" style={{ margin: "6px 0" }}>{notice}</div>}

            {selId && (
              <NucleiCanvas
                source={blob} nuclei={data?.nuclei ?? []} showDeleted={false} mode={mode} busy={!!busy} onPoint={onPoint} colorOf={colorOf}
                legend={
                  <>
                    <span className="legend"><i style={{ background: PYK_COLOR.pyknotic }} /> pyknotic</span>
                    <span className="legend"><i style={{ background: PYK_COLOR.normal }} /> normal</span>
                    <span className="legend"><i style={{ background: PYK_COLOR.not_evaluated }} /> not evaluated</span>
                    <span className="legend">thick outline = corrected by you</span>
                  </>
                }
              />
            )}

            {data && ps && (
              <table className="tbl small" style={{ marginTop: 12 }}>
                <tbody>
                  <tr><td>Nuclei in image</td><td>{ps.total} ({ps.evaluated} evaluated{ps.notEvaluated ? `, ${ps.notEvaluated} cut by the edge` : ""}{ps.unclassified ? `, ${ps.unclassified} without features` : ""})</td></tr>
                  <tr><td>Pyknotic nuclei</td><td><b>{ps.pyknotic}</b>{ps.overridden ? ` (${ps.overridden} manually corrected)` : ""}</td></tr>
                  <tr><td>% pyknotic</td><td><b>{f(ps.percent, 1)}%</b> of evaluated nuclei</td></tr>
                  <tr><td>Pyknotic density</td><td>{f(ps.densityPerMm2, 0)} per mm² of tissue</td></tr>
                  <tr><td>Pyknotic nuclear size</td><td>{f(ps.meanAreaUm2, 1)} µm² (normal nuclei: {f(ps.normalMeanAreaUm2, 1)} µm²)</td></tr>
                  <tr><td>Pyknotic nuclear shape</td><td>circularity {f(ps.meanCircularity, 2)} · solidity {f(ps.meanSolidity, 2)} · eccentricity {f(ps.meanEccentricity, 2)}</td></tr>
                </tbody>
              </table>
            )}

            {scatter.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <div className="sub" style={{ fontSize: 12, margin: "0 0 4px" }}>
                  Every nucleus: size vs. darkness. Pyknotic nuclei should sit bottom-right of the dashed lines (small and dark):
                  <span style={{ color: PYK_COLOR.pyknotic }}> ● pyknotic</span> <span style={{ color: PYK_COLOR.normal }}> ● normal</span>
                  <span style={{ color: PYK_COLOR.not_evaluated }}> ● not evaluated</span>
                </div>
                <Scatter pts={scatter} xMark={R.use_area ? R.max_area_um2 : null}
                         yMark={R.use_hyper ? (R.hyper_basis === "relative" ? R.min_h_rel : R.min_h_od) : null}
                         yLabel={R.hyper_basis === "relative" ? "H relative to image median" : "mean hematoxylin OD"} />
              </div>
            )}

            {data && live.length > 0 && (
              <details style={{ marginTop: 12 }}>
                <summary style={{ cursor: "pointer", color: "var(--muted)", fontSize: 13 }}>Per-nucleus table (pyknotic first; first 100 of {live.length})</summary>
                <div style={{ overflowX: "auto", maxHeight: 340, overflowY: "auto", marginTop: 8 }}>
                  <table className="tbl">
                    <thead><tr><th>ID</th><th>Status</th><th>Criteria passed</th><th>Area µm²</th><th>Circ.</th><th>Solidity</th><th>Eccentr.</th>
                      <th>Mean H OD</th><th>Gray mean</th><th>Gray min</th><th>Gray SD</th><th>Cytoplasm eosin ×</th></tr></thead>
                    <tbody>
                      {sortedRows.slice(0, 100).map((n) => {
                        const s = finalStatus(n);
                        return (
                          <tr key={n.id}>
                            <td>{n.id}</td>
                            <td style={{ color: s ? PYK_COLOR[s] : undefined }}>{s ? PYK_LABEL[s] : "–"}{n.pykUser ? " (you)" : ""}</td>
                            <td>{n.pykWhy || "–"}</td>
                            <td>{f(n.features?.area_um2 ?? n.area_um2, 1)}</td><td>{f(n.features?.circularity, 2)}</td><td>{f(n.features?.solidity, 2)}</td>
                            <td>{f(n.features?.eccentricity, 2)}</td><td>{f(n.features?.h_mean_od, 2)}</td><td>{f(n.features?.gray_mean, 0)}</td>
                            <td>{f(n.features?.gray_min, 0)}</td><td>{f(n.features?.gray_std, 0)}</td><td>{f(n.features?.ring_e_rel, 2)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </details>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>All images</strong>
              <span className="badge">{rows.length} / {segmented.length} analysed</span>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button disabled={!!busy || enabled === 0} onClick={detectAll}>Detect pyknosis in all images</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportSummary}>Download pyknosis CSV</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportNuclei}>Download nuclei CSV</button>
            </div>
            {rows.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>File</th><th>Group</th><th>Animal</th><th>Region</th><th>Nuclei</th><th>Pyknotic</th><th>% pyknotic</th><th>Pyknotic/mm²</th><th>Mean size µm²</th><th>Corrected</th><th></th></tr></thead>
                  <tbody>
                    {rows.map((i) => {
                      const p = segSummaries[i.id].pyknosis!;
                      return (
                        <tr key={i.id}>
                          <td><div className="fname" title={i.fileName}>{i.fileName}</div></td>
                          <td>{groupName(i.groupId)}</td><td>{i.animalId || "–"}</td><td>{i.region || "–"}</td>
                          <td>{p.evaluated}</td><td><b>{p.pyknotic}</b></td><td>{f(p.percent, 1)}</td><td>{f(p.densityPerMm2, 0)}</td><td>{f(p.meanAreaUm2, 1)}</td>
                          <td>{p.overridden || ""}</td>
                          <td>
                            {!sameRules(p.rules, R) && <span className="badge bad">other settings: re-run</span>}{" "}
                            {p.unclassified > 0 && <span className="badge bad">{p.unclassified} without features</span>}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            <p className="sub" style={{ fontSize: 12, margin: "10px 0 0" }}>
              % pyknotic = pyknotic ÷ evaluated nuclei × 100 (nuclei cut by the image edge are not judged). Density is per mm² of tissue and becomes per-ROI
              in Step 9. Pyknosis is also produced by processing artefacts and by dark glia, so confirm the flags on the image and validate against a
              blinded manual count (Step 14). For statistics the <b>animal</b> is the unit (Step 11).
            </p>
          </div>
        </>
      )}
    </>
  );
}
