"use client";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import NucleiCanvas, { Mode } from "@/components/NucleiCanvas";
import { effectiveCalibration, fmtUm } from "@/lib/calibration";
import { downloadCsv } from "@/lib/csv";
import { idbGet } from "@/lib/imageDb";
import {
  fetchEngines, hitTest, loadSeg, makeSummary, runNucleusAt, runSegment, sameParams, saveSeg,
} from "@/lib/segmentation";
import { useProject } from "@/lib/store";
import type { Nucleus, SegData, SegParams } from "@/lib/types";

const f = (v: number | null | undefined, d = 2) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(d));
type Edit = { kind: "delete" | "add"; id: number };

function Slider({ label, value, min, max, step, unit, onChange, hint }: {
  label: string; value: number; min: number; max: number; step: number; unit?: string; hint?: string;
  onChange: (v: number) => void;
}) {
  return (
    <div className="seg-field">
      <label>{label}</label>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      <span className="badge">{value}{unit ? ` ${unit}` : ""}</span>
      {hint && <span className="sub" style={{ margin: 0, fontSize: 12 }}>{hint}</span>}
    </div>
  );
}

export default function SegmentationPage() {
  const { ready, groups, images, profiles, segParams, segSummaries, setSegParams, setSegSummary, clearSegSummaries } = useProject();
  const [engines, setEngines] = useState<{ classical: boolean; cellpose: boolean } | null | undefined>(undefined);
  const [selId, setSelId] = useState("");
  const selRef = useRef("");
  const [blob, setBlob] = useState<Blob | null>(null);
  const [data, setData] = useState<SegData | null>(null);
  const [mode, setMode] = useState<Mode>("inspect");
  const [showDeleted, setShowDeleted] = useState(false);
  const [undo, setUndo] = useState<Edit[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [errors, setErrors] = useState<string[]>([]);
  const [notice, setNotice] = useState("");

  useEffect(() => { fetchEngines().then(setEngines); }, []);

  useEffect(() => {
    selRef.current = selId;
    setBlob(null); setData(null); setUndo([]); setNotice(""); setMode("inspect");
    if (!selId) return;
    let alive = true;
    idbGet<Blob>("images", selId).then((b) => { if (alive) setBlob(b ?? null); }).catch(() => {});
    loadSeg(selId).then((d) => { if (alive && d) setData(d); }).catch(() => {});
    return () => { alive = false; };
  }, [selId]);

  if (!ready) return null;

  const img = images.find((i) => i.id === selId);
  const groupName = (id: string) => groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const calOf = (id: string) => effectiveCalibration(images.find((i) => i.id === id)!, profiles).umPerPx;
  const calibrated = images.filter((i) => effectiveCalibration(i, profiles).umPerPx);
  const cellposeOn = !!engines?.cellpose && segParams.engine !== "classical";
  const sum = selId ? segSummaries[selId] : undefined;
  const live = data ? data.nuclei.filter((n) => !n.deleted) : [];
  const paramsBad = segParams.min_area_um2 >= segParams.max_area_um2;

  /** Save full result (IndexedDB) + summary (localStorage); refresh the view if it is the open image. */
  async function store(id: string, d: SegData, ranAt?: string) {
    await saveSeg(id, d);
    setSegSummary(id, makeSummary(d, ranAt ?? segSummaries[id]?.ranAt));
    if (selRef.current === id) setData(d);
  }

  async function segmentOne(id: string) {
    const im = images.find((i) => i.id === id)!;
    const um = calOf(id);
    if (!um) throw new Error("not calibrated");
    const b = await idbGet<Blob>("images", id);
    if (!b) throw new Error("image file missing from browser storage");
    const d = await runSegment(b, im.fileName, um, segParams);
    await store(id, d, new Date().toISOString());
    return d;
  }

  async function runSelected() {
    if (!selId) return;
    if ((sum?.edited || (sum?.labeledNeuron ?? 0) + (sum?.labeledNonNeuron ?? 0) > 0 || sum?.neuron || sum?.pyknosis || sum?.morphology) &&
        !window.confirm("Re-running discards your manual additions/deletions and any neuron classification, pyknosis, morphology results, drawn layers or labels for this image. Continue?")) return;
    setErrors([]); setNotice(""); setUndo([]); setBusy("Segmenting…");
    try { await segmentOne(selId); }
    catch (e) { setErrors([`${img?.fileName}: ${e instanceof Error ? e.message : "failed"}`]); }
    setBusy(null);
  }

  async function runAll() {
    setErrors([]); setNotice("");
    const errs: string[] = [];
    images.filter((i) => !calOf(i.id)).forEach((i) => errs.push(`${i.fileName}: skipped, not calibrated.`));
    const todo = calibrated.filter((i) => {
      const sm = segSummaries[i.id];
      if (sm?.edited || (sm?.labeledNeuron ?? 0) + (sm?.labeledNonNeuron ?? 0) > 0 || (sm?.pyknosis?.overridden ?? 0) > 0 || (sm?.morphology?.layers.length ?? 0) > 0) {
        errs.push(`${i.fileName}: skipped, it has manual edits, labels, corrections or drawn layers (re-run it individually to discard them).`);
        return false;
      }
      return true;
    });
    for (let k = 0; k < todo.length; k++) {
      setBusy(`Segmenting ${k + 1} / ${todo.length}…`);
      try { await segmentOne(todo[k].id); }
      catch (e) { errs.push(`${todo[k].fileName}: ${e instanceof Error ? e.message : "failed"}`); }
    }
    setErrors(errs); setBusy(null);
  }

  // ---- manual correction -------------------------------------------------
  async function onPoint(x: number, y: number) {
    if (!data || !blob || !img || busy) return;
    setNotice("");
    if (mode === "delete") {
      const hit = hitTest(data.nuclei, x, y, data.umPerPx);
      if (!hit) { setNotice("No nucleus under that click."); return; }
      setUndo((u) => [...u, { kind: "delete", id: hit.id }]);
      await store(selId, { ...data, nuclei: data.nuclei.map((n) => (n.id === hit.id ? { ...n, deleted: true } : n)) });
    } else if (mode === "add") {
      if (hitTest(data.nuclei, x, y, data.umPerPx)) { setNotice("A nucleus is already outlined there. Use Delete mode to remove it first."); return; }
      setBusy("Outlining nucleus…");
      try {
        const n: Nucleus = await runNucleusAt(blob, img.fileName, data, x, y);
        setUndo((u) => [...u, { kind: "add", id: n.id }]);
        await store(selId, { ...data, nuclei: [...data.nuclei, n], nextId: data.nextId + 1 });
        if (n.method === "disc") setNotice("No clear nucleus found there: added a circle of the typical diameter.");
      } catch (e) { setNotice(e instanceof Error ? e.message : "Could not add nucleus."); }
      setBusy(null);
    }
  }

  async function undoLast() {
    if (!data || !undo.length) return;
    const last = undo[undo.length - 1];
    setUndo((u) => u.slice(0, -1));
    await store(selId, {
      ...data,
      nuclei: last.kind === "delete"
        ? data.nuclei.map((n) => (n.id === last.id ? { ...n, deleted: false } : n))
        : data.nuclei.filter((n) => n.id !== last.id),
    });
  }

  async function restoreDeleted() {
    if (!data) return;
    setUndo([]);
    await store(selId, { ...data, nuclei: data.nuclei.map((n) => ({ ...n, deleted: false })) });
  }

  // ---- export --------------------------------------------------------------
  const rows = images.filter((i) => segSummaries[i.id]).map((i) => ({ img: i, s: segSummaries[i.id] }));

  function exportSummary() {
    downloadCsv("neuroeye_cell_counts.csv", rows.map(({ img: i, s }) => ({
      file_name: i.fileName, group: groupName(i.groupId), animal_id: i.animalId, region: i.region,
      magnification: i.magnification, um_per_px: s.umPerPx,
      total_cells: s.count, auto_cells: s.autoCount, manually_added: s.added, manually_deleted: s.deleted,
      tissue_area_mm2: s.tissueAreaMm2, cells_per_mm2_tissue: s.densityPerMm2,
      mean_nuclear_area_um2: s.meanAreaUm2, median_nuclear_area_um2: s.medianAreaUm2, mean_h_od: s.meanHOd,
      engine: s.engineUsed, diameter_um: s.params.diameter_um, threshold_scale: s.params.threshold_scale,
      cellprob_threshold: s.params.cellprob_threshold, min_area_um2: s.params.min_area_um2, max_area_um2: s.params.max_area_um2,
      split_touching: s.params.split_touching, adaptive: s.params.adaptive,
      bg_od_threshold: s.params.bg_od_threshold, normalize: s.params.normalize,
    })));
  }

  async function exportNuclei() {
    const out: Record<string, string | number | boolean>[] = [];
    for (const { img: i } of rows) {
      const d = await loadSeg(i.id);
      if (!d) continue;
      for (const n of d.nuclei) {
        if (n.deleted) continue;
        out.push({
          file_name: i.fileName, group: groupName(i.groupId), animal_id: i.animalId, region: i.region,
          nucleus_id: n.id, source: n.source, centroid_x_px: n.cx, centroid_y_px: n.cy,
          area_um2: n.area_um2, perimeter_um: n.perimeter_um, equiv_diameter_um: n.equiv_diameter_um,
          mean_h_od: n.mean_h_od, touches_border: n.touches_border,
        });
      }
    }
    downloadCsv("neuroeye_nuclei_level.csv", out);
  }

  const modeBtn = (m: Mode, label: string) => (
    <button className={`tab ${mode === m ? "on" : ""}`} disabled={!data || !!busy} onClick={() => setMode(m)}>{label}</button>
  );

  return (
    <>
      <h1>Nuclei Segmentation</h1>
      <p className="sub">
        H&amp;E module, Step 5. Detects nuclei on the hematoxylin channel, gives the <b>total cell count</b> and size/intensity of every
        nucleus, and lets you correct false and missed detections. Neuron vs. non-neuronal classification comes in Step 6.
      </p>

      {images.length === 0 && <div className="card pending">Upload images first (Step 2) and calibrate them (Step 3).</div>}

      {images.length > 0 && (
        <>
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>Settings (same for every image in the project)</strong>
              <button className="ghost" style={{ color: "var(--text)" }}
                      onClick={() => setSegParams({ diameter_um: 8, threshold_scale: 1, cellprob_threshold: 0, min_area_um2: 10, max_area_um2: 350, split_touching: true, adaptive: false, bg_od_threshold: 0.15, normalize: "none", engine: "auto" })}>
                Reset to defaults
              </button>
            </div>

            <div className="seg-field" style={{ marginTop: 6 }}>
              <label>Method</label>
              <select value={segParams.engine} onChange={(e) => setSegParams({ engine: e.target.value as SegParams["engine"] })}>
                <option value="auto">Auto (Cellpose if available)</option>
                <option value="classical">Classical (threshold + watershed)</option>
                <option value="cellpose" disabled={engines?.cellpose === false}>Cellpose</option>
              </select>
              {engines === null && <span className="badge bad">backend offline</span>}
              {engines && !engines.cellpose && <span className="sub" style={{ margin: 0, fontSize: 12 }}>Cellpose is not installed on the server, the classical method is used.</span>}
            </div>

            <Slider label="Nuclear diameter" value={segParams.diameter_um} min={4} max={24} step={0.5} unit="µm"
                    onChange={(v) => setSegParams({ diameter_um: v })} hint="typical nucleus; also guides splitting" />
            {cellposeOn ? (
              <Slider label="Cell probability threshold" value={segParams.cellprob_threshold} min={-4} max={4} step={0.25}
                      onChange={(v) => setSegParams({ cellprob_threshold: v })} hint="lower = more nuclei" />
            ) : (
              <Slider label="Detection threshold (× Otsu)" value={segParams.threshold_scale} min={0.5} max={1.5} step={0.05}
                      onChange={(v) => setSegParams({ threshold_scale: v })} hint="lower = more sensitive, higher = stricter" />
            )}
            <Slider label="Minimum nuclear area" value={segParams.min_area_um2} min={1} max={100} step={1} unit="µm²"
                    onChange={(v) => setSegParams({ min_area_um2: v })} hint="smaller objects are discarded as debris" />
            <Slider label="Maximum nuclear area" value={segParams.max_area_um2} min={50} max={1000} step={10} unit="µm²"
                    onChange={(v) => setSegParams({ max_area_um2: v })} hint="larger objects are discarded as clumps" />
            <Slider label="Background sensitivity (OD sum)" value={segParams.bg_od_threshold} min={0.05} max={0.4} step={0.01}
                    onChange={(v) => setSegParams({ bg_od_threshold: v })} hint="empty glass is excluded from the tissue area" />
            {paramsBad && <div className="card warn" style={{ marginTop: 6 }}>Minimum area must be smaller than maximum area.</div>}

            <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
              <label className="chk"><input type="checkbox" checked={segParams.split_touching} onChange={(e) => setSegParams({ split_touching: e.target.checked })} /> Split touching nuclei</label>
              {!cellposeOn && (
                <label className="chk"><input type="checkbox" checked={segParams.adaptive} onChange={(e) => setSegParams({ adaptive: e.target.checked })} /> Local (adaptive) threshold for uneven staining</label>
              )}
              <label className="chk"><input type="checkbox" checked={segParams.normalize === "macenko"} onChange={(e) => setSegParams({ normalize: e.target.checked ? "macenko" : "none" })} /> Macenko-normalise before segmenting</label>
            </div>
            <p className="sub" style={{ fontSize: 12, margin: "6px 0 0" }}>
              Normalisation only helps the detection; nuclear intensity (mean H OD) is always measured on the raw image.
              Changing a setting does not alter existing results until you re-run them, so use the same settings for all groups.
            </p>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <strong>Check and correct one image</strong>
            <div className="row" style={{ marginTop: 10, flexWrap: "wrap" }}>
              <select value={selId} onChange={(e) => setSelId(e.target.value)} style={{ maxWidth: 360 }}>
                <option value="">Select an image…</option>
                {images.map((i) => <option key={i.id} value={i.id}>{i.fileName}{segSummaries[i.id] ? `  (${segSummaries[i.id].count} nuclei)` : ""}</option>)}
              </select>
              <button disabled={!selId || !!busy || paramsBad || !calOf(selId)} onClick={runSelected}>
                {sum ? "Re-run segmentation" : "Segment this image"}
              </button>
              {selId && !calOf(selId) && <span className="badge bad">not calibrated: <Link href="/calibration" style={{ color: "inherit" }}>calibrate first</Link></span>}
              {busy && <span className="badge">{busy}</span>}
            </div>
            {errors.length > 0 && <div className="card warn" style={{ marginTop: 8 }}>{errors.map((e, i) => <div key={i}>{e}</div>)}</div>}
            {data && data.warnings.length > 0 && <div className="card warn" style={{ marginTop: 8 }}>{data.warnings.map((w, i) => <div key={i}>{w}</div>)}</div>}

            {data && (
              <>
                <div className="row" style={{ flexWrap: "wrap", marginTop: 6 }}>
                  <span className="sub" style={{ margin: 0 }}>Click mode</span>
                  {modeBtn("inspect", "View")}
                  {modeBtn("delete", "Delete false detection")}
                  {modeBtn("add", "Add missed nucleus")}
                  <button className="ghost" style={{ color: "var(--text)" }} disabled={!undo.length || !!busy} onClick={undoLast}>Undo</button>
                  <label className="chk"><input type="checkbox" checked={showDeleted} onChange={(e) => setShowDeleted(e.target.checked)} /> show deleted</label>
                  {sum && sum.deleted > 0 && <button className="ghost" style={{ color: "var(--text)" }} disabled={!!busy} onClick={restoreDeleted}>Restore {sum.deleted} deleted</button>}
                </div>
                {notice && <div className="card warn" style={{ margin: "6px 0" }}>{notice}</div>}
              </>
            )}

            {selId && <NucleiCanvas source={blob} nuclei={data?.nuclei ?? []} showDeleted={showDeleted} mode={mode} busy={!!busy} onPoint={onPoint} />}
            {selId && !data && blob && !busy && <p className="sub" style={{ fontSize: 13, marginTop: 8 }}>Not segmented yet. Press “Segment this image”.</p>}

            {data && sum && (
              <table className="tbl small" style={{ marginTop: 12 }}>
                <tbody>
                  <tr><td>Total cells (nuclei)</td><td><b>{sum.count}</b> ({sum.autoCount} automatic{sum.added ? ` + ${sum.added} added` : ""}{sum.deleted ? `, ${sum.deleted} deleted` : ""})</td></tr>
                  <tr><td>Tissue area</td><td>{f(sum.tissueAreaMm2, 3)} mm²</td></tr>
                  <tr><td>Cell density</td><td>{f(sum.densityPerMm2, 0)} cells/mm² of tissue</td></tr>
                  <tr><td>Nuclear area (mean / median)</td><td>{f(sum.meanAreaUm2, 1)} / {f(sum.medianAreaUm2, 1)} µm²</td></tr>
                  <tr><td>Mean hematoxylin OD of nuclei</td><td>{f(sum.meanHOd, 3)}</td></tr>
                  <tr><td>Method used</td><td>{sum.engineUsed} · pixel size {fmtUm(sum.umPerPx)} µm/px</td></tr>
                </tbody>
              </table>
            )}

            {data && live.length > 0 && (
              <details style={{ marginTop: 12 }}>
                <summary style={{ cursor: "pointer", color: "var(--muted)", fontSize: 13 }}>Per-nucleus table (first 100 of {live.length})</summary>
                <div style={{ overflowX: "auto", maxHeight: 320, overflowY: "auto", marginTop: 8 }}>
                  <table className="tbl">
                    <thead><tr><th>ID</th><th>Source</th><th>x (px)</th><th>y (px)</th><th>Area µm²</th><th>Perimeter µm</th><th>Eq. diam. µm</th><th>Mean H OD</th><th>Edge</th></tr></thead>
                    <tbody>
                      {live.slice(0, 100).map((n) => (
                        <tr key={n.id}>
                          <td>{n.id}</td><td>{n.source}</td><td>{n.cx.toFixed(0)}</td><td>{n.cy.toFixed(0)}</td>
                          <td>{n.area_um2.toFixed(1)}</td><td>{n.perimeter_um.toFixed(1)}</td><td>{n.equiv_diameter_um.toFixed(1)}</td>
                          <td>{n.mean_h_od.toFixed(3)}</td><td>{n.touches_border ? "yes" : ""}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>All images</strong>
              <span className="badge">{calibrated.length} / {images.length} calibrated · {rows.length} segmented</span>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button disabled={!!busy || !calibrated.length || paramsBad} onClick={runAll}>Segment all calibrated images</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportSummary}>Download counts CSV</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportNuclei}>Download nuclei CSV</button>
              <button className="ghost" disabled={!rows.length || !!busy} onClick={() => { if (window.confirm("Delete all segmentation results, including manual edits?")) { clearSegSummaries(); setData(null); setUndo([]); } }}>Clear results</button>
            </div>
            {rows.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>File</th><th>Group</th><th>Animal</th><th>Region</th><th>Cells</th><th>Cells/mm²</th><th>Mean area µm²</th><th>Edits</th><th></th></tr></thead>
                  <tbody>
                    {rows.map(({ img: i, s }) => {
                      const cur = calOf(i.id);
                      const stale = !cur || Math.abs(cur - s.umPerPx) / s.umPerPx > 1e-9;
                      return (
                        <tr key={i.id}>
                          <td><div className="fname" title={i.fileName}>{i.fileName}</div></td>
                          <td>{groupName(i.groupId)}</td><td>{i.animalId || "–"}</td><td>{i.region || "–"}</td>
                          <td><b>{s.count}</b></td><td>{f(s.densityPerMm2, 0)}</td><td>{f(s.meanAreaUm2, 1)}</td>
                          <td>{s.edited ? `+${s.added} / −${s.deleted}` : ""}</td>
                          <td>
                            {stale && <span className="badge bad">recalibrated: re-run</span>}{" "}
                            {!sameParams(s.params, segParams) && <span className="badge bad">other settings</span>}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            <p className="sub" style={{ fontSize: 12, margin: "10px 0 0" }}>
              Density = cells per mm² of <b>tissue</b> (empty glass excluded). Nuclei cut by the image edge are counted but flagged
              (“Edge”) in the nuclei CSV. For statistics the <b>animal</b>, not the image or cell, is the unit (Step 11).
              Image sets are processed in your browser session; results are stored locally and are not uploaded anywhere except to your own backend.
            </p>
          </div>
        </>
      )}
    </>
  );
}
