"use client";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import NucleiCanvas, { Mode, Overlay, OutlineStyle } from "@/components/NucleiCanvas";
import { effectiveCalibration, fmtUm } from "@/lib/calibration";
import { downloadCsv } from "@/lib/csv";
import { idbGet } from "@/lib/imageDb";
import {
  Pt, RoiInput, analyzeRois, bbox, buildNucleiRows, copyShapeTo, moveTo, rectFromSize, rectPoints, roiAreaMm2, roiColor, roiKey, roiTidyRecords, summaryKey,
} from "@/lib/regions";
import { loadSeg, pointInPolygon } from "@/lib/segmentation";
import { useProject } from "@/lib/store";
import { REGIONS } from "@/lib/types";
import type { ImageRecord, Roi, RoiAnalysisParams, RoiRow, SegData } from "@/lib/types";

const f = (v: unknown, d = 2) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "–");
type Tool = "none" | "rect" | "poly" | "stamp" | "move";
type CopyTarget = "all" | "magnification" | "region" | "group";
const regionOrOther = (r: string) => ((REGIONS as readonly string[]).includes(r) ? r : "Other");
const neutral = (): OutlineStyle => ({ stroke: "#8aa0b3", width: 1 });

export default function RegionsPage() {
  const {
    ready, groups, images, profiles, segParams, morphParams, segSummaries, rois, roiResults, setImageRois, setRoiResults, clearRoiResults,
  } = useProject();
  const [selId, setSelId] = useState("");
  const selRef = useRef("");
  const [blob, setBlob] = useState<Blob | null>(null);
  const [seg, setSeg] = useState<SegData | null>(null);
  const [tool, setTool] = useState<Tool>("none");
  const [draft, setDraft] = useState<Pt[]>([]);
  const [label, setLabel] = useState<string>(REGIONS[0]);
  const [stampW, setStampW] = useState(500);
  const [stampH, setStampH] = useState(500);
  const [moveId, setMoveId] = useState<number | null>(null);
  const [showNuclei, setShowNuclei] = useState(true);
  const [useWhole, setUseWhole] = useState(true);
  const [copyId, setCopyId] = useState<number | null>(null);
  const [copyTarget, setCopyTarget] = useState<CopyTarget>("all");
  const [replaceSame, setReplaceSame] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [errors, setErrors] = useState<string[]>([]);
  const [notice, setNotice] = useState("");
  const [copyLog, setCopyLog] = useState<string[]>([]);

  useEffect(() => {
    selRef.current = selId;
    setBlob(null); setSeg(null); setTool("none"); setDraft([]); setMoveId(null); setCopyId(null); setNotice(""); setCopyLog([]);
    if (!selId) return;
    const rec = images.find((i) => i.id === selId);
    if (rec && (REGIONS as readonly string[]).includes(rec.region)) setLabel(rec.region);
    let alive = true;
    idbGet<Blob>("images", selId).then((b) => { if (alive) setBlob(b ?? null); }).catch(() => {});
    if (segSummaries[selId]) loadSeg(selId).then((d) => { if (alive && d) setSeg(d); }).catch(() => {});
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selId]);

  const img = images.find((i) => i.id === selId);
  const um = img ? effectiveCalibration(img, profiles).umPerPx : null;
  const dims = seg ? { w: seg.width, h: seg.height } : img && img.widthPx ? { w: img.widthPx, h: img.heightPx } : null;
  const list: Roi[] = useMemo(() => rois[selId] ?? [], [rois, selId]);

  const colorOf = useCallback(() => neutral(), []);
  const overlays = useMemo<Overlay[]>(() => {
    const out: Overlay[] = list.map((r) => {
      const a = roiAreaMm2(r.points, um);
      return {
        points: r.points, stroke: roiColor(r.label), fill: `${roiColor(r.label)}22`, width: r.id === moveId ? 4 : 2.5,
        label: `${r.label.replace("Hippocampus – ", "")}${a !== null ? ` · ${a.toFixed(3)} mm²` : ""}`,
      };
    });
    if (draft.length) out.push({ points: draft, stroke: "#ffd43b", closed: false, vertices: true, width: 2, dash: "5 3" });
    return out;
  }, [list, draft, um, moveId]);

  if (!ready) return null;

  const groupName = (id: string) => groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const idx = images.findIndex((i) => i.id === selId);
  const params: RoiAnalysisParams = {
    bg_od_threshold: segParams.bg_od_threshold, empty_od_threshold: morphParams.empty_od_threshold,
    min_vacuole_um2: morphParams.min_vacuole_um2, max_vacuole_um2: morphParams.max_vacuole_um2, exclude_border: morphParams.exclude_border,
  };

  // ---- ROI editing -----------------------------------------------------------
  function save(next: Roi[]) { setImageRois(selId, next); }
  const nextId = () => Math.max(0, ...list.map((r) => r.id)) + 1;
  function addRoi(points: Pt[], kind: Roi["kind"]) {
    save([...list, { id: nextId(), label, kind, points, createdAt: new Date().toISOString() }]);
  }

  function onPoint(x: number, y: number) {
    if (busy || tool === "none") return;
    setNotice("");
    const p: Pt = [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
    if (tool === "poly") { setDraft((d) => [...d, p]); return; }
    if (tool === "rect") {
      if (!draft.length) { setDraft([p]); return; }
      const [a] = draft;
      if (Math.abs(p[0] - a[0]) < 5 || Math.abs(p[1] - a[1]) < 5) { setNotice("Click the opposite corner, away from the first one."); return; }
      addRoi(rectPoints(a[0], a[1], p[0], p[1]), "rectangle"); setDraft([]); return;
    }
    if (tool === "stamp") {
      if (!um) { setNotice("Calibrate this image first: the size is given in µm."); return; }
      const pts = rectFromSize(p[0], p[1], stampW, stampH, um, dims?.w ?? 1e9, dims?.h ?? 1e9);
      if (!pts) { setNotice("That rectangle is larger than the image."); return; }
      addRoi(pts, "rectangle"); return;
    }
    if (tool === "move" && moveId !== null) {
      save(list.map((r) => (r.id === moveId ? { ...r, points: moveTo(r.points, p[0], p[1], dims?.w ?? 1e9, dims?.h ?? 1e9) } : r)));
    }
  }

  function finishPolygon() {
    if (draft.length < 3) { setNotice("A polygon needs at least 3 points."); return; }
    addRoi(draft, "polygon"); setDraft([]);
  }
  const chooseTool = (t: Tool) => { setTool(t); setDraft([]); setNotice(""); if (t !== "move") setMoveId(null); };

  function copySize() {
    const src = list.find((r) => r.id === copyId);
    if (!src || !img) return;
    if (!um) { setCopyLog(["The source image is not calibrated."]); return; }
    const targets = images.filter((t) => t.id !== img.id && (
      copyTarget === "all" ||
      (copyTarget === "magnification" && t.magnification === img.magnification) ||
      (copyTarget === "region" && t.region === img.region) ||
      (copyTarget === "group" && t.groupId === img.groupId)));
    const log: string[] = [];
    let ok = 0;
    for (const t of targets) {
      const tum = effectiveCalibration(t, profiles).umPerPx;
      if (!tum) { log.push(`${t.fileName}: not calibrated, skipped.`); continue; }
      if (!t.widthPx || !t.heightPx) { log.push(`${t.fileName}: image size unknown, skipped.`); continue; }
      const pts = copyShapeTo(src.points, um, tum, t.widthPx, t.heightPx);
      if (!pts) { log.push(`${t.fileName}: the ROI is larger than this image, skipped.`); continue; }
      const existing = rois[t.id] ?? [];
      const dup = existing.filter((r) => r.label === src.label);
      if (dup.length && !replaceSame) { log.push(`${t.fileName}: already has a ${src.label} ROI, skipped.`); continue; }
      const kept = existing.filter((r) => r.label !== src.label || !replaceSame);
      setImageRois(t.id, [...kept, { id: Math.max(0, ...existing.map((r) => r.id)) + 1, label: src.label, kind: src.kind, points: pts, createdAt: new Date().toISOString() }]);
      ok++;
    }
    setCopyLog([`Copied to ${ok} of ${targets.length} images (same size in µm, centred; use “Move” to reposition).`, ...log]);
  }

  // ---- analysis --------------------------------------------------------------
  function roiInputs(i: ImageRecord, d: { w: number; h: number } | null): RoiInput[] {
    const mine = rois[i.id] ?? [];
    if (mine.length) return mine.map((r) => ({ id: r.id, label: r.label, points: r.points }));
    if (useWhole && d) return [{ id: 0, label: regionOrOther(i.region), points: rectPoints(0, 0, d.w, d.h), whole_image: true }];
    return [];
  }
  const currentRoiKey = (i: ImageRecord) => ((rois[i.id] ?? []).length ? roiKey(rois[i.id]) : "whole");

  async function analyseOne(i: ImageRecord) {
    const cal = effectiveCalibration(i, profiles).umPerPx;
    if (!cal) throw new Error("not calibrated");
    const b = await idbGet<Blob>("images", i.id);
    if (!b) throw new Error("image file missing from browser storage");
    const d = segSummaries[i.id] ? await loadSeg(i.id) : null;
    if (d && Math.abs(d.umPerPx - cal) / cal > 1e-9) throw new Error("calibration changed since segmentation: re-run Step 5 for this image");
    const dm = d ? { w: d.width, h: d.height } : i.widthPx ? { w: i.widthPx, h: i.heightPx } : null;
    const inputs = roiInputs(i, dm);
    if (!inputs.length) throw new Error("no ROI drawn (tick “whole image” to analyse it without ROIs)");
    const rows = await analyzeRois(b, i.fileName, cal, inputs, d ? buildNucleiRows(d) : [], params);
    setRoiResults(i.id, {
      ranAt: new Date().toISOString(), umPerPx: cal, roiKey: currentRoiKey(i), inputsKey: summaryKey(segSummaries[i.id]),
      segmented: !!d, params, rows,
    });
  }

  async function runSelected() {
    if (!img) return;
    setErrors([]); setBusy("Analysing…");
    try { await analyseOne(img); } catch (e) { setErrors([`${img.fileName}: ${e instanceof Error ? e.message : "failed"}`]); }
    setBusy(null);
  }

  async function runAll() {
    setErrors([]);
    const errs: string[] = [];
    const todo = images.filter((i) => (rois[i.id]?.length ?? 0) > 0 || useWhole);
    for (let k = 0; k < todo.length; k++) {
      setBusy(`Image ${k + 1} / ${todo.length}…`);
      try { await analyseOne(todo[k]); } catch (e) { errs.push(`${todo[k].fileName}: ${e instanceof Error ? e.message : "failed"}`); }
    }
    setErrors(errs); setBusy(null);
  }

  // ---- results ---------------------------------------------------------------
  const flat = images.flatMap((i) => (roiResults[i.id]?.rows ?? []).map((row) => ({ img: i, set: roiResults[i.id], row })));

  const stale = (i: ImageRecord): string[] => {
    const s = roiResults[i.id];
    if (!s) return [];
    const out: string[] = [];
    const cal = effectiveCalibration(i, profiles).umPerPx;
    if (s.roiKey !== currentRoiKey(i)) out.push("ROIs changed");
    if (!cal || Math.abs(cal - s.umPerPx) / s.umPerPx > 1e-9) out.push("recalibrated");
    if (s.inputsKey !== summaryKey(segSummaries[i.id])) out.push("nuclei/classification changed");
    if (JSON.stringify(s.params) !== JSON.stringify(params)) out.push("other settings");
    return out;
  };

  const tidyRecords = () => roiTidyRecords(images, roiResults, groupName);

  async function exportNuclei() {
    const out: Record<string, string | number | boolean | null>[] = [];
    for (const i of images) {
      const s = roiResults[i.id];
      if (!s || !s.segmented) continue;
      const d = await loadSeg(i.id);
      if (!d) continue;
      const mine = rois[i.id] ?? [];
      const defs: { id: number; label: string; pts: Pt[]; whole: boolean }[] = mine.length
        ? mine.map((r) => ({ id: r.id, label: r.label, pts: r.points, whole: false }))
        : [{ id: 0, label: regionOrOther(i.region), pts: rectPoints(0, 0, d.width, d.height), whole: true }];
      for (const n of d.nuclei) {
        if (n.deleted) continue;
        for (const r of defs) {
          if (!pointInPolygon(n.cx, n.cy, r.pts)) continue;
          out.push({
            file_name: i.fileName, animal_id: i.animalId, group: groupName(i.groupId), region: r.label, roi_id: r.id, whole_image: r.whole,
            nucleus_id: n.id, centroid_x_px: n.cx, centroid_y_px: n.cy, touches_border: n.touches_border,
            area_um2: n.features?.area_um2 ?? n.area_um2, perimeter_um: n.features?.perimeter_um ?? n.perimeter_um,
            circularity: n.features?.circularity ?? "", solidity: n.features?.solidity ?? "", aspect_ratio: n.features?.aspect_ratio ?? "",
            eccentricity: n.features?.eccentricity ?? "", class: n.cls ?? "", pyknosis: (n.pykUser ?? n.pyk) ?? "", mean_h_od: n.mean_h_od,
          });
        }
      }
    }
    downloadCsv("neuroeye_nuclei_by_region.csv", out);
  }

  const toolBtn = (t: Tool, text: string, disabled = false) => (
    <button className={`tab ${tool === t ? "on" : ""}`} disabled={disabled || !!busy || !img} onClick={() => chooseTool(tool === t ? "none" : t)}>{text}</button>
  );
  const sel = selId ? segSummaries[selId] : undefined;
  const selSet = selId ? roiResults[selId] : undefined;
  const mode: Mode = tool === "none" || (tool === "move" && moveId === null) ? "inspect" : "draw";
  const withRois = images.filter((i) => (rois[i.id]?.length ?? 0) > 0).length;

  return (
    <>
      <h1>Regions</h1>
      <p className="sub">
        H&amp;E module, Step 9. Outline <b>regions of interest</b> (cortex, hippocampus CA1/CA2/CA3/DG, PFC) on each image, then run the analysis
        <b> inside each region only</b>: area in mm², stain intensity, cell-free area, and the cell count, neuron, pyknosis and morphology results of the
        nuclei in it. Use the same ROI size on every image so the sampled area is consistent.
      </p>

      {images.length === 0 && <div className="card pending">Upload images first (Step 2).</div>}

      {images.length > 0 && (
        <>
          <div className="card">
            <strong>1 · Draw the regions</strong>
            <div className="row" style={{ marginTop: 10, flexWrap: "wrap" }}>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={idx <= 0} onClick={() => setSelId(images[idx - 1].id)}>◀</button>
              <select value={selId} onChange={(e) => setSelId(e.target.value)} style={{ maxWidth: 380 }}>
                <option value="">Select an image…</option>
                {images.map((i) => <option key={i.id} value={i.id}>{i.fileName}{(rois[i.id]?.length ?? 0) ? `  (${rois[i.id].length} ROI)` : ""}</option>)}
              </select>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={idx < 0 || idx >= images.length - 1} onClick={() => setSelId(images[idx + 1].id)}>▶</button>
              {img && (um
                ? <span className="badge">{fmtUm(um)} µm/px</span>
                : <span className="badge bad">not calibrated: <Link href="/calibration" style={{ color: "inherit" }}>calibrate</Link> to get areas</span>)}
              <span className="badge">{withRois} / {images.length} images have ROIs</span>
            </div>

            {img && (
              <>
                <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
                  <span className="sub" style={{ margin: 0 }}>Region</span>
                  <select value={label} onChange={(e) => setLabel(e.target.value)}>{REGIONS.map((r) => <option key={r}>{r}</option>)}</select>
                  {toolBtn("rect", "Rectangle (2 corners)")}
                  {toolBtn("poly", "Polygon")}
                  {toolBtn("stamp", "Fixed-size rectangle", !um)}
                  {tool === "stamp" && (
                    <>
                      <input type="number" min={10} step={10} value={stampW} onChange={(e) => setStampW(Number(e.target.value))} style={{ width: 80 }} />
                      <span className="sub" style={{ margin: 0 }}>×</span>
                      <input type="number" min={10} step={10} value={stampH} onChange={(e) => setStampH(Number(e.target.value))} style={{ width: 80 }} />
                      <span className="sub" style={{ margin: 0 }}>µm</span>
                    </>
                  )}
                  {tool === "poly" && (
                    <>
                      <button disabled={draft.length < 3} onClick={finishPolygon}>Finish ({draft.length} points)</button>
                      <button className="ghost" style={{ color: "var(--text)" }} disabled={!draft.length} onClick={() => setDraft((d) => d.slice(0, -1))}>Undo point</button>
                    </>
                  )}
                  {tool === "move" && <span className="badge">{moveId === null ? "choose a region below, then click its new centre" : "click the new centre on the image"}</span>}
                  {seg && <label className="chk"><input type="checkbox" checked={showNuclei} onChange={(e) => setShowNuclei(e.target.checked)} /> show nuclei</label>}
                </div>
                <p className="sub" style={{ fontSize: 12, margin: "4px 0" }}>
                  {tool === "rect" && "Click two opposite corners."}
                  {tool === "poly" && "Click around the region, then press Finish."}
                  {tool === "stamp" && "Click where the centre of the rectangle should be. The same size in µm gives the same sampled area on every image."}
                  {tool === "none" && "Pick a tool to draw. Regions are saved with the project and can be re-used to re-run the analysis."}
                </p>
                {notice && <div className="card warn" style={{ margin: "6px 0" }}>{notice}</div>}
              </>
            )}

            {selId && (
              <NucleiCanvas
                source={blob} nuclei={showNuclei ? seg?.nuclei ?? [] : []} showDeleted={false} mode={mode} busy={!!busy} onPoint={onPoint}
                colorOf={colorOf} overlays={overlays}
                legend={<>{REGIONS.filter((r) => list.some((x) => x.label === r)).map((r) => <span key={r} className="legend"><i style={{ background: roiColor(r) }} /> {r}</span>)}</>}
              />
            )}

            {img && list.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>#</th><th>Region</th><th>Shape</th><th>Size</th><th>Area mm²</th><th></th></tr></thead>
                  <tbody>
                    {list.map((r) => {
                      const b = bbox(r.points);
                      return (
                        <tr key={r.id}>
                          <td>{r.id}</td>
                          <td>
                            <select value={r.label} onChange={(e) => save(list.map((x) => (x.id === r.id ? { ...x, label: e.target.value } : x)))}>
                              {REGIONS.map((l) => <option key={l}>{l}</option>)}
                            </select>
                          </td>
                          <td>{r.kind}</td>
                          <td>{um ? `${(b.w * um).toFixed(0)} × ${(b.h * um).toFixed(0)} µm` : "–"}</td>
                          <td><b>{f(roiAreaMm2(r.points, um), 4)}</b></td>
                          <td>
                            <button className="ghost" style={{ color: "var(--text)" }} onClick={() => { setTool("move"); setMoveId(r.id); setDraft([]); }}>Move</button>{" "}
                            <button className="ghost" style={{ color: "var(--text)" }} disabled={!um} onClick={() => { setCopyId(copyId === r.id ? null : r.id); setCopyLog([]); }}>Copy size…</button>{" "}
                            <button className="ghost" onClick={() => { save(list.filter((x) => x.id !== r.id)); if (moveId === r.id) setMoveId(null); if (copyId === r.id) setCopyId(null); }}>Delete</button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {copyId !== null && (
              <div className="card" style={{ marginTop: 10 }}>
                <strong style={{ fontSize: 13 }}>Copy this ROI’s size and shape to other images</strong>
                <div className="row" style={{ flexWrap: "wrap", marginTop: 6 }}>
                  <span className="sub" style={{ margin: 0 }}>Copy to</span>
                  <select value={copyTarget} onChange={(e) => setCopyTarget(e.target.value as CopyTarget)}>
                    <option value="all">all other images</option>
                    <option value="magnification">images with the same magnification</option>
                    <option value="region">images with the same region (metadata)</option>
                    <option value="group">images of the same group</option>
                  </select>
                  <label className="chk"><input type="checkbox" checked={replaceSame} onChange={(e) => setReplaceSame(e.target.checked)} /> replace an existing ROI with the same region</label>
                  <button onClick={copySize}>Copy</button>
                </div>
                <p className="sub" style={{ fontSize: 12, margin: "4px 0 0" }}>
                  The copy has the same physical size in µm on each target (using its own calibration) and is centred on it. Open each image and use “Move” to place it over the right structure.
                </p>
                {copyLog.map((l, i) => <div key={i} className="sub" style={{ fontSize: 12, margin: "2px 0" }}>{l}</div>)}
              </div>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <strong>2 · Analyse inside the regions</strong>
            <p className="sub" style={{ fontSize: 12, margin: "4px 0 6px" }}>
              Uses the settings of the earlier steps (tissue threshold from Step 5, cell-free limits and edge handling from Step 8). Counts, neurons, pyknosis and shape
              statistics use the nuclei of Steps 5–8 whose <b>centre</b> lies inside the ROI; run those steps first for the images you want. Densities are per mm² of ROI
              (the sampled area) and per mm² of tissue in it.
            </p>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <label className="chk"><input type="checkbox" checked={useWhole} onChange={(e) => setUseWhole(e.target.checked)} /> analyse the whole image when it has no ROI</label>
              <button disabled={!img || !!busy} onClick={runSelected}>Analyse this image</button>
              <button disabled={!!busy} onClick={runAll}>Analyse all images</button>
              {busy && <span className="badge">{busy}</span>}
            </div>
            {img && (
              <div className="sub" style={{ fontSize: 12, margin: "6px 0 0" }}>
                This image: nuclei {sel ? "✓" : "✗ (Step 5)"} · neurons {sel?.neuron ? "✓" : "✗ (Step 6)"} · pyknosis {sel?.pyknosis ? "✓" : "✗ (Step 7)"} · shape statistics {sel?.morphology?.nUsed ? "✓" : "✗ (Step 8)"}
              </div>
            )}
            {errors.length > 0 && <div className="card warn" style={{ marginTop: 8 }}>{errors.map((e, i) => <div key={i}>{e}</div>)}</div>}

            {img && selSet && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>Region</th><th>ROI mm²</th><th>Tissue mm²</th><th>Nuclei</th><th>Nuclei/mm²</th><th>Neurons</th><th>Neurons/mm²</th><th>% pyknotic</th><th>H OD</th><th>Cell-free %</th></tr></thead>
                  <tbody>
                    {selSet.rows.map((r: RoiRow) => (
                      <tr key={r.roi_id}>
                        <td>{r.whole_image ? `${r.roi_label} (whole image)` : r.roi_label}</td><td>{f(r.roi_area_mm2, 4)}</td><td>{f(r.tissue_in_roi_mm2, 4)}</td>
                        <td>{f(r.nuclei_count, 0)}</td><td>{f(r.nuclei_per_mm2_roi, 0)}</td><td>{f(r.neuron_count, 0)}</td><td>{f(r.neurons_per_mm2_roi, 0)}</td>
                        <td>{f(r.pyknotic_percent, 1)}</td><td>{f(r.h_mean_od, 3)}</td><td>{f(r.cell_free_pct, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {selSet.rows.flatMap((r) => r.warnings).map((w, i) => <div key={i} className="card warn" style={{ marginTop: 6 }}>{w}</div>)}
              </div>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>3 · Results: one row per image and region</strong>
              <span className="badge">{flat.length} rows · {Object.keys(roiResults).length} images</span>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button disabled={!flat.length} onClick={() => downloadCsv("neuroeye_roi_summary.csv", tidyRecords())}>Download tidy table (CSV)</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!flat.length} onClick={exportNuclei}>Download nuclei with region (CSV)</button>
              <button className="ghost" disabled={!flat.length || !!busy} onClick={() => { if (window.confirm("Delete all region results? (the ROIs themselves are kept)")) clearRoiResults(); }}>Clear results</button>
            </div>
            {flat.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>Image</th><th>Animal</th><th>Group</th><th>Region</th><th>ROI mm²</th><th>Nuclei</th><th>Nuclei/mm²</th><th>Neurons</th><th>Neurons/mm²</th><th>% pyknotic</th><th>Pyknotic/mm²</th><th>Mean area µm²</th><th>Cell-free %</th><th></th></tr></thead>
                  <tbody>
                    {flat.map(({ img: i, row }) => (
                      <tr key={`${i.id}-${row.roi_id}`}>
                        <td><div className="fname" title={i.fileName}>{i.fileName}</div></td><td>{i.animalId || "–"}</td><td>{groupName(i.groupId)}</td>
                        <td>{row.whole_image ? `${row.roi_label} (whole)` : row.roi_label}</td><td>{f(row.roi_area_mm2, 4)}</td>
                        <td>{f(row.nuclei_count, 0)}</td><td>{f(row.nuclei_per_mm2_roi, 0)}</td><td>{f(row.neuron_count, 0)}</td><td>{f(row.neurons_per_mm2_roi, 0)}</td>
                        <td>{f(row.pyknotic_percent, 1)}</td><td>{f(row.pyknotic_per_mm2_roi, 0)}</td><td>{f(row.area_um2_mean, 1)}</td><td>{f(row.cell_free_pct, 2)}</td>
                        <td>{stale(i).map((s) => <span key={s} className="badge bad" style={{ marginRight: 4 }}>{s}: re-run</span>)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="sub" style={{ fontSize: 12, margin: "10px 0 0" }}>
              A value shown as “–” means that step has not been run for the image (for example neurons not classified yet). The tidy table has every parameter as a column,
              ready for Step 11. For statistics the <b>animal</b> is the unit: average the regions of an animal first, never pool cells or fields.
            </p>
          </div>
        </>
      )}
    </>
  );
}
