"use client";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { effectiveCalibration } from "@/lib/calibration";
import { downloadCsv } from "@/lib/csv";
import { idbGet, idbPut } from "@/lib/imageDb";
import { TrainRow, trainingRows } from "@/lib/neurons";
import {
  base64ToBlob, canonical, describeSet, hashText, makeParamSet, normalizeImported, paramsFromState, resultToSegData, runPipelineApi, safeStem,
} from "@/lib/pipeline";
import { finalStatus } from "@/lib/pyknosis";
import { Pt, rectPoints, roiKey, roiTidyRecords, summaryKey } from "@/lib/regions";
import { loadSeg, makeSummary, pointInPolygon, saveSeg } from "@/lib/segmentation";
import { useProject } from "@/lib/store";
import { REGIONS } from "@/lib/types";
import type { ImageRecord, ParamSet, SegSummary } from "@/lib/types";
import { API_URL } from "@/lib/api";
import { downloadBlob, downloadJson, makeZip } from "@/lib/zip";

type State = "queued" | "running" | "ran" | "cached" | "skipped" | "error";
type Status = { state: State; msg?: string; seconds?: number };
const f = (v: unknown, d = 1) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "–");
const regionOrOther = (r: string) => ((REGIONS as readonly string[]).includes(r) ? r : "Other");
const FEATURE_COLS = ["area_um2", "perimeter_um", "circularity", "solidity", "aspect_ratio", "eccentricity", "h_mean_od", "h_max_od", "h_rel", "h_cv",
  "h_std_od", "gray_mean", "gray_min", "gray_std", "nucleolus_ratio", "ring_e_rel", "ring_h_rel", "ring_e_od", "ring_h_od"];
const STATE_COLOR: Record<State, string> = { queued: "#9aa7b4", running: "#4cc9f0", ran: "#3fb950", cached: "#3fb950", skipped: "#e3c565", error: "#f85149" };

/** Manual work that a batch run must not silently overwrite. */
const isProtected = (s: SegSummary | undefined) =>
  !!s && (s.edited || (s.labeledNeuron ?? 0) + (s.labeledNonNeuron ?? 0) > 0 || (s.pyknosis?.overridden ?? 0) > 0 || (s.morphology?.layers.length ?? 0) > 0);

export default function PipelinePage() {
  const {
    ready, groups, images, profiles, segParams, neuronRules, neuronMethod, pyknosisRules, morphParams, segSummaries, rois, roiResults,
    paramSets, activeParamSetId, pipelineRuns, setSegParams, setNeuronRules, setNeuronMethod, setPyknosisRules, setMorphParams,
    setSegSummary, setRoiResults, addParamSet, removeParamSet, setActiveParamSet, setPipelineRun, clearPipelineRuns,
  } = useProject();
  const [newName, setNewName] = useState("");
  const [useWhole, setUseWhole] = useState(true);
  const [includeQc, setIncludeQc] = useState(true);
  const [force, setForce] = useState(false);
  const [overwrite, setOverwrite] = useState(false);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number; startedAt: number } | null>(null);
  const [now, setNow] = useState(Date.now());
  const [statuses, setStatuses] = useState<Record<string, Status>>({});
  const [errors, setErrors] = useState<string[]>([]);
  const [info, setInfo] = useState<{ pipeline_version: string; code_hash: string; output_dir: string | null } | null | undefined>(undefined);
  const [qcView, setQcView] = useState<{ id: string; url: string } | null>(null);
  const cancelRef = useRef(false);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    fetch(`${API_URL}/he/pipeline/info`, { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).then(setInfo).catch(() => setInfo(null));
  }, []);
  useEffect(() => {
    if (!busy) return;
    const t = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(t);
  }, [busy]);
  useEffect(() => () => { if (qcView) URL.revokeObjectURL(qcView.url); }, [qcView]);

  if (!ready) return null;

  const groupName = (id: string) => groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const active: ParamSet | undefined = paramSets.find((s) => s.id === activeParamSetId);
  const stateParams = () => ({ segParams, neuronRules, neuronMethod, pyknosisRules, morphParams, useWhole });

  // ---- parameter sets --------------------------------------------------------
  async function createSet() {
    const name = newName.trim() || `Set ${paramSets.length + 1} (${new Date().toISOString().slice(0, 10)})`;
    addParamSet(await makeParamSet(name, paramsFromState(stateParams())));
    setNewName("");
  }

  async function importSet(file: File | undefined) {
    if (!file) return;
    try {
      const { name, params } = normalizeImported(JSON.parse(await file.text()));
      addParamSet(await makeParamSet(name, params));
      setErrors([]);
    } catch (e) { setErrors([`Could not import ${file.name}: ${e instanceof Error ? e.message : "invalid file"}`]); }
  }

  function useInSteps(s: ParamSet) {
    setSegParams(s.params.seg); setNeuronRules(s.params.neuron.rules); setNeuronMethod(s.params.neuron.method);
    setPyknosisRules(s.params.pyknosis);
    const { ring_um: _r, ...morph } = s.params.morph; void _r;
    setMorphParams(morph);
  }

  const downloadSet = (s: ParamSet) =>
    downloadJson(`analysis_parameters_${safeStem(s.name)}.json`, {
      parameter_set: s,
      software: { app: "NeuroEYE", module: "he", pipeline_version: info?.pipeline_version ?? null, code_hash: info?.code_hash ?? null },
      exported_at: new Date().toISOString(),
    });

  // ---- the batch ------------------------------------------------------------
  const setStatus = (id: string, st: Status) => setStatuses((x) => ({ ...x, [id]: st }));

  async function gatherTraining(): Promise<TrainRow[]> {
    const rows: TrainRow[] = [];
    for (const i of images) {
      if (!segSummaries[i.id]) continue;
      const d = await loadSeg(i.id);
      if (d) rows.push(...trainingRows(d));
    }
    return rows;
  }

  async function runBatch() {
    if (!active || busy) return;
    const set = active;
    setErrors([]); setBusy(true); cancelRef.current = false;
    setStatuses(Object.fromEntries(images.map((i) => [i.id, { state: "queued" as State }])));
    let training: TrainRow[] | null = null;
    let trainingKey = "";
    try {
      if (set.params.neuron.method === "model") {
        training = await gatherTraining();
        const n = { neuron: training.filter((t) => t.label === "neuron").length, non_neuron: training.filter((t) => t.label === "non_neuron").length };
        if (n.neuron < 5 || n.non_neuron < 5) {
          throw new Error(`This parameter set uses the random forest and needs at least 5 labelled cells of each class (Step 7 page); found ${n.neuron} neurons and ${n.non_neuron} non-neuronal.`);
        }
        trainingKey = await hashText(canonical(training));
      }
    } catch (e) { setErrors([e instanceof Error ? e.message : "failed"]); setBusy(false); return; }

    const t0 = Date.now();
    setProgress({ done: 0, total: images.length, startedAt: t0 });
    let done = 0;
    for (const img of images) {
      if (cancelRef.current) { setStatus(img.id, { state: "skipped", msg: "cancelled" }); continue; }
      setStatus(img.id, { state: "running" });
      try {
        const um = effectiveCalibration(img, profiles).umPerPx;
        if (!um) throw new Error("not calibrated");
        const mine = rois[img.id] ?? [];
        if (!mine.length && !set.params.use_whole_image) throw new Error("no ROI drawn, and this parameter set does not analyse whole images");
        const roiK = mine.length ? roiKey(mine) : "whole";
        const key = `${img.id}|${img.sizeBytes}|${um}|${roiK}|${set.hash}|${trainingKey}`;
        const sm = segSummaries[img.id];
        if (!overwrite && isProtected(sm)) { setStatus(img.id, { state: "skipped", msg: "has manual work (edits, labels, corrections or layers): kept" }); done++; setProgress({ done, total: images.length, startedAt: t0 }); continue; }
        if (!force && sm && pipelineRuns[img.id]?.cacheKey === key && pipelineRuns[img.id].hasQc === includeQc) {
          setStatus(img.id, { state: "cached", msg: "already analysed with these settings" }); done++; setProgress({ done, total: images.length, startedAt: t0 }); continue;
        }
        const blob = await idbGet<Blob>("images", img.id);
        if (!blob) throw new Error("image file missing from browser storage");
        const ts = performance.now();
        abortRef.current = new AbortController();
        const res = await runPipelineApi({ blob, img, groupName: groupName(img.groupId), umPerPx: um, rois: mine, set, training, includeQc, useCache: !force, signal: abortRef.current.signal });
        const seconds = (performance.now() - ts) / 1000;

        const d = resultToSegData(res, um, set, training);
        await saveSeg(img.id, d);
        const ranAt = new Date().toISOString();
        const summary = makeSummary(d, ranAt);
        setSegSummary(img.id, summary);
        const p = set.params;
        setRoiResults(img.id, {
          ranAt, umPerPx: um, roiKey: roiK, inputsKey: summaryKey(summary), segmented: true,
          params: { bg_od_threshold: p.seg.bg_od_threshold, empty_od_threshold: p.morph.empty_od_threshold, min_vacuole_um2: p.morph.min_vacuole_um2, max_vacuole_um2: p.morph.max_vacuole_um2, exclude_border: p.morph.exclude_border },
          rows: res.rois,
        });
        if (res.qc_png_base64) await idbPut("thumbs", `qc:${img.id}`, base64ToBlob(res.qc_png_base64));
        setPipelineRun(img.id, {
          setId: set.id, setName: set.name, paramsHash: set.hash, cacheKey: key, ranAt, seconds: Math.round(seconds * 10) / 10,
          engineUsed: res.engine_used, codeHash: res.code_hash, pipelineVersion: res.pipeline_version, serverCache: res.cached,
          nNuclei: res.nuclei.length, nRois: res.rois.length, hasQc: !!res.qc_png_base64, warnings: res.warnings,
        });
        setStatus(img.id, { state: "ran", msg: res.cached ? "from the server cache" : undefined, seconds });
      } catch (e) {
        const aborted = e instanceof DOMException && e.name === "AbortError";
        setStatus(img.id, { state: aborted ? "skipped" : "error", msg: aborted ? "cancelled" : e instanceof Error ? e.message : "failed" });
        if (aborted) cancelRef.current = true;
      }
      done++;
      setProgress({ done, total: images.length, startedAt: t0 });
    }
    setBusy(false);
  }

  function cancel() { cancelRef.current = true; abortRef.current?.abort(); }

  // ---- QC images --------------------------------------------------------------
  async function viewQc(id: string) {
    const b = await idbGet<Blob>("thumbs", `qc:${id}`);
    if (!b) return;
    if (qcView) URL.revokeObjectURL(qcView.url);
    setQcView({ id, url: URL.createObjectURL(b) });
  }
  async function downloadQc(i: ImageRecord) {
    const b = await idbGet<Blob>("thumbs", `qc:${i.id}`);
    if (b) downloadBlob(`${safeStem(i.fileName)}_qc.png`, b);
  }
  async function downloadAllQc() {
    const files: { name: string; data: Uint8Array }[] = [];
    for (const i of images) {
      const b = await idbGet<Blob>("thumbs", `qc:${i.id}`);
      if (b) files.push({ name: `qc/${safeStem(i.fileName)}_${i.id.slice(-6)}_qc.png`, data: new Uint8Array(await b.arrayBuffer()) });
    }
    if (files.length) downloadBlob("neuroeye_qc_images.zip", makeZip(files));
  }

  // ---- tables ----------------------------------------------------------------
  const runRows = images.filter((i) => pipelineRuns[i.id]);

  async function exportNuclei() {
    const out: Record<string, string | number | boolean | null>[] = [];
    for (const i of runRows) {
      const d = await loadSeg(i.id);
      if (!d) continue;
      const mine = rois[i.id] ?? [];
      const defs: { label: string; pts: Pt[] }[] = mine.length ? mine.map((r) => ({ label: r.label, pts: r.points })) : [{ label: regionOrOther(i.region), pts: rectPoints(0, 0, d.width, d.height) }];
      for (const n of d.nuclei) {
        if (n.deleted) continue;
        out.push({
          file_name: i.fileName, group: groupName(i.groupId), animal_id: i.animalId, region: i.region, magnification: i.magnification,
          nucleus_id: n.id, centroid_x_px: n.cx, centroid_y_px: n.cy, equiv_diameter_um: n.equiv_diameter_um, touches_border: n.touches_border,
          ...Object.fromEntries(FEATURE_COLS.map((k) => [k, n.features?.[k] ?? ""])),
          class: n.cls ?? "", class_score: n.clsScore ?? "", criteria_neuron: n.clsWhy ?? "",
          pyknosis: finalStatus(n) ?? "", pyknosis_automatic: n.pyk ?? "", pyknosis_manual: n.pykUser ?? "", criteria_pyknosis: n.pykWhy ?? "",
          rois: defs.filter((r) => pointInPolygon(n.cx, n.cy, r.pts)).map((r) => r.label).join("; "),
        });
      }
    }
    downloadCsv("neuroeye_nuclei_table.csv", out);
  }

  const elapsed = progress ? Math.round((now - progress.startedAt) / 1000) : 0;
  const remaining = progress && progress.done > 0 && progress.done < progress.total ? Math.round(((now - progress.startedAt) / progress.done) * (progress.total - progress.done) / 1000) : null;
  const counts = Object.values(statuses).reduce((a, s) => ({ ...a, [s.state]: (a[s.state] ?? 0) + 1 }), {} as Partial<Record<State, number>>);

  return (
    <>
      <h1>Batch Pipeline</h1>
      <p className="sub">
        H&amp;E module, Step 10. Runs the <b>whole analysis</b> (nuclei, features, neurons, pyknosis, ROI measurements, morphology and a QC overlay) on every image with
        <b> one saved parameter set</b>, so all images of a comparison are analysed with identical settings. Unchanged images are not re-run, and the results appear in
        the Segmentation, Neuron, Pyknosis, Morphology and Regions pages, where you can check and correct them.
      </p>

      {images.length === 0 && <div className="card pending">Upload images first (Step 2) and calibrate them (Step 3).</div>}

      {images.length > 0 && (
        <>
          <div className="card">
            <strong>1 · Parameter set</strong>
            <p className="sub" style={{ fontSize: 12, margin: "4px 0 8px" }}>
              A parameter set freezes every setting of Steps 5–9 under a name and a fingerprint. Set up the steps once on a few images, save the settings as a set,
              then run the batch with that set. Download it to document or repeat the analysis.
            </p>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <input value={newName} placeholder="Name of the new set" onChange={(e) => setNewName(e.target.value)} style={{ width: 240 }} />
              <button onClick={createSet}>Save current step settings as a set</button>
              <label className="chk"><input type="checkbox" checked={useWhole} onChange={(e) => setUseWhole(e.target.checked)} /> analyse the whole image when it has no ROI</label>
              <label className="ghost" style={{ cursor: "pointer", color: "var(--text)", padding: "6px 12px", border: "1px solid var(--line)", borderRadius: 8, fontSize: 13 }}>
                Import a set (JSON)
                <input type="file" accept=".json,application/json" style={{ display: "none" }} onChange={(e) => { void importSet(e.target.files?.[0]); e.target.value = ""; }} />
              </label>
            </div>
            {paramSets.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>Use</th><th>Name</th><th>Saved</th><th>Fingerprint</th><th>Main settings</th><th></th></tr></thead>
                  <tbody>
                    {paramSets.map((s) => (
                      <tr key={s.id}>
                        <td><input type="radio" name="activeSet" checked={s.id === activeParamSetId} onChange={() => setActiveParamSet(s.id)} /></td>
                        <td><b>{s.name}</b></td><td>{new Date(s.createdAt).toLocaleDateString()}</td><td><code>{s.hash.slice(0, 8)}</code></td>
                        <td style={{ fontSize: 12 }}>{describeSet(s.params)}</td>
                        <td>
                          <button className="ghost" style={{ color: "var(--text)" }} onClick={() => downloadSet(s)}>Download</button>{" "}
                          <button className="ghost" style={{ color: "var(--text)" }} title="Load these settings into the step pages" onClick={() => useInSteps(s)}>Use in steps</button>{" "}
                          <button className="ghost" onClick={() => { if (window.confirm(`Delete the parameter set “${s.name}”?`)) removeParamSet(s.id); }}>Delete</button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {paramSets.length === 0 && <div className="card warn" style={{ marginTop: 8 }}>No parameter set yet: set up Steps 5–9 (or keep the defaults) and press “Save current step settings as a set”.</div>}
            {info && <p className="sub" style={{ fontSize: 12, margin: "8px 0 0" }}>Pipeline {info.pipeline_version} · code {info.code_hash}{info.output_dir ? ` · the server also saves QC images to ${info.output_dir}/qc/` : ""}</p>}
            {info === null && <div className="card warn" style={{ marginTop: 8 }}>The backend is not reachable.</div>}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <strong>2 · Run</strong>
            <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
              <span className="badge">active set: {active ? active.name : "none"}</span>
              <label className="chk"><input type="checkbox" checked={includeQc} onChange={(e) => setIncludeQc(e.target.checked)} disabled={busy} /> save QC overlay images</label>
              <label className="chk"><input type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} disabled={busy} /> re-run even if unchanged</label>
              <label className="chk"><input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} disabled={busy} /> overwrite images with manual work</label>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button disabled={!active || busy} onClick={runBatch}>Run batch on {images.length} images</button>
              {busy && <button className="ghost" onClick={cancel}>Cancel</button>}
              {progress && <span className="badge">{progress.done} / {progress.total}{busy ? ` · ${elapsed}s elapsed${remaining !== null ? ` · about ${remaining}s left` : ""}` : ` · finished in ${elapsed}s`}</span>}
            </div>
            {progress && (
              <div style={{ height: 8, background: "var(--line)", borderRadius: 4, marginTop: 8 }}>
                <div style={{ width: `${(100 * progress.done) / Math.max(1, progress.total)}%`, height: 8, borderRadius: 4, background: "var(--accent)", transition: "width .2s" }} />
              </div>
            )}
            {progress && (
              <div className="sub" style={{ fontSize: 12, margin: "6px 0 0" }}>
                {(["ran", "cached", "skipped", "error"] as State[]).filter((k) => counts[k]).map((k) => <span key={k} style={{ marginRight: 12, color: STATE_COLOR[k] }}>● {counts[k]} {k}</span>)}
              </div>
            )}
            {errors.length > 0 && <div className="card warn" style={{ marginTop: 8 }}>{errors.map((e, i) => <div key={i}>{e}</div>)}</div>}
            <p className="sub" style={{ fontSize: 12, margin: "8px 0 0" }}>
              Images that already have a result with the same image, calibration, ROIs and parameter set are skipped. Images with manual work (deleted or added nuclei, neuron labels,
              pyknosis corrections, drawn layers) are kept unless you tick “overwrite”. Images are processed one after another.
            </p>
            {progress && (
              <div style={{ overflowX: "auto", marginTop: 8 }}>
                <table className="tbl">
                  <thead><tr><th>Image</th><th>Status</th><th>Note</th></tr></thead>
                  <tbody>
                    {images.map((i) => {
                      const s = statuses[i.id];
                      return s ? (
                        <tr key={i.id}>
                          <td><div className="fname" title={i.fileName}>{i.fileName}</div></td>
                          <td style={{ color: STATE_COLOR[s.state] }}>● {s.state}{s.seconds ? ` (${s.seconds.toFixed(1)}s)` : ""}</td>
                          <td style={{ fontSize: 12 }}>{s.msg ?? ""}</td>
                        </tr>
                      ) : null;
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>3 · Results and QC</strong>
              <span className="badge">{runRows.length} / {images.length} images analysed</span>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button disabled={!runRows.length} onClick={() => downloadCsv("neuroeye_roi_summary.csv", roiTidyRecords(images, roiResults, groupName))}>Download ROI summary (CSV)</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!runRows.length} onClick={exportNuclei}>Download nuclei table (CSV)</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!runRows.some((i) => pipelineRuns[i.id].hasQc)} onClick={downloadAllQc}>Download QC images (ZIP)</button>
              <button className="ghost" disabled={!runRows.length || busy} onClick={() => { if (window.confirm("Forget the batch-run records? The results themselves are kept; the next run will re-analyse every image.")) clearPipelineRuns(); }}>Clear run records</button>
            </div>
            {runRows.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>Image</th><th>Group</th><th>Animal</th><th>Region</th><th>ROIs</th><th>Nuclei</th><th>Neurons</th><th>% pyknotic</th><th>Time</th><th>Parameter set</th><th>QC</th></tr></thead>
                  <tbody>
                    {runRows.map((i) => {
                      const r = pipelineRuns[i.id];
                      const s = segSummaries[i.id];
                      const um = effectiveCalibration(i, profiles).umPerPx;
                      const mine = rois[i.id] ?? [];
                      const base = `${i.id}|${i.sizeBytes}|${um}|${mine.length ? roiKey(mine) : "whole"}|${r.paramsHash}|`;
                      const stale = !r.cacheKey.startsWith(base);
                      return (
                        <tr key={i.id}>
                          <td><div className="fname" title={i.fileName}>{i.fileName}</div></td><td>{groupName(i.groupId)}</td><td>{i.animalId || "–"}</td><td>{i.region || "–"}</td>
                          <td>{r.nRois}</td><td>{s?.count ?? r.nNuclei}</td><td>{s?.neuron?.count ?? "–"}</td><td>{f(s?.pyknosis?.percent)}</td><td>{f(r.seconds)}s{r.serverCache ? " (cache)" : ""}</td>
                          <td>
                            {r.setName}{" "}
                            {r.paramsHash !== active?.hash && <span className="badge bad">not the active set</span>}{" "}
                            {stale && <span className="badge bad">image/ROIs changed: re-run</span>}{" "}
                            {(r.warnings.length > 0) && <span className="badge bad" title={r.warnings.join("\n")}>{r.warnings.length} warning{r.warnings.length > 1 ? "s" : ""}</span>}
                          </td>
                          <td>
                            {r.hasQc ? (<>
                              <button className="ghost" style={{ color: "var(--text)" }} onClick={() => viewQc(i.id)}>View</button>{" "}
                              <button className="ghost" style={{ color: "var(--text)" }} onClick={() => downloadQc(i)}>PNG</button>
                            </>) : "–"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            {qcView && (
              <div style={{ marginTop: 12 }}>
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span className="sub" style={{ margin: 0, fontSize: 13 }}>QC overlay: orange = neuron, cyan = non-neuronal, red = pyknotic, coloured outlines = ROIs</span>
                  <button className="ghost" onClick={() => setQcView(null)}>Close</button>
                </div>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={qcView.url} alt="QC overlay" style={{ width: "100%", borderRadius: 6, marginTop: 6 }} />
              </div>
            )}
            <p className="sub" style={{ fontSize: 12, margin: "10px 0 0" }}>
              Check the QC overlays before trusting the numbers, and validate the automatic counts against a blinded manual count (Step 14). Results made by the batch can be
              corrected in the step pages; corrected images are protected from later batch runs. Open{" "}
              <Link href="/regions" style={{ color: "var(--accent)" }}>Regions</Link> to see the tidy per-region table.
            </p>
          </div>
        </>
      )}
    </>
  );
}
