"use client";
import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import NucleiCanvas, { Mode, OutlineStyle } from "@/components/NucleiCanvas";
import { downloadCsv } from "@/lib/csv";
import { idbGet } from "@/lib/imageDb";
import {
  CLASS_COLOR, CLASS_LABEL, DEFAULT_NEURON_RULES, FEATURE_LABEL, TrainRow, classify, evaluateClassifier,
  fetchFeatures, hasAllFeatures, liveNuclei, sameRules, trainingRows,
} from "@/lib/neurons";
import { hitTest, loadSeg, makeSummary, saveSeg } from "@/lib/segmentation";
import { useProject } from "@/lib/store";
import type { NeuronRules, Nucleus, SegData } from "@/lib/types";

const f = (v: number | null | undefined, d = 2) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(d));
const pct = (v: number | null | undefined) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(0)}%`);
const RECOMMENDED = 50;
const MIN_LABELS = 5;
const FEATURE_COLS = ["area_um2", "h_mean_od", "h_rel", "h_cv", "nucleolus_ratio", "circularity", "solidity", "eccentricity",
  "ring_e_od", "ring_h_od", "ring_e_rel", "ring_h_rel"];
type Tool = "view" | "neuron" | "non_neuron" | "clear";

function Criterion({ on, onToggle, label, value, min, max, step, unit, hint, onChange }: {
  on: boolean; onToggle: (v: boolean) => void; label: string; value: number; min: number; max: number; step: number;
  unit?: string; hint: string; onChange: (v: number) => void;
}) {
  return (
    <div className="seg-field" style={{ opacity: on ? 1 : 0.5 }}>
      <label className="chk" style={{ minWidth: 210 }}>
        <input type="checkbox" checked={on} onChange={(e) => onToggle(e.target.checked)} /> {label}
      </label>
      <input type="range" min={min} max={max} step={step} value={value} disabled={!on} onChange={(e) => onChange(Number(e.target.value))} />
      <span className="badge">{value}{unit ? ` ${unit}` : ""}</span>
      <span className="sub" style={{ margin: 0, fontSize: 12 }}>{hint}</span>
    </div>
  );
}

function Progress({ n, label }: { n: number; label: string }) {
  const w = Math.min(100, (n / RECOMMENDED) * 100);
  return (
    <div style={{ minWidth: 220 }}>
      <div className="sub" style={{ margin: 0, fontSize: 12 }}>{label}: <b>{n}</b> / {RECOMMENDED}</div>
      <div style={{ height: 6, background: "var(--line)", borderRadius: 3, marginTop: 3 }}>
        <div style={{ width: `${w}%`, height: 6, borderRadius: 3, background: n >= RECOMMENDED ? "#3fb950" : "var(--accent)" }} />
      </div>
    </div>
  );
}

export default function NeuronsPage() {
  const {
    ready, groups, images, segSummaries, setSegSummary, neuronRules, setNeuronRules, neuronMethod, setNeuronMethod,
    classifierReport, setClassifierReport,
  } = useProject();
  const [selId, setSelId] = useState("");
  const selRef = useRef("");
  const [blob, setBlob] = useState<Blob | null>(null);
  const [data, setData] = useState<SegData | null>(null);
  const dataRef = useRef<SegData | null>(null);
  dataRef.current = data;
  const [tool, setTool] = useState<Tool>("view");
  const [colorBy, setColorBy] = useState<"class" | "neutral">("class");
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

  /** Save full result (IndexedDB) + summary (localStorage); refresh the view if it is the open image. */
  async function store(id: string, d: SegData) {
    await saveSeg(id, d);
    setSegSummary(id, makeSummary(d, segSummaries[id]?.ranAt));
    if (selRef.current === id) { dataRef.current = d; setData(d); }
  }

  // Rules are cheap: re-classify the open image shortly after a threshold changes.
  useEffect(() => {
    if (neuronMethod !== "rules" || !selId) return;
    const d = dataRef.current;
    if (!d || !d.neuron?.featuresAt || !hasAllFeatures(d)) return;
    const upToDate = d.neuron.method === "rules" && d.neuron.rules && sameRules(d.neuron.rules, neuronRules) &&
      d.nuclei.every((n) => n.deleted || n.cls);
    if (upToDate) return;
    const t = setTimeout(async () => {
      const cur = dataRef.current;
      if (!cur || selRef.current !== selId) return;
      try { await store(selId, await classify(cur, "rules", neuronRules, [])); }
      catch (e) { setErrors([e instanceof Error ? e.message : "classification failed"]); }
    }, 350);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [neuronRules, neuronMethod, selId, data?.neuron?.featuresAt]);

  const colorOf = useCallback((n: Nucleus): OutlineStyle => {
    if (n.userLabel) return { stroke: CLASS_COLOR[n.userLabel], width: 3.5 };
    if (colorBy === "neutral") return { stroke: "#e3c565" };
    return { stroke: n.cls ? CLASS_COLOR[n.cls] : "#9aa7b4" };
  }, [colorBy]);

  if (!ready) return null;

  const segmented = images.filter((i) => segSummaries[i.id]);
  const groupName = (id: string) => groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const img = images.find((i) => i.id === selId);
  const live = liveNuclei(data);
  const nNeu = live.filter((n) => n.cls === "neuron").length;
  const nNon = live.filter((n) => n.cls === "non_neuron").length;
  const classified = nNeu + nNon > 0;
  const needFeatures = live.filter((n) => !n.features).length;
  const totalLab = {
    neuron: segmented.reduce((s, i) => s + (segSummaries[i.id].labeledNeuron ?? 0), 0),
    non_neuron: segmented.reduce((s, i) => s + (segSummaries[i.id].labeledNonNeuron ?? 0), 0),
  };
  const canTrain = totalLab.neuron >= MIN_LABELS && totalLab.non_neuron >= MIN_LABELS;

  async function gatherTraining(): Promise<TrainRow[]> {
    const rows: TrainRow[] = [];
    for (const i of segmented) {
      const d = i.id === selRef.current && dataRef.current ? dataRef.current : await loadSeg(i.id);
      if (d) rows.push(...trainingRows(d));
    }
    return rows;
  }

  function checkTraining(rows: TrainRow[]) {
    const c = { neuron: rows.filter((r) => r.label === "neuron").length, non_neuron: rows.filter((r) => r.label === "non_neuron").length };
    if (c.neuron < MIN_LABELS || c.non_neuron < MIN_LABELS) {
      throw new Error(`Need at least ${MIN_LABELS} labelled cells with features per class (about ${RECOMMENDED} recommended); ` +
        `have ${c.neuron} neurons and ${c.non_neuron} non-neuronal. Compute features after labelling.`);
    }
  }

  async function withFeatures(id: string): Promise<SegData> {
    let d = id === selRef.current && dataRef.current ? dataRef.current : await loadSeg(id);
    if (!d) throw new Error("not segmented");
    if (!hasAllFeatures(d) || !d.neuron?.featuresAt) {
      const b = await idbGet<Blob>("images", id);
      if (!b) throw new Error("image file missing from browser storage");
      d = await fetchFeatures(b, images.find((i) => i.id === id)!.fileName, d);
      await store(id, d);
    }
    return d;
  }

  async function computeFeaturesSelected() {
    if (!selId) return;
    setErrors([]); setNotice(""); setBusy("Measuring nuclei…");
    try {
      const b = blob ?? (await idbGet<Blob>("images", selId));
      if (!b || !data || !img) throw new Error("image or segmentation missing");
      await store(selId, await fetchFeatures(b, img.fileName, data));
    } catch (e) { setErrors([e instanceof Error ? e.message : "failed"]); }
    setBusy(null);
  }

  async function classifySelected() {
    if (!selId) return;
    setErrors([]); setNotice(""); setBusy("Classifying…");
    try {
      const training = neuronMethod === "model" ? await gatherTraining() : [];
      if (neuronMethod === "model") checkTraining(training);
      const d = await withFeatures(selId);
      await store(selId, await classify(d, neuronMethod, neuronRules, training));
    } catch (e) { setErrors([e instanceof Error ? e.message : "failed"]); }
    setBusy(null);
  }

  async function classifyAll() {
    setErrors([]); setNotice("");
    const errs: string[] = [];
    try {
      const training = neuronMethod === "model" ? await gatherTraining() : [];
      if (neuronMethod === "model") checkTraining(training);
      for (let k = 0; k < segmented.length; k++) {
        const id = segmented[k].id;
        setBusy(`Classifying ${k + 1} / ${segmented.length}…`);
        try {
          const d = await withFeatures(id);
          await store(id, await classify(d, neuronMethod, neuronRules, training));
        } catch (e) { errs.push(`${segmented[k].fileName}: ${e instanceof Error ? e.message : "failed"}`); }
      }
    } catch (e) { errs.push(e instanceof Error ? e.message : "failed"); }
    setErrors(errs); setBusy(null);
  }

  async function trainAndEvaluate() {
    setErrors([]); setBusy("Training random forest…");
    try {
      const rows = await gatherTraining();
      checkTraining(rows);
      setClassifierReport(await evaluateClassifier(rows));
    } catch (e) { setErrors([e instanceof Error ? e.message : "failed"]); }
    setBusy(null);
  }

  async function onPoint(x: number, y: number) {
    if (!data || busy || tool === "view") return;
    setNotice("");
    const hit = hitTest(data.nuclei, x, y, data.umPerPx);
    if (!hit) { setNotice("No nucleus under that click."); return; }
    const label = tool === "clear" ? undefined : tool;
    await store(selId, { ...data, nuclei: data.nuclei.map((n) => (n.id === hit.id ? { ...n, userLabel: label } : n)) });
    if (label && !hit.features) setNotice("Labelled. Compute the nuclear features so this cell can be used for training.");
  }

  async function clearLabels() {
    if (!data || !window.confirm("Remove all your neuron / non-neuronal labels on this image?")) return;
    await store(selId, { ...data, nuclei: data.nuclei.map((n) => { const { userLabel: _u, ...rest } = n; void _u; return rest; }) });
  }

  // ---- export -------------------------------------------------------------
  const rows = segmented.filter((i) => segSummaries[i.id].neuron);

  function exportSummary() {
    downloadCsv("neuroeye_neuron_counts.csv", rows.map((i) => {
      const s = segSummaries[i.id]; const n = s.neuron!;
      return {
        file_name: i.fileName, group: groupName(i.groupId), animal_id: i.animalId, region: i.region, magnification: i.magnification,
        tissue_area_mm2: s.tissueAreaMm2, total_cells: s.count, neurons: n.count, non_neuronal: n.nonNeuron, unclassified: n.unclassified,
        percent_neurons: n.percent, neurons_per_mm2_tissue: n.densityPerMm2, non_neuronal_per_mm2_tissue: n.nonNeuronDensityPerMm2,
        method: n.method,
        min_area_um2: n.rules?.use_area ? n.rules.min_area_um2 : "", max_h_rel: n.rules?.use_pale ? n.rules.max_h_rel : "",
        min_nucleolus_ratio: n.rules?.use_nucleolus ? n.rules.min_nucleolus_ratio : "", min_ring_rel: n.rules?.use_cytoplasm ? n.rules.min_ring_rel : "",
        score_threshold: n.rules?.score_threshold ?? "",
        trained_on_neurons: n.trainedOn?.neuron ?? "", trained_on_non_neuronal: n.trainedOn?.non_neuron ?? "",
        classifier_holdout_accuracy: n.method === "model" ? classifierReport?.holdout.accuracy ?? "" : "",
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
          class: n.cls ?? "", score: n.clsScore ?? "", criteria_passed: n.clsWhy ?? "", user_label: n.userLabel ?? "",
          touches_border: n.touches_border, ...Object.fromEntries(FEATURE_COLS.map((k) => [k, n.features?.[k] ?? ""])),
        });
      }
    }
    downloadCsv("neuroeye_neuron_nuclei_level.csv", out);
  }

  const toolBtn = (t: Tool, label: string, color?: string) => (
    <button className={`tab ${tool === t ? "on" : ""}`} disabled={!data || !!busy} onClick={() => setTool(t)}
            style={color && tool === t ? { borderColor: color, color } : undefined}>{label}</button>
  );
  const mode: Mode = tool === "view" ? "inspect" : "label";
  const R = neuronRules;
  const setR = (p: Partial<NeuronRules>) => setNeuronRules(p);
  const rep = classifierReport;

  return (
    <>
      <h1>Neuron Classification</h1>
      <p className="sub">
        H&amp;E module, Step 6. Splits the nuclei from Step 5 into <b>neurons</b> (large, pale, vesicular nuclei with a nucleolus and a stained
        cytoplasmic rim) and <b>non-neuronal cells</b> (small, dark, uniform nuclei, mostly glia), and gives the <b>neuronal density</b>
        (neurons per mm² of tissue). Start with the rules, then label example cells and train a classifier.
      </p>

      {segmented.length === 0 && (
        <div className="card pending">Segment nuclei first: <Link href="/segmentation" style={{ color: "var(--accent)" }}>Step 5 · Nuclei Segmentation</Link>.</div>
      )}

      {segmented.length > 0 && (
        <>
          <div className="card">
            <strong>Method (same for every image in the project)</strong>
            <div className="row" style={{ flexWrap: "wrap", marginTop: 10 }}>
              <button className={`tab ${neuronMethod === "rules" ? "on" : ""}`} onClick={() => setNeuronMethod("rules")}>Rules (adjustable thresholds)</button>
              <button className={`tab ${neuronMethod === "model" ? "on" : ""}`} onClick={() => setNeuronMethod("model")}>Random forest (trained on my labels)</button>
            </div>

            {neuronMethod === "rules" ? (
              <>
                <p className="sub" style={{ fontSize: 12, margin: "4px 0 6px" }}>
                  Each ticked criterion votes (weights: area 2, paleness 2, nucleolus 1, cytoplasm 1). A nucleus is a neuron when the weighted
                  share of passed criteria reaches the score threshold. Results update live for the open image.
                </p>
                <Criterion on={R.use_area} onToggle={(v) => setR({ use_area: v })} label="Larger nucleus: area ≥" value={R.min_area_um2}
                           min={5} max={300} step={1} unit="µm²" hint="neuronal nuclei are bigger than glial nuclei" onChange={(v) => setR({ min_area_um2: v })} />
                <Criterion on={R.use_pale} onToggle={(v) => setR({ use_pale: v })} label="Paler nucleus: H rel. ≤" value={R.max_h_rel}
                           min={0.3} max={1.5} step={0.05} hint="mean hematoxylin relative to the image’s median nucleus (1 = typical)" onChange={(v) => setR({ max_h_rel: v })} />
                <Criterion on={R.use_nucleolus} onToggle={(v) => setR({ use_nucleolus: v })} label="Nucleolus: contrast ≥" value={R.min_nucleolus_ratio}
                           min={1} max={4} step={0.1} hint="darkest spot vs. typical chromatin; needs ≥ 20x" onChange={(v) => setR({ min_nucleolus_ratio: v })} />
                <Criterion on={R.use_cytoplasm} onToggle={(v) => setR({ use_cytoplasm: v })} label="Stained cytoplasm: rim ≥" value={R.min_ring_rel}
                           min={0.8} max={3} step={0.05} hint="eosin or hematoxylin around the nucleus vs. bare tissue" onChange={(v) => setR({ min_ring_rel: v })} />
                <div className="seg-field">
                  <label>Score threshold</label>
                  <input type="range" min={0.2} max={1} step={0.05} value={R.score_threshold} onChange={(e) => setR({ score_threshold: Number(e.target.value) })} />
                  <span className="badge">{R.score_threshold}</span>
                  <button className="ghost" style={{ color: "var(--text)" }} onClick={() => setR(DEFAULT_NEURON_RULES)}>Reset to defaults</button>
                </div>
                {!(R.use_area || R.use_pale || R.use_nucleolus || R.use_cytoplasm) && <div className="card warn">Tick at least one criterion.</div>}
              </>
            ) : (
              <p className="sub" style={{ fontSize: 13, margin: "8px 0 0" }}>
                Click example neurons and non-neuronal cells on an image below (about {RECOMMENDED} of each, from several animals and groups), then press
                “Train &amp; evaluate”. The forest is re-trained from your labels every time it classifies, so results are reproducible.
              </p>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <strong>Classify, check and label one image</strong>
            <div className="row" style={{ marginTop: 10, flexWrap: "wrap" }}>
              <select value={selId} onChange={(e) => setSelId(e.target.value)} style={{ maxWidth: 360 }}>
                <option value="">Select an image…</option>
                {segmented.map((i) => <option key={i.id} value={i.id}>{i.fileName}{segSummaries[i.id].neuron ? `  (${segSummaries[i.id].neuron!.count} neurons)` : ""}</option>)}
              </select>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!selId || !data || !!busy} onClick={computeFeaturesSelected}>
                {data?.neuron?.featuresAt && needFeatures === 0 ? "Re-measure features" : "Compute nuclear features"}
              </button>
              <button disabled={!selId || !data || !!busy} onClick={classifySelected}>Classify this image</button>
              {busy && <span className="badge">{busy}</span>}
            </div>
            {data && needFeatures > 0 && <div className="card warn" style={{ marginTop: 6 }}>{needFeatures} nuclei have no features yet. Press “Compute nuclear features”.</div>}
            {data?.neuron?.featureWarnings?.map((w, i) => <div key={i} className="card warn" style={{ marginTop: 6 }}>{w}</div>)}
            {errors.length > 0 && <div className="card warn" style={{ marginTop: 6 }}>{errors.map((e, i) => <div key={i}>{e}</div>)}</div>}

            {data && (
              <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
                <span className="sub" style={{ margin: 0 }}>Click mode</span>
                {toolBtn("view", "View")}
                {toolBtn("neuron", "Label: neuron", CLASS_COLOR.neuron)}
                {toolBtn("non_neuron", "Label: non-neuronal", CLASS_COLOR.non_neuron)}
                {toolBtn("clear", "Clear label")}
                <span className="sub" style={{ margin: 0 }}>Outlines</span>
                <select value={colorBy} onChange={(e) => setColorBy(e.target.value as "class" | "neutral")}>
                  <option value="class">coloured by predicted class</option>
                  <option value="neutral">neutral (unbiased labelling)</option>
                </select>
                {(segSummaries[selId]?.labeledNeuron ?? 0) + (segSummaries[selId]?.labeledNonNeuron ?? 0) > 0 && (
                  <button className="ghost" disabled={!!busy} onClick={clearLabels}>Clear labels on this image</button>
                )}
              </div>
            )}
            {notice && <div className="card warn" style={{ margin: "6px 0" }}>{notice}</div>}

            {selId && (
              <NucleiCanvas
                source={blob} nuclei={data?.nuclei ?? []} showDeleted={false} mode={mode} busy={!!busy} onPoint={onPoint} colorOf={colorOf}
                legend={
                  <>
                    <span className="legend"><i style={{ background: CLASS_COLOR.neuron }} /> neuron</span>
                    <span className="legend"><i style={{ background: CLASS_COLOR.non_neuron }} /> non-neuronal</span>
                    <span className="legend"><i style={{ background: "#9aa7b4" }} /> not classified</span>
                    <span className="legend">thick outline = labelled by you</span>
                  </>
                }
              />
            )}

            {data && (
              <table className="tbl small" style={{ marginTop: 12 }}>
                <tbody>
                  <tr><td>Neurons</td><td><b>{classified ? nNeu : "–"}</b></td></tr>
                  <tr><td>Non-neuronal cells</td><td>{classified ? nNon : "–"}</td></tr>
                  <tr><td>Neuronal density</td><td><b>{classified && data.tissueAreaMm2 ? f(nNeu / data.tissueAreaMm2, 0) : "–"}</b> neurons/mm² of tissue</td></tr>
                  <tr><td>Share of neurons</td><td>{classified ? `${f((100 * nNeu) / (nNeu + nNon), 1)}%` : "–"}</td></tr>
                  <tr><td>Tissue area</td><td>{f(data.tissueAreaMm2, 3)} mm²</td></tr>
                  <tr><td>Method</td><td>{data.neuron?.method ? (data.neuron.method === "rules" ? "rules" : `random forest (${data.neuron.trainedOn?.neuron ?? 0} + ${data.neuron.trainedOn?.non_neuron ?? 0} labelled cells)`) : "–"}</td></tr>
                </tbody>
              </table>
            )}

            {data && live.length > 0 && (
              <details style={{ marginTop: 12 }}>
                <summary style={{ cursor: "pointer", color: "var(--muted)", fontSize: 13 }}>Per-nucleus table (first 100 of {live.length})</summary>
                <div style={{ overflowX: "auto", maxHeight: 320, overflowY: "auto", marginTop: 8 }}>
                  <table className="tbl">
                    <thead><tr><th>ID</th><th>Class</th><th>Score</th><th>Criteria passed</th><th>Your label</th><th>Area µm²</th>
                      <th>{FEATURE_LABEL.h_rel}</th><th>{FEATURE_LABEL.nucleolus_ratio}</th><th>{FEATURE_LABEL.ring_e_rel}</th></tr></thead>
                    <tbody>
                      {live.slice(0, 100).map((n) => (
                        <tr key={n.id}>
                          <td>{n.id}</td>
                          <td style={{ color: n.cls ? CLASS_COLOR[n.cls] : undefined }}>{n.cls ? CLASS_LABEL[n.cls] : "–"}</td>
                          <td>{f(n.clsScore, 2)}</td><td>{n.clsWhy || "–"}</td>
                          <td>{n.userLabel ? CLASS_LABEL[n.userLabel] : ""}</td>
                          <td>{f(n.features?.area_um2 ?? n.area_um2, 1)}</td><td>{f(n.features?.h_rel, 2)}</td>
                          <td>{f(n.features?.nucleolus_ratio, 2)}</td><td>{f(n.features?.ring_e_rel, 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <strong>Your labelled cells and classifier accuracy</strong>
            <div className="row" style={{ flexWrap: "wrap", marginTop: 10, gap: 24 }}>
              <Progress n={totalLab.neuron} label="Neurons labelled" />
              <Progress n={totalLab.non_neuron} label="Non-neuronal labelled" />
              <button disabled={!canTrain || !!busy} onClick={trainAndEvaluate}>Train &amp; evaluate</button>
            </div>
            {!canTrain && <p className="sub" style={{ fontSize: 12, margin: "4px 0 0" }}>Label at least {MIN_LABELS} cells of each class (all images together) and compute their features to enable training.</p>}
            <p className="sub" style={{ fontSize: 12, margin: "6px 0 0" }}>
              Label without looking at group names where you can, and pick cells from several animals and groups. Only cells with computed features are used.
            </p>

            {rep && (
              <div style={{ marginTop: 12 }}>
                <table className="tbl small">
                  <tbody>
                    <tr><td>Held-out accuracy</td><td><b>{pct(rep.holdout.accuracy)}</b> (95% CI {pct(rep.holdout.accuracy_ci95[0])} to {pct(rep.holdout.accuracy_ci95[1])}) on {rep.n_test} cells not used for training</td></tr>
                    <tr><td>Balanced accuracy</td><td>{pct(rep.holdout.balanced_accuracy)} (always guessing the larger class would score {pct(rep.holdout.majority_baseline)})</td></tr>
                    <tr><td>{rep.cross_val.folds}-fold cross-validation</td><td>{pct(rep.cross_val.accuracy_mean)} ± {pct(rep.cross_val.accuracy_sd)}</td></tr>
                    <tr><td>Labelled cells</td><td>{rep.n_labelled.neuron} neurons, {rep.n_labelled.non_neuron} non-neuronal ({rep.n_train} train / {rep.n_test} test)</td></tr>
                  </tbody>
                </table>
                <table className="tbl small" style={{ marginTop: 10 }}>
                  <thead><tr><th></th><th>Precision</th><th>Recall</th><th>F1</th><th>Held-out n</th></tr></thead>
                  <tbody>
                    {rep.holdout.labels.map((c) => (
                      <tr key={c}><td>{CLASS_LABEL[c]}</td><td>{pct(rep.holdout.per_class[c].precision)}</td><td>{pct(rep.holdout.per_class[c].recall)}</td>
                        <td>{pct(rep.holdout.per_class[c].f1)}</td><td>{rep.holdout.per_class[c].n}</td></tr>
                    ))}
                  </tbody>
                </table>
                <table className="tbl small" style={{ marginTop: 10 }}>
                  <thead><tr><th>True ↓ / predicted →</th>{rep.holdout.labels.map((c) => <th key={c}>{CLASS_LABEL[c]}</th>)}</tr></thead>
                  <tbody>
                    {rep.holdout.labels.map((c, i) => <tr key={c}><td>{CLASS_LABEL[c]}</td>{rep.holdout.confusion[i].map((v, j) => <td key={j}>{v}</td>)}</tr>)}
                  </tbody>
                </table>
                <p className="sub" style={{ fontSize: 12, margin: "10px 0 0" }}>
                  Most informative features: {rep.feature_importance.slice(0, 4).map((x) => `${FEATURE_LABEL[x.feature] ?? x.feature} (${(x.importance * 100).toFixed(0)}%)`).join(", ")}.
                </p>
                {rep.warnings.map((w, i) => <div key={i} className="card warn" style={{ marginTop: 6 }}>{w}</div>)}
                <p className="sub" style={{ fontSize: 12, margin: "6px 0 0" }}>
                  Evaluated {new Date(rep.trainedAt).toLocaleString()}. Re-run it after labelling more cells. The classifier used on your images is trained on all labelled cells.
                </p>
              </div>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>All images</strong>
              <span className="badge">{rows.length} / {segmented.length} classified</span>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button disabled={!!busy || (neuronMethod === "rules" && !(R.use_area || R.use_pale || R.use_nucleolus || R.use_cytoplasm))} onClick={classifyAll}>
                Classify all images ({neuronMethod === "rules" ? "rules" : "random forest"})
              </button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportSummary}>Download neuron counts CSV</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportNuclei}>Download nuclei CSV</button>
            </div>
            {rows.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead><tr><th>File</th><th>Group</th><th>Animal</th><th>Region</th><th>Cells</th><th>Neurons</th><th>Non-neuronal</th><th>% neurons</th><th>Neurons/mm²</th><th>Method</th><th></th></tr></thead>
                  <tbody>
                    {rows.map((i) => {
                      const s = segSummaries[i.id]; const n = s.neuron!;
                      const stale = n.method !== neuronMethod ||
                        (n.method === "rules" && !!n.rules && !sameRules(n.rules, neuronRules)) ||
                        (n.method === "model" && (n.trainedOn?.neuron !== totalLab.neuron || n.trainedOn?.non_neuron !== totalLab.non_neuron));
                      return (
                        <tr key={i.id}>
                          <td><div className="fname" title={i.fileName}>{i.fileName}</div></td>
                          <td>{groupName(i.groupId)}</td><td>{i.animalId || "–"}</td><td>{i.region || "–"}</td>
                          <td>{s.count}</td><td><b>{n.count}</b></td><td>{n.nonNeuron}</td><td>{f(n.percent, 1)}</td><td>{f(n.densityPerMm2, 0)}</td>
                          <td>{n.method === "rules" ? "rules" : "forest"}</td>
                          <td>
                            {stale && <span className="badge bad">other settings: re-classify</span>}{" "}
                            {n.unclassified > 0 && <span className="badge bad">{n.unclassified} unclassified</span>}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            <p className="sub" style={{ fontSize: 12, margin: "10px 0 0" }}>
              Neuronal density = neurons per mm² of tissue (empty glass excluded); it becomes per-ROI in Step 9. Automatic classification of H&amp;E nuclei is
              approximate: check the overlay, and validate against a blinded manual count (Step 14) before using the numbers for statistics.
            </p>
          </div>
        </>
      )}
    </>
  );
}
