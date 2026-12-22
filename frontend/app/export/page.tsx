"use client";
import { useState } from "react";
import { toCsv } from "@/lib/csv";
import { loadNucleiRows, renderPlot, safeName, DEFAULT_COLORS } from "@/lib/graphs";
import { idbGet } from "@/lib/imageDb";
import { roiTidyRecords } from "@/lib/regions";
import { buildStatsRows, runStats, StatsResponse } from "@/lib/stats";
import { useProject } from "@/lib/store";
import { downloadBlob, makeZip, ZipFile } from "@/lib/zip";

type Rows = Parameters<typeof toCsv>[0];
const VERSION = "0.1.0"; // keep in step with backend/app/main.py
const enc = new TextEncoder();
const csvText = (r: Rows) => "\uFEFF" + toCsv(r);
const html = (s: unknown) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");

export default function ExportPage() {
  const p = useProject();
  const [busy, setBusy] = useState("");
  const [notes, setNotes] = useState<string[]>([]);
  const [figures, setFigures] = useState(true);
  const groupName = (id: string) => p.groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const tidy = () => roiTidyRecords(p.images, p.roiResults, groupName);

  async function nuclei(): Promise<Rows> {
    const out: Rows = [];
    for (const i of p.images) {
      // loadNucleiRows skips images without an animal ID, so give those a marker and blank it again
      const r = await loadNucleiRows([{ ...i, animalId: i.animalId.trim() || "-" }], p.rois, groupName, "region");
      for (const n of r.rows) out.push({ file_name: i.fileName, image_id: i.id, ...n, animal: i.animalId.trim() });
    }
    return out;
  }

  async function stats(): Promise<StatsResponse> {
    const { rows, parameters } = buildStatsRows(tidy(), "region");
    const used = rows.filter((r) => r.group !== "Unassigned");
    if (!used.length || !parameters.length) throw new Error("no ROI results in assigned groups (run Step 10 first)");
    const groups = p.groups.map((g) => g.name).filter((n) => used.some((r) => r.group === n));
    return runStats({ rows: used, parameters, groups, correction: "holm", overrides: [] });
  }

  const calibration = (): Rows => p.images.map((i) => ({
    file_name: i.fileName, group: groupName(i.groupId), animal: i.animalId, magnification: i.magnification,
    um_per_px: i.umPerPx ?? p.profiles[i.magnification]?.umPerPx ?? "",
    source: i.umPerPx ? i.calSource ?? "image" : p.profiles[i.magnification] ? "magnification profile" : "NOT CALIBRATED",
    um_per_px_used_in_analysis: p.roiResults[i.id]?.umPerPx ?? "",
  }));

  const parameters = () => ({
    software: "NeuroEYE", version: VERSION, exported_at: new Date().toISOString(),
    current_settings: {
      segmentation: p.segParams, neuron_rules: p.neuronRules, neuron_method: p.neuronMethod,
      classifier: p.classifierReport, pyknosis_rules: p.pyknosisRules, morphology: p.morphParams,
    },
    parameter_sets: p.paramSets, active_parameter_set: p.activeParamSetId,
    pipeline_runs: p.pipelineRuns, rois: p.rois,
    statistics: { unit: "animal", region_level: "region", correction: "holm", test_overrides: "none (automatic selection)" },
  });

  async function zipAll(): Promise<void> {
    const files: ZipFile[] = [];
    const warn: string[] = [];
    const add = (name: string, text: string) => files.push({ name, data: enc.encode(text) });
    const addBlob = async (name: string, b: Blob) => files.push({ name, data: new Uint8Array(await b.arrayBuffer()) });

    setBusy("Collecting tables…");
    add("nuclei_level.csv", csvText(await nuclei()));
    add("roi_summary.csv", csvText(tidy() as unknown as Rows));
    add("calibration_log.csv", csvText(calibration()));
    add("analysis_parameters.json", JSON.stringify(parameters(), null, 2));

    let res: StatsResponse | null = null;
    try {
      res = await stats();
      add("animal_level.csv", csvText(res.animal_level));
      add("stats_results.csv", csvText(res.results));
    } catch (e) { warn.push(`Statistics not included: ${(e as Error).message}`); }

    if (figures && res) {
      const { rows, parameters: all } = buildStatsRows(tidy(), "region");
      const keys = all.filter((k) => /pykno|neuron|density|count/i.test(k)).slice(0, 8);
      const groups = p.groups.map((g) => g.name).filter((n) => rows.some((r) => r.group === n));
      const colors = Object.fromEntries(groups.map((g, k) => [g, DEFAULT_COLORS[k % DEFAULT_COLORS.length]]));
      for (const region of [...new Set(rows.map((r) => String(r.region)))]) {
        for (const parameter of keys) {
          setBusy(`Figure: ${parameter}, ${region}…`);
          try {
            const { blob } = await renderPlot({
              kind: "box", fmt: "png", dpi: 300, rows: rows.filter((r) => r.group !== "Unassigned"), parameter, region, groups, colors,
              title: `${parameter} (${region})`, xlabel: "Group", ylabel: parameter, font_size: 12, width_in: 6, height_in: 4.5,
              brackets: true, show_ns: false, test: null, correction: "holm", bins: 30,
            });
            await addBlob(`figures/${safeName(region)}_${safeName(parameter)}.png`, blob);
          } catch (e) { warn.push(`Figure ${parameter} / ${region}: ${(e as Error).message}`); }
        }
      }
    }

    setBusy("Adding QC overlays…");
    let missing = 0;
    for (const [k, i] of p.images.entries()) {
      const b = await idbGet<Blob>("thumbs", `qc:${i.id}`);
      if (b) await addBlob(`qc/${k + 1}_${safeName(i.fileName)}.png`, b);
      else missing++;
    }
    if (missing) warn.push(`${missing} image(s) have no QC overlay (run Step 10 with QC enabled).`);

    add("report.html", report(files.map((f) => f.name), warn));
    downloadBlob("neuroeye_export.zip", makeZip(files));
    setNotes(warn);
  }

  function report(names: string[], warn: string[]) {
    const list = (a: string[]) => `<ul>${a.map((x) => `<li>${html(x)}</li>`).join("")}</ul>`;
    return `<!doctype html><meta charset="utf-8"><title>NeuroEYE report</title><body style="font-family:sans-serif;max-width:800px;margin:auto">
<h1>NeuroEYE analysis report</h1><p>Version ${VERSION}, exported ${new Date().toLocaleString()}. ${p.images.length} images.</p>
<h2>Methods</h2><p>H&amp;E images were calibrated in µm per pixel. Hematoxylin and eosin were separated by colour deconvolution,
nuclei were segmented and measured inside regions of interest, and pyknotic nuclei were flagged by rule-based criteria with manual correction where applied.
Values were averaged per animal (the unit of replication). Tests were chosen from normality and variance checks, with Holm correction for post-hoc comparisons.
Exact settings are in analysis_parameters.json.</p>
<h2>Parameters</h2><pre style="white-space:pre-wrap">${html(JSON.stringify(parameters().current_settings, null, 2))}</pre>
<h2>Files</h2>${list(names)}${warn.length ? `<h2>Warnings</h2>${list(warn)}` : ""}</body>`;
  }

  async function run(label: string, job: () => Promise<void>) {
    setBusy(label); setNotes([]);
    try { await job(); } catch (e) { setNotes([(e as Error).message]); }
    setBusy("");
  }
  const save = (name: string, text: string) => downloadBlob(name, new Blob([text], { type: name.endsWith("json") ? "application/json" : "text/csv;charset=utf-8" }));
  const csv = (name: string, get: () => Rows | Promise<Rows>) => run(`Preparing ${name}…`, async () => {
    const rows = await get();
    if (!rows.length) throw new Error(`${name}: no data yet`);
    save(name, csvText(rows));
  });

  if (!p.ready) return <p className="sub">Loading project…</p>;
  const buttons: [string, () => void][] = [
    ["nuclei_level.csv", () => csv("nuclei_level.csv", nuclei)],
    ["roi_summary.csv", () => csv("roi_summary.csv", () => tidy() as unknown as Rows)],
    ["animal_level.csv", () => csv("animal_level.csv", async () => (await stats()).animal_level)],
    ["stats_results.csv", () => csv("stats_results.csv", async () => (await stats()).results)],
    ["calibration_log.csv", () => csv("calibration_log.csv", calibration)],
    ["analysis_parameters.json", () => run("Preparing…", async () => save("analysis_parameters.json", JSON.stringify(parameters(), null, 2)))],
  ];
  return (
    <div>
      <h1>Export</h1>
      <p className="sub">Statistics here use automatic test selection, separate regions and Holm correction.</p>
      <div className="card">
        <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
          {buttons.map(([name, fn]) => <button key={name} disabled={!!busy} onClick={fn}>{name}</button>)}
        </div>
      </div>
      <div className="card">
        <label className="chk"><input type="checkbox" checked={figures} onChange={(e) => setFigures(e.target.checked)} /> Include box plots (PNG, 300 dpi)</label>
        <button disabled={!!busy} onClick={() => run("Building ZIP…", zipAll)}>Download everything (ZIP + HTML report)</button>
        {busy && <p className="sub">{busy}</p>}
      </div>
      {notes.length > 0 && <div className="card warn">{notes.map((n, k) => <div key={k}>{n}</div>)}</div>}
    </div>
  );
}
