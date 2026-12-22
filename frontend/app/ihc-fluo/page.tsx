"use client";
import { useState } from "react";
import { API_URL } from "@/lib/api";
import { downloadCsv } from "@/lib/csv";
import { renderPlot, safeName, DEFAULT_COLORS } from "@/lib/graphs";
import { idbGet } from "@/lib/imageDb";
import { runStats, StatsResponse, StatsRow } from "@/lib/stats";
import { useProject } from "@/lib/store";
import { downloadBlob } from "@/lib/zip";

export default function MarkersPage() {
  const p = useProject();
  const [module, setModule] = useState("ihc");
  const [filter, setFilter] = useState("");
  const [weak, setWeak] = useState(0.15);
  const [background, setBackground] = useState("");
  const [rows, setRows] = useState<StatsRow[]>([]);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [parameter, setParameter] = useState("");
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  const chosen = p.images.filter((i) => i.fileName.toLowerCase().includes(filter.toLowerCase()));
  const params = rows.length ? Object.keys(rows[0]).filter((k) => !["file_name", "group", "animal", "region"].includes(k) && !k.endsWith("_background")) : [];
  const usable = rows.filter((r) => r.group && r.animal);
  const groups = p.groups.map((g) => g.name).filter((n) => usable.some((r) => r.group === n));

  async function job(fn: () => Promise<void>) {
    setBusy(true); setMsg("");
    try { await fn(); } catch (e) { setMsg((e as Error).message); }
    setBusy(false);
  }

  const analyze = () => job(async () => {
    setRows([]); setStats(null);
    const out: StatsRow[] = [];
    const skipped: string[] = [];
    for (const i of chosen) {
      const um = i.umPerPx ?? p.profiles[i.magnification]?.umPerPx;
      const blob = await idbGet<Blob>("images", i.id);
      if (!um || !blob) { skipped.push(`${i.fileName} (${um ? "image not stored" : "not calibrated"})`); continue; }
      const body = new FormData();
      body.append("file", blob, i.fileName);
      body.append("module", module);
      body.append("um_per_px", String(um));
      body.append("rois", JSON.stringify(p.rois[i.id] ?? []));
      body.append("params", JSON.stringify(module === "ihc" ? { weak } : { background: background === "" ? null : Number(background), coloc: ["red", "green"] }));
      const res = await fetch(`${API_URL}/markers/analyze`, { method: "POST", body });
      if (!res.ok) { skipped.push(`${i.fileName} (error ${res.status})`); continue; }
      const group = p.groups.find((g) => g.id === i.groupId)?.name ?? "";
      for (const r of (await res.json()).rows) out.push({ file_name: i.fileName, group, animal: i.animalId.trim(), ...r });
    }
    setRows(out);
    setMsg(skipped.length ? `Skipped: ${skipped.join(", ")}` : "");
  });

  const compare = () => job(async () => {
    setStats(await runStats({ rows: usable, parameters: params, groups, correction: "holm", overrides: [] }));
  });

  const plot = () => job(async () => {
    const name = parameter || params[0];
    for (const region of [...new Set(usable.map((r) => String(r.region)))]) {
      const { blob } = await renderPlot({
        kind: "box", fmt: "png", dpi: 300, rows: usable, parameter: name, region, groups,
        colors: Object.fromEntries(groups.map((g, k) => [g, DEFAULT_COLORS[k % DEFAULT_COLORS.length]])),
        title: `${name} (${region})`, xlabel: "Group", ylabel: name, font_size: 12, width_in: 6, height_in: 4.5,
        brackets: true, show_ns: false, test: null, correction: "holm", bins: 30,
      });
      downloadBlob(`${safeName(region)}_${safeName(name)}.png`, blob);
    }
  });

  if (!p.ready) return <p className="sub">Loading project…</p>;
  return (
    <div>
      <h1>IHC and Fluorescence</h1>
      <p className="sub">Uses your groups, calibration and ROIs. Analyse one stain or marker at a time, with identical settings for all groups.</p>
      <div className="card">
        <p><select value={module} onChange={(e) => { setModule(e.target.value); setRows([]); setStats(null); }}>
          <option value="ihc">IHC (DAB)</option><option value="fluo">Fluorescence (ROS, MitoSOX)</option>
        </select></p>
        <p><label>File name contains <input value={filter} onChange={(e) => setFilter(e.target.value)} /></label> ({chosen.length} images)</p>
        {module === "ihc"
          ? <p><label>DAB positive threshold (OD) <input type="number" step="0.01" value={weak} onChange={(e) => setWeak(Number(e.target.value))} /></label></p>
          : <p><label>Fixed background level (blank = 5th percentile of each image) <input type="number" value={background} onChange={(e) => setBackground(e.target.value)} /></label></p>}
        <button disabled={busy || !chosen.length} onClick={analyze}>{busy ? "Working…" : "Analyse"}</button>
      </div>
      {msg && <div className="card warn">{msg}</div>}
      {rows.length > 0 && (
        <div className="card">
          <button onClick={() => downloadCsv(`${module}_results.csv`, rows)}>Results CSV</button>{" "}
          <button disabled={busy || groups.length < 2} onClick={compare}>Run statistics</button>{" "}
          {stats && <><button onClick={() => downloadCsv(`${module}_stats.csv`, stats.results)}>Statistics CSV</button>{" "}
            <button onClick={() => downloadCsv(`${module}_animal_level.csv`, stats.animal_level)}>Animal-level CSV</button></>}
          <p><select value={parameter} onChange={(e) => setParameter(e.target.value)}>{params.map((k) => <option key={k}>{k}</option>)}</select>{" "}
            <button disabled={busy || !groups.length} onClick={plot}>Box plot PNG</button></p>
          <div style={{ overflowX: "auto" }}>
            <table className="tbl small">
              <thead><tr>{Object.keys(rows[0]).map((k) => <th key={k}>{k}</th>)}</tr></thead>
              <tbody>{rows.map((r, n) => <tr key={n}>{Object.values(r).map((v, k) => <td key={k}>{typeof v === "number" ? Number(v.toFixed(3)) : String(v ?? "–")}</td>)}</tr>)}</tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
