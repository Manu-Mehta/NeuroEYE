"use client";
import { useState } from "react";
import { API_URL } from "@/lib/api";
import { downloadCsv } from "@/lib/csv";
import { loadSeg } from "@/lib/segmentation";
import { useProject } from "@/lib/store";

type Score = { tp: number; fp: number; fn: number; precision: number | null; recall: number | null; f1: number | null };
type Agreement = { n: number; pearson_r: number | null; spearman_rho: number | null; bias: number | null; loa_low: number | null; loa_high: number | null; points: { mean: number; diff: number }[] };
type Result = { agreement: Record<string, Agreement>; detection: { overall: Score | null; per_image: (Score & { file_name: string })[] } };

const fmt = (v: number | null) => (v === null ? "–" : v.toFixed(3));

// Simple CSV reader for the two templates (file names with commas are quoted).
function parseCsv(text: string): Record<string, string>[] {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((l) => l.trim());
  const cells = (l: string) => l.split(/,(?=(?:[^"]*"[^"]*")*[^"]*$)/).map((c) => c.trim().replace(/^"|"$/g, "").replace(/""/g, '"'));
  const head = cells(lines[0] ?? "").map((h) => h.toLowerCase());
  return lines.slice(1).map((l) => Object.fromEntries(cells(l).map((c, i) => [head[i], c])));
}

function BlandAltman({ name, a }: { name: string; a: Agreement }) {
  if (a.bias === null) return null;
  const ys = [...a.points.map((p) => p.diff), a.loa_low!, a.loa_high!];
  const xs = a.points.map((p) => p.mean);
  const scale = (v: number, list: number[], from: number, to: number) => {
    const lo = Math.min(...list), hi = Math.max(...list);
    return hi === lo ? (from + to) / 2 : from + ((v - lo) / (hi - lo)) * (to - from);
  };
  return (
    <figure>
      <figcaption>{name}: automated − manual (y) against their mean (x, {fmt(Math.min(...xs))} to {fmt(Math.max(...xs))})</figcaption>
      <svg viewBox="0 0 400 220" style={{ width: "100%", maxWidth: 480 }} fill="currentColor">
        {([["bias", a.bias], ["+1.96 SD", a.loa_high!], ["−1.96 SD", a.loa_low!]] as [string, number][]).map(([label, v]) => (
          <g key={label}>
            <line x1="10" x2="390" y1={scale(v, ys, 200, 20)} y2={scale(v, ys, 200, 20)} stroke="currentColor" strokeDasharray={label === "bias" ? "" : "5 4"} />
            <text x="390" y={scale(v, ys, 200, 20) - 4} fontSize="11" textAnchor="end">{label} {fmt(v)}</text>
          </g>
        ))}
        {a.points.map((p, i) => <circle key={i} cx={scale(p.mean, xs, 20, 300)} cy={scale(p.diff, ys, 200, 20)} r="4" />)}
      </svg>
    </figure>
  );
}

export default function ValidationPage() {
  const { ready, images } = useProject();
  const [counts, setCounts] = useState<Record<string, string>[]>([]);
  const [points, setPoints] = useState<Record<string, string>[]>([]);
  const [radius, setRadius] = useState(5);
  const [res, setRes] = useState<Result | null>(null);
  const [msg, setMsg] = useState("");

  const load = (set: (r: Record<string, string>[]) => void) => async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    set(f ? parseCsv(await f.text()) : []);
    setRes(null);
  };

  async function run() {
    setMsg(""); setRes(null);
    try {
      const metrics: Record<string, { auto: number[]; manual: number[] }> = {};
      const add = (name: string, auto: number, manual: number) => {
        (metrics[name] ??= { auto: [], manual: [] }).auto.push(auto);
        metrics[name].manual.push(manual);
      };
      const detection = [];
      const skipped: string[] = [];
      const names = new Set([...counts, ...points].map((r) => r.file_name));
      for (const name of names) {
        const match = images.filter((i) => i.fileName === name);
        const seg = match.length === 1 ? await loadSeg(match[0].id) : null;
        if (!seg) { skipped.push(`${name} (${match.length > 1 ? "duplicate file name" : "not found or not segmented"})`); continue; }
        // Raw automated output: user-added nuclei and user corrections are ignored.
        const auto = seg.nuclei.filter((n) => n.source === "auto");
        const mm2 = (seg.width * seg.height * seg.umPerPx ** 2) / 1e6;
        const row = counts.find((r) => r.file_name === name);
        const val = (k: string) => (row?.[k] ? Number(row[k]) : NaN);
        if (Number.isFinite(val("total"))) add("Total count", auto.length, val("total"));
        const evaluated = auto.filter((n) => n.pyk === "pyknotic" || n.pyk === "normal");
        if (evaluated.length && val("total") > 0 && Number.isFinite(val("pyknotic")))
          add("% pyknotic", (100 * evaluated.filter((n) => n.pyk === "pyknotic").length) / evaluated.length, (100 * val("pyknotic")) / val("total"));
        if (auto.some((n) => n.cls) && Number.isFinite(val("neurons")))
          add("Neuronal density (per mm²)", auto.filter((n) => n.cls === "neuron").length / mm2, val("neurons") / mm2);
        const manual = points.filter((r) => r.file_name === name && r.x && r.y).map((r) => [Number(r.x), Number(r.y)]);
        if (manual.length) detection.push({ file_name: name, auto: auto.map((n) => [n.cx, n.cy]), manual, max_dist_px: radius / seg.umPerPx });
      }
      const r = await fetch(`${API_URL}/validation/analyze`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ metrics, detection }) });
      if (!r.ok) throw new Error(`Server error ${r.status}: check the values in your CSV files.`);
      setRes(await r.json());
      if (skipped.length) setMsg(`Skipped: ${skipped.join(", ")}`);
    } catch (e) { setMsg((e as Error).message); }
  }

  if (!ready) return <p className="sub">Loading project…</p>;
  const det = res?.detection;
  return (
    <div>
      <h1>Validation</h1>
      <p className="sub">Compare with a blinded expert on 10–20 whole images. Give the expert the images and blank templates only, with no group names or automated results.</p>
      <div className="card">
        <button onClick={() => downloadCsv("manual_counts.csv", images.map((i) => ({ file_name: i.fileName, total: "", pyknotic: "", neurons: "" })))}>Counts template</button>{" "}
        <button onClick={() => downloadCsv("manual_points.csv", images.map((i) => ({ file_name: i.fileName, x: "", y: "" })))}>Points template</button>
        <p><label>Manual counts CSV <input type="file" accept=".csv" onChange={load(setCounts)} /></label></p>
        <p><label>Manual nucleus points CSV (one row per nucleus, original pixels) <input type="file" accept=".csv" onChange={load(setPoints)} /></label></p>
        <p><label>Match distance (µm) <input type="number" min="1" step="0.5" value={radius} onChange={(e) => setRadius(Number(e.target.value) || 5)} /></label></p>
        <button disabled={!counts.length && !points.length} onClick={run}>Validate</button>
      </div>
      {msg && <div className="card warn">{msg}</div>}
      {res && Object.entries(res.agreement).map(([name, a]) => (
        <div className="card" key={name}>
          <b>{name}</b>: n = {a.n}, Pearson r = {fmt(a.pearson_r)}, Spearman ρ = {fmt(a.spearman_rho)}, bias = {fmt(a.bias)}
          {a.n < 10 && <p>Fewer than 10 images: treat as preliminary.</p>}
          <BlandAltman name={name} a={a} />
        </div>
      ))}
      {det?.overall && (
        <div className="card">
          <b>Nucleus detection</b>
          <table className="tbl small">
            <thead><tr><th>Image</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
            <tbody>{[...det.per_image, { ...det.overall, file_name: "All images" }].map((r) => (
              <tr key={r.file_name}><td>{r.file_name}</td><td>{r.tp}</td><td>{r.fp}</td><td>{r.fn}</td><td>{fmt(r.precision)}</td><td>{fmt(r.recall)}</td><td>{fmt(r.f1)}</td></tr>
            ))}</tbody>
          </table>
        </div>
      )}
    </div>
  );
}
