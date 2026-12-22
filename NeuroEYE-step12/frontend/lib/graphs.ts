import { API_URL } from "./api";
import { finalStatus } from "./pyknosis";
import { loadSeg, pointInPolygon } from "./segmentation";
import { REGIONS } from "./types";
import type { ImageRecord, Roi } from "./types";
import type { RegionLevel } from "./stats";

/** Step 12: figures. Drawing is done by the backend (matplotlib) so PNG (300 dpi), SVG and PDF all match what is previewed. */

export type PlotKind = "box" | "bar" | "violin" | "histogram" | "pie" | "heatmap";
export type ImageFmt = "png" | "svg" | "pdf";

export const KINDS: { id: PlotKind; label: string; help: string }[] = [
  { id: "box", label: "Box plot", help: "Box-and-whisker with every animal as a dot and significance stars (main plot)." },
  { id: "bar", label: "Bar (mean ± SEM)", help: "Group means with SEM error bars, animal dots and significance stars." },
  { id: "violin", label: "Violin", help: "Distribution shape per group with animal dots and significance stars." },
  { id: "histogram", label: "Histogram + KDE", help: "Distribution of a nuclear feature per group (nuclei pooled across animals; descriptive only)." },
  { id: "pie", label: "Pie: normal vs pyknotic", help: "Share of normal and pyknotic nuclei per group (nuclei pooled; not evaluated edge nuclei left out)." },
  { id: "heatmap", label: "Heatmap: region × group", help: "Mean of the chosen parameter per region and group (mean of animal means), e.g. % pyknotic." },
];
export const NEEDS_NUCLEI = (k: PlotKind) => k === "histogram" || k === "pie";

export const DEFAULT_COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D", "#BAB0AC"];

/** "pyknotic_per_mm2_roi" -> "Pyknotic per mm² roi"; adds the unit in brackets where the name implies one. */
export function suggestLabel(name: string): string {
  if (!name) return "";
  let base = name;
  let unit = "";
  const rules: [RegExp, string][] = [
    [/_percent$/, "%"], [/_per_mm2(_roi|_tissue)?$/, "per mm²"], [/_um2$/, "µm²"], [/_mm2$/, "mm²"], [/_um$/, "µm"], [/_od$/, "OD"], [/_iod_um2$/, "µm²"],
  ];
  for (const [re, u] of rules) if (re.test(base)) { unit = u; base = base.replace(/_(roi|tissue)$/, ""); base = base.replace(re, ""); break; }
  const words = base.replace(/_/g, " ").trim();
  const label = words.charAt(0).toUpperCase() + words.slice(1);
  return unit ? `${label} (${unit})` : label;
}

export type NucleusRow = { group: string; animal: string; region: string; pyknotic: boolean | null } & Record<string, string | number | boolean | null>;

const regionOrOther = (r: string) => ((REGIONS as readonly string[]).includes(r) ? r : "Other");
const regionGroup = (l: string) => (l.startsWith("Hippocampus") ? "Hippocampus" : l);

/** One row per nucleus (non-deleted) and ROI that contains its centroid; same region rules as Step 9. */
export async function loadNucleiRows(
  images: ImageRecord[], rois: Record<string, Roi[]>, groupName: (id: string) => string, level: RegionLevel,
): Promise<{ rows: NucleusRow[]; features: string[]; images: number }> {
  const rows: NucleusRow[] = [];
  const feats = new Set<string>();
  let used = 0;
  for (const i of images) {
    const d = await loadSeg(i.id);
    if (!d || !i.animalId.trim()) continue;
    used++;
    const mine = rois[i.id] ?? [];
    const defs: { label: string; pts: [number, number][] | null }[] = mine.length
      ? mine.map((r) => ({ label: r.label, pts: r.points }))
      : [{ label: regionOrOther(i.region), pts: null }];
    for (const n of d.nuclei) {
      if (n.deleted) continue;
      const st = finalStatus(n);
      const base: Record<string, number | null> = {
        area_um2: n.area_um2, perimeter_um: n.perimeter_um, equiv_diameter_um: n.equiv_diameter_um, mean_h_od: n.mean_h_od,
        ...(n.features ?? {}),
      };
      for (const [k, v] of Object.entries(base)) if (typeof v === "number" && Number.isFinite(v)) feats.add(k);
      for (const r of defs) {
        if (r.pts && !pointInPolygon(n.cx, n.cy, r.pts)) continue;
        rows.push({
          group: groupName(i.groupId), animal: i.animalId.trim(), region: level === "region" ? r.label : regionGroup(r.label),
          pyknotic: st === "pyknotic" ? true : st === "normal" ? false : null,   // null: not evaluated / not classified
          ...base,
        });
      }
    }
  }
  return { rows, features: [...feats].sort(), images: used };
}

export type RenderBody = {
  kind: PlotKind; fmt: ImageFmt; dpi: number;
  rows?: Record<string, unknown>[]; nuclei?: Record<string, unknown>[];
  parameter?: string; region: string | null; groups: string[]; colors: Record<string, string>;
  title: string; xlabel: string; ylabel: string; font_size: number; width_in: number; height_in: number;
  brackets: boolean; show_ns: boolean; test: string | null; correction: "holm" | "bonferroni"; bins: number;
};
export type RenderInfo = { test?: string; reason?: string; p?: number | null; stars?: string; n_per_group?: Record<string, number>; overridden?: boolean; warnings: string[] };

export async function renderPlot(body: RenderBody, signal?: AbortSignal): Promise<{ blob: Blob; info: RenderInfo }> {
  const res = await fetch(`${API_URL}/plots/render`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* keep status */ }
    throw new Error(msg);
  }
  const j = await res.json();
  const bin = atob(j.data_base64);
  const bytes = new Uint8Array(bin.length);
  for (let k = 0; k < bin.length; k++) bytes[k] = bin.charCodeAt(k);
  return { blob: new Blob([bytes], { type: j.mime }), info: { warnings: [], ...j.info } };
}

export const safeName = (s: string) => s.replace(/[^\p{L}\p{N}._-]+/gu, "_").replace(/^_+|_+$/g, "").slice(0, 60) || "figure";
