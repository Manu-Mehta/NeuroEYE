import { API_URL } from "./api";
import type { roiTidyRecords } from "./regions";

/** Step 11: group statistics. The ANIMAL is the unit of replication; the server averages each animal's ROIs first. */

export type StatsRow = Record<string, string | number | boolean | null>;
export type RegionLevel = "region" | "region_group";   // CA1 / CA3 / DG separately, or pooled as "Hippocampus"
export type Correction = "holm" | "bonferroni";

export const TEST_LABELS: Record<string, string> = {
  student: "Unpaired t-test",
  welch: "Welch t-test",
  mannwhitney: "Mann-Whitney U",
  anova: "One-way ANOVA + Tukey HSD",
  welch_anova: "Welch ANOVA + Games-Howell",
  kruskal: "Kruskal-Wallis + Dunn",
};

// Columns of the tidy ROI table that identify a row (everything else numeric is a parameter).
const NOT_PARAMETERS = new Set([
  "file_name", "animal_id", "group", "magnification", "image_region", "um_per_px", "roi_id", "region", "region_group",
  "whole_image", "nuclei_segmented", "warnings",
]);

export type Tidy = ReturnType<typeof roiTidyRecords>;

/** Rows for the API (group, animal, region + parameters) and the list of numeric parameters that have data. */
export function buildStatsRows(tidy: Tidy, level: RegionLevel): { rows: StatsRow[]; parameters: string[] } {
  const params = new Set<string>();
  const rows: StatsRow[] = tidy.map((t) => {
    const rec = t as unknown as Record<string, unknown>;
    const row: StatsRow = {
      group: String(rec.group ?? ""),
      animal: String(rec.animal_id ?? "").trim(),
      region: String(level === "region" ? rec.region : rec.region_group),
    };
    for (const [k, v] of Object.entries(rec)) {
      if (NOT_PARAMETERS.has(k)) continue;
      if (typeof v === "number" && Number.isFinite(v)) { row[k] = v; params.add(k); }
      else if (v === null || v === undefined) row[k] = null;
    }
    return row;
  });
  return { rows, parameters: [...params].sort() };
}

export type Descriptive = { group: string; n: number; mean: number | null; sd: number | null; sem: number | null; median: number | null; q1: number | null; q3: number | null; iqr: number | null };
export type Pairwise = { group1: string; group2: string; mean_diff: number | null; p: number | null; p_adj: number | null; ci_low: number | null; ci_high: number | null; method: string; stars: string };
export type StatDetail = {
  region: string; parameter: string; error?: string;
  test?: string; test_label?: string; reason?: string; overridden?: boolean; k?: number; n_total?: number;
  n_per_group?: Record<string, number>; statistic?: number | null; df?: number[] | null; p?: number | null; stars?: string;
  effect_size?: number | null; effect_size_name?: string; ci_low?: number | null; ci_high?: number | null; ci_note?: string; warning?: string;
  descriptives?: Descriptive[];
  assumptions?: { normal: boolean; equal_var: boolean; shapiro: Record<string, { W: number | null; p: number | null; normal: boolean | null; note: string }>; levene: { W: number | null; p: number | null; equal_var: boolean } };
  pairwise?: Pairwise[];
  allowed_tests: string[];
};
export type StatsResponse = {
  details: StatDetail[];
  results: Record<string, string | number | null>[];     // tidy stats_results table (one row per comparison)
  animal_level: Record<string, string | number | null>[];
  n_rows: number; n_animals: number; rows_without_animal: number; correction: Correction;
};

export async function runStats(
  body: { rows: StatsRow[]; parameters: string[]; groups: string[]; correction: Correction; overrides: { region: string; parameter: string; test: string }[] },
  signal?: AbortSignal,
): Promise<StatsResponse> {
  const res = await fetch(`${API_URL}/stats/analyze`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* keep status */ }
    throw new Error(msg);
  }
  return res.json();
}

export const fmtP = (p: number | null | undefined) => (p === null || p === undefined ? "–" : p < 0.0001 ? "<0.0001" : p.toFixed(4));
export const fmtN = (v: number | null | undefined, d = 3) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "–");

/** Cheap fingerprint to tell whether the data/settings changed since an analysis was run. */
export function fingerprint(x: unknown): string {
  const s = JSON.stringify(x);
  let h = 5381;
  for (let i = 0; i < s.length; i++) h = ((h << 5) + h + s.charCodeAt(i)) | 0;
  return (h >>> 0).toString(36) + ":" + s.length;
}
