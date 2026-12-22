import { API_URL } from "./api";
import type {
  CellFree, Layer, LayerResult, MorphParams, MorphSummary, MorphologyData, NuclearMorphology, SegData,
} from "./types";

export const DEFAULT_MORPH_PARAMS: MorphParams = {
  exclude_border: true,
  empty_od_threshold: 0.15,
  min_vacuole_um2: 10,
  max_vacuole_um2: 3000,
};

export const MORPH_FEATURES: { key: string; label: string; unit: string; dec: number }[] = [
  { key: "area_um2", label: "Nuclear area", unit: "µm²", dec: 1 },
  { key: "perimeter_um", label: "Nuclear perimeter", unit: "µm", dec: 1 },
  { key: "circularity", label: "Circularity", unit: "", dec: 3 },
  { key: "solidity", label: "Solidity", unit: "", dec: 3 },
  { key: "aspect_ratio", label: "Aspect ratio (major/minor axis)", unit: "", dec: 2 },
  { key: "eccentricity", label: "Eccentricity", unit: "", dec: 3 },
];
export const HIST_FEATURES = [...MORPH_FEATURES, { key: "nn_distance_um", label: "Nearest-neighbour distance", unit: "µm", dec: 1 }];

export const LAYER_LABELS = ["CA1 pyramidal layer", "CA2 pyramidal layer", "CA3 pyramidal layer", "DG granule layer", "Other layer"];
export const LAYER_COLORS = ["#4cc9f0", "#b794f4", "#f6ad55", "#68d391", "#f687b3"];

/** Step 8 needs the aspect ratio feature added in this step: older features lack it. */
export const hasMorphFeatures = (d: SegData) =>
  d.nuclei.every((n) => n.deleted || (!!n.features && "aspect_ratio" in n.features));

/** Identifies the set of live nuclei, to notice later edits (deleted / added nuclei in Step 5). */
export const nucleiSignature = (d: SegData) => {
  const live = d.nuclei.filter((n) => !n.deleted);
  return `${live.length}:${live.reduce((s, n) => (s + n.id * 7919) % 1000003, 0)}`;
};

async function request<T>(path: string, init: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, init);
  if (!res.ok) {
    let detail: unknown = "";
    try { detail = (await res.json()).detail; } catch { detail = await res.text(); }
    throw new Error(typeof detail === "string" && detail ? detail : `HTTP ${res.status}`);
  }
  return res.json();
}

type NuclearApi = Omit<NuclearMorphology, "computedAt" | "signature" | "excludeBorder">;

/** Nuclear shape statistics, nuclear/total area ratio, crowding and distribution tables. */
export async function computeNuclear(d: SegData, p: MorphParams): Promise<NuclearMorphology> {
  const live = d.nuclei.filter((n) => !n.deleted);
  const r = await request<NuclearApi>("/he/morphology/summary", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      um_per_px: d.umPerPx, tissue_area_mm2: d.tissueAreaMm2, exclude_border: p.exclude_border,
      nuclei: live.map((n) => ({
        id: n.id, cx: n.cx, cy: n.cy, touches_border: n.touches_border,
        area_um2: n.features?.area_um2 ?? n.area_um2, perimeter_um: n.features?.perimeter_um ?? n.perimeter_um,
        circularity: n.features?.circularity ?? null, solidity: n.features?.solidity ?? null,
        aspect_ratio: n.features?.aspect_ratio ?? null, eccentricity: n.features?.eccentricity ?? null,
      })),
    }),
  });
  return { ...r, computedAt: new Date().toISOString(), signature: nucleiSignature(d), excludeBorder: p.exclude_border };
}

export async function computeCellFree(blob: Blob, fileName: string, umPerPx: number, p: MorphParams): Promise<CellFree> {
  const fd = new FormData();
  fd.append("file", blob, fileName);
  fd.append("um_per_px", String(umPerPx));
  fd.append("empty_od_threshold", String(p.empty_od_threshold));
  fd.append("min_vacuole_um2", String(p.min_vacuole_um2));
  fd.append("max_vacuole_um2", String(p.max_vacuole_um2));
  const r = await request<Omit<CellFree, "computedAt" | "params">>("/he/morphology/cell-free", { method: "POST", body: fd });
  return {
    ...r, computedAt: new Date().toISOString(),
    params: { empty_od_threshold: p.empty_od_threshold, min_vacuole_um2: p.min_vacuole_um2, max_vacuole_um2: p.max_vacuole_um2 },
  };
}

export async function computeLayer(points: [number, number][], umPerPx: number): Promise<LayerResult> {
  return request<LayerResult>("/he/morphology/layer-thickness", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ points, um_per_px: umPerPx }),
  });
}

export const emptyMorphology = (): MorphologyData => ({ layers: [], nextLayerId: 1 });

export const sameCellFreeParams = (a: CellFree["params"], p: MorphParams) =>
  a.empty_od_threshold === p.empty_od_threshold && a.min_vacuole_um2 === p.min_vacuole_um2 && a.max_vacuole_um2 === p.max_vacuole_um2;

/** Small summary kept in localStorage (the full tables live in IndexedDB with the nuclei). */
export function morphSummary(d: SegData): MorphSummary | undefined {
  const m = d.morphology;
  if (!m || (!m.nuclear && !m.cellFree && !m.layers.length)) return undefined;
  const nu = m.nuclear;
  return {
    computedAt: nu?.computedAt ?? null,
    nTotal: nu?.n_total ?? 0, nUsed: nu?.n_used ?? 0, excludeBorder: nu?.excludeBorder ?? true,
    stats: nu?.stats ?? {},
    nuclearAreaRatioPct: nu?.nuclear_area_ratio_pct ?? null,
    nnMeanUm: nu?.nn?.mean ?? null, nnMedianUm: nu?.nn?.median ?? null, clarkEvansR: nu?.nn?.clark_evans_r ?? null,
    cellFree: m.cellFree
      ? { percent: m.cellFree.cell_free_percent, vacuoleCount: m.cellFree.vacuole_count, meanVacuoleUm2: m.cellFree.vacuole_mean_um2, params: m.cellFree.params }
      : null,
    layers: m.layers.map((l: Layer) => ({
      label: l.label, medianUm: l.result.thickness_median_um, meanUm: l.result.thickness_mean_um, sdUm: l.result.thickness_sd_um,
      areaUm2: l.result.area_um2, lengthUm: l.result.length_um,
    })),
  };
}
