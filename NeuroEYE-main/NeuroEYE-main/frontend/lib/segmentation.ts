import { API_URL } from "./api";
import { morphSummary } from "./morphology";
import { pykSummary } from "./pyknosis";
import { idbGet, idbPut } from "./imageDb";
import type { NeuronSummary, Nucleus, SegData, SegParams, SegSummary } from "./types";

export const DEFAULT_SEG_PARAMS: SegParams = {
  engine: "auto",
  diameter_um: 8,
  threshold_scale: 1,
  cellprob_threshold: 0,
  min_area_um2: 10,
  max_area_um2: 350,
  split_touching: true,
  adaptive: false,
  bg_od_threshold: 0.15,
  normalize: "none",
};

export const sameParams = (a: SegParams, b: SegParams) =>
  (Object.keys(DEFAULT_SEG_PARAMS) as (keyof SegParams)[]).every((k) => a[k] === b[k]);

async function post<T>(path: string, fd: FormData): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, { method: "POST", body: fd });
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).detail; } catch { detail = await res.text(); }
    throw new Error(typeof detail === "string" && detail ? detail : `HTTP ${res.status}`);
  }
  return res.json();
}

export async function fetchEngines(): Promise<{ classical: boolean; cellpose: boolean; default: string } | null> {
  try {
    const res = await fetch(`${API_URL}/he/segmentation-engines`, { cache: "no-store" });
    return res.ok ? await res.json() : null;
  } catch {
    return null;
  }
}

type ApiNucleus = Omit<Nucleus, "deleted">;
type ApiSegment = {
  width: number; height: number; engine_used: string; warnings: string[];
  tissue_area_mm2: number | null; nuclei: ApiNucleus[];
};

export async function runSegment(blob: Blob, fileName: string, umPerPx: number, p: SegParams): Promise<SegData> {
  const fd = new FormData();
  fd.append("file", blob, fileName);
  fd.append("um_per_px", String(umPerPx));
  (Object.keys(p) as (keyof SegParams)[]).forEach((k) => fd.append(k, String(p[k])));
  const r = await post<ApiSegment>("/he/segment", fd);
  const nuclei: Nucleus[] = r.nuclei.map((n) => ({ ...n, deleted: false }));
  return {
    width: r.width, height: r.height, umPerPx, params: { ...p },
    engineUsed: r.engine_used, warnings: r.warnings, tissueAreaMm2: r.tissue_area_mm2,
    nextId: nuclei.reduce((m, n) => Math.max(m, n.id), 0) + 1,
    nuclei,
  };
}

/** Outline one nucleus at a click (x, y in ORIGINAL pixels). */
export async function runNucleusAt(blob: Blob, fileName: string, d: SegData, x: number, y: number): Promise<Nucleus> {
  const fd = new FormData();
  fd.append("file", blob, fileName);
  fd.append("x", String(x));
  fd.append("y", String(y));
  fd.append("um_per_px", String(d.umPerPx));
  fd.append("diameter_um", String(d.params.diameter_um));
  fd.append("split_touching", String(d.params.split_touching));
  const n = await post<ApiNucleus>("/he/nucleus-at", fd);
  return { ...n, id: d.nextId, deleted: false };
}

export const loadSeg = (id: string) => idbGet<SegData>("segmentations", id);
export const saveSeg = (id: string, d: SegData) => idbPut("segmentations", id, d);

export function makeSummary(d: SegData, ranAt = new Date().toISOString()): SegSummary {
  const live = d.nuclei.filter((n) => !n.deleted);
  const areas = live.map((n) => n.area_um2).sort((a, b) => a - b);
  const mid = Math.floor(areas.length / 2);
  const median = areas.length ? (areas.length % 2 ? areas[mid] : (areas[mid - 1] + areas[mid]) / 2) : null;
  const added = live.filter((n) => n.source === "manual").length;
  const deleted = d.nuclei.filter((n) => n.deleted).length;
  const nm = d.neuron;
  let neuron: NeuronSummary | undefined;
  if (nm?.classifiedAt && nm.method) {
    const neurons = live.filter((n) => n.cls === "neuron").length;
    const non = live.filter((n) => n.cls === "non_neuron").length;
    neuron = {
      count: neurons, nonNeuron: non, unclassified: live.length - neurons - non,
      percent: neurons + non ? (100 * neurons) / (neurons + non) : null,
      densityPerMm2: d.tissueAreaMm2 ? neurons / d.tissueAreaMm2 : null,
      nonNeuronDensityPerMm2: d.tissueAreaMm2 ? non / d.tissueAreaMm2 : null,
      method: nm.method, rules: nm.rules, trainedOn: nm.trainedOn, classifiedAt: nm.classifiedAt,
    };
  }
  return {
    ranAt, umPerPx: d.umPerPx, engineUsed: d.engineUsed, params: d.params,
    count: live.length, autoCount: live.length - added, added, deleted, edited: added > 0 || deleted > 0,
    tissueAreaMm2: d.tissueAreaMm2,
    densityPerMm2: d.tissueAreaMm2 ? live.length / d.tissueAreaMm2 : null,
    meanAreaUm2: areas.length ? areas.reduce((s, a) => s + a, 0) / areas.length : null,
    medianAreaUm2: median,
    meanHOd: live.length ? live.reduce((s, n) => s + n.mean_h_od, 0) / live.length : null,
    labeledNeuron: live.filter((n) => n.userLabel === "neuron").length,
    labeledNonNeuron: live.filter((n) => n.userLabel === "non_neuron").length,
    neuron,
    pyknosis: pykSummary(d),
    morphology: morphSummary(d),
  };
}

// ---------------------------------------------------------------- hit-testing
export function pointInPolygon(x: number, y: number, poly: [number, number][]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** The (non-deleted) nucleus under a click, if any. Overlapping outlines: the
 *  smallest wins; tiny nuclei also accept a click near their centre. */
export function hitTest(nuclei: Nucleus[], x: number, y: number, umPerPx: number): Nucleus | null {
  let best: Nucleus | null = null;
  for (const n of nuclei) {
    if (n.deleted || !pointInPolygon(x, y, n.contour)) continue;
    if (!best || n.area_um2 < best.area_um2) best = n;
  }
  if (best) return best;
  let near: Nucleus | null = null;
  let nearD = Infinity;
  for (const n of nuclei) {
    if (n.deleted) continue;
    const d = Math.hypot(n.cx - x, n.cy - y);
    const tol = Math.max(6, (n.equiv_diameter_um / 2 / umPerPx) * 0.9);
    if (d <= tol && d < nearD) { near = n; nearD = d; }
  }
  return near;
}
