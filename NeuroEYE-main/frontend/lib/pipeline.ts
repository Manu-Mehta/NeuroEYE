import { API_URL } from "./api";
import { DEFAULT_MORPH_PARAMS, nucleiSignature } from "./morphology";
import { DEFAULT_NEURON_RULES, TrainRow } from "./neurons";
import { DEFAULT_PYK_RULES } from "./pyknosis";
import { DEFAULT_SEG_PARAMS } from "./segmentation";
import type {
  CellFree, ImageRecord, MorphParams, NeuronClass, NeuronMethod, NeuronRules, NuclearMorphology, Nucleus, NucleusFeatures, ParamSet,
  PipelineParams, PykStatus, PyknosisRules, Roi, RoiRow, SegData, SegParams,
} from "./types";

// ------------------------------------------------------------- parameter sets
export const DEFAULT_RING_UM = 3;

export function paramsFromState(s: {
  segParams: SegParams; neuronRules: NeuronRules; neuronMethod: NeuronMethod; pyknosisRules: PyknosisRules; morphParams: MorphParams; useWhole: boolean;
}): PipelineParams {
  return {
    seg: { ...s.segParams },
    neuron: { method: s.neuronMethod, rules: { ...s.neuronRules } },
    pyknosis: { ...s.pyknosisRules },
    morph: { ...s.morphParams, ring_um: DEFAULT_RING_UM },
    use_whole_image: s.useWhole,
  };
}

/** Deterministic JSON (sorted keys), so equal parameters always give the same hash. */
export function canonical(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(canonical).join(",")}]`;
  if (v && typeof v === "object") {
    return `{${Object.keys(v as object).sort().map((k) => `${JSON.stringify(k)}:${canonical((v as Record<string, unknown>)[k])}`).join(",")}}`;
  }
  return JSON.stringify(v);
}

export async function hashText(text: string): Promise<string> {
  try {
    if (globalThis.crypto?.subtle) {
      const buf = await globalThis.crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
      return Array.from(new Uint8Array(buf)).map((b) => b.toString(16).padStart(2, "0")).join("").slice(0, 16);
    }
  } catch { /* fall through */ }
  let h1 = 0xdeadbeef, h2 = 0x41c6ce57;                  // cyrb53 fallback (insecure origins have no crypto.subtle)
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 2654435761); h2 = Math.imul(h2 ^ c, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(16).padStart(14, "0");
}

export async function makeParamSet(name: string, params: PipelineParams): Promise<ParamSet> {
  const hash = await hashText(canonical(params));
  return { id: `ps-${Date.now().toString(36)}-${hash.slice(0, 6)}`, name, createdAt: new Date().toISOString(), hash, params };
}

/** Accepts an exported parameter set ({name, params}) or bare parameters; missing fields fall back to the defaults. */
export function normalizeImported(raw: unknown): { name: string; params: PipelineParams } {
  if (!raw || typeof raw !== "object") throw new Error("not a parameter-set file");
  const r = raw as Record<string, unknown>;
  const src = (r.parameter_set ?? r) as Record<string, unknown>;
  const p = (src.params ?? src) as Partial<PipelineParams>;
  if (!p || typeof p !== "object" || !("seg" in p || "neuron" in p || "pyknosis" in p || "morph" in p)) throw new Error("no analysis parameters found in this file");
  return {
    name: typeof src.name === "string" && src.name ? src.name : "Imported set",
    params: {
      seg: { ...DEFAULT_SEG_PARAMS, ...(p.seg ?? {}) },
      neuron: { method: p.neuron?.method === "model" ? "model" : "rules", rules: { ...DEFAULT_NEURON_RULES, ...(p.neuron?.rules ?? {}) } },
      pyknosis: { ...DEFAULT_PYK_RULES, ...(p.pyknosis ?? {}) },
      morph: { ...DEFAULT_MORPH_PARAMS, ring_um: DEFAULT_RING_UM, ...(p.morph ?? {}) },
      use_whole_image: p.use_whole_image !== false,
    },
  };
}

/** A few lines describing a set, for the table. */
export function describeSet(p: PipelineParams): string {
  const n = p.neuron;
  return [
    `${p.seg.engine}, nuclei ${p.seg.diameter_um} µm, area ${p.seg.min_area_um2}–${p.seg.max_area_um2} µm²`,
    n.method === "rules" ? `neurons: rules (area ≥ ${n.rules.min_area_um2} µm², score ≥ ${n.rules.score_threshold})` : "neurons: random forest",
    `pyknosis: area ≤ ${p.pyknosis.max_area_um2} µm²${p.pyknosis.use_hyper ? `, ${p.pyknosis.hyper_basis === "relative" ? `H ≥ ${p.pyknosis.min_h_rel}×` : `H OD ≥ ${p.pyknosis.min_h_od}`}` : ""}`,
  ].join(" · ");
}

// ------------------------------------------------------------------ the run
export type ApiNucleus = {
  id: number; cx: number; cy: number; area_um2: number; perimeter_um: number; equiv_diameter_um: number; mean_h_od: number;
  touches_border: boolean; contour: [number, number][]; features: NucleusFeatures;
  cls: NeuronClass; cls_score: number; cls_why: string; pyk: PykStatus; pyk_why: string; rois: number[];
};

export type PipelineApiResult = {
  pipeline_version: string; code_hash: string; width: number; height: number; engine_used: string; tissue_area_mm2: number | null;
  nuclei: ApiNucleus[]; rois: RoiRow[]; roi_defs: { id: number; label: string }[];
  image_morphology: Omit<NuclearMorphology, "computedAt" | "signature" | "excludeBorder">;
  cell_free: Omit<CellFree, "computedAt" | "params" | "warnings">;
  feature_warnings: string[]; warnings: string[]; timings: Record<string, number>;
  cached: boolean; cache_key: string; qc_png_base64: string | null;
};

export async function runPipelineApi(opts: {
  blob: Blob; img: ImageRecord; groupName: string; umPerPx: number; rois: Roi[]; set: ParamSet; training: TrainRow[] | null;
  includeQc: boolean; useCache: boolean; signal?: AbortSignal;
}): Promise<PipelineApiResult> {
  const fd = new FormData();
  fd.append("file", opts.blob, opts.img.fileName);
  fd.append("um_per_px", String(opts.umPerPx));
  fd.append("metadata", JSON.stringify({
    file_name: opts.img.fileName, image_id: opts.img.id, group: opts.groupName, animal_id: opts.img.animalId,
    region: opts.img.region, magnification: opts.img.magnification,
  }));
  fd.append("rois", JSON.stringify(opts.rois.map((r) => ({ id: r.id, label: r.label, points: r.points }))));
  fd.append("params", JSON.stringify(opts.set.params.neuron.method === "model" ? { ...opts.set.params, training: opts.training } : opts.set.params));
  fd.append("include_qc", String(opts.includeQc));
  fd.append("use_cache", String(opts.useCache));
  const res = await fetch(`${API_URL}/he/pipeline/run`, { method: "POST", body: fd, signal: opts.signal });
  if (!res.ok) {
    let detail: unknown = "";
    try { detail = (await res.json()).detail; } catch { detail = await res.text(); }
    throw new Error(typeof detail === "string" && detail ? detail : `HTTP ${res.status}`);
  }
  return res.json();
}

/** The same data structure the step-by-step pages produce, so Steps 5-9 show and can correct the batch results. */
export function resultToSegData(res: PipelineApiResult, umPerPx: number, set: ParamSet, training: TrainRow[] | null): SegData {
  const now = new Date().toISOString();
  const p = set.params;
  const nuclei: Nucleus[] = res.nuclei.map((n) => ({
    id: n.id, cx: n.cx, cy: n.cy, area_um2: n.area_um2, perimeter_um: n.perimeter_um, equiv_diameter_um: n.equiv_diameter_um,
    mean_h_od: n.mean_h_od, touches_border: n.touches_border, source: "auto", deleted: false, contour: n.contour,
    features: n.features, cls: n.cls, clsScore: n.cls_score, clsWhy: n.cls_why, pyk: n.pyk, pykWhy: n.pyk_why,
  }));
  const counts = { neuron: 0, non_neuron: 0 };
  (training ?? []).forEach((t) => counts[t.label]++);
  const d: SegData = {
    width: res.width, height: res.height, umPerPx, params: { ...p.seg }, engineUsed: res.engine_used, warnings: res.warnings,
    tissueAreaMm2: res.tissue_area_mm2, nextId: nuclei.reduce((m, n) => Math.max(m, n.id), 0) + 1, nuclei,
    neuron: {
      featuresAt: now, featureWarnings: res.feature_warnings, classifiedAt: now, method: p.neuron.method,
      rules: p.neuron.method === "rules" ? { ...p.neuron.rules } : undefined, trainedOn: p.neuron.method === "model" ? counts : undefined,
    },
    pyknosis: { classifiedAt: now, rules: { ...p.pyknosis } },
  };
  d.morphology = {
    nuclear: { ...res.image_morphology, computedAt: now, signature: nucleiSignature(d), excludeBorder: p.morph.exclude_border },
    cellFree: {
      ...res.cell_free, computedAt: now, warnings: [],
      params: { empty_od_threshold: p.morph.empty_od_threshold, min_vacuole_um2: p.morph.min_vacuole_um2, max_vacuole_um2: p.morph.max_vacuole_um2 },
    },
    layers: [], nextLayerId: 1,
  };
  return d;
}

export function base64ToBlob(b64: string, type = "image/png"): Blob {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type });
}

export const safeStem = (fileName: string) => fileName.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 80) || "image";
