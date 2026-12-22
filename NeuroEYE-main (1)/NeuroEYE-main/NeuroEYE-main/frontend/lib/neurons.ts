import { API_URL } from "./api";
import type {
  ClassifierReport, NeuronClass, NeuronMethod, NeuronRules, Nucleus, NucleusFeatures, SegData,
} from "./types";

export const DEFAULT_NEURON_RULES: NeuronRules = {
  use_area: true, min_area_um2: 45,
  use_pale: true, max_h_rel: 0.95,
  use_nucleolus: true, min_nucleolus_ratio: 1.5,
  use_cytoplasm: true, min_ring_rel: 1.15,
  score_threshold: 0.6,
};

export const sameRules = (a: NeuronRules, b: NeuronRules) =>
  (Object.keys(DEFAULT_NEURON_RULES) as (keyof NeuronRules)[]).every((k) => a[k] === b[k]);

export const CLASS_LABEL: Record<NeuronClass, string> = { neuron: "Neuron", non_neuron: "Non-neuronal (glia)" };
export const CLASS_COLOR: Record<NeuronClass, string> = { neuron: "#ff8a4c", non_neuron: "#4cc9f0" };

export const FEATURE_LABEL: Record<string, string> = {
  area_um2: "Nuclear area", h_mean_od: "Mean H OD", h_rel: "Paleness (H rel. to image)", h_cv: "Chromatin texture (CV)",
  nucleolus_ratio: "Nucleolus contrast", circularity: "Circularity", solidity: "Solidity", eccentricity: "Eccentricity",
  ring_e_rel: "Cytoplasm eosin (rel.)", ring_h_rel: "Cytoplasm hematoxylin (rel.)",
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

const json = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

type FeatureRow = NucleusFeatures & { id: number };

/** Measure size/stain/texture/nucleolus/shape/cytoplasm features of every live nucleus (raw image). */
export async function fetchFeatures(blob: Blob, fileName: string, d: SegData): Promise<SegData> {
  const live = d.nuclei.filter((n) => !n.deleted);
  const fd = new FormData();
  fd.append("file", blob, fileName);
  fd.append("um_per_px", String(d.umPerPx));
  fd.append("bg_od_threshold", String(d.params.bg_od_threshold));
  fd.append("nuclei", JSON.stringify(live.map((n) => ({ id: n.id, contour: n.contour, area_um2: n.area_um2 }))));
  const r = await request<{ features: FeatureRow[]; warnings: string[] }>("/he/neuron/features", { method: "POST", body: fd });
  const byId = new Map(r.features.map((f) => [f.id, f]));
  return {
    ...d,
    nuclei: d.nuclei.map((n) => {
      const f = byId.get(n.id);
      if (!f) return n;
      const { id: _id, ...features } = f;
      void _id;
      return { ...n, features };
    }),
    neuron: { ...d.neuron, featuresAt: new Date().toISOString(), featureWarnings: r.warnings },
  };
}

export type TrainRow = { features: NucleusFeatures; label: NeuronClass };

/** Labelled cells (with features) of one image, as training rows. */
export const trainingRows = (d: SegData): TrainRow[] =>
  d.nuclei
    .filter((n) => !n.deleted && n.userLabel && n.features)
    .map((n) => ({ features: n.features as NucleusFeatures, label: n.userLabel as NeuronClass }));

export const hasAllFeatures = (d: SegData) => d.nuclei.every((n) => n.deleted || !!n.features);

/** Classify every live nucleus (needs features). Rules run instantly; the model is re-trained from `training`. */
export async function classify(
  d: SegData, method: NeuronMethod, rules: NeuronRules, training: TrainRow[],
): Promise<SegData> {
  const live = d.nuclei.filter((n) => !n.deleted && n.features);
  const body = method === "rules"
    ? { mode: "rules", rules, nuclei: live.map((n) => ({ id: n.id, features: n.features })) }
    : { mode: "model", training, nuclei: live.map((n) => ({ id: n.id, features: n.features })) };
  const r = await request<{ classes: { id: number; cls: NeuronClass; score: number; passed: string[] }[] }>(
    "/he/neuron/classify", json(body));
  const byId = new Map(r.classes.map((c) => [c.id, c]));
  const counts = { neuron: 0, non_neuron: 0 };
  training.forEach((t) => counts[t.label]++);
  return {
    ...d,
    nuclei: d.nuclei.map((n) => {
      const c = byId.get(n.id);
      if (!c) { const { cls: _c, clsScore: _s, clsWhy: _w, ...rest } = n; void _c; void _s; void _w; return rest; }
      return { ...n, cls: c.cls, clsScore: c.score, clsWhy: c.passed.join(", ") };
    }),
    neuron: {
      ...d.neuron, classifiedAt: new Date().toISOString(), method,
      rules: method === "rules" ? { ...rules } : undefined,
      trainedOn: method === "model" ? counts : undefined,
    },
  };
}

export async function evaluateClassifier(training: TrainRow[]): Promise<ClassifierReport> {
  const r = await request<Omit<ClassifierReport, "trainedAt">>("/he/neuron/evaluate", json({ training }));
  return { ...r, trainedAt: new Date().toISOString() };
}

export const liveNuclei = (d: SegData | null): Nucleus[] => (d ? d.nuclei.filter((n) => !n.deleted) : []);
