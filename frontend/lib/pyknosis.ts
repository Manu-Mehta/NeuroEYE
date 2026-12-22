import { API_URL } from "./api";
import type { Nucleus, PykStatus, PyknosisRules, PyknosisSummary, SegData } from "./types";

export const DEFAULT_PYK_RULES: PyknosisRules = {
  use_area: true, max_area_um2: 30,
  use_hyper: true, hyper_basis: "relative", min_h_rel: 1.25, min_h_od: 0.6,
  use_shape: true, min_circularity: 0.85, min_solidity: 0.9,
  use_eosin: false, min_ring_e_rel: 1.3,
  require_all: true, min_passed: 2,
  exclude_border: true,
};

export const sameRules = (a: PyknosisRules, b: PyknosisRules) =>
  (Object.keys(DEFAULT_PYK_RULES) as (keyof PyknosisRules)[]).every((k) => a[k] === b[k]);

export const PYK_COLOR: Record<PykStatus, string> = { pyknotic: "#f85149", normal: "#3fb950", not_evaluated: "#9aa7b4" };
export const PYK_LABEL: Record<PykStatus, string> = { pyknotic: "Pyknotic", normal: "Normal", not_evaluated: "Not evaluated (edge)" };

/** Final status of a nucleus: the user's correction wins over the automatic result. */
export const finalStatus = (n: Nucleus): PykStatus | undefined => n.pykUser ?? n.pyk;

/** Step 7 needs the intensity features added after Step 6 (gray_mean ...): features measured in Step 6 lack them. */
export const hasPykFeatures = (d: SegData) =>
  d.nuclei.every((n) => n.deleted || (!!n.features && "gray_mean" in n.features));

export async function detectPyknosis(d: SegData, rules: PyknosisRules): Promise<SegData> {
  const live = d.nuclei.filter((n) => !n.deleted && n.features);
  const res = await fetch(`${API_URL}/he/pyknosis/classify`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      rules,
      nuclei: live.map((n) => ({ id: n.id, features: n.features, touches_border: n.touches_border })),
    }),
  });
  if (!res.ok) {
    let detail: unknown = "";
    try { detail = (await res.json()).detail; } catch { detail = await res.text(); }
    throw new Error(typeof detail === "string" && detail ? detail : `HTTP ${res.status}`);
  }
  const r: { results: { id: number; status: PykStatus; passed: string[] }[] } = await res.json();
  const byId = new Map(r.results.map((c) => [c.id, c]));
  return {
    ...d,
    nuclei: d.nuclei.map((n) => {
      const c = byId.get(n.id);
      if (!c) { const { pyk: _p, pykWhy: _w, ...rest } = n; void _p; void _w; return rest; }
      return { ...n, pyk: c.status, pykWhy: c.passed.join(", ") };
    }),
    pyknosis: { classifiedAt: new Date().toISOString(), rules: { ...rules } },
  };
}

const mean = (v: number[]) => (v.length ? v.reduce((s, x) => s + x, 0) / v.length : null);

/** Per-image summary from the FINAL statuses (automatic result + manual corrections). */
export function pykSummary(d: SegData): PyknosisSummary | undefined {
  if (!d.pyknosis?.classifiedAt) return undefined;
  const live = d.nuclei.filter((n) => !n.deleted);
  const st = live.map((n) => ({ n, s: finalStatus(n) }));
  const pyk = st.filter((x) => x.s === "pyknotic").map((x) => x.n);
  const norm = st.filter((x) => x.s === "normal").map((x) => x.n);
  const evaluated = pyk.length + norm.length;
  const col = (ns: Nucleus[], k: string) => mean(ns.map((n) => n.features?.[k]).filter((v): v is number => typeof v === "number"));
  const area = (ns: Nucleus[]) => mean(ns.map((n) => n.features?.area_um2 ?? n.area_um2));
  return {
    total: live.length, evaluated, pyknotic: pyk.length, normal: norm.length,
    notEvaluated: st.filter((x) => x.s === "not_evaluated").length,
    unclassified: st.filter((x) => !x.s).length,
    overridden: live.filter((n) => n.pykUser).length,
    percent: evaluated ? (100 * pyk.length) / evaluated : null,
    densityPerMm2: d.tissueAreaMm2 ? pyk.length / d.tissueAreaMm2 : null,
    meanAreaUm2: area(pyk), meanCircularity: col(pyk, "circularity"), meanSolidity: col(pyk, "solidity"),
    meanEccentricity: col(pyk, "eccentricity"), normalMeanAreaUm2: area(norm),
    rules: d.pyknosis.rules, classifiedAt: d.pyknosis.classifiedAt,
  };
}
