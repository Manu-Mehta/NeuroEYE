import { API_URL } from "./api";
import type { StainMetrics } from "./types";

export type StainPreviews = {
  original: string; hematoxylin: string; eosin: string; tissue_mask: string; normalized?: string;
};
export type StainResponse = { metrics: StainMetrics; previews?: StainPreviews };

export async function runStain(
  blob: Blob,
  fileName: string,
  o: { umPerPx: number; bgOdThreshold: number; previews: boolean; normalize: "none" | "macenko" },
): Promise<StainResponse> {
  const fd = new FormData();
  fd.append("file", blob, fileName);
  fd.append("um_per_px", String(o.umPerPx));
  fd.append("bg_od_threshold", String(o.bgOdThreshold));
  fd.append("previews", o.previews ? "true" : "false");
  fd.append("normalize", o.normalize);
  const res = await fetch(`${API_URL}/he/stain-analyze`, { method: "POST", body: fd });
  if (!res.ok) {
    let detail = "";
    try { detail = (await res.json()).detail; } catch { detail = await res.text(); }
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return res.json();
}
