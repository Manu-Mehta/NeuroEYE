import { API_URL } from "./api";
import { finalStatus } from "./pyknosis";
import type { ImageRecord, Roi, RoiAnalysisParams, RoiResultSet, RoiRow, SegData, SegSummary } from "./types";

// ---------------------------------------------------------------- geometry
export type Pt = [number, number];

export const ROI_COLORS: Record<string, string> = {
  Cortex: "#4cc9f0", "Hippocampus – CA1": "#f6ad55", "Hippocampus – CA2": "#ed8936", "Hippocampus – CA3": "#dd6b20",
  "Hippocampus – DG": "#f687b3", PFC: "#68d391", Other: "#b794f4",
};
export const roiColor = (label: string) => ROI_COLORS[label] ?? "#b794f4";

export const polygonAreaPx2 = (pts: Pt[]) => {
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % pts.length];
    s += x1 * y2 - x2 * y1;
  }
  return Math.abs(s) / 2;
};

/** Polygon area in mm² (null when the image is not calibrated). */
export const roiAreaMm2 = (pts: Pt[], umPerPx: number | null) => (umPerPx ? (polygonAreaPx2(pts) * umPerPx * umPerPx) / 1e6 : null);

export const bbox = (pts: Pt[]) => {
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
};

export const rectPoints = (x0: number, y0: number, x1: number, y1: number): Pt[] => {
  const xa = Math.min(x0, x1), xb = Math.max(x0, x1), ya = Math.min(y0, y1), yb = Math.max(y0, y1);
  return [[xa, ya], [xb, ya], [xb, yb], [xa, yb]];
};

const round1 = (p: Pt): Pt => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10];

/** Rectangle of a physical size centred on (cx, cy), shifted to stay inside the image; null if it does not fit. */
export function rectFromSize(cx: number, cy: number, wUm: number, hUm: number, umPerPx: number, width: number, height: number): Pt[] | null {
  const w = wUm / umPerPx, h = hUm / umPerPx;
  if (!(w > 0 && h > 0) || w > width || h > height) return null;
  const x0 = Math.min(Math.max(cx - w / 2, 0), width - w);
  const y0 = Math.min(Math.max(cy - h / 2, 0), height - h);
  return rectPoints(x0, y0, x0 + w, y0 + h).map(round1);
}

/** Move a shape so the centre of its bounding box is at (cx, cy), kept inside the image when it fits. */
export function moveTo(pts: Pt[], cx: number, cy: number, width: number, height: number): Pt[] {
  const b = bbox(pts);
  let dx = cx - b.cx, dy = cy - b.cy;
  if (b.w <= width) dx = Math.min(Math.max(dx, -b.x0), width - b.x1);
  if (b.h <= height) dy = Math.min(Math.max(dy, -b.y0), height - b.y1);
  return pts.map(([x, y]) => round1([x + dx, y + dy]));
}

/** The same physical shape and size on another image (its own calibration), centred there. */
export function copyShapeTo(pts: Pt[], srcUm: number, dstUm: number, dstW: number, dstH: number): Pt[] | null {
  const k = srcUm / dstUm;
  const b = bbox(pts);
  if (b.w * k > dstW || b.h * k > dstH) return null;
  const scaled = pts.map(([x, y]) => [b.cx + (x - b.cx) * k, b.cy + (y - b.cy) * k] as Pt);
  return moveTo(scaled, dstW / 2, dstH / 2, dstW, dstH);
}

/** Identifies the ROIs of an image, to notice later edits. */
export const roiKey = (rois: Roi[]) =>
  rois.map((r) => `${r.id}:${r.label}:${r.points.map((p) => `${Math.round(p[0])},${Math.round(p[1])}`).join(";")}`).join("|");

/** Identifies the nuclei and their classification (from the stored summary), to notice later changes in Steps 5-7. */
export const summaryKey = (s: SegSummary | undefined) =>
  s ? [s.count, s.deleted, s.added, s.neuron?.classifiedAt ?? "", s.neuron?.count ?? "", s.pyknosis?.classifiedAt ?? "", s.pyknosis?.pyknotic ?? "",
    s.pyknosis?.overridden ?? "", s.morphology?.computedAt ?? ""].join("|") : "";

// ---------------------------------------------------------------------- API
/** Per-nucleus rows for the backend: results of Steps 5-8 (missing steps are null). */
export function buildNucleiRows(d: SegData) {
  return d.nuclei.filter((n) => !n.deleted).map((n) => ({
    id: n.id, cx: n.cx, cy: n.cy, touches_border: n.touches_border,
    area_um2: n.features?.area_um2 ?? n.area_um2, perimeter_um: n.features?.perimeter_um ?? n.perimeter_um,
    circularity: n.features?.circularity ?? null, solidity: n.features?.solidity ?? null,
    aspect_ratio: n.features?.aspect_ratio ?? null, eccentricity: n.features?.eccentricity ?? null,
    cls: n.cls ?? null, pyk: finalStatus(n) ?? null,
  }));
}

export type RoiInput = { id: number; label: string; points: Pt[]; whole_image?: boolean };

export async function analyzeRois(
  blob: Blob, fileName: string, umPerPx: number, rois: RoiInput[], nuclei: ReturnType<typeof buildNucleiRows>, p: RoiAnalysisParams,
): Promise<RoiRow[]> {
  const fd = new FormData();
  fd.append("file", blob, fileName);
  fd.append("um_per_px", String(umPerPx));
  fd.append("rois", JSON.stringify(rois));
  fd.append("nuclei", JSON.stringify(nuclei));
  (Object.keys(p) as (keyof RoiAnalysisParams)[]).forEach((k) => fd.append(k, String(p[k])));
  const res = await fetch(`${API_URL}/he/roi/analyze`, { method: "POST", body: fd });
  if (!res.ok) {
    let detail: unknown = "";
    try { detail = (await res.json()).detail; } catch { detail = await res.text(); }
    throw new Error(typeof detail === "string" && detail ? detail : `HTTP ${res.status}`);
  }
  return (await res.json()).rois as RoiRow[];
}

/** One tidy record per image and region: image / animal / group / region columns, then every parameter. */
export function roiTidyRecords(images: ImageRecord[], roiResults: Record<string, RoiResultSet>, groupName: (id: string) => string) {
  return images.flatMap((i) => (roiResults[i.id]?.rows ?? []).map((row) => ({ i, set: roiResults[i.id], row }))).map(({ i, set, row }) => {
    const { warnings, roi_id, roi_label, region_group, whole_image, ...rest } = row;
    return {
      file_name: i.fileName, animal_id: i.animalId, group: groupName(i.groupId), magnification: i.magnification, image_region: i.region,
      um_per_px: set.umPerPx, roi_id, region: roi_label, region_group, whole_image, nuclei_segmented: set.segmented,
      ...rest, warnings: (warnings as string[]).join(" | "),
    };
  });
}
