import type { ImageRecord, MagProfile } from "./types";

export const UNITS = { nm: 0.001, "µm": 1, mm: 1000 } as const;
export type UnitName = keyof typeof UNITS;

/** µm per pixel from a line of `pixels` px that spans `length` `unit`. */
export const umFromLine = (pixels: number, length: number, unit: UnitName) =>
  pixels > 0 ? (length * UNITS[unit]) / pixels : NaN;

/** Typical light-microscopy pixel sizes are ~0.05–5 µm/px. */
export const plausible = (um: number) => um >= 0.01 && um <= 20;

export type CalSource = "scalebar" | "manual" | "profile" | "none";
export type EffectiveCal = { umPerPx: number | null; source: CalSource; warning?: string };

export const SOURCE_LABEL: Record<CalSource, string> = {
  scalebar: "scale bar",
  manual: "manual",
  profile: "magnification profile",
  none: "not calibrated",
};
export const PROFILE_LABEL: Record<MagProfile["source"], string> = {
  reference: "reference image",
  scalebar: "scale bar",
  manual: "manual",
};

/** The pixel size actually used for an image: own calibration first, else the
 *  profile of its magnification, else none (analysis must be blocked). */
export function effectiveCalibration(img: ImageRecord, profiles: Record<string, MagProfile>): EffectiveCal {
  if (img.umPerPx && img.umPerPx > 0) return { umPerPx: img.umPerPx, source: img.calSource ?? "manual" };
  const p = img.magnification ? profiles[img.magnification] : undefined;
  if (p) {
    let warning: string | undefined;
    if (p.refWidthPx && img.widthPx && p.refWidthPx !== img.widthPx) {
      warning = `Image is ${img.widthPx}px wide but the profile was measured on ${p.refWidthPx}px; confirm same camera/resolution.`;
    }
    return { umPerPx: p.umPerPx, source: "profile", warning };
  }
  return { umPerPx: null, source: "none" };
}

export const fmtUm = (v: number) => (v >= 1 ? v.toFixed(3) : v.toFixed(4));
