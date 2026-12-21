export const REGIONS = [
  "Cortex",
  "Hippocampus – CA1",
  "Hippocampus – CA2",
  "Hippocampus – CA3",
  "Hippocampus – DG",
  "PFC",
  "Other",
] as const;

export const MAGNIFICATIONS = ["4x", "10x", "20x", "40x", "63x", "100x"] as const;

export type ImageRecord = {
  id: string;
  fileName: string;
  sizeBytes: number;
  widthPx: number;      // 0 = unknown (preview unavailable)
  heightPx: number;
  groupId: string;      // "" = not assigned yet
  animalId: string;
  region: string;
  magnification: string;
  addedAt: string;
  umPerPx?: number;                    // this image's own calibration (overrides profile)
  calSource?: "scalebar" | "manual";
};

// Pixel size shared by all images of one magnification (same microscope/camera).
export type MagProfile = {
  umPerPx: number;
  source: "reference" | "scalebar" | "manual";
  refWidthPx?: number;                 // width of the image it was measured on, for sanity checks
  updatedAt: string;
};

export const isComplete = (r: ImageRecord) =>
  !!(r.groupId && r.animalId.trim() && r.region && r.magnification);

// ---- Step 4: stain intensity ----
export type StainMetrics = {
  um_per_px: number | null;
  bg_od_threshold: number;
  analysis_scale: number;
  tissue_fraction: number;
  tissue_area_mm2: number | null;
  h_mean_od: number; h_median_od: number; h_sd_od: number; h_iod_um2: number | null;
  e_mean_od: number; e_median_od: number; e_sd_od: number; e_iod_um2: number | null;
  gray_mean: number; gray_sd: number;
  measured_on: "raw";
};

export type StainRecord = { metrics: StainMetrics; ranAt: string };
