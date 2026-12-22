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

// ---- Step 5: nuclei segmentation ----
export type SegParams = {
  engine: "auto" | "classical" | "cellpose";
  diameter_um: number;
  threshold_scale: number;       // classical: threshold = Otsu x this
  cellprob_threshold: number;    // cellpose
  min_area_um2: number;
  max_area_um2: number;
  split_touching: boolean;
  adaptive: boolean;
  bg_od_threshold: number;
  normalize: "none" | "macenko";
};

export type Nucleus = {
  id: number;
  cx: number; cy: number;                // centroid, ORIGINAL image pixels
  area_um2: number;
  perimeter_um: number;
  equiv_diameter_um: number;
  mean_h_od: number;
  touches_border: boolean;
  source: "auto" | "manual";
  method?: "region" | "disc";            // how a manually added nucleus was outlined
  deleted: boolean;                      // false-positive removed by the user (kept for the audit trail)
  contour: [number, number][];           // outline, ORIGINAL image pixels
  // ---- Step 6 (all optional: absent until features are computed / cells are classified) ----
  features?: NucleusFeatures;
  userLabel?: NeuronClass;               // training label clicked by the user
  cls?: NeuronClass;                     // predicted class
  clsScore?: number;                     // rules: share of criteria passed (0-1); model: P(neuron)
  clsWhy?: string;                       // rules: criteria that passed
  // ---- Step 7 (pyknosis) ----
  pyk?: PykStatus;                       // automatic result
  pykWhy?: string;                       // criteria that passed
  pykUser?: "pyknotic" | "normal";       // manual correction (overrides the automatic result)
};

/** Full result for one image. Lives in IndexedDB (can be thousands of nuclei). */
export type SegData = {
  width: number; height: number;
  umPerPx: number;
  params: SegParams;
  engineUsed: string;
  warnings: string[];
  tissueAreaMm2: number | null;
  nextId: number;
  nuclei: Nucleus[];
  neuron?: NeuronMeta;                   // Step 6 bookkeeping
  pyknosis?: { classifiedAt: string; rules: PyknosisRules };   // Step 7 bookkeeping
  morphology?: MorphologyData;           // Step 8
};

/** Small summary kept in localStorage next to the project metadata. */
export type SegSummary = {
  ranAt: string;
  umPerPx: number;
  engineUsed: string;
  params: SegParams;
  count: number;                         // after manual edits
  autoCount: number;
  added: number;
  deleted: number;
  edited: boolean;
  tissueAreaMm2: number | null;
  densityPerMm2: number | null;          // cells per mm² of tissue
  meanAreaUm2: number | null;
  medianAreaUm2: number | null;
  meanHOd: number | null;
  // Step 6
  labeledNeuron?: number;
  labeledNonNeuron?: number;
  neuron?: NeuronSummary;
  pyknosis?: PyknosisSummary;            // Step 7
  morphology?: MorphSummary;             // Step 8
};

// ---- Step 6: neuron vs. non-neuronal classification ----
export type NeuronClass = "neuron" | "non_neuron";
export type NucleusFeatures = Record<string, number | null>;

export type NeuronRules = {
  use_area: boolean; min_area_um2: number;
  use_pale: boolean; max_h_rel: number;
  use_nucleolus: boolean; min_nucleolus_ratio: number;
  use_cytoplasm: boolean; min_ring_rel: number;
  score_threshold: number;
};

export type NeuronMethod = "rules" | "model";

export type NeuronMeta = {
  featuresAt?: string;
  featureWarnings?: string[];
  classifiedAt?: string;
  method?: NeuronMethod;
  rules?: NeuronRules;                                  // when method = rules
  trainedOn?: { neuron: number; non_neuron: number };   // when method = model
};

export type NeuronSummary = {
  count: number; nonNeuron: number; unclassified: number;
  percent: number | null;
  densityPerMm2: number | null;                         // neurons per mm² of tissue
  nonNeuronDensityPerMm2: number | null;
  method: NeuronMethod;
  rules?: NeuronRules;
  trainedOn?: { neuron: number; non_neuron: number };
  classifiedAt: string;
};

export type ClassifierReport = {
  trainedAt: string;
  n_labelled: { neuron: number; non_neuron: number };
  n_train: number; n_test: number;
  holdout: {
    accuracy: number; accuracy_ci95: [number, number]; balanced_accuracy: number; majority_baseline: number;
    per_class: Record<NeuronClass, { precision: number; recall: number; f1: number; n: number }>;
    confusion: number[][]; labels: NeuronClass[];
  };
  cross_val: { folds: number; accuracy_mean: number; accuracy_sd: number };
  feature_importance: { feature: string; importance: number }[];
  warnings: string[];
};

// ---- Step 7: pyknotic nuclei ----
export type PykStatus = "pyknotic" | "normal" | "not_evaluated";

export type PyknosisRules = {
  use_area: boolean; max_area_um2: number;
  use_hyper: boolean; hyper_basis: "relative" | "absolute"; min_h_rel: number; min_h_od: number;
  use_shape: boolean; min_circularity: number; min_solidity: number;
  use_eosin: boolean; min_ring_e_rel: number;
  require_all: boolean; min_passed: number;
  exclude_border: boolean;
};

export type PyknosisSummary = {
  total: number;                         // live nuclei
  evaluated: number;                     // not cut by the image edge
  pyknotic: number; normal: number; notEvaluated: number; unclassified: number;
  overridden: number;                    // manually corrected
  percent: number | null;                // pyknotic / evaluated x 100
  densityPerMm2: number | null;          // pyknotic per mm² of tissue
  meanAreaUm2: number | null;            // mean size and shape of the pyknotic nuclei
  meanCircularity: number | null; meanSolidity: number | null; meanEccentricity: number | null;
  normalMeanAreaUm2: number | null;
  rules: PyknosisRules;
  classifiedAt: string;
};

// ---- Step 8: morphology ----
export type MorphParams = {
  exclude_border: boolean;               // leave edge-cut nuclei out of the per-nucleus statistics
  empty_od_threshold: number;            // pixels paler than this count as empty
  min_vacuole_um2: number;               // smaller holes are pores (counted as tissue)
  max_vacuole_um2: number;               // larger holes are tears / ventricles (left out)
};

export type MorphStat = {
  n: number; mean: number | null; median: number | null; sd: number | null; sem: number | null;
  p25: number | null; p75: number | null; min: number | null; max: number | null;
};
export type Distribution = { edges: number[]; counts: number[]; n: number; n_clipped: number };

export type NuclearMorphology = {
  computedAt: string;
  signature: string;                     // which nuclei it was computed from (detects later edits)
  excludeBorder: boolean;
  n_total: number; n_used: number; n_excluded_border: number;
  stats: Record<string, MorphStat>;      // area_um2, perimeter_um, circularity, solidity, aspect_ratio, eccentricity
  nuclear_area_um2: number | null;
  nuclear_area_ratio_pct: number | null; // all nuclear area / tissue area x 100
  nn: {
    n: number; mean: number | null; median: number | null; sd: number | null; sem: number | null;
    clark_evans_r: number | null; density_per_mm2: number | null;
  } | null;
  nn_by_id: Record<string, number | null>;
  distributions: Record<string, Distribution>;
};

export type Vacuole = { area_um2: number | null; contour: [number, number][] };
export type CellFree = {
  computedAt: string;
  params: { empty_od_threshold: number; min_vacuole_um2: number; max_vacuole_um2: number };
  tissue_mm2: number | null; tissue_region_mm2: number | null; cell_free_mm2: number | null;
  cell_free_percent: number | null;
  vacuole_count: number; vacuole_mean_um2: number | null; vacuole_median_um2: number | null;
  vacuoles: Vacuole[];
  warnings: string[];
};

export type LayerResult = {
  area_um2: number | null; length_um: number | null;
  thickness_mean_um: number | null; thickness_median_um: number | null; thickness_sd_um: number | null;
  thickness_p10_um: number | null; thickness_p90_um: number | null;
  thickness_min_um: number | null; thickness_max_um: number | null;
  n_samples: number; raster_um_per_px: number | null;
};
export type Layer = {
  id: number; label: string; points: [number, number][];     // outline, ORIGINAL image pixels
  umPerPx: number; computedAt: string; result: LayerResult;
};

export type MorphologyData = {
  nuclear?: NuclearMorphology;
  cellFree?: CellFree;
  layers: Layer[];
  nextLayerId: number;
};

export type MorphSummary = {
  computedAt: string | null;
  nTotal: number; nUsed: number; excludeBorder: boolean;
  stats: Record<string, MorphStat>;
  nuclearAreaRatioPct: number | null;
  nnMeanUm: number | null; nnMedianUm: number | null; clarkEvansR: number | null;
  cellFree: { percent: number | null; vacuoleCount: number; meanVacuoleUm2: number | null; params: CellFree["params"] } | null;
  layers: { label: string; medianUm: number | null; meanUm: number | null; sdUm: number | null; areaUm2: number | null; lengthUm: number | null }[];
};

// ---- Step 9: regions of interest ----
export type Roi = {
  id: number;
  label: string;                         // one of REGIONS
  kind: "rectangle" | "polygon";
  points: [number, number][];            // outline, ORIGINAL image pixels
  createdAt: string;
};

/** One tidy row of parameters for one ROI (names are the CSV column names). */
export type RoiRow = {
  roi_id: number; roi_label: string; region_group: string; whole_image: boolean;
  roi_area_mm2: number | null; warnings: string[];
  [parameter: string]: number | string | boolean | null | string[];
};

export type RoiAnalysisParams = {
  bg_od_threshold: number; empty_od_threshold: number; min_vacuole_um2: number; max_vacuole_um2: number; exclude_border: boolean;
};

export type RoiResultSet = {
  ranAt: string;
  umPerPx: number;
  roiKey: string;                        // which ROIs it was run on
  inputsKey: string;                     // which nuclei / classification it used ("" = image only)
  segmented: boolean;
  params: RoiAnalysisParams;
  rows: RoiRow[];
};

// ---- Step 10: batch pipeline ----
/** Everything that defines an analysis. Saved as a named, hashed "parameter set" so all images of a comparison use identical settings. */
export type PipelineParams = {
  seg: SegParams;
  neuron: { method: NeuronMethod; rules: NeuronRules };
  pyknosis: PyknosisRules;
  morph: MorphParams & { ring_um: number };
  use_whole_image: boolean;              // analyse the whole image when it has no ROI
};

export type ParamSet = {
  id: string; name: string; createdAt: string;
  hash: string;                          // short SHA-256 of the parameters
  params: PipelineParams;
};

/** The latest batch run of one image. */
export type PipelineRun = {
  setId: string; setName: string; paramsHash: string;
  cacheKey: string;                      // image | calibration | ROIs | parameters | training cells
  ranAt: string; seconds: number;
  engineUsed: string; codeHash: string; pipelineVersion: string;
  serverCache: boolean;
  nNuclei: number; nRois: number; hasQc: boolean;
  warnings: string[];
};
