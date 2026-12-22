# NeuroEYE

Image-analysis web app for neurohistology. **Current focus: H&E module** (stain intensity, cell count,
morphology, region-specific analysis, pyknotic nuclei, neuronal density, group statistics, CSV export).
IHC and fluorescence (ROS, Janus Green, MitoSOX) modules are planned.

## Architecture (Vercel + GitHub)

```
neuroeye/
  frontend/   Next.js (TypeScript) -> deploy on Vercel
  backend/    FastAPI (Python)     -> deploy on Render / Railway / Fly.io / HF Spaces (Docker)
```

Vercel serverless functions have a ~250 MB size limit and short run times, so heavy image-analysis
libraries (Cellpose/PyTorch, scikit-image, OpenCV) run in the separate Python backend.
The frontend talks to it through `NEXT_PUBLIC_API_URL`.

## Run locally

```bash
# Terminal 1 - backend
cd backend
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Terminal 2 - frontend
cd frontend
cp .env.example .env.local
npm install
npm run dev                                          # http://localhost:3000
```

## Push to GitHub

```bash
git init && git add . && git commit -m "NeuroEYE step 1: scaffold"
git branch -M main
git remote add origin https://github.com/<your-username>/neuroeye.git
git push -u origin main
```

## Deploy

1. **Backend:** create a Web Service from the repo (Root directory `backend`, Dockerfile). Set env var
   `CORS_ORIGINS=https://<your-app>.vercel.app`. Note the service URL.
2. **Frontend:** import the repo in Vercel, set **Root Directory = `frontend`**, and add env var
   `NEXT_PUBLIC_API_URL=<backend URL>`. Deploy.

## Step 5: nuclei segmentation and total cell count

Page **6 · Nuclei Segmentation** (`frontend/app/segmentation`), backend `backend/app/modules/he/segmentation.py`.

- Nuclei are found on the hematoxylin channel with a **classical** method (Otsu or local threshold, hole filling,
  distance-transform watershed to split touching nuclei) or, if installed, **Cellpose**.
- Sliders: nuclear diameter (µm), detection threshold (× Otsu) or Cellpose cell-probability threshold, min/max nuclear area (µm²).
- Per nucleus: ID, centroid, area (µm²), perimeter (µm), equivalent diameter (µm), mean hematoxylin OD, edge flag.
- Per image: total cell count and cells/mm² of tissue. Mean H OD is always measured on the raw image.
- QC overlay with **Delete false detection** / **Add missed nucleus** (click), Undo, and CSV export (counts and per-nucleus).
- Settings are stored once per project, and each result remembers the settings it was made with
  (the table flags results made with different settings or before a recalibration).

API: `POST /he/segment`, `POST /he/nucleus-at`, `GET /he/segmentation-engines`.

Optional Cellpose (large download, PyTorch): `pip install -r backend/requirements-cellpose.txt`.
Without it the app uses the classical method automatically. The default Docker image does not include Cellpose.

Run the backend tests with `cd backend && pip install -r requirements-dev.txt && pytest`.

## Step 6: neuron vs. non-neuronal classification

Page **7 · Neuron Classification** (`frontend/app/neurons`), backend `backend/app/modules/he/neurons.py`.

1. **Features** per nucleus, measured on the raw image: area, mean hematoxylin OD, paleness relative to the image (`h_rel`),
   chromatin texture, nucleolus contrast, shape, and eosin/hematoxylin in a cytoplasmic rim around the nucleus.
2. **Rules** (adjustable thresholds): larger area, paler nucleus, visible nucleolus, stained cytoplasm. Each ticked criterion
   votes (weights 2/2/1/1); a nucleus is a neuron when the share of passed criteria reaches the score threshold. Live for the open image.
3. **Random forest**: click about 50 example neurons and 50 non-neuronal cells, then *Train & evaluate*. The report gives held-out
   accuracy (with 95% CI), balanced accuracy, precision/recall/F1, a confusion matrix and cross-validation. The classifier applied to your
   images is re-trained from all your labels on every request (nothing is stored on the server).
4. **Output**: neuron count, non-neuronal count and **neuronal density (neurons/mm² of tissue)** per image, plus CSV export
   (per image and per nucleus, with the features and the criteria that passed).

API: `POST /he/neuron/features`, `POST /he/neuron/classify`, `POST /he/neuron/evaluate`.
New backend dependency: `scikit-learn` (`pip install -r backend/requirements.txt`).

## Step 7: pyknotic nuclei

Page **8 · Pyknosis** (`frontend/app/pyknosis`), backend `backend/app/modules/he/pyknosis.py`.

- A nucleus is **pyknotic** when it is small (shrunken), hyperchromatic (very dark), and round and dense; optionally also with a
  hypereosinophilic cytoplasmic rim. Every threshold is adjustable (defaults are only a starting point), criteria can be switched
  off, and you choose whether all enabled criteria or at least N must pass. Darkness is judged relative to the image’s median nucleus
  (assumes most nuclei are normal) or as an absolute hematoxylin OD.
- Per nucleus: area, circularity, solidity, eccentricity, mean/min grayscale intensity, texture (SD), hematoxylin OD and the pyknotic flag.
- Per image: pyknotic count, **% pyknotic** (of evaluated nuclei; nuclei cut by the image edge are not judged), pyknotic density
  (per mm² of tissue), and mean size and shape of the pyknotic nuclei.
- Overlay: pyknotic nuclei **red**, normal **green**, not evaluated grey; click to mark a nucleus pyknotic or normal
  (corrections are kept next to the automatic result and exported). A size-vs-darkness plot shows the thresholds while you tune them.

API: `POST /he/pyknosis/classify` (uses the features from `POST /he/neuron/features`, which now also returns peak/SD of hematoxylin OD
and grayscale mean/min/SD). Features measured in Step 6 are refreshed on the Pyknosis page with one click.

## Step 8: morphological changes

Page **9 · Morphology** (`frontend/app/morphology`), backend `backend/app/modules/he/morphology.py`.

- **Nuclear shape** per image: n, mean, median, SD, min, max of area, perimeter, circularity, solidity, aspect ratio (major/minor axis)
  and eccentricity, plus the **nuclear-to-total-area ratio** (all nuclear area / tissue area). Nuclei cut by the image edge can be left out
  of the shape and crowding statistics (they still count as neighbours and in the area ratio).
- **Crowding**: nearest-neighbour distance (mean, median, SD) and the Clark-Evans ratio R (R < 1 clustered, 1 random, > 1 evenly spaced; no edge correction).
- **Cell-free (vacuolated / empty) area %**: pale holes completely enclosed by tissue, with a smallest and largest vacuole size
  (smaller holes are pores, larger ones tears or ventricles). The vacuoles are drawn on the image for checking.
- **Layer thickness**: outline a hippocampal pyramidal (CA1-CA3) or granule (DG) layer by clicking around it; the width along its centre line is
  measured (mean, SD, median, 10-90%, area, length). Several layers per image.
- **Distribution tables** with fixed bins per feature (and a histogram on screen), so images and groups can be pooled for the graphs in Step 12.
- CSV export: summary per image, per nucleus (with nearest-neighbour distance), distribution tables, layer thickness.

API: `POST /he/morphology/summary`, `POST /he/morphology/cell-free`, `POST /he/morphology/layer-thickness`.
`POST /he/neuron/features` now also returns perimeter and aspect ratio (press *Measure nuclear features* once on the Morphology page).

## Step 9: region-specific analysis (ROIs)

Page **4 · Regions** (`frontend/app/regions`), backend `backend/app/modules/he/regions.py`.

- **Draw ROIs** on each image: rectangle (2 corners), polygon, or a **fixed-size rectangle** (width × height in µm, click to place) so the sampled area is the same
  everywhere. Label each ROI Cortex, Hippocampus – CA1 / CA2 / CA3 / DG, PFC or Other. Move, relabel and delete ROIs; they are saved with the project.
- **Copy ROI size** to other images (all, same magnification, same region, same group): the copy has the same physical size and shape in µm using each
  image’s own calibration, centred on the target, ready to be moved into place.
- **Analyse inside each ROI only** (one backend call per image): ROI area in mm² (from the calibration), tissue area in the ROI, stain intensity (hematoxylin / eosin OD,
  integrated OD, grayscale; raw image), cell-free area %, and, for nuclei whose **centroid** lies in the ROI, the count and density, neuron count and
  neuronal density (Step 6), pyknotic count / % / density and size / shape (Step 7), and nuclear shape, nuclear-to-total-area ratio and crowding (Step 8).
  Densities are per mm² of ROI and per mm² of tissue in it. A parameter whose step has not been run is left empty, not zero.
- **Output**: a tidy table with one row per image and region (image, animal, group, region, then every parameter as a column), a nuclei-level table with the region of each nucleus,
  and flags when ROIs, calibration, nuclei/classification or settings changed after a result was computed.
- Images without ROIs can be analysed as one whole-image region.

API: `POST /he/roi/analyze`.

## Step 10: batch pipeline

Page **10 · Batch Pipeline** (`frontend/app/pipeline`), backend `backend/app/modules/he/pipeline.py`.

- `run_pipeline(image, metadata, calibration, rois, params)` runs the whole H&E analysis on one image with one parameter set and returns
  **(a) a per-nucleus table and (b) a per-ROI summary table**: segmentation, nuclear features, neuron classification, pyknosis, ROI measurements
  (area, stain, cell-free area, counts, neurons, pyknosis, morphology, crowding), whole-image morphology and a **QC overlay image**.
  `run_pipeline_full` returns everything (outlines, QC PNG, timings, warnings). Identical parameters give identical results.
- **Parameter sets**: freeze all settings of Steps 5-9 under a name and a fingerprint (SHA-256), download / import them as JSON
  (the file also records the pipeline version and a hash of the analysis code), and load a set back into the step pages.
- **Batch run** over all images with a progress bar, elapsed / remaining time and Cancel. Images that already have a result for the same image, calibration,
  ROIs and parameter set are **not re-run (cached)**; the server also caches results on disk, keyed by the image, calibration, ROIs, every parameter and a hash of the
  code, so a changed setting or a code update never returns a stale result. Images with manual work (deleted/added nuclei, neuron labels, pyknosis corrections,
  drawn layers) are kept unless you choose to overwrite them.
- The results are stored exactly like the step-by-step pages store theirs, so Steps 5-9 show them and you can check and correct any image there.
- **QC overlays** (nuclei coloured by class, pyknotic nuclei in red, ROI outlines with their area, counts): viewed in the page, downloaded one by one or as a ZIP,
  and written by the server to `outputs/qc/`.
- Output: ROI summary (CSV), nuclei table with each nucleus's regions (CSV), QC images (ZIP), parameter set (JSON).

API: `POST /he/pipeline/run`, `GET /he/pipeline/info`. Environment variables `NEUROEYE_OUTPUT_DIR` (default `outputs`) and `NEUROEYE_SAVE_FILES=0`
(write no files) are described in `backend/.env.example`.

## Step 11: statistics

Page **11 · Statistics** (`frontend/app/statistics`), backend `backend/app/modules/stats/tests.py`, API `backend/app/routers/stats.py`.

- Input is the tidy ROI table of Steps 9-10 (one row per image and region). **The animal is the unit of replication**: all ROIs/images of one
  animal in one region are averaged first, then groups are compared. Group names follow renames; rows without an animal ID are left out.
- Run **for every parameter and separately for every region** (each ROI label, or pooled as Hippocampus). Pick the groups and parameters to include.
- Per group: n, mean, SD, SEM, median, IQR. Assumptions: Shapiro-Wilk per group and Levene (Brown-Forsythe, median-centred) across groups.
- **Test choice** (stated on screen with the reason, and overridable per comparison):

  | groups | assumptions hold | normal, unequal variance | not normal |
  |---|---|---|---|
  | 2 | unpaired t-test | Welch t-test | Mann-Whitney U |
  | 3+ | one-way ANOVA + Tukey HSD | Welch ANOVA + Games-Howell | Kruskal-Wallis + Dunn (Holm or Bonferroni) |

- **Effect sizes and CIs**: Cohen's d with the 95% CI of the mean difference (t-tests); rank-biserial r with a descriptive 2.5-97.5% range of pairwise
  differences (Mann-Whitney); eta squared (ANOVA / Welch ANOVA / Kruskal-Wallis H); 95% CIs of each pairwise difference for Tukey and Games-Howell.
- Significance coding: ns p>0.05, * <0.05, ** <0.01, *** <0.001, **** <0.0001.
- Groups with fewer than 3 animals are flagged (normality cannot be checked, power is low). p values are **not** adjusted across the many parameters
  and regions; treat them as exploratory unless the comparisons were pre-specified.
- Output: `stats_results.csv` (region, parameter, comparison, test, statistic, p, adjusted p, stars, effect size, CI, n) and `animal_level.csv`
  (the averaged data the tests used).

Only numpy, pandas and scipy are used (no new dependency). API: `POST /stats/analyze`, `GET /stats/info`.

## Step 12: graphs with significance

Page **12 · Graphs** (`frontend/app/graphs`), backend `backend/app/modules/plots/figures.py`, API `backend/app/routers/plots.py`.

- **Box-and-whisker** (main plot) with every animal as a dot and **significance brackets** (stars between compared groups), **bar chart** (mean ± SEM) with dots,
  **violin**, **histogram + KDE** of a nuclear feature (area, intensity, shape ...) per group, **pie** of normal vs pyknotic nuclei per group, and a
  **region × group heatmap** (e.g. % pyknotic).
- The group plots use the same rule as Step 11: **one value per animal** (ROIs averaged), and the brackets come from the same test selection (automatic or your override;
  Tukey / Games-Howell / Dunn adjusted p for 3+ groups). The test used and the reason are shown under the figure. Histogram and pie pool nuclei across animals, so they
  describe distributions and are not meant for tests (a note says so).
- Controls: parameter (or nuclear feature), region (one region or all), region level (each ROI label or pooled Hippocampus), groups to show, **group colours**, font size,
  figure size, title, axis labels (units are suggested from the parameter name, e.g. `_percent` -> (%), `_um2` -> (µm²)), bins, "ns" brackets, test, correction.
  Group names follow the names in Project Setup, so renamed groups appear renamed.
- **Download** each figure as PNG (300 dpi), SVG or PDF. Figures are drawn on the server with matplotlib, so the preview and the downloads are identical.
- Histogram and pie need the nuclei stored in the browser: press *Load nuclei data* on those tabs (images need an animal ID and Step 5 / Step 7 results).

New backend dependency: `matplotlib` (`pip install -r backend/requirements.txt`). API: `POST /plots/render`, `GET /plots/info`.

## Roadmap
Step 1 scaffold -> 2 groups & upload -> 3 calibration -> 4 stain -> 5 segmentation -> 6 neurons -> 7 pyknosis -> 8 morphology -> 9 regions ->
10 pipeline -> 11 stats -> **12 graphs (done)** -> 13 export -> 14 validation.
