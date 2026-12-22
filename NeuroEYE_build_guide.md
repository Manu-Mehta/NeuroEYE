# NeuroEYE – Step-by-Step Build Guide (H&E Module)

Paste each **Prompt** into an AI coding assistant (Claude Code recommended) one at a time, and run the **Commands** in your terminal. Test after every step before moving on.

**Stack:** Python 3.10+, Streamlit (UI), scikit-image / OpenCV (image analysis), Cellpose or StarDist (nuclei segmentation), SciPy / statsmodels / scikit-posthocs (statistics), Plotly / Matplotlib / Seaborn (graphs), pandas (CSV).

---

## Step 0 – Environment

```bash
mkdir NeuroEYE && cd NeuroEYE
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install streamlit numpy pandas scipy scikit-image opencv-python-headless \
  pillow tifffile statsmodels scikit-posthocs plotly matplotlib seaborn \
  streamlit-drawable-canvas cellpose pytesseract openpyxl
```

> Optional: install Tesseract OCR on your system if you want scale-bar text (e.g., "100 µm") read automatically.

---

## Step 1 – Project scaffold

**Prompt:**
```
Create a Streamlit app called NeuroEYE with this structure:
neuroeye/
  app.py                (main UI, sidebar navigation)
  modules/
    he/                 (H&E module: calibration.py, stain.py, segmentation.py,
                         pyknosis.py, morphology.py, regions.py, pipeline.py)
    stats/              (tests.py)
    plots/              (figures.py)
    io_utils.py         (image loading, CSV export)
  data/ outputs/ tests/
Sidebar: Project Setup, Image Upload, Calibration, Regions, Analysis,
Statistics, Graphs, Export. Use st.session_state to keep data between pages.
Design the code so IHC and Fluorescence modules can be added later
as sibling folders (modules/ihc, modules/fluo) with the same pipeline interface.
```

---

## Step 2 – Experimental groups and image upload

**Prompt:**
```
Build the "Project Setup" and "Image Upload" pages.
- Default groups: Control, Test 1, Test 2, Test 3. User can add, delete and
  rename groups at any time (renaming must update all stored data).
- Upload multiple images (TIFF, PNG, JPG) and assign each image to:
  group, animal/sample ID, brain region (Cortex, Hippocampus [CA1, CA3, DG],
  PFC, Other), and magnification (e.g., 10x, 20x, 40x).
- Store this in a pandas "metadata" table and show it as an editable table.
```

---

## Step 3 – Scale bar calibration (µm per pixel)

**Prompt:**
```
Write modules/he/calibration.py with three calibration modes:
1. Scale bar in image: let the user draw a line over the scale bar
   (streamlit-drawable-canvas) and type its real length (µm); compute µm/pixel.
   Optionally try auto-detection of the bar (long horizontal high-contrast
   line near image corners) and OCR the label with pytesseract; always ask
   the user to confirm.
2. Reference image: user uploads a reference/stage-micrometer image taken at
   the same magnification, marks a known distance, and the resulting
   µm/pixel is saved as a profile per magnification (e.g., "20x = 0.325 µm/px").
   Apply this profile to every image without a scale bar at the same magnification.
3. Manual entry of µm/pixel.
Save calibration with each image, show it on screen, and block analysis for
images with no calibration. Convert all later measurements to µm, µm², and cells/mm².
```

---

## Step 4 – Stain intensity (H&E color deconvolution)

**Prompt:**
```
Write modules/he/stain.py:
- Optional stain normalization (Macenko or Reinhard) to reduce batch variation.
- Color deconvolution with skimage.color.rgb2hed to separate hematoxylin and eosin channels.
- Per image/ROI output: mean and median hematoxylin OD, mean and median eosin OD,
  integrated optical density, and mean grayscale intensity.
- Tissue mask (exclude white background) so empty glass does not bias the values.
- Show channel previews in the UI.
```

---

## Step 5 – Nuclei segmentation and total cell count

**Prompt:**
```
Write modules/he/segmentation.py:
- Segment nuclei from the hematoxylin channel using Cellpose (model "nuclei")
  or StarDist, with classical fallback (Otsu/adaptive threshold +
  watershed on the distance transform).
- Sliders for diameter, probability threshold and min/max nucleus area (µm²).
- Return a labeled mask, and a table with one row per nucleus: ID, centroid,
  area (µm²), perimeter, equivalent diameter, mean H intensity.
- Total cell count per image/ROI; overlay contours on the image for visual QC;
  allow the user to delete false detections and add missed ones by clicking.
```

---

## Step 6 – Neuron vs. non-neuronal classification (for neuronal density)

**Prompt:**
```
In modules/he/segmentation.py add a neuron classifier:
- Rule-based first pass: neurons = larger, paler (vesicular) nuclei with a visible
  nucleolus and surrounding eosinophilic/basophilic cytoplasm; glia = smaller,
  darker, round nuclei. Use area, mean H intensity and texture features,
  with user-adjustable thresholds.
- Allow the user to label ~50 example cells per class by clicking, then
  train a RandomForest on the extracted features and apply it to all images.
- Output neuron count and neuronal density = neurons / ROI area (neurons/mm²).
- Report classifier accuracy on a held-out set of the user's labeled cells.
```

---

## Step 7 – Pyknotic nuclei detection and architecture

**Prompt:**
```
Write modules/he/pyknosis.py:
- Flag a nucleus as pyknotic if it meets user-adjustable criteria:
  small area, high hematoxylin optical density (hyperchromatic), high
  solidity/circularity (shrunken, round, dense), and optional
  hypereosinophilic cytoplasm. Show defaults and let the user tune them.
- Per nucleus: area, circularity, solidity, eccentricity, mean and min intensity,
  texture (std of intensity) and a pyknotic yes/no flag.
- Per image/ROI: pyknotic count, % pyknotic = pyknotic / total nuclei x 100,
  pyknotic density (per mm²), and mean pyknotic nuclear size and shape.
- Colour pyknotic nuclei red and normal nuclei green in the overlay,
  with manual correction by the user.
```

---

## Step 8 – Morphological changes

**Prompt:**
```
Write modules/he/morphology.py computing per ROI:
- Mean/median nuclear area, perimeter, circularity, solidity, aspect ratio,
  eccentricity, nuclear-to-total-area ratio.
- Cell/tissue measures: nuclear crowding (nearest-neighbour distance),
  cell-free (vacuolated/empty) area %, and layer thickness for hippocampal
  pyramidal/granule layers when the user draws the layer.
- Distribution tables of each feature for histograms.
```

---

## Step 9 – Region-specific analysis (Cortex, Hippocampus, PFC)

**Prompt:**
```
Write modules/he/regions.py and the "Regions" page:
- Let the user draw ROIs (polygon/rectangle) on each image and label them:
  Cortex, Hippocampus (CA1, CA2, CA3, DG), PFC.
- Compute ROI area in mm² from the calibration.
- Run the full pipeline (stain, count, neurons, pyknosis, morphology)
  inside each ROI only.
- Save ROI polygons so analysis can be re-run; support copying ROI size
  to other images to keep sampling area consistent.
- Output a tidy table: image, animal, group, region, parameter values.
```

---

## Step 10 – Batch pipeline

**Prompt:**
```
Write modules/he/pipeline.py: run_pipeline(image, metadata, calibration, rois, params)
that returns (a) per-nucleus table and (b) per-ROI summary table, with a
progress bar for batch runs over all images, cached results, and a saved
parameter set so every image in a comparison is analysed with identical settings.
Save an overlay QC image for each analysed image to outputs/qc/.
```

---

## Step 11 – Statistics

**Prompt:**
```
Write modules/stats/tests.py. Use the ANIMAL (not individual cells or images)
as the unit of replication: average fields per animal first, then compare groups.
For every parameter, and separately for every region:
- Descriptive stats per group (n, mean, SD, SEM, median, IQR).
- Normality (Shapiro-Wilk) and homogeneity of variance (Levene).
- 2 groups: unpaired t-test (or Welch) if assumptions hold, otherwise Mann-Whitney U.
- 3+ groups: one-way ANOVA + Tukey (or Welch ANOVA + Games-Howell) if assumptions hold,
  otherwise Kruskal-Wallis + Dunn with Bonferroni/Holm correction.
- Effect sizes (Cohen's d / eta squared) and 95% CIs.
- Significance coding: ns p>0.05, * <0.05, ** <0.01, *** <0.001, **** <0.0001.
- The UI should state which test was chosen and why; allow the user to override it.
```

---

## Step 12 – Graphs with significance

**Prompt:**
```
Write modules/plots/figures.py with Plotly/Matplotlib functions:
- Box-and-whisker with individual data points and significance brackets
  (stars between compared groups) - main plot for each parameter.
- Bar chart (mean ± SEM) with dots, violin plot, histogram/KDE of nuclear
  area or intensity per group, pie chart of normal vs. pyknotic nuclei per
  group, and a region x group heatmap of % pyknotic.
- User controls: choose parameter, region, groups, colours, font size,
  axis labels (with units), title.
- Group names must follow the renamed groups.
- Download each figure as PNG (300 dpi), SVG and PDF.
```

---

## Step 13 – CSV / report export

**Prompt:**
```
Build the "Export" page with download buttons (st.download_button) for:
1. nuclei_level.csv  (one row per nucleus)
2. roi_summary.csv   (one row per image-region)
3. animal_level.csv  (averaged per animal; the data used for statistics)
4. stats_results.csv (test, statistic, p, adjusted p, effect size, CI, n)
5. calibration_log.csv and analysis_parameters.json (for reproducibility)
6. A ZIP with all CSVs, figures and QC overlays, and an optional PDF/HTML report
   with methods text, software version and parameters.
```

---

## Step 14 – Validation (do not skip)

**Prompt:**
```
Create tests/ and a validation page: compare automated counts, % pyknotic and
neuronal density against manual counts by a blinded expert on at least 10-20
images; report Pearson/Spearman correlation, Bland-Altman plot, precision,
recall and F1 for nuclei detection. Add unit tests (pytest) for calibration
(known scale -> known µm/px), area conversion, and the statistics module with
synthetic data.
```

---

## Step 15 – Run and package

```bash
streamlit run neuroeye/app.py
```

```bash
# Optional: share as a desktop app / container
pip install pyinstaller
pip freeze > requirements.txt
# or: docker build -t neuroeye .
```

---

## Step 16 – Later modules (same interface)

**Prompt:**
```
Add modules/ihc (DAB/colored IHC: color deconvolution, % positive area,
H-score, positive cell count) and modules/fluo (ROS, Janus Green, MitoSOX:
background subtraction, per-channel mean fluorescence intensity, CTCF,
colocalization). Reuse the group, calibration, ROI, statistics, graph
and export modules unchanged.
```

---

### Key scientific cautions

- **Blind** image analysis to group; keep the same settings for all groups.
- Keep **magnification, exposure and staining batch** consistent; use stain normalization.
- Use **animal = n** for statistics, not cells or fields.
- Always validate automatic pyknosis and neuron classification against manual counting.
