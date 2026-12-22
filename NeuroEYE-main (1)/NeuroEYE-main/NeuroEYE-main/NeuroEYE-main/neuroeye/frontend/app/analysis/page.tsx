"use client";
import Link from "next/link";
import { useState } from "react";
import { effectiveCalibration, fmtUm } from "@/lib/calibration";
import { downloadCsv } from "@/lib/csv";
import { idbGet } from "@/lib/imageDb";
import { runStain, StainPreviews } from "@/lib/stain";
import { useProject } from "@/lib/store";

const f3 = (v: number | null | undefined) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(3));

export default function AnalysisPage() {
  const { ready, groups, images, profiles, stainResults, setStainResult, clearStainResults } = useProject();
  const [selId, setSelId] = useState("");
  const [bg, setBg] = useState(0.15);
  const [norm, setNorm] = useState<"none" | "macenko">("none");
  const [previews, setPreviews] = useState<StainPreviews | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [errors, setErrors] = useState<string[]>([]);

  if (!ready) return null;

  const calOf = (id: string) => effectiveCalibration(images.find((i) => i.id === id)!, profiles);
  const groupName = (id: string) => groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const calibrated = images.filter((i) => effectiveCalibration(i, profiles).umPerPx);

  async function analyze(id: string, withPreviews: boolean) {
    const img = images.find((i) => i.id === id)!;
    const cal = calOf(id);
    if (!cal.umPerPx) throw new Error("not calibrated");
    const blob = await idbGet<Blob>("images", id);
    if (!blob) throw new Error("image file missing from browser storage");
    const res = await runStain(blob, img.fileName, { umPerPx: cal.umPerPx, bgOdThreshold: bg, previews: withPreviews, normalize: norm });
    setStainResult(id, { metrics: res.metrics, ranAt: new Date().toISOString() });
    return res;
  }

  async function runOne() {
    if (!selId) return;
    setErrors([]); setPreviews(null); setBusy("Analysing…");
    try {
      const res = await analyze(selId, true);
      setPreviews(res.previews ?? null);
    } catch (e) {
      setErrors([`${images.find((i) => i.id === selId)?.fileName}: ${e instanceof Error ? e.message : "failed"}`]);
    }
    setBusy(null);
  }

  async function runAll() {
    setErrors([]); setPreviews(null);
    const errs: string[] = [];
    images.filter((i) => !effectiveCalibration(i, profiles).umPerPx)
      .forEach((i) => errs.push(`${i.fileName}: skipped, not calibrated.`));
    for (let k = 0; k < calibrated.length; k++) {
      setBusy(`Analysing ${k + 1} / ${calibrated.length}…`);
      try { await analyze(calibrated[k].id, false); }
      catch (e) { errs.push(`${calibrated[k].fileName}: ${e instanceof Error ? e.message : "failed"}`); }
    }
    setErrors(errs); setBusy(null);
  }

  const rows = images.filter((i) => stainResults[i.id]).map((i) => ({ img: i, r: stainResults[i.id].metrics }));

  function exportCsv() {
    downloadCsv("neuroeye_stain_intensity.csv", rows.map(({ img, r }) => ({
      file_name: img.fileName, group: groupName(img.groupId), animal_id: img.animalId, region: img.region,
      magnification: img.magnification, um_per_px: r.um_per_px, bg_od_threshold: r.bg_od_threshold,
      tissue_area_mm2: r.tissue_area_mm2, tissue_fraction: r.tissue_fraction,
      h_mean_od: r.h_mean_od, h_median_od: r.h_median_od, h_sd_od: r.h_sd_od, h_iod_um2: r.h_iod_um2,
      e_mean_od: r.e_mean_od, e_median_od: r.e_median_od, e_sd_od: r.e_sd_od, e_iod_um2: r.e_iod_um2,
      gray_mean: r.gray_mean, gray_sd: r.gray_sd, analysis_scale: r.analysis_scale, measured_on: r.measured_on,
    })));
  }

  const tiles: [keyof StainPreviews, string][] = [
    ["original", "Original"], ["hematoxylin", "Hematoxylin only"], ["eosin", "Eosin only"],
    ["tissue_mask", "Tissue mask (red = excluded)"], ["normalized", "Macenko-normalised (preview only)"],
  ];
  const selMetrics = selId ? stainResults[selId]?.metrics : undefined;

  return (
    <>
      <h1>Analysis</h1>
      <p className="sub">
        H&amp;E module. Step 4 measures <b>stain intensity</b>. Cell counts, pyknosis, morphology and neuronal density are added in
        later steps and will run together in the full pipeline.
      </p>

      {images.length === 0 && <div className="card pending">Upload images first (Step 2) and calibrate them (Step 3).</div>}

      {images.length > 0 && (
        <>
          <div className="card">
            <strong>Stain intensity settings</strong>
            <div className="row" style={{ marginTop: 10, flexWrap: "wrap" }}>
              <span className="sub" style={{ margin: 0 }}>Background sensitivity (OD sum)</span>
              <input type="range" min={0.05} max={0.4} step={0.01} value={bg} onChange={(e) => setBg(Number(e.target.value))} />
              <span className="badge">{bg.toFixed(2)}</span>
              <span className="sub" style={{ margin: 0, fontSize: 12 }}>higher = stricter (excludes more pale areas)</span>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <span className="sub" style={{ margin: 0 }}>Normalisation preview</span>
              <select value={norm} onChange={(e) => setNorm(e.target.value as "none" | "macenko")}>
                <option value="none">None</option>
                <option value="macenko">Macenko</option>
              </select>
            </div>
            <p className="sub" style={{ fontSize: 12, margin: "6px 0 0" }}>
              Intensity values are always measured on the <b>raw</b> image. Normalisation would remove real group differences in
              staining, so it is shown as a preview only and will be used for segmentation later.
            </p>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <strong>Single image: preview and check</strong>
            <div className="row" style={{ marginTop: 10, flexWrap: "wrap" }}>
              <select value={selId} onChange={(e) => { setSelId(e.target.value); setPreviews(null); }} style={{ maxWidth: 360 }}>
                <option value="">Select an image…</option>
                {images.map((i) => <option key={i.id} value={i.id}>{i.fileName}</option>)}
              </select>
              <button disabled={!selId || !!busy} onClick={runOne}>Analyse &amp; preview</button>
              {selId && !calOf(selId).umPerPx && (
                <span className="badge bad">not calibrated: <Link href="/calibration" style={{ color: "inherit" }}>calibrate first</Link></span>
              )}
            </div>
            {previews && (
              <div className="tiles">
                {tiles.filter(([k]) => previews[k]).map(([k, label]) => (
                  <figure key={k}>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={previews[k]} alt={label} />
                    <figcaption>{label}</figcaption>
                  </figure>
                ))}
              </div>
            )}
            {selMetrics && (
              <table className="tbl small" style={{ marginTop: 12 }}>
                <tbody>
                  <tr><td>Tissue area</td><td>{f3(selMetrics.tissue_area_mm2)} mm² ({(selMetrics.tissue_fraction * 100).toFixed(1)}% of image)</td></tr>
                  <tr><td>Hematoxylin OD (mean / median)</td><td>{f3(selMetrics.h_mean_od)} / {f3(selMetrics.h_median_od)}</td></tr>
                  <tr><td>Eosin OD (mean / median)</td><td>{f3(selMetrics.e_mean_od)} / {f3(selMetrics.e_median_od)}</td></tr>
                  <tr><td>Integrated OD (H / E)</td><td>{f3(selMetrics.h_iod_um2)} / {f3(selMetrics.e_iod_um2)} OD·µm²</td></tr>
                  <tr><td>Mean gray level</td><td>{f3(selMetrics.gray_mean)} (0–255)</td></tr>
                </tbody>
              </table>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <strong>All images</strong>
              <span className="badge">{calibrated.length} / {images.length} calibrated</span>
            </div>
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button disabled={!!busy || !calibrated.length} onClick={runAll}>Run stain analysis on all calibrated images</button>
              <button className="ghost" style={{ color: "var(--text)" }} disabled={!rows.length} onClick={exportCsv}>Download CSV</button>
              <button className="ghost" disabled={!rows.length} onClick={clearStainResults}>Clear results</button>
              {busy && <span className="badge">{busy}</span>}
            </div>
            {errors.length > 0 && <div className="card warn" style={{ marginTop: 8 }}>{errors.map((e, i) => <div key={i}>{e}</div>)}</div>}

            {rows.length > 0 && (
              <div style={{ overflowX: "auto", marginTop: 10 }}>
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>File</th><th>Group</th><th>Animal</th><th>Region</th><th>Tissue mm²</th>
                      <th>H mean OD</th><th>E mean OD</th><th>H IOD</th><th>Gray</th><th></th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map(({ img, r }) => {
                      const cur = effectiveCalibration(img, profiles).umPerPx;
                      const stale = !cur || !r.um_per_px || Math.abs(cur - r.um_per_px) / r.um_per_px > 1e-9;
                      return (
                        <tr key={img.id}>
                          <td><div className="fname" title={img.fileName}>{img.fileName}</div></td>
                          <td>{groupName(img.groupId)}</td><td>{img.animalId || "–"}</td><td>{img.region || "–"}</td>
                          <td>{f3(r.tissue_area_mm2)}</td><td>{f3(r.h_mean_od)}</td><td>{f3(r.e_mean_od)}</td>
                          <td>{f3(r.h_iod_um2)}</td><td>{f3(r.gray_mean)}</td>
                          <td>{stale && <span className="badge bad">recalibrated: re-run</span>}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            <p className="sub" style={{ fontSize: 12, margin: "10px 0 0" }}>
              OD = optical density (0 = no stain). IOD = sum of OD over tissue × pixel area (OD·µm²), comparable across images of
              different resolution. Pixel size used: {calibrated.length ? `e.g. ${fmtUm(effectiveCalibration(calibrated[0], profiles).umPerPx!)} µm/px` : "–"}.
            </p>
          </div>
        </>
      )}
    </>
  );
}
