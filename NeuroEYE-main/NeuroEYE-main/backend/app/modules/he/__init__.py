from app.modules.base import AnalysisModule


class HEModule(AnalysisModule):
    name = "he"
    parameters = [   # per-ROI columns (see regions.analyze_rois); a few of the main ones
        "roi_area_mm2", "tissue_in_roi_mm2", "h_mean_od", "e_mean_od", "h_iod_um2", "cell_free_pct",
        "nuclei_count", "nuclei_per_mm2_roi", "neuron_count", "neurons_per_mm2_roi", "percent_neurons",
        "pyknotic_count", "pyknotic_percent", "pyknotic_per_mm2_roi",
        "area_um2_mean", "circularity_mean", "solidity_mean", "nuclear_area_ratio_pct", "nn_distance_mean_um",
    ]

    def analyze(self, image, calibration, roi, params):
        """Shared module interface: returns {'nuclei': per-nucleus table, 'summary': per-ROI table}.
        `params` is the pipeline parameter set; optional keys 'metadata' (dict) and 'out_dir' (QC / cache folder)."""
        from app.modules.he.pipeline import nuclei_table, roi_table, run_pipeline_full
        p = dict(params or {})
        res = run_pipeline_full(image, p.pop("metadata", None), calibration, [roi] if roi else None, p,
                                out_dir=p.pop("out_dir", None), include_qc=bool(p.get("include_qc", False)))
        return {"nuclei": nuclei_table(res), "summary": roi_table(res)}
