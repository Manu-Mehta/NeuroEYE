from app.modules.base import AnalysisModule


class HEModule(AnalysisModule):
    name = "he"
    parameters = [
        "stain_intensity_h", "stain_intensity_e", "total_cell_count",
        "neuron_count", "neuronal_density_per_mm2",
        "pyknotic_count", "pyknotic_percent", "pyknotic_density_per_mm2",
        "mean_nuclear_area_um2", "mean_circularity", "mean_solidity",
    ]

    def analyze(self, image, calibration, roi, params):
        from app.modules.he.pipeline import run_pipeline
        return run_pipeline(image, calibration, roi, params)
