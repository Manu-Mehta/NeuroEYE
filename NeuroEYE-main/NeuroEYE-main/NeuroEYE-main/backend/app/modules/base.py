"""Common interface so IHC and fluorescence modules can be added later without
changing groups, calibration, ROIs, statistics, graphs or export."""
from abc import ABC, abstractmethod
from typing import Any


class AnalysisModule(ABC):
    name: str = ""
    parameters: list[str] = []   # column names this module produces per ROI

    @abstractmethod
    def analyze(self, image: Any, calibration: dict, roi: dict | None, params: dict) -> dict:
        """Return {'nuclei': [...], 'summary': {...}} for one image/ROI."""
