"""Histogram snapshot and source shared by calibration and dialog tests."""

from dataclasses import dataclass

import numpy as np

from nlab.analysis.dose_calibration import McaDoseCalibrationSnapshot


@dataclass
class _McaSource:
    snapshot: McaDoseCalibrationSnapshot

    def dose_calibration_snapshot(self) -> McaDoseCalibrationSnapshot:
        return self.snapshot


def _mca_snapshot(counts: list[int]) -> McaDoseCalibrationSnapshot:
    return McaDoseCalibrationSnapshot(
        histogram=np.asarray(counts, dtype=np.uint32),
        count_rate_raw=123,
        pulse_deadtime_ms=0.125,
        acquisition_elapsed_s=12.0,
        roi=(1, 2),
    )
