from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from cartographer.coil.calibration import fit_coil_temperature_model
from cartographer.interfaces.printer import CoilCalibrationReference, Sample

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def test_fit_coil_temperature_model_records_sample_temperature_range(mocker: MockerFixture) -> None:
    data_per_height = {
        height: [Sample(frequency=3e6, time=0, position=None, temperature=temp, raw_count=0) for temp in temperatures]
        for height, temperatures in ((1.0, (43.215, 70.126)), (2.0, (42.124, 65.215)))
    }
    _ = mocker.patch("cartographer.coil.calibration._process_samples", side_effect=[(1.0, 2.0, 3e6), (2.0, 4.0, 3.1e6)])
    _ = mocker.patch("cartographer.coil.calibration.curve_fit", return_value=(np.array([1.0, 2.0]), np.eye(2)))

    config = fit_coil_temperature_model(data_per_height, CoilCalibrationReference(2.9e6, 0))

    assert config.temperature_range == (42.12, 70.13)
