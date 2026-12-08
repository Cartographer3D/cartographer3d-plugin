from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from cartographer.adapters.klipper.configuration import KlipperConfiguration
from cartographer.config.fields import parse
from cartographer.interfaces.configuration import CoilCalibrationConfiguration, CoilConfiguration

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

COEFFS = (3.0991369076649886e-05, -13.04871896005751, -0.003917096657189427, 1544.3203560140907)


def _parse_calibration(mocker: MockerFixture, values: list[float]) -> CoilCalibrationConfiguration | None:
    config = mocker.Mock()
    config.error = ValueError
    config.getfloatlist = mocker.Mock(return_value=values)
    return parse(CoilConfiguration, config, name="coil", min_temp=0, max_temp=105).calibration


def test_parse_accepts_model_only_and_model_with_range(mocker: MockerFixture) -> None:
    assert _parse_calibration(mocker, list(COEFFS)) == CoilCalibrationConfiguration(*COEFFS)
    parsed = _parse_calibration(mocker, [*COEFFS, 43.6, 70.0])
    assert parsed is not None
    assert parsed.temperature_range == (43.6, 70.0)
    with pytest.raises(ValueError, match="4 or 6 values"):
        _ = _parse_calibration(mocker, [1.0, 2.0, 3.0])


def test_config_values_round_trip() -> None:
    assert CoilCalibrationConfiguration(*COEFFS).as_config_values() == list(COEFFS)
    assert CoilCalibrationConfiguration(*COEFFS, (43.6, 70.0)).as_config_values() == [*COEFFS, 43.6, 70.0]


@pytest.mark.parametrize(
    ("temperature_range", "saved"), [(None, "1.0,2.0,3.0,4.0"), ((43.6, 70.0), "1.0,2.0,3.0,4.0,43.6,70.0")]
)
def test_save_coil_model_writes_flat_calibration(
    mocker: MockerFixture, temperature_range: tuple[float, float] | None, saved: str
) -> None:
    configfile = mocker.Mock()
    config = mocker.Mock(spec=KlipperConfiguration, _config=configfile)
    config.name = "cartographer"
    model = CoilCalibrationConfiguration(1.0, 2.0, 3.0, 4.0, temperature_range)

    KlipperConfiguration.save_coil_model(config, model)

    configfile.set.assert_called_once_with("cartographer coil", "calibration", saved)
