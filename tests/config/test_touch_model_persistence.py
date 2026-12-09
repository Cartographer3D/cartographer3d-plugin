from __future__ import annotations

from typing import TYPE_CHECKING

from cartographer.adapters.klipper.configuration import KlipperConfiguration
from cartographer.interfaces.configuration import TouchConfig, TouchModelConfiguration

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


class TestTouchModelFields:
    def test_model_has_concrete_types(self) -> None:
        """TouchModelConfiguration fields are concrete (not Optional) int/float."""
        cfg = TouchModelConfiguration(name="model", speed=3.0, z_offset=0.0, samples=3, sample_range=0.010)
        assert isinstance(cfg.samples, int)
        assert isinstance(cfg.sample_range, float)

    def test_non_default_values_stored(self) -> None:
        """Non-default samples/sample_range values are preserved as-is."""
        cfg = TouchModelConfiguration(name="custom", speed=3.0, z_offset=0.0, samples=7, sample_range=0.008)
        assert cfg.samples == 7
        assert abs(cfg.sample_range - 0.008) < 1e-9


def test_save_touch_model_persists_hold_distance(mocker: MockerFixture) -> None:
    configfile = mocker.Mock()
    mcu = mocker.Mock()
    mcu.get_mcu_version.return_value = "v6.4.0"
    config = mocker.Mock(spec=KlipperConfiguration, _config=configfile, _mcu=mcu)
    config.touch_model_prefix = "cartographer touch_model"
    config.touch = TouchConfig()
    model = TouchModelConfiguration(name="held", speed=2.0, z_offset=0.0, hold_distance=0.05)

    KlipperConfiguration.save_touch_model(config, model)

    configfile.set.assert_any_call("cartographer touch_model held", "hold_distance", 0.05)
    assert config.touch.models["held"].hold_distance == 0.05
