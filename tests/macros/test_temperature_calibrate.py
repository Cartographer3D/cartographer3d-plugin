from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from cartographer.interfaces.printer import Position, Sample
from cartographer.macros.fields import get_all_params
from cartographer.macros.temperature_calibrate import (
    TemperatureCalibrateMacro,
    TemperatureCalibrateParams,
    TemperatureStallError,
)
from tests.mocks.params import MockParams

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def test_phase_data_is_written_when_the_phase_aborts(mocker: MockerFixture) -> None:
    toolhead = mocker.Mock()
    toolhead.get_position = mocker.Mock(return_value=Position(175, 175, 1.2))
    toolhead.get_axis_limits = mocker.Mock(return_value=(0, 300))
    toolhead.get_last_move_time = mocker.Mock(return_value=0.0)
    mcu = mocker.MagicMock()
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    macro = TemperatureCalibrateMacro(mcu, toolhead, config, mocker.Mock(), mocker.Mock(), mocker.Mock())
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    write = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")

    def wait(target_temp: int, cooling: bool) -> None:
        _ = target_temp
        if cooling:
            callback = mcu.register_callback.call_args.args[0]
            callback(mocker.Mock(time=-1.0))  # from before the move ended: dropped
            callback(mocker.Mock(time=1.0))
            callback(mocker.Mock(time=1.05))  # within SAMPLE_INTERVAL of the last kept: dropped
            callback(mocker.Mock(time=1.1))
            return
        msg = "stalled"
        raise TemperatureStallError(msg)

    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait)
    macro_params = MockParams()
    macro_params.params = {"MIN_TEMP": "40", "MAX_TEMP": "60", "BED_TEMP": "110"}

    with pytest.raises(TemperatureStallError):
        macro.run(macro_params)

    assert write.call_count == 1  # the cooldown samples of the aborted phase
    assert [sample.time for sample in write.call_args.args[0]] == [1.0, 1.1]


def test_stream_is_kept_open_for_the_whole_run(mocker: MockerFixture) -> None:
    # Callbacks alone do not make the MCU stream; without an open session the coil
    # temperature freezes at the last sample and every wait stalls.
    toolhead = mocker.Mock()
    toolhead.get_position = mocker.Mock(return_value=Position(175, 175, 1.2))
    toolhead.get_axis_limits = mocker.Mock(return_value=(0, 300))
    mcu = mocker.MagicMock()
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    macro = TemperatureCalibrateMacro(mcu, toolhead, config, mocker.Mock(), mocker.Mock(), mocker.Mock())
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    session = mcu.start_session.return_value

    def wait(target_temp: int, cooling: bool) -> None:
        _ = target_temp, cooling
        session.__enter__.assert_called_once()
        session.__exit__.assert_not_called()

    wait_temperature = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait)
    macro_params = MockParams()
    macro_params.params = {"MIN_TEMP": "40", "MAX_TEMP": "60", "BED_TEMP": "110"}
    macro.run(macro_params)

    ramp_waits = [
        mocker.call(target_temp=40, cooling=True),
        mocker.call(target_temp=39, cooling=False),
        mocker.call(target_temp=60, cooling=False),
    ]
    assert wait_temperature.call_args_list == ramp_waits * 3
    mcu.start_session.assert_called_once()
    start_condition = mcu.start_session.call_args.args[0]
    assert start_condition(mocker.Mock()) is False  # streams, but never stores samples
    session.__exit__.assert_called_once()


def test_bed_heats_only_after_reaching_the_first_height(mocker: MockerFixture) -> None:
    events: list[str] = []

    def move(**kwargs: float) -> None:
        events.append(f"move z={kwargs['z']:g}" if "z" in kwargs else "move xy")

    def run_gcode(script: str, **_: object) -> None:
        events.append(" ".join(script.split()[:2]))

    def wait_temperature(**_: object) -> None:
        events.append("wait temp")

    toolhead = mocker.Mock()
    toolhead.get_position = mocker.Mock(return_value=Position(175, 175, 1.0))
    toolhead.get_axis_limits = mocker.Mock(return_value=(0, 300))
    toolhead.get_last_move_time = mocker.Mock(return_value=0.0)
    toolhead.move = mocker.Mock(side_effect=move)
    toolhead.wait_moves = mocker.Mock(side_effect=lambda: events.append("wait"))
    gcode = mocker.Mock()
    gcode.run_gcode = mocker.Mock(side_effect=run_gcode)
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    macro = TemperatureCalibrateMacro(mocker.MagicMock(), toolhead, config, gcode, mocker.Mock(), mocker.Mock())
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait_temperature)
    macro_params = MockParams()
    macro_params.params = {"MIN_TEMP": "30", "MAX_TEMP": "60", "BED_TEMP": "110"}
    macro.run(macro_params)

    first_heat = events.index("M140 S110")
    assert events[first_heat - 2 : first_heat] == ["move z=1", "wait"]


def test_heating_samples_are_written_and_callback_removed_when_heating_stalls(mocker: MockerFixture) -> None:
    toolhead = mocker.Mock()
    toolhead.get_axis_limits = mocker.Mock(return_value=(0, 300))
    toolhead.get_last_move_time = mocker.Mock(return_value=0.0)
    mcu = mocker.MagicMock()
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    macro = TemperatureCalibrateMacro(mcu, toolhead, config, mocker.Mock(), mocker.Mock(), mocker.Mock())
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")

    def filepath(label: str) -> str:
        return label

    _ = mocker.patch("cartographer.macros.temperature_calibrate.generate_filepath", side_effect=filepath)
    write = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    cooldown_sample = Sample(frequency=3e6, time=1.0, position=None, temperature=40.0, raw_count=0)
    heating_sample = Sample(frequency=3e6, time=2.0, position=None, temperature=50.0, raw_count=0)

    def wait(target_temp: int, cooling: bool) -> None:
        if cooling:
            mcu.register_callback.call_args.args[0](cooldown_sample)
        elif target_temp == 60:
            mcu.register_callback.call_args.args[0](heating_sample)
            msg = "stalled"
            raise TemperatureStallError(msg)

    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait)

    with pytest.raises(TemperatureStallError):
        macro.run(MockParams())

    assert write.call_args_list == [
        mocker.call([cooldown_sample], "temp_calib_cool_before_h1mm"),
        mocker.call([heating_sample], "temp_calib_h1mm"),
    ]
    assert mcu.unregister_callback.call_args_list == mcu.register_callback.call_args_list
    mcu.start_session.return_value.__exit__.assert_called_once()


def test_min_temp_parameter_allows_25_c() -> None:
    min_temp = next(param for param in get_all_params(TemperatureCalibrateParams) if param.name == "MIN_TEMP")
    assert min_temp.min == 25
    assert min_temp.default == 40
