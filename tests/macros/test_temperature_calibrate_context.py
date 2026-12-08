from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, Mock, call

import pytest

from cartographer.interfaces.errors import PrinterShutdownError
from cartographer.interfaces.printer import GCodeDispatch, Mcu, Sample, Toolhead
from cartographer.macros.temperature_calibrate import TemperatureCalibrateMacro, TemperatureStallError
from tests.mocks.params import MockParams

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


@pytest.fixture
def calibration(mocker: MockerFixture) -> tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock]:
    params = MockParams()
    mcu, toolhead, gcode = MagicMock(spec=Mcu), Mock(spec=Toolhead), Mock(spec=GCodeDispatch)
    toolhead.get_axis_limits.return_value = (0, 100)
    toolhead.get_last_move_time.return_value = 0.0
    config, executor = Mock(), Mock()
    config.bed_mesh.zero_reference_position = (50, 50)
    config.general.travel_speed = 100
    macro = TemperatureCalibrateMacro(mcu, toolhead, config, gcode, executor, Mock())
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.generate_filepath", return_value="samples.csv")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    return macro, params, mcu, gcode, executor, config


def test_all_calibration_scripts_receive_original_command(
    mocker: MockerFixture, calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock]
) -> None:
    macro, params, mcu, gcode, executor, config = calibration
    wait = mocker.patch.object(macro, "_wait_for_temperature")

    macro.run(params)

    assert gcode.run_gcode.call_args_list == [
        script_call
        for _ in range(3)
        for script_call in (
            call("M140 S0\nM106 S255", gcmd=params),
            call("M140 S90\nM106 S0", gcmd=params),
        )
    ] + [call("M140 S0", gcmd=params)]
    assert all(script_call.kwargs["gcmd"] is params for script_call in gcode.run_gcode.call_args_list)
    assert wait.call_args_list == [
        wait_call
        for _ in range(3)
        for wait_call in (
            call(target_temp=40, cooling=True),
            call(target_temp=39, cooling=False),
            call(target_temp=60, cooling=False),
        )
    ]
    assert mcu.register_callback.call_count == mcu.unregister_callback.call_count == 6
    executor.run.assert_called_once_with(mocker.ANY, {1: [], 2: [], 3: []}, mcu.get_coil_reference.return_value)
    config.save_coil_model.assert_called_once_with(executor.run.return_value)


def test_calibration_attempts_heater_off_on_stall_without_masking_the_stall(
    mocker: MockerFixture, calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock]
) -> None:
    macro, params, mcu, gcode, executor, _ = calibration
    stall = TemperatureStallError("heating stalled")
    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=[None, None, stall])
    gcode.run_gcode.side_effect = [None, None, RuntimeError("heater command failed")]

    with pytest.raises(TemperatureStallError) as error:
        macro.run(params)

    assert error.value is stall
    assert gcode.run_gcode.call_args == call("M140 S0", gcmd=params)
    mcu.start_session.return_value.__exit__.assert_called_once()
    executor.run.assert_not_called()


def test_heater_off_precedes_abort_cleanup_and_stream_failure_preserves_stall(
    mocker: MockerFixture, calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock]
) -> None:
    macro, params, mcu, gcode, executor, _ = calibration
    params.params["INTERLEAVE"] = "0"
    stall = TemperatureStallError("heating stalled")
    sample = Sample(time=1.0, temperature=55.0, frequency=3e6, raw_count=0, position=None)

    def wait(*, target_temp: int, **_: object) -> None:
        if target_temp == 60:
            callback = mcu.register_callback.call_args.args[0]
            callback(sample)
            raise stall

    def close_stream(*_: object) -> None:
        msg = "stream teardown failed"
        raise RuntimeError(msg)

    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait)
    write = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    session = mcu.start_session.return_value
    session.__exit__.side_effect = close_stream
    cleanup = Mock()
    cleanup.attach_mock(gcode.run_gcode, "gcode")
    cleanup.attach_mock(write, "write")
    cleanup.attach_mock(session.__exit__, "close_stream")

    with pytest.raises(TemperatureStallError) as error:
        macro.run(params)

    assert error.value is stall
    assert cleanup.mock_calls[-3:] == [
        call.gcode("M140 S0", gcmd=params),
        call.write([sample], "samples.csv"),
        call.close_stream(mocker.ANY, mocker.ANY, mocker.ANY),
    ]
    executor.run.assert_not_called()


def test_csv_path_failure_does_not_hide_printer_shutdown(
    mocker: MockerFixture, calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock]
) -> None:
    macro, params, mcu, gcode, _, _ = calibration

    def wait(*, target_temp: int, **_: object) -> None:
        if target_temp == 60:
            callback = mcu.register_callback.call_args.args[0]
            callback(Sample(time=1.0, temperature=55.0, frequency=3e6, raw_count=0, position=None))
            raise PrinterShutdownError()

    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait)
    generate_filepath = mocker.patch(
        "cartographer.macros.temperature_calibrate.generate_filepath", side_effect=FileNotFoundError("no tmp")
    )

    with pytest.raises(PrinterShutdownError):
        macro.run(params)

    generate_filepath.assert_called_once_with("temp_calib_h1mm")
    assert gcode.run_gcode.call_args == call("M140 S0", gcmd=params)
    assert mcu.register_callback.call_count == mcu.unregister_callback.call_count == 2


def test_wait_for_temperature_aborts_when_no_samples_arrive(
    mocker: MockerFixture, calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock]
) -> None:
    macro, params, mcu, gcode, executor, _ = calibration
    mcu.get_last_sample.return_value = None
    _ = mocker.patch("cartographer.macros.temperature_calibrate.time.monotonic", side_effect=[0.0, 0.0, 301.0])

    with pytest.raises(TemperatureStallError, match="No coil temperature readings"):
        macro.run(params)

    assert gcode.run_gcode.call_args == call("M140 S0", gcmd=params)
    executor.run.assert_not_called()
