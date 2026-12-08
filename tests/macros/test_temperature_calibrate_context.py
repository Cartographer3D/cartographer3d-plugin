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


@pytest.mark.parametrize("interleave", [False, True])
def test_all_calibration_scripts_receive_original_command(
    mocker: MockerFixture,
    calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock],
    interleave: bool,
) -> None:
    macro, params, mcu, gcode, executor, config = calibration
    if not interleave:
        params.params = {"INTERLEAVE": "0"}
    mcu.get_last_sample.return_value = Sample(time=1.0, temperature=60.0, frequency=3e6, raw_count=0, position=None)
    wait = mocker.patch.object(macro, "_wait_for_temperature")

    macro.run(params)

    ramps = 1 if interleave else 3
    assert gcode.run_gcode.call_args_list == [
        call("M140 S0\nM106 S255", gcmd=params),
        call("M140 S90\nM106 S0", gcmd=params),
    ] * ramps + [call("M140 S0", gcmd=params)]
    assert all(script_call.kwargs["gcmd"] is params for script_call in gcode.run_gcode.call_args_list)
    ramp_waits = [call(target_temp=40, cooling=True, phase_start_time=None), call(target_temp=39, cooling=False)]
    if not interleave:
        ramp_waits.append(call(target_temp=60, cooling=False, phase_start_time=mocker.ANY))
    assert wait.call_args_list == ramp_waits * ramps
    assert mcu.register_callback.call_count == mcu.unregister_callback.call_count == 2 * ramps
    executor.run.assert_called_once_with(mocker.ANY, {1: [], 2: [], 3: []}, mcu.get_coil_reference.return_value)
    config.save_coil_model.assert_called_once_with(executor.run.return_value)


def test_bed_off_failure_does_not_hide_the_heating_stall(
    mocker: MockerFixture, calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock]
) -> None:
    # Arrange
    macro, params, mcu, gcode, executor, _ = calibration
    params.params["INTERLEAVE"] = "0"
    stall = TemperatureStallError("heating stalled")
    # Cooldown and warmup finish; the wait during sample collection stalls.
    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=[None, None, stall])
    # The initial cooldown and heat commands succeed; the final bed-off fails.
    gcode.run_gcode.side_effect = [None, None, RuntimeError("heater command failed")]

    # Act
    with pytest.raises(TemperatureStallError) as error:
        macro.run(params)

    # Assert
    assert error.value is stall
    assert gcode.run_gcode.call_args == call("M140 S0", gcmd=params)
    mcu.start_session.return_value.__exit__.assert_called_once()
    executor.run.assert_not_called()


def test_heating_stall_attempts_bed_off_before_saving_samples_and_closing_stream(
    mocker: MockerFixture, calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock]
) -> None:
    # Arrange
    macro, params, mcu, gcode, executor, _ = calibration
    params.params["INTERLEAVE"] = "0"
    stall = TemperatureStallError("heating stalled")
    sample = Sample(time=1.0, temperature=55.0, frequency=3e6, raw_count=0, position=None)

    def stall_during_heating(*, target_temp: int, **_: object) -> None:
        if target_temp == 60:
            record_sample = mcu.register_callback.call_args.args[0]
            record_sample(sample)
            raise stall

    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=stall_during_heating)
    write_samples = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    close_stream = mcu.start_session.return_value.__exit__
    close_stream.side_effect = RuntimeError("stream teardown failed")
    cleanup = Mock()
    cleanup.attach_mock(gcode.run_gcode, "gcode")
    cleanup.attach_mock(write_samples, "write_samples")
    cleanup.attach_mock(close_stream, "close_stream")

    # Act
    with pytest.raises(TemperatureStallError) as error:
        macro.run(params)

    # Assert
    assert error.value is stall
    assert cleanup.mock_calls[-3:] == [
        call.gcode("M140 S0", gcmd=params),
        call.write_samples([sample], "samples.csv"),
        call.close_stream(TemperatureStallError, stall, mocker.ANY),
    ]
    executor.run.assert_not_called()


def test_csv_path_failure_does_not_hide_printer_shutdown(
    mocker: MockerFixture, calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock]
) -> None:
    macro, params, mcu, gcode, _, _ = calibration
    params.params = {"INTERLEAVE": "0"}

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


@pytest.mark.parametrize("stall_time, phase_time", [(4.0, 10.0), (10.0, 4.0)], ids=["stall", "phase-timeout"])
def test_interleaved_dwell_aborts_and_turns_off_bed_when_no_samples_arrive(
    mocker: MockerFixture,
    calibration: tuple[TemperatureCalibrateMacro, MockParams, Mock, Mock, Mock, Mock],
    stall_time: float,
    phase_time: float,
) -> None:
    macro, params, mcu, gcode, executor, _ = calibration
    deadline = min(stall_time, phase_time)
    now = 0.0

    def sleep(seconds: float) -> None:
        nonlocal now
        now += seconds
        assert now <= deadline + 0.1

    clock = mocker.patch("cartographer.macros.temperature_calibrate.time")
    clock.monotonic.side_effect = lambda: now
    _ = mocker.patch.object(macro.scheduler, "sleep", side_effect=sleep)
    _ = mocker.patch.object(macro, "_wait_for_temperature")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.STALL_ABORT_TIME", stall_time)
    _ = mocker.patch("cartographer.macros.temperature_calibrate.MAX_PHASE_TIME", phase_time)
    mcu.get_last_sample.return_value = None

    with pytest.raises(TemperatureStallError, match="No coil temperature readings during interleaved heating"):
        macro.run(params)

    assert now >= deadline
    assert gcode.run_gcode.call_args_list == [
        call("M140 S0\nM106 S255", gcmd=params),
        call("M140 S90\nM106 S0", gcmd=params),
        call("M140 S0", gcmd=params),
    ]
    assert mcu.register_callback.call_count == 3  # cooldown and two dwells
    assert mcu.register_callback.call_args_list == mcu.unregister_callback.call_args_list
    mcu.start_session.return_value.__exit__.assert_called_once()
    executor.run.assert_not_called()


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
