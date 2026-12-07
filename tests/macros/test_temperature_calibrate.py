from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from cartographer.interfaces.errors import McuDisconnectedError, PrinterShutdownError
from cartographer.interfaces.printer import Position, Sample
from cartographer.macros.fields import get_all_params
from cartographer.macros.temperature_calibrate import (
    STALL_ABORT_TIME,
    TemperatureCalibrateMacro,
    TemperatureCalibrateParams,
    TemperatureStallError,
    TouchRecord,
    collection_targets,
    correct_for_growth,
)
from tests.mocks.params import MockParams

if TYPE_CHECKING:
    from collections.abc import Callable
    from unittest.mock import Mock

    from pytest_mock import MockerFixture


def test_collection_targets_step_up_to_max() -> None:
    assert collection_targets(40, 70, 0) == [70]
    assert collection_targets(40, 70, 10) == [50, 60, 70]
    assert collection_targets(40, 65, 10) == [50, 60, 65]


def _run(mocker: MockerFixture, touch: Mock | None, **params: str) -> tuple[Mock, Mock, Mock]:
    toolhead = mocker.Mock()
    toolhead.get_position = mocker.Mock(return_value=Position(175, 175, 1.2))
    toolhead.get_axis_limits = mocker.Mock(return_value=(0, 300))
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    mcu = mocker.MagicMock()
    macro = TemperatureCalibrateMacro(mcu, toolhead, config, mocker.Mock(), mocker.Mock(), mocker.Mock(), touch=touch)
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    write = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    _ = mocker.patch("cartographer.macros.temperature_calibrate._write_touches")
    wait = mocker.patch.object(macro, "_wait_for_temperature")
    macro_params = MockParams()
    macro_params.params = {"MIN_TEMP": "40", "MAX_TEMP": "60", "BED_TEMP": "110", "INTERLEAVE": "0", **params}
    macro.run(macro_params)
    return toolhead, wait, write


def test_touch_step_rereferences_z_before_each_step(mocker: MockerFixture) -> None:
    touch = mocker.Mock()
    touch.perform_probe = mocker.Mock(return_value=0.03)

    toolhead, wait, _ = _run(mocker, touch, TOUCH_STEP="10")

    heating = [c.kwargs["target_temp"] for c in wait.call_args_list if c.kwargs["cooling"] is False]
    # per phase: reach 39, then 50 / 60 with a touch before each and one closing touch; 3 phases
    assert heating == [39, 50, 60] * 3
    assert touch.perform_probe.call_count == 9
    assert toolhead.set_z_position.call_args_list == [mocker.call(1.2 - 0.03)] * 9


def test_without_touch_step_never_touches(mocker: MockerFixture) -> None:
    touch = mocker.Mock()

    toolhead, wait, _ = _run(mocker, touch)

    heating = [c.kwargs["target_temp"] for c in wait.call_args_list if c.kwargs["cooling"] is False]
    assert heating == [39, 60] * 3
    touch.perform_probe.assert_not_called()
    toolhead.set_z_position.assert_not_called()


def test_touch_step_without_touch_probe_is_rejected(mocker: MockerFixture) -> None:
    with pytest.raises(RuntimeError, match="TOUCH_STEP"):
        _ = _run(mocker, None, TOUCH_STEP="5")


def test_failed_touch_retries_then_continues_without(mocker: MockerFixture) -> None:
    touch = mocker.Mock()
    touch.perform_probe = mocker.Mock(side_effect=RuntimeError("triggered prior to movement"))

    toolhead, wait, _ = _run(mocker, touch, TOUCH_STEP="10")

    heating = [c.kwargs["target_temp"] for c in wait.call_args_list if c.kwargs["cooling"] is False]
    assert heating == [39, 50, 60] * 3  # every phase still collects
    assert touch.perform_probe.call_count == 2 * 3  # one retry per phase, then it stops touching
    toolhead.set_z_position.assert_not_called()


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

    def wait(target_temp: float, cooling: bool, phase_start_time: float | None = None) -> None:
        _ = target_temp, phase_start_time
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
    macro_params.params = {"MIN_TEMP": "40", "MAX_TEMP": "60", "BED_TEMP": "110", "INTERLEAVE": "0"}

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

    def wait(target_temp: float, cooling: bool, phase_start_time: float | None = None) -> None:
        _ = target_temp, cooling, phase_start_time
        session.__enter__.assert_called_once()
        session.__exit__.assert_not_called()

    wait_temperature = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait)
    macro_params = MockParams()
    macro_params.params = {"MIN_TEMP": "40", "MAX_TEMP": "60", "BED_TEMP": "110", "INTERLEAVE": "0"}
    macro.run(macro_params)

    ramp_waits = [
        mocker.call(target_temp=40, cooling=True, phase_start_time=None),
        mocker.call(target_temp=39, cooling=False),
        mocker.call(target_temp=60, cooling=False, phase_start_time=mocker.ANY),
    ]
    assert wait_temperature.call_args_list == ramp_waits * 3
    mcu.start_session.assert_called_once()
    start_condition = mcu.start_session.call_args.args[0]
    assert start_condition(mocker.Mock()) is False  # streams, but never stores samples
    session.__exit__.assert_called_once()


class _Rig:
    """Fake clock + coil: temperature rises at `rate` C/s; samples are delivered on every sleep."""

    def __init__(self, mocker: MockerFixture, rate: float) -> None:
        self.now: float = 0.0
        self.rate: float = rate
        self.callbacks: list[Callable[[Sample], None]] = []
        self.toolhead: Mock = mocker.Mock()
        self.toolhead.get_position = mocker.Mock(return_value=Position(175, 175, 1.0))
        self.toolhead.get_axis_limits = mocker.Mock(return_value=(0, 300))
        self.toolhead.get_last_move_time = mocker.Mock(side_effect=lambda: self.now)
        self.mcu: Mock = mocker.MagicMock()
        self.mcu.register_callback = mocker.Mock(side_effect=self.callbacks.append)
        self.mcu.unregister_callback = mocker.Mock(side_effect=self.callbacks.remove)
        self.mcu.get_last_sample = mocker.Mock(side_effect=lambda: self._sample())
        self.scheduler: Mock = mocker.Mock()
        self.task_executor: Mock = mocker.Mock()
        self.scheduler.sleep = mocker.Mock(side_effect=self._sleep)
        fake_time = mocker.Mock()
        fake_time.monotonic = mocker.Mock(side_effect=lambda: self.now)
        _ = mocker.patch("cartographer.macros.temperature_calibrate.time", fake_time)

    def _sample(self) -> Sample:
        return Sample(frequency=3e6, time=self.now, position=None, temperature=self.temperature, raw_count=0)

    @property
    def temperature(self) -> float:
        return 39 + self.rate * self.now

    def _sleep(self, seconds: float) -> None:
        self.now += seconds
        for callback in list(self.callbacks):
            callback(self._sample())

    def wait_for_temperature(self, *, cooling: bool, **_: object) -> None:
        if cooling:
            self._sleep(0.0)  # The coil is already below MIN_TEMP; record a cooldown sample.


def _run_interleaved(
    mocker: MockerFixture, rig: _Rig, touch: Mock | None, scan: Mock | None = None, **params: str
) -> tuple[Mock, Mock]:
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    rig.task_executor = mocker.Mock()
    macro = TemperatureCalibrateMacro(
        rig.mcu, rig.toolhead, config, mocker.Mock(), rig.task_executor, rig.scheduler, touch=touch, scan=scan
    )
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    _ = mocker.patch("cartographer.macros.temperature_calibrate._write_touches")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.generate_filepath", side_effect=_filepath_label)
    write = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    wait = mocker.patch.object(macro, "_wait_for_temperature", side_effect=rig.wait_for_temperature)
    macro_params = MockParams()
    macro_params.params = {"MIN_TEMP": "40", "MAX_TEMP": "60", "BED_TEMP": "110", **params}  # interleave is the default
    macro.run(macro_params)
    return wait, write


@pytest.mark.parametrize("touch_step", ["0", "10"])
def test_interleave_cycles_heights_in_one_ramp(mocker: MockerFixture, touch_step: str) -> None:
    rig = _Rig(mocker, rate=0.2)  # 39 -> 60 C in 105 s
    touch = mocker.Mock()
    touch.perform_probe = mocker.Mock(return_value=0.01)

    wait, write = _run_interleaved(mocker, rig, touch, TOUCH_STEP=touch_step)

    assert wait.call_args_list == [  # ONE cooldown
        mocker.call(target_temp=40, cooling=True, phase_start_time=None),
        mocker.call(target_temp=39, cooling=False),
    ]
    heights = [c.kwargs["z"] for c in rig.toolhead.move.call_args_list if set(c.kwargs) == {"z", "speed"}]
    # Cooling height twice (start + cooldown), ramp start at 1, optional touch return to 1, then 1/2/3 cycles.
    first_cycle = [200, 200, 1] if touch_step == "0" else [200, 200, 1, 1]
    assert heights[: len(first_cycle)] == first_cycle
    assert heights[len(first_cycle) : len(first_cycle) + 6] == [1, 2, 3, 1, 2, 3]
    assert touch.perform_probe.call_count == (0 if touch_step == "0" else 3)  # before 50 and 60, plus closing
    written = {c.args[1]: c.args[0] for c in write.call_args_list}
    assert set(written) == {"temp_calib_cool_before", "temp_calib_h1mm", "temp_calib_h2mm", "temp_calib_h3mm"}
    counts = [len(written[f"temp_calib_h{height}mm"]) for height in (1, 2, 3)]
    assert all(n > 50 for n in counts)  # every height sampled across the whole ramp
    assert max(s.temperature for s in written["temp_calib_h3mm"]) > 55


def test_interleave_aborts_on_stall(mocker: MockerFixture) -> None:
    rig = _Rig(mocker, rate=0.0)
    with pytest.raises(TemperatureStallError, match="Coil temperature stalled"):
        _ = _run_interleaved(mocker, rig, None)
    assert rig.now >= STALL_ABORT_TIME


def _linear_freq(distance: float) -> float:
    return 1000.0 - 100.0 * distance  # 100 Hz per mm, falling with distance


def _sample(t: float, f: float = 500.0) -> Sample:
    return Sample(frequency=f, time=t, position=None, temperature=50.0, raw_count=0)


def test_correct_for_growth_interpolates_between_touches() -> None:
    # The bed rose 0.02 mm between the start and the touch at t=10, and 0.04 mm more by t=20.
    touches = [TouchRecord(10.0, 2, 50.0, 0.02, 0.02), TouchRecord(20.0, 2, 55.0, 0.04, 0.06)]
    samples = [_sample(t) for t in (0.0, 5.0, 10.0, 15.0, 20.0)]

    corrected = correct_for_growth(samples, 2.0, touches, _linear_freq)

    # gap = 2 - trigger * fraction; the shift is nominal - freq_at(gap) = -100 * trigger * fraction
    assert [round(c.frequency - 500.0, 6) for c in corrected] == [0.0, -1.0, -2.0, -2.0, -4.0]
    assert [c.time for c in corrected] == [s.time for s in samples]


def test_correct_for_growth_ignores_touches_before_the_data() -> None:
    touches = [TouchRecord(1.0, 1, 40.0, 0.5, 0.5), TouchRecord(20.0, 1, 50.0, 0.02, 0.52)]
    samples = [_sample(t) for t in (10.0, 15.0)]

    corrected = correct_for_growth(samples, 1.0, touches, _linear_freq)

    # the first touch predates the data: the interval runs 10 -> 20 with the second touch's 0.02
    assert [round(c.frequency - 500.0, 6) for c in corrected] == [0.0, -1.0]


def test_correct_for_growth_leaves_samples_after_the_last_touch_unchanged() -> None:
    touches = [TouchRecord(10.0, 1, 50.0, 0.02, 0.02)]
    samples = [_sample(t) for t in (0.0, 5.0, 10.0, 15.0)]

    corrected = correct_for_growth(samples, 1.0, touches, _linear_freq)

    assert [s.frequency for s in corrected] == [500.0, 499.0, 498.0, 500.0]
    assert corrected[-1] is samples[-1]


def _scan_with_linear_frequency(mocker: MockerFixture) -> Mock:
    def distance_to_frequency(distance: float, temperature: float) -> float:
        _ = temperature
        return _linear_freq(distance)

    scan = mocker.Mock()
    scan.has_model.return_value = True
    scan.get_model.return_value.config.reference_temperature = 28.0
    scan.get_model.return_value.distance_to_frequency.side_effect = distance_to_frequency
    return scan


def test_sequential_fit_uses_only_touches_from_the_sample_height(mocker: MockerFixture) -> None:
    rig = _Rig(mocker, rate=0.2)
    touch = mocker.Mock()
    failed_touch = RuntimeError("triggered prior to movement")
    # Height 1's closing touch fails twice; height 2's opening touch cannot close that interval.
    touch.perform_probe.side_effect = [0.0, 0.02, failed_touch, failed_touch, 0.50, 0.04, 0.0, 0.0, 0.0, 0.0]
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    macro = TemperatureCalibrateMacro(
        rig.mcu,
        rig.toolhead,
        config,
        mocker.Mock(),
        rig.task_executor,
        rig.scheduler,
        touch=touch,
        scan=_scan_with_linear_frequency(mocker),
    )
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    _ = mocker.patch("cartographer.macros.temperature_calibrate._write_touches")

    def wait(*, target_temp: float, cooling: bool, **_: object) -> None:
        if not cooling and target_temp >= 50:
            if target_temp == 50:
                rig.scheduler.sleep(0.0)
            rig.scheduler.sleep(5.0)
            rig.scheduler.sleep(5.0)

    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait)
    params = MockParams()
    params.params = {"INTERLEAVE": "0", "TOUCH_STEP": "10"}

    macro.run(params)

    data = rig.task_executor.run.call_args.args[1]
    assert [s.frequency - 3e6 for s in data[1]] == [0.0, -1.0, -2.0, 0.0, 0.0]
    assert [s.frequency - 3e6 for s in data[2][:3]] == [0.0, -2.0, -4.0]


def test_interleaved_fit_receives_growth_corrected_samples(mocker: MockerFixture) -> None:
    rig = _Rig(mocker, rate=0.2)
    touch = mocker.Mock()
    touch.perform_probe = mocker.Mock(return_value=0.01)
    scan = _scan_with_linear_frequency(mocker)

    _, write = _run_interleaved(mocker, rig, touch, scan, TOUCH_STEP="10", DWELL="3")

    data = rig.task_executor.run.call_args.args[1]
    written = {c.args[1]: c.args[0] for c in write.call_args_list}
    for height in (1, 2, 3):  # touches only happen at height 1, but all three heights share them
        shifted = [s.frequency - 3e6 for s in data[height]]
        assert min(shifted) < -0.5  # The shift can reach 100 Hz/mm * 0.01 mm late in an interval.
        assert max(shifted) <= 0.0
        assert all(s.frequency == 3e6 for s in written[f"temp_calib_h{height}mm"])  # CSVs stay raw.


def test_fit_is_uncorrected_without_a_scan_model(mocker: MockerFixture) -> None:
    rig = _Rig(mocker, rate=0.2)
    touch = mocker.Mock()
    touch.perform_probe = mocker.Mock(return_value=0.01)

    _ = _run_interleaved(mocker, rig, touch, None, TOUCH_STEP="10", DWELL="3")

    data = rig.task_executor.run.call_args.args[1]
    assert all(s.frequency == 3e6 for s in data[1])


@pytest.mark.parametrize("interleave", ["0", "1"])
def test_bed_heats_only_after_reaching_the_first_height(mocker: MockerFixture, interleave: str) -> None:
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
    _ = mocker.patch.object(macro, "_dwell", return_value=True)
    macro_params = MockParams()
    macro_params.params = {"MIN_TEMP": "30", "MAX_TEMP": "60", "BED_TEMP": "110", "INTERLEAVE": interleave}
    macro.run(macro_params)

    first_heat = events.index("M140 S110")
    assert events[first_heat - 2 : first_heat] == ["move z=1", "wait"]
    assert events.count("M140 S110") == (1 if interleave == "1" else 3)
    assert events[-2:] == ["M140 S0", "move z=200"]


def test_correct_for_growth_evaluates_the_scan_model_a_constant_number_of_times() -> None:
    # Per-sample model evaluation blocked the reactor for 10 s on a real 19k-sample run.
    calls: list[float] = []

    def freq_at(distance: float) -> float:
        calls.append(distance)
        return _linear_freq(distance)

    touches = [TouchRecord(100.0, 1, 50.0, 0.02, 0.02)]
    _ = correct_for_growth([_sample(t / 10) for t in range(1000)], 1.0, touches, freq_at)

    assert len(calls) <= 3


def _filepath_label(label: str) -> str:
    return label


def test_min_temp_parameter_allows_25_c() -> None:
    min_temp = next(param for param in get_all_params(TemperatureCalibrateParams) if param.name == "MIN_TEMP")
    assert min_temp.min == 25
    assert min_temp.default == 40


def test_heating_samples_are_written_and_callback_removed_when_heating_stalls(mocker: MockerFixture) -> None:
    toolhead = mocker.Mock()
    toolhead.get_axis_limits = mocker.Mock(return_value=(0, 300))
    toolhead.get_last_move_time = mocker.Mock(return_value=0.0)
    mcu = mocker.MagicMock()
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    macro = TemperatureCalibrateMacro(mcu, toolhead, config, mocker.Mock(), mocker.Mock(), mocker.Mock())
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.generate_filepath", side_effect=_filepath_label)
    write = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    cooldown_sample = Sample(frequency=3e6, time=1.0, position=None, temperature=40.0, raw_count=0)
    heating_sample = Sample(frequency=3e6, time=2.0, position=None, temperature=50.0, raw_count=0)

    def wait(target_temp: float, cooling: bool, phase_start_time: float | None = None) -> None:
        _ = phase_start_time
        if cooling:
            mcu.register_callback.call_args.args[0](cooldown_sample)
        elif target_temp == 60:
            mcu.register_callback.call_args.args[0](heating_sample)
            msg = "stalled"
            raise TemperatureStallError(msg)

    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait)
    macro_params = MockParams()
    macro_params.params = {"INTERLEAVE": "0"}

    with pytest.raises(TemperatureStallError):
        macro.run(macro_params)

    assert write.call_args_list == [
        mocker.call([cooldown_sample], "temp_calib_cool_before_h1mm"),
        mocker.call([heating_sample], "temp_calib_h1mm"),
    ]
    assert mcu.unregister_callback.call_args_list == mcu.register_callback.call_args_list
    mcu.start_session.return_value.__exit__.assert_called_once()


def test_interleave_dwells_at_each_height_and_discards_unsettled_samples(mocker: MockerFixture) -> None:
    rig = _Rig(mocker, rate=2.0)
    moves: list[tuple[float, float]] = []

    def move(**kwargs: float) -> None:
        if "z" in kwargs:
            moves.append((kwargs["z"], rig.now))

    rig.toolhead.move = mocker.Mock(side_effect=move)
    _, write = _run_interleaved(mocker, rig, None, DWELL="1")

    written = {c.args[1]: c.args[0] for c in write.call_args_list}
    for (height, start), (_, end) in zip(moves[3:6], moves[4:7]):
        assert 1.0 <= end - start <= 1.11  # 1 s plus at most one polling interval
        samples = written[f"temp_calib_h{height:g}mm"]
        first_sample = min(sample.time for sample in samples if start <= sample.time <= end)
        assert start + 0.2 <= first_sample <= start + 0.31  # 0.2 s settle plus at most one sample interval


def test_interleave_phase_timeout_keeps_data_and_closes_stream(mocker: MockerFixture) -> None:
    max_phase_time = 10.0
    _ = mocker.patch("cartographer.macros.temperature_calibrate.MAX_PHASE_TIME", max_phase_time)
    rig = _Rig(mocker, rate=0.2)  # Still making progress at the timeout.
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    macro = TemperatureCalibrateMacro(rig.mcu, rig.toolhead, config, mocker.Mock(), rig.task_executor, rig.scheduler)
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.generate_filepath", side_effect=_filepath_label)
    write = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")

    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=rig.wait_for_temperature)

    with pytest.raises(TemperatureStallError, match="Interleaved heating exceeded"):
        macro.run(MockParams())

    assert rig.now >= max_phase_time
    assert not rig.callbacks
    rig.mcu.start_session.return_value.__exit__.assert_called_once()
    assert [c.args[1] for c in write.call_args_list] == [
        "temp_calib_cool_before",
        "temp_calib_h1mm",
        "temp_calib_h2mm",
        "temp_calib_h3mm",
    ]


@pytest.mark.parametrize("error_type", [PrinterShutdownError, McuDisconnectedError])
@pytest.mark.parametrize("interleave", ["0", "1"])
def test_fatal_touch_error_aborts_without_retrying(
    mocker: MockerFixture, error_type: type[RuntimeError], interleave: str
) -> None:
    rig = _Rig(mocker, rate=2.0)
    touch = mocker.Mock()
    error = error_type()
    touch.perform_probe = mocker.Mock(side_effect=[0.03, error])
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    gcode = mocker.Mock()
    macro = TemperatureCalibrateMacro(
        rig.mcu, rig.toolhead, config, gcode, rig.task_executor, rig.scheduler, touch=touch
    )
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    _ = mocker.patch("cartographer.macros.temperature_calibrate.generate_filepath", side_effect=_filepath_label)
    write = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")
    write_touches = mocker.patch("cartographer.macros.temperature_calibrate._write_touches")

    def wait_for_temperature(*, target_temp: float, **_: object) -> None:
        if target_temp == 50:  # Sequential mode: deliver samples before the second touch.
            rig.scheduler.sleep(1.0)

    _ = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait_for_temperature)
    params = MockParams()
    params.params = {"INTERLEAVE": interleave, "TOUCH_STEP": "10"}

    with pytest.raises(error_type) as exc:
        macro.run(params)

    assert exc.value is error
    # One success, one fatal error, no retry; both probes use the triggering command.
    assert touch.perform_probe.call_args_list == [mocker.call(gcmd=params)] * 2
    assert all(c.kwargs["gcmd"] is params for c in touch.perform_probe.call_args_list)
    assert gcode.run_gcode.call_args == mocker.call("M140 S0", gcmd=params)
    rig.toolhead.set_z_position.assert_called_once_with(1.0 - 0.03)
    assert any(c.args[0] and c.args[1] == "temp_calib_h1mm" for c in write.call_args_list)
    write_touches.assert_called_once_with([TouchRecord(0.0, 1, 39.0, 0.03, 0.03)], "temp_calib_touches")
    assert not rig.callbacks
    rig.mcu.start_session.return_value.__exit__.assert_called_once()
    rig.task_executor.run.assert_not_called()
    config.save_coil_model.assert_not_called()
