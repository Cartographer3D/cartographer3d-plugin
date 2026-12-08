from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from cartographer.interfaces.printer import Position, Sample
from cartographer.macros.fields import get_all_params
from cartographer.macros.temperature_calibrate import (
    STALL_ABORT_TIME,
    TemperatureCalibrateMacro,
    TemperatureCalibrateParams,
    TemperatureStallError,
)
from tests.mocks.params import MockParams

if TYPE_CHECKING:
    from collections.abc import Callable
    from unittest.mock import Mock

    from pytest_mock import MockerFixture


def _filepath_label(label: str) -> str:
    return label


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

    def wait(target_temp: int, cooling: bool) -> None:
        _ = target_temp, cooling
        session.__enter__.assert_called_once()
        session.__exit__.assert_not_called()

    wait_temperature = mocker.patch.object(macro, "_wait_for_temperature", side_effect=wait)
    macro_params = MockParams()
    macro_params.params = {"MIN_TEMP": "40", "MAX_TEMP": "60", "BED_TEMP": "110", "INTERLEAVE": "0"}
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

    def wait(target_temp: int, cooling: bool) -> None:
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


def test_min_temp_parameter_allows_25_c() -> None:
    min_temp = next(param for param in get_all_params(TemperatureCalibrateParams) if param.name == "MIN_TEMP")
    assert min_temp.min == 25
    assert min_temp.default == 40


class _Rig:
    """Fake clock + coil: temperature rises at `rate` C/s; samples are delivered on every sleep."""

    def __init__(self, mocker: MockerFixture, rate: float) -> None:
        self.now: float = 0.0
        self.rate: float = rate
        self.callbacks: list[Callable[[Sample], None]] = []
        self.toolhead: Mock = mocker.Mock()
        self.toolhead.get_axis_limits = mocker.Mock(return_value=(0, 300))
        self.toolhead.get_last_move_time = mocker.Mock(side_effect=lambda: self.now)
        self.mcu: Mock = mocker.MagicMock()
        self.mcu.register_callback = mocker.Mock(side_effect=self.callbacks.append)
        self.mcu.unregister_callback = mocker.Mock(side_effect=self.callbacks.remove)
        self.mcu.get_last_sample = mocker.Mock(side_effect=self._sample)
        self.scheduler: Mock = mocker.Mock()
        self.scheduler.sleep = mocker.Mock(side_effect=self._sleep)
        fake_time = mocker.Mock()
        fake_time.monotonic = mocker.Mock(side_effect=lambda: self.now)
        _ = mocker.patch("cartographer.macros.temperature_calibrate.time", fake_time)
        _ = mocker.patch("cartographer.macros.temperature_calibrate.generate_filepath", side_effect=_filepath_label)
        self.write: Mock = mocker.patch("cartographer.macros.temperature_calibrate.write_samples_to_csv")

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


def _run_interleaved(mocker: MockerFixture, rig: _Rig, **params: str) -> Mock:
    config = mocker.Mock()
    config.bed_mesh.zero_reference_position = (175, 175)
    macro = TemperatureCalibrateMacro(rig.mcu, rig.toolhead, config, mocker.Mock(), mocker.Mock(), rig.scheduler)
    _ = mocker.patch("cartographer.macros.temperature_calibrate.scipy_helpers.raise_if_curve_fit_unavailable")
    wait = mocker.patch.object(macro, "_wait_for_temperature", side_effect=rig.wait_for_temperature)
    macro_params = MockParams()
    # Leave INTERLEAVE unset to exercise the default.
    macro_params.params = {"MIN_TEMP": "40", "MAX_TEMP": "60", "BED_TEMP": "110", **params}
    macro.run(macro_params)
    return wait


def test_interleave_cycles_heights_in_one_ramp(mocker: MockerFixture) -> None:
    rig = _Rig(mocker, rate=0.2)  # 39 -> 60 C in 105 s

    wait = _run_interleaved(mocker, rig)

    assert wait.call_args_list == [
        mocker.call(target_temp=40, cooling=True),
        mocker.call(target_temp=39, cooling=False),
    ]
    heights = [c.kwargs["z"] for c in rig.toolhead.move.call_args_list if set(c.kwargs) == {"z", "speed"}]
    # cooling height twice (start + cooldown), ramp start at 1, then 1/2/3 cycles
    assert heights[:3] == [200, 200, 1]
    assert heights[3:9] == [1, 2, 3, 1, 2, 3]
    written = {c.args[1]: c.args[0] for c in rig.write.call_args_list}
    assert set(written) == {"temp_calib_cool_before", "temp_calib_h1mm", "temp_calib_h2mm", "temp_calib_h3mm"}
    counts = [len(written[f"temp_calib_h{height}mm"]) for height in (1, 2, 3)]
    assert all(n > 50 for n in counts)  # every height sampled across the whole ramp
    assert max(s.temperature for s in written["temp_calib_h3mm"]) > 55


def test_interleave_dwells_at_each_height_and_discards_unsettled_samples(mocker: MockerFixture) -> None:
    rig = _Rig(mocker, rate=2.0)
    moves: list[tuple[float, float]] = []

    def move(**kwargs: float) -> None:
        if "z" in kwargs:
            moves.append((kwargs["z"], rig.now))

    rig.toolhead.move = mocker.Mock(side_effect=move)
    _ = _run_interleaved(mocker, rig, DWELL="1")

    written = {c.args[1]: c.args[0] for c in rig.write.call_args_list}
    for (height, start), (_, end) in zip(moves[3:6], moves[4:7]):
        assert 1.0 <= end - start <= 1.11  # 1 s plus at most one polling interval
        samples = written[f"temp_calib_h{height:g}mm"]
        first_sample = min(sample.time for sample in samples if start <= sample.time <= end)
        assert start + 0.2 <= first_sample <= start + 0.31  # 0.2 s settle plus at most one sample interval


def test_interleave_aborts_on_stall(mocker: MockerFixture) -> None:
    rig = _Rig(mocker, rate=0.0)
    with pytest.raises(TemperatureStallError, match="Coil temperature stalled"):
        _ = _run_interleaved(mocker, rig)
    assert rig.now >= STALL_ABORT_TIME


def test_interleave_phase_timeout_keeps_data_and_closes_stream(mocker: MockerFixture) -> None:
    max_phase_time = 10.0
    _ = mocker.patch("cartographer.macros.temperature_calibrate.MAX_PHASE_TIME", max_phase_time)
    rig = _Rig(mocker, rate=0.2)  # Still making progress at the timeout.

    with pytest.raises(TemperatureStallError, match="Interleaved heating exceeded"):
        _ = _run_interleaved(mocker, rig)

    assert rig.now >= max_phase_time
    assert not rig.callbacks
    rig.mcu.start_session.return_value.__exit__.assert_called_once()
    assert [c.args[1] for c in rig.write.call_args_list] == [
        "temp_calib_cool_before",
        "temp_calib_h1mm",
        "temp_calib_h2mm",
        "temp_calib_h3mm",
    ]
