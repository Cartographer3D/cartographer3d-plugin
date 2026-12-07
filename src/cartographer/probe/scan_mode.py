from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import override

from cartographer.interfaces.printer import AxisTwistCompensation, Endstop, HomingState, Position, ProbeMode, Sample
from cartographer.probe.scan_model import ScanModelSelectorMixin, TemperatureCompensationModel

if TYPE_CHECKING:
    from cartographer.interfaces.configuration import (
        Configuration,
        ScanModelConfiguration,
    )
    from cartographer.interfaces.printer import MacroParams, Mcu, Toolhead
    from cartographer.stream import Session

logger = logging.getLogger(__name__)


TRIGGER_DISTANCE = 2.0
# Worst case from the scan trigger to the Z steppers halting: Klipper's
# multi-MCU trsync timeout (25 ms) stops them even if the trigger report is
# lost, plus a few ms of sampling and detection. Homing halts without a
# deceleration ramp, so overshoot is speed x this.
WORST_CASE_STOP_TIME = 0.030
# Share of the trigger height that overshoot may use up.
MAX_OVERSHOOT_FRACTION = 0.5


def max_safe_probe_speed(trigger_distance: float) -> float:
    """Fastest descent whose worst-case overshoot stays well clear of the bed."""
    return trigger_distance * MAX_OVERSHOOT_FRACTION / WORST_CASE_STOP_TIME


@dataclass(frozen=True)
class ScanModeConfiguration:
    x_offset: float
    y_offset: float
    probe_speed: float

    samples: int
    models: dict[str, ScanModelConfiguration]

    @staticmethod
    def from_config(config: Configuration):
        return ScanModeConfiguration(
            x_offset=config.general.x_offset,
            y_offset=config.general.y_offset,
            probe_speed=config.scan.probe_speed,
            samples=config.scan.samples,
            models=config.scan.models,
        )


class ScanMode(ScanModelSelectorMixin, ProbeMode, Endstop):
    """Implementation for Scan mode."""

    @property
    @override
    def offset(self) -> Position:
        return Position(self._config.x_offset, self._config.y_offset, self.probe_height)

    @property
    @override
    def is_ready(self) -> bool:
        return self.has_model()

    @property
    @override
    def last_homing_time(self) -> float:
        return self._last_homing_time

    def __init__(
        self,
        mcu: Mcu,
        toolhead: Toolhead,
        config: ScanModeConfiguration,
        temperature_compensation: TemperatureCompensationModel | None,
        axis_twist_compensation: AxisTwistCompensation | None,
    ) -> None:
        super().__init__(config.models)
        self._last_homing_time: float = 0.0
        self._toolhead: Toolhead = toolhead
        self._config: ScanModeConfiguration = config
        self.probe_height: float = TRIGGER_DISTANCE
        self._mcu: Mcu = mcu
        self._temperature_compensation: TemperatureCompensationModel | None = temperature_compensation
        self._axis_twist_compensation: AxisTwistCompensation | None = axis_twist_compensation

        self.last_z_result: float | None = None

    @override
    def get_compensation_model(self) -> TemperatureCompensationModel | None:
        return self._temperature_compensation

    @override
    def get_status(self, eventtime: float) -> dict[str, object]:
        return {
            "current_model": self.get_model().name if self.has_model() else "none",
            "models": ", ".join(self._config.models.keys()),
            "last_z_result": round(self.last_z_result, 6) if self.last_z_result is not None else None,
        }

    @override
    def perform_probe(self, *, gcmd: MacroParams, speed: float | None = None) -> float:
        speed = speed if speed is not None else self._config.probe_speed
        max_speed = max_safe_probe_speed(self.probe_height)
        if speed > max_speed:
            logger.warning(
                "Scan probe speed %.1f mm/s capped to %.1f mm/s, the fastest that stops safely "
                "above the bed from the %.1f mm trigger",
                speed,
                max_speed,
                self.probe_height,
            )
            speed = max_speed
        if not self._toolhead.is_homed("z"):
            msg = "Z axis must be homed before probing"
            raise RuntimeError(msg)

        dist = self.measure_distance()
        if dist > self.probe_height + 0.5:
            # Safely move downwards
            _ = self._toolhead.z_probing_move(self, speed=speed, gcmd=gcmd)
        elif self._toolhead.get_position().z < self.probe_height:
            self._toolhead.move(z=self.probe_height, speed=speed)
            self._toolhead.wait_moves()

        delta = self.probe_height - self.measure_distance()

        toolhead_pos = self._toolhead.get_position()
        dist = toolhead_pos.z + delta

        if math.isinf(dist):
            msg = "Toolhead stopped outside model range"
            raise RuntimeError(msg)

        z_result = dist
        if self._axis_twist_compensation:
            z_result += self._axis_twist_compensation.get_z_compensation_value(x=toolhead_pos.x, y=toolhead_pos.y)

        logger.info(
            "probe at %.3f,%.3f is z=%.6f",
            toolhead_pos.x,
            toolhead_pos.y,
            z_result,
        )
        self.last_z_result = z_result
        return self.last_z_result

    def measure_distance(
        self, *, time: float | None = None, min_sample_count: int | None = None, skip_count: int = 5
    ) -> float:
        model = self.get_model()

        min_sample_count = min_sample_count or self._config.samples
        time = time or self._toolhead.get_last_move_time()

        with self._mcu.start_session(lambda sample: sample.time >= time) as session:
            session.wait_for(lambda samples: len(samples) >= min_sample_count + skip_count)
        samples = session.get_items()[skip_count:]

        dist = float(
            np.median(
                [model.frequency_to_distance(sample.frequency, temperature=sample.temperature) for sample in samples]
            )
        )
        return dist

    def calculate_sample_distance(self, sample: Sample) -> float:
        model = self.get_model()
        return model.frequency_to_distance(sample.frequency, temperature=sample.temperature)

    @override
    def query_is_triggered(self, print_time: float) -> bool:
        if not self.has_model():
            return True  # No model loaded, assume triggered
        distance = self.measure_distance(time=print_time)
        return distance <= self.get_endstop_position()

    @override
    def get_endstop_position(self) -> float:
        return self.probe_height

    @override
    def home_start(self, print_time: float) -> object:
        # TODO: We should get the temperature from the coil
        # This is good enough, as we will correct the distance
        # with the measurement after homing triggers.
        trigger_frequency = self.get_model().distance_to_frequency(self.probe_height, temperature=40)
        return self._mcu.start_homing_scan(print_time, trigger_frequency)

    @override
    def on_home_end(self, homing_state: HomingState) -> None:
        if not homing_state.is_homing_z():
            return
        distance = self.measure_distance()
        if not math.isfinite(distance):
            msg = "Toolhead stopped outside model range"
            raise RuntimeError(msg)

        homing_state.set_z_homed_position(distance)
        self._last_homing_time = self._toolhead.get_last_move_time()

    @override
    def note_homing_complete(self) -> None:
        self._last_homing_time = self._toolhead.get_last_move_time()

    @override
    def home_wait(self, home_end_time: float) -> float:
        return self._mcu.stop_homing(home_end_time)

    def start_session(self) -> Session[Sample]:
        time = self._toolhead.get_last_move_time()
        return self._mcu.start_session(lambda sample: sample.time >= time)
