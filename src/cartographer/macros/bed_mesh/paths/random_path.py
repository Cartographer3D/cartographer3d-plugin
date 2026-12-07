from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING, Iterator, final

from typing_extensions import override

from cartographer.macros.bed_mesh.interfaces import PathGenerator

if TYPE_CHECKING:
    from cartographer.macros.bed_mesh.interfaces import Point


@final
class RandomPathGenerator(PathGenerator):
    def __init__(self, main_direction: str, max_corner_radius: float | None = None):
        del main_direction, max_corner_radius

    @override
    def generate_path(
        self,
        points: list[Point],
        x_axis_limits: tuple[float, float],
        y_axis_limits: tuple[float, float],
    ) -> Iterator[Point]:
        del x_axis_limits, y_axis_limits

        if not points:
            return

        remaining = points[:]
        current = random.choice(remaining)
        yield current
        remaining.remove(current)

        while remaining:
            weights = [math.dist(current, point) for point in remaining]
            if not any(weights):
                next_point = random.choice(remaining)
            else:
                next_point = random.choices(remaining, weights=weights, k=1)[0]

            yield next_point
            remaining.remove(next_point)
            current = next_point
