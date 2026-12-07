from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from cartographer.adapters.klipper.bed_mesh import KlipperBedMesh
from cartographer.interfaces.printer import Position

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


@pytest.mark.parametrize("profile_name", [None, "default", "custom"])
@pytest.mark.parametrize("save_profile", [None, False, True])
def test_apply_mesh_controls_saving_without_changing_active_mesh(
    mocker: MockerFixture, profile_name: str | None, save_profile: bool | None
) -> None:
    config = Mock()
    firmware_mesh = config.get_printer.return_value.load_object.return_value
    z_mesh = mocker.patch("cartographer.adapters.klipper.bed_mesh.bed_mesh.ZMesh")
    adapter = KlipperBedMesh(config)
    points = [Position(x=x, y=y, z=(x + y) / 100) for y in (10.0, 20.0) for x in (10.0, 20.0)]

    if save_profile is None:
        adapter.apply_mesh(points, profile_name)
    else:
        adapter.apply_mesh(points, profile_name, save_profile=save_profile)

    assert z_mesh.call_args.args[1] == profile_name
    z_mesh.return_value.build_mesh.assert_called_once_with([[0.2, 0.3], [0.3, 0.4]])
    firmware_mesh.set_mesh.assert_called_once_with(z_mesh.return_value)
    if save_profile is not False and profile_name is not None:
        firmware_mesh.save_profile.assert_called_once_with(profile_name)
    else:
        firmware_mesh.save_profile.assert_not_called()


def test_apply_mesh_rejects_missing_grid_point(mocker: MockerFixture) -> None:
    config = Mock()
    firmware_mesh = config.get_printer.return_value.load_object.return_value
    _ = mocker.patch("cartographer.adapters.klipper.bed_mesh.bed_mesh.ZMesh")
    adapter = KlipperBedMesh(config)
    points = [
        Position(x=10.0, y=10.0, z=0.2),
        Position(x=20.0, y=10.0, z=0.3),
        Position(x=10.0, y=20.0, z=0.3),
    ]

    with pytest.raises(RuntimeError, match="Mesh has missing points or inconsistent coordinates"):
        adapter.apply_mesh(points, "default", save_profile=True)

    firmware_mesh.set_mesh.assert_not_called()
    firmware_mesh.save_profile.assert_not_called()
