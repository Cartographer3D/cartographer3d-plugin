from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest
from mcu import MCU_trsync

from cartographer.interfaces.mcu_platform import McuPlatform
from cartographer.mcu.commands import CartographerCommands, HomeCommand
from cartographer.mcu.mcu import CartographerMcu

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


@pytest.fixture
def homing_mcu(mocker: MockerFixture) -> tuple[CartographerMcu, Mock, Mock]:
    platform = mocker.Mock(spec=McuPlatform)
    platform.is_disconnected.return_value = False
    platform.create_trigger_dispatch.return_value.stop.return_value = MCU_trsync.REASON_ENDSTOP_HIT
    mcu = CartographerMcu(platform, mocker.Mock())
    commands = mocker.Mock(spec=CartographerCommands)
    _ = mocker.patch.object(mcu, "_commands", commands)
    _ = mocker.patch.object(mcu, "_sensor_ready", True)
    return mcu, platform, commands


def test_touch_converts_latched_clock_after_stopping(homing_mcu: tuple[CartographerMcu, Mock, Mock]) -> None:
    mcu, platform, commands = homing_mcu
    commands.query_trigger_clock.return_value = 0  # Zero is valid after the MCU counter wraps.
    platform.clock32_to_clock64.return_value = 1 << 32
    platform.clock_to_print_time.return_value = 4.5

    result = mcu.stop_homing(5.0, use_trigger_clock=True)

    assert result == 4.5
    assert commands.mock_calls == [call.send_stop_home(), call.query_trigger_clock()]
    platform.clock32_to_clock64.assert_called_once_with(0)
    platform.clock_to_print_time.assert_called_once_with(1 << 32)


def test_touch_without_trigger_clock_uses_halt_time(homing_mcu: tuple[CartographerMcu, Mock, Mock]) -> None:
    mcu, platform, commands = homing_mcu
    commands.query_trigger_clock.return_value = None

    result = mcu.stop_homing(5.0, use_trigger_clock=True)

    assert result == 5.0
    platform.clock32_to_clock64.assert_not_called()


def test_scan_does_not_query_trigger_clock(homing_mcu: tuple[CartographerMcu, Mock, Mock]) -> None:
    mcu, _, commands = homing_mcu

    result = mcu.stop_homing(5.0)

    assert result == 5.0
    commands.query_trigger_clock.assert_not_called()


def test_unsuccessful_touch_does_not_query_trigger_clock(homing_mcu: tuple[CartographerMcu, Mock, Mock]) -> None:
    mcu, platform, commands = homing_mcu
    platform.create_trigger_dispatch.return_value.stop.return_value = MCU_trsync.REASON_HOST_REQUEST

    result = mcu.stop_homing(5.0, use_trigger_clock=True)

    assert result == 0.0
    commands.query_trigger_clock.assert_not_called()


@pytest.fixture
def hold_mcu(homing_mcu: tuple[CartographerMcu, Mock, Mock]) -> tuple[CartographerMcu, Mock, Mock]:
    mcu, platform, commands = homing_mcu
    platform.get_mcu_version.return_value = "v6.4.0"
    platform.get_constants.return_value = {"MCU": "stm32g431xx"}
    platform.create_trigger_dispatch.return_value.get_oid.return_value = 3
    commands.supports_trigger_clock = True
    return mcu, platform, commands


@pytest.mark.parametrize(
    "version",
    [
        "v6.4.0",
        "6.4.0",
        "v6.4.1-0-g123abcd",
        "Cartographer v4 6.4.0",
        "Cartographer v4 6.4.0 Lite",
        "Cartographer v2-v3 6.5.1",
    ],
)
def test_supported_firmware_packs_hold_time(hold_mcu: tuple[CartographerMcu, Mock, Mock], version: str) -> None:
    mcu, platform, commands = hold_mcu
    platform.get_mcu_version.return_value = version

    _ = mcu.start_homing_touch(1.0, 1000, hold_ms=25)

    commands.send_home.assert_called_once_with(HomeCommand(3, MCU_trsync.REASON_ENDSTOP_HIT, 0, 1000, 0x1901))


@pytest.mark.parametrize(
    "version",
    ["v6.3.9", "v6.4.0-rc1", "unknown", None, "Cartographer v4 6.3.0", "CARTOGRAPHER v4 6.2.0", "Cartographer v4"],
)
def test_unrecognized_or_older_firmware_does_not_arm_touch_hold(
    hold_mcu: tuple[CartographerMcu, Mock, Mock], version: str | None
) -> None:
    mcu, platform, commands = hold_mcu
    platform.get_mcu_version.return_value = version

    with pytest.raises(RuntimeError, match="hold_distance requires"):
        _ = mcu.start_homing_touch(1.0, 1000, hold_ms=25)

    commands.send_home.assert_not_called()
    platform.create_trigger_dispatch.return_value.start.assert_not_called()


def test_firmware_without_clock_query_does_not_arm_touch_hold(hold_mcu: tuple[CartographerMcu, Mock, Mock]) -> None:
    mcu, platform, commands = hold_mcu
    commands.supports_trigger_clock = False

    with pytest.raises(RuntimeError, match="trigger clock reporting"):
        _ = mcu.start_homing_touch(1.0, 1000, hold_ms=25)

    commands.send_home.assert_not_called()
    platform.create_trigger_dispatch.return_value.start.assert_not_called()


def test_other_mcu_target_does_not_arm_touch_hold(hold_mcu: tuple[CartographerMcu, Mock, Mock]) -> None:
    mcu, platform, commands = hold_mcu
    platform.get_constants.return_value = {"MCU": "rp2040"}

    with pytest.raises(RuntimeError, match="hold_distance requires"):
        _ = mcu.start_homing_touch(1.0, 1000, hold_ms=25)

    commands.send_home.assert_not_called()
    platform.create_trigger_dispatch.return_value.start.assert_not_called()


def test_v3_firmware_packs_hold_time(hold_mcu: tuple[CartographerMcu, Mock, Mock]) -> None:
    mcu, platform, commands = hold_mcu
    platform.get_mcu_version.return_value = "Cartographer v2-v3 6.4.0"
    platform.get_constants.return_value = {"MCU": "stm32f042x6"}

    _ = mcu.start_homing_touch(1.0, 1000, hold_ms=25)

    commands.send_home.assert_called_once_with(HomeCommand(3, MCU_trsync.REASON_ENDSTOP_HIT, 0, 1000, 0x1901))


def test_zero_hold_does_not_require_compatible_firmware(homing_mcu: tuple[CartographerMcu, Mock, Mock]) -> None:
    mcu, platform, commands = homing_mcu
    platform.create_trigger_dispatch.return_value.get_oid.return_value = 3

    _ = mcu.start_homing_touch(1.0, 1000)

    commands.send_home.assert_called_once_with(HomeCommand(3, MCU_trsync.REASON_ENDSTOP_HIT, 0, 1000, 1))
    platform.get_mcu_version.assert_not_called()


def test_held_touch_without_trigger_clock_fails_after_stopping(hold_mcu: tuple[CartographerMcu, Mock, Mock]) -> None:
    mcu, platform, commands = hold_mcu
    commands.query_trigger_clock.return_value = None
    _ = mcu.start_homing_touch(1.0, 1000, hold_ms=25)

    with pytest.raises(RuntimeError, match="did not report the trigger clock"):
        _ = mcu.stop_homing(5.0, use_trigger_clock=True)

    commands.send_stop_home.assert_called_once_with()
    platform.create_trigger_dispatch.return_value.stop.assert_called_once_with()
    platform.clock32_to_clock64.assert_not_called()
