from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest
from mcu import MCU_trsync

from cartographer.interfaces.mcu_platform import McuPlatform
from cartographer.mcu.commands import CartographerCommands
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
