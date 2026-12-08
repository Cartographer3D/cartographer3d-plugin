from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from cartographer.adapters.klipper.probe import KlipperProbeSession
from cartographer.adapters.klipper_v12.probe import KlipperV12CartographerProbe
from cartographer.interfaces.printer import Position

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


@pytest.fixture
def probe_mode(mocker: MockerFixture) -> Mock:
    mock = mocker.Mock()
    mock.perform_probe = mocker.Mock(return_value=1.5)
    mock.offset = Position(0, 0, 0)
    mock.note_homing_complete = mocker.Mock()
    return mock


@pytest.fixture
def toolhead(mocker: MockerFixture) -> Mock:
    mock = mocker.Mock()
    mock.get_position = mocker.Mock(return_value=Position(10, 20, 5))
    return mock


@pytest.fixture
def session(probe_mode: Mock, toolhead: Mock) -> KlipperProbeSession:
    return KlipperProbeSession(probe_mode, toolhead)


def test_native_probe_preserves_command(toolhead: Mock, probe_mode: Mock) -> None:
    probe = KlipperV12CartographerProbe(toolhead, probe_mode, Mock(), Mock(), Mock())
    gcmd = Mock()
    gcmd.get_float.return_value = 18.0

    assert probe.run_probe(gcmd) == [10, 20, 1.5]

    gcmd.get_float.assert_called_once_with("PROBE_SPEED", None, above=0.0)
    probe_mode.perform_probe.assert_called_once_with(gcmd=gcmd, speed=18.0)
    assert probe_mode.perform_probe.call_args.kwargs["gcmd"] is gcmd


class TestRunProbe:
    def test_calls_perform_probe(self, session: KlipperProbeSession, probe_mode: Mock) -> None:
        gcmd = Mock()
        gcmd.get = Mock(return_value=None)
        gcmd.get_float = Mock(return_value=None)

        session.run_probe(gcmd)

        probe_mode.perform_probe.assert_called_once_with(gcmd=gcmd, speed=None)
        assert probe_mode.perform_probe.call_args.kwargs["gcmd"] is gcmd

    def test_passes_probe_speed(self, session: KlipperProbeSession, probe_mode: Mock) -> None:
        # Homing via probe:z_virtual_endstop sends stepper_z homing_speed as PROBE_SPEED.
        gcmd = Mock()
        gcmd.get = Mock(return_value=None)

        def get_float(name: str, default: float | None = None, **_: float) -> float | None:
            return 20.0 if name == "PROBE_SPEED" else default

        gcmd.get_float = Mock(side_effect=get_float)

        session.run_probe(gcmd)

        probe_mode.perform_probe.assert_called_once_with(gcmd=gcmd, speed=20.0)

    def test_stores_result(self, session: KlipperProbeSession) -> None:
        gcmd = Mock()
        gcmd.get = Mock(return_value=None)

        session.run_probe(gcmd)

        results = session.pull_probed_results()
        assert len(results) == 1
        assert results[0] == [10, 20, 1.5]

    def test_calls_note_homing_complete_when_home_attempt_num_present(
        self, session: KlipperProbeSession, probe_mode: Mock
    ) -> None:
        gcmd = Mock()

        def get_param(name: str, default: str | None = None) -> str | None:
            return "0" if name == "HOME_ATTEMPT_NUM" else default

        gcmd.get = Mock(side_effect=get_param)

        session.run_probe(gcmd)

        probe_mode.note_homing_complete.assert_called_once()

    def test_does_not_call_note_homing_complete_for_regular_probing(
        self, session: KlipperProbeSession, probe_mode: Mock
    ) -> None:
        gcmd = Mock()
        gcmd.get = Mock(return_value=None)

        session.run_probe(gcmd)

        probe_mode.note_homing_complete.assert_not_called()


class TestEndProbeSession:
    def test_clears_results(self, session: KlipperProbeSession) -> None:
        gcmd = Mock()
        gcmd.get = Mock(return_value=None)

        session.run_probe(gcmd)
        session.end_probe_session()

        assert session.pull_probed_results() == []
