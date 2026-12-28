"""Live monitor: program naming, Qiskit reference, shot counting, and the service hook."""

import io

import pytest

from emulator import monitor as monitor_module
from emulator import serial_service
from emulator.emulator import QubitEmulator
from emulator.experiments import bell_prepare
from emulator.mock_fpga import ACCEPTANCE, LocalLink, MockFPGA
from emulator.monitor import ShotMonitor, Step, describe, qiskit_p1
from emulator.protocol import Ack, Error, FrameParser, IQData, Pulse, Readout, Reset, decode_payload, encode_message
from emulator.serial_service import SerialService


class MonitoredLink(LocalLink):
    def __init__(self, emulator, monitor):
        super().__init__(emulator)
        self.monitor = monitor

    def transact(self, request):
        (frame,) = FrameParser().feed(request)
        reply = super().transact(request)
        self.monitor.observe(decode_payload(frame), decode_payload(reply))
        return reply


def monitored(**kwargs):
    mon = ShotMonitor(io.StringIO())
    return MockFPGA(MonitoredLink(QubitEmulator(seed=5, **kwargs), mon)), mon


def drive(phase, n, wait=0, ch=0, gain=32767, k=0):
    return Step(wait, ch, k, phase, gain, n)


@pytest.mark.parametrize(
    "steps,final_wait,expected",
    [
        ([], 0, "idle"),
        ([drive(0, 10), drive(48, 5)], 0, "H"),
        ([drive(0, 10), drive(48, 5)] * 2, 0, "H H"),
        ([drive(0, 10), drive(48, 5, wait=3)], 0, "X wait(3) -Y/2"),  # a gap: not the H recipe
        ([drive(0, 10)], 500, "X wait(500)"),
        ([drive(3, 7)], 0, "pulse(ph=3,n=7)"),
        ([drive(0, 10, k=2, gain=100)], 0, "pulse(ph=0,n=10,K=2,g=100)"),
    ],
)
def test_program_names(steps, final_wait, expected):
    assert describe(tuple(steps), final_wait) == expected


def test_h_is_not_formed_across_two_qubits():
    assert describe((drive(0, 10, ch=0), drive(48, 5, ch=1)), show_qubit=True) == "X:q0 -Y/2:q1"


def test_acceptance_programs_match_qiskit():
    fpga, mon = monitored()
    for pulses in ACCEPTANCE.values():
        for _ in range(1000):
            fpga.reset()
            for phase, samples in pulses:
                fpga.pulse(phase, samples)
            fpga.readout()
    rows = list(mon.rows.values())
    assert [r.name for r in rows] == list(ACCEPTANCE)
    assert [r.ideal for r in rows] == pytest.approx([0, 1, 1, 0.5, 0, 0.5, 0], abs=1e-3)
    assert all(r.shots == 1000 and r.verdict == "ok" for r in rows)


@pytest.mark.parametrize("phase,n,gain", [(0, 3, 32767), (11, 7, 20000), (40, 13, 5000)])
def test_qiskit_reference_agrees_with_the_emulator_for_other_pulses(phase, n, gain):
    emu = QubitEmulator()
    emu.apply_pulse(Pulse(1, 0, 0, 0, 5, 32767, 5))  # start away from the pole so the phase matters
    emu.apply_pulse(Pulse(2, 5, 0, 0, phase, gain, n))
    assert qiskit_p1((drive(5, 5), drive(phase, n, gain=gain)), 0) == pytest.approx(emu.probability_one, abs=1e-3)


def test_bell_state_reports_each_qubit():
    fpga, mon = monitored(n_qubits=2)
    for _ in range(1000):
        fpga.reset()
        bell_prepare(fpga)
        fpga.readout(0)
        fpga.readout(1)
    q0, q1 = mon.rows.values()
    assert (q0.name, q0.qubit, q1.qubit) == ("H:q0 H:q1 CZ H:q1", 0, 1)
    assert q0.ideal == pytest.approx(0.5, abs=1e-3) and q1.ideal == pytest.approx(0.5, abs=1e-3)
    assert q0.verdict == q1.verdict == "ok"


IQ1 = IQData(1, [(13107, 0)])
X = Pulse(1, 0, 0, 0, 0, 32767, 10)


def test_shots_that_cannot_be_judged_are_skipped():
    mon = ShotMonitor(io.StringIO())
    mon.observe(X, Ack(1))
    mon.observe(Readout(1, 10, 0, 1), IQ1)  # joined mid-shot: no RESET seen yet
    assert not mon.rows
    mon.observe(Reset(1), Ack(1))
    mon.observe(X, Error(1, 3))  # rejected pulses are not part of the program
    mon.observe(Readout(1, 0, 0, 1), IQ1)
    mon.observe(X, Ack(1))
    mon.observe(Readout(1, 10, 0, 1), IQ1)  # pulse after a readout: collapsed state
    assert [r.name for r in mon.rows.values()] == ["idle"]


def test_wrong_statistics_are_flagged_and_few_shots_are_not_judged():
    mon = ShotMonitor(io.StringIO())
    for n in range(1000):
        mon.observe(Reset(1), Ack(1))
        mon.observe(Readout(1, 0, 0, 1), IQ1)  # idle that always reads 1
        (row,) = mon.rows.values()
        assert row.verdict == ("OFF" if n == 999 else f"{n + 1}/1000 shots")


def test_works_without_qiskit(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "qiskit", None)  # makes the import fail
    assert monitor_module.qiskit_p1((drive(0, 10),), 0) is None


def test_table_limits_to_recent_rows():
    fpga, mon = monitored()
    for n in range(1, 31):
        fpga.reset()
        fpga.pulse(1, n)
        fpga.readout()
    table = mon.table(max_rows=5)
    assert "n=30)" in table and "n=26)" in table and "n=25)" not in table
    assert len(mon.table().splitlines()) == 31


class Port:
    def __init__(self, data):
        self.incoming, self.written, self.in_waiting = data, b"", 4096

    def read(self, size=1):
        data, self.incoming = self.incoming[:size], self.incoming[size:]
        return data

    def write(self, data):
        self.written += data


SHOT = encode_message(Reset(1), 0) + encode_message(X, 1) + encode_message(Readout(2, 10, 0, 8), 2)


def test_service_feeds_the_monitor():
    mon = ShotMonitor(io.StringIO(), live=True)
    SerialService(Port(SHOT * 3), QubitEmulator(seed=1), monitor=mon).step()
    (row,) = mon.rows.values()
    assert (row.name, row.shots, row.ones) == ("X", 3, 3)
    assert "live monitor" in mon.out.getvalue()


def test_cli_loads_qiskit_before_it_opens_the_port(monkeypatch):
    calls = []
    monkeypatch.setattr(serial_service, "qiskit_p1", lambda *_: calls.append("qiskit"))

    def refuse(_):
        calls.append("open")
        raise ValueError("stop here")

    monkeypatch.setattr(serial_service, "open_port", refuse)
    assert serial_service.main(["--port", "COM5", "--monitor"]) == 1
    assert calls == ["qiskit", "open"]


def test_a_broken_monitor_does_not_stop_the_service():
    class Broken(ShotMonitor):
        def observe(self, *_):
            raise RuntimeError("bug")

    port = Port(SHOT)
    service = SerialService(port, QubitEmulator(seed=1), monitor=Broken(io.StringIO()))
    service.step()
    assert len(FrameParser().feed(port.written)) == 3 and service.monitor is None
