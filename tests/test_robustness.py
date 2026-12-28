"""Failure handling and worst-case timing: internal errors, ERROR frames from the FPGA,
long decohering pulses, and serial ports that are missing or disappear."""

import time

import numpy as np
import pytest
import serial

from emulator import serial_service
from emulator.emulator import QubitEmulator, pulse_samples, sample_unitaries
from emulator.protocol import Ack, Error, ErrorCode, FrameParser, Pulse, Readout, Reset, decode_payload, encode_message

NOISY = dict(t1=20e-6, t2=15e-6)


def transact(emu, msg, seq=0):
    (frame,) = FrameParser().feed(encode_message(msg, seq))
    return emu.handle_frame(frame)


def test_internal_failure_is_error_4_and_leaves_the_state_alone(monkeypatch):
    emu = QubitEmulator(**NOISY)
    transact(emu, Pulse(1, 0, 0, 0, 0, 32767, 5))
    rho, tick = emu.rho.copy(), emu.time

    def broken(*_):
        raise RuntimeError("bug")

    with monkeypatch.context() as m:
        m.setattr(emu, "_pulse_channel", broken)
        # tick 500 leaves an idle gap, which has already decayed the state when the failure hits
        (reply,) = FrameParser().feed(transact(emu, Pulse(2, 500, 0, 0, 0, 32767, 5), seq=9))
    assert reply.seq == 9 and decode_payload(reply) == Error(2, ErrorCode.INTERNAL)
    assert np.array_equal(emu.rho, rho) and emu.time == tick
    assert emu.handle_message(Reset(3)) == Ack(3)  # still serving


def test_error_frame_from_the_fpga_is_not_answered():
    emu = QubitEmulator()
    assert transact(emu, Error(5, ErrorCode.CRC_FAILURE)) == b""


def test_service_survives_an_error_frame_from_the_fpga():
    class Port:
        incoming = encode_message(Error(5, 1), 1) + encode_message(Reset(6), 2)
        written = b""
        in_waiting = 64

        def read(self, size=1):
            data, self.incoming = self.incoming[:size], self.incoming[size:]
            return data

        def write(self, data):
            self.written += data

    port = Port()
    serial_service.SerialService(port, QubitEmulator()).step()
    (reply,) = FrameParser().feed(port.written)
    assert reply.seq == 2 and decode_payload(reply) == Ack(6)


@pytest.mark.parametrize("freq_word", [0, 1, 6, 16, 31])
@pytest.mark.parametrize("duration", [1, 7, 64, 200])
def test_periodic_shortcut_matches_sample_by_sample(freq_word, duration):
    emu = QubitEmulator(**NOISY)
    start = np.array([[0.7, 0.2 - 0.1j], [0.2 + 0.1j, 0.3]])
    emu.rho = start
    emu.apply_pulse(Pulse(1, 0, 0, freq_word, 11, 30000, duration))

    ref = QubitEmulator(**NOISY)
    ref.rho = start
    for u in sample_unitaries(*pulse_samples(freq_word, 11, 30000, duration)):
        ref.rho = u @ ref.rho @ u.conj().T
        ref._apply_superop(ref._decay_superop(1))
    assert np.allclose(emu.rho, ref.rho, atol=1e-12)


@pytest.mark.parametrize("n_qubits", [1, 2])
@pytest.mark.parametrize("freq_word", [0, 1])
def test_longest_pulse_answers_well_inside_the_2_s_timeout(n_qubits, freq_word):
    emu = QubitEmulator(n_qubits=n_qubits, **NOISY)
    start = time.perf_counter()
    reply = emu.handle_message(Pulse(1, 0, 0, freq_word, 0, 32767, 65535))
    assert time.perf_counter() - start < 1.0
    assert reply == Ack(1)
    assert np.trace(emu.rho).real == pytest.approx(1, abs=1e-9)


def test_cli_reports_a_missing_port(monkeypatch, capsys):
    def missing(_):
        raise serial.SerialException("no such port")

    monkeypatch.setattr(serial_service, "open_port", missing)
    assert serial_service.main(["--port", "COM99"]) == 1
    assert "Cannot open COM99" in capsys.readouterr().err


def test_cli_reports_an_unplugged_adapter(monkeypatch, capsys):
    class Unplugged:
        in_waiting = 0

        def read(self, size=1):
            raise serial.SerialException("device removed")

        def close(self):
            pass

    monkeypatch.setattr(serial_service, "open_port", lambda _: Unplugged())
    assert serial_service.main(["--port", "COM5"]) == 1
    assert "Lost COM5" in capsys.readouterr().err


def test_readout_far_in_the_future_is_fine():
    emu = QubitEmulator(seed=1, **NOISY)
    emu.handle_message(Pulse(1, 0, 0, 0, 0, 32767, 10))
    emu.handle_message(Readout(2, 2**64 - 1, 0, 8))
    assert emu.measurements == [0]  # fully relaxed
