"""Mock FPGA links and the characterization experiments."""

import socket
import threading

import numpy as np
import pytest

from emulator.emulator import QubitEmulator
from emulator.experiments import RabiResult, pi_pulse_length, rabi_sweep
from emulator.mock_fpga import ControllerError, LocalLink, MockFPGA, SerialLink, _SocketPort
from emulator.protocol import Ack, Reset, decode_payload, encode_message
from emulator.serial_service import SerialService, open_port


def local_fpga(seed=0, **kwargs):
    return MockFPGA(LocalLink(QubitEmulator(seed=seed, **kwargs)))


# ------------------------------------------------------------------ mock FPGA


@pytest.mark.parametrize("pulses,expected", [([], 0.0), ([(0, 10)], 1.0), ([(0, 5)], 0.5), ([(0, 10), (48, 5)], 0.5)])
def test_mock_fpga_gate_statistics(pulses, expected):
    fpga, shots, ones = local_fpga(seed=4), 600, 0
    for _ in range(shots):
        fpga.reset()
        for phase, samples in pulses:
            fpga.pulse(phase, samples)
        ones += fpga.readout()
    assert abs(ones / shots - expected) <= 0.05


def test_mock_fpga_tracks_logical_time():
    fpga = local_fpga()
    fpga.reset()
    fpga.pulse(0, 10)
    fpga.wait(100)
    fpga.pulse(0, 5)
    assert fpga.tick == 115
    fpga.reset()
    assert fpga.tick == 0


def test_seq_numbers_wrap_after_255():
    fpga = local_fpga()
    for _ in range(300):  # each reset is one request; SEQ must wrap 255 -> 0 and keep matching
        fpga.reset()
    assert fpga._seq == 300 % 256


def test_error_reply_raises():
    # Only the emulator can catch this one: the request is well formed, but its tick is in the past.
    fpga = local_fpga()
    fpga.pulse(0, 10)
    fpga.tick = 3
    with pytest.raises(ControllerError, match="INVALID_TIME"):
        fpga.pulse(0, 10)


def test_serial_link_times_out_when_nobody_answers():
    class Silent:
        in_waiting = 0

        def write(self, data):
            return len(data)

        def read(self, size=1):
            return b""

    with pytest.raises(ControllerError, match="no reply"):
        SerialLink(Silent(), timeout=0.1).transact(encode_message(Reset(1), 0))


def test_serial_link_skips_a_late_reply_to_an_abandoned_request():
    class Scripted:
        """Replies are queued in advance: a stale ACK for SEQ 7, then the real one for SEQ 8."""

        in_waiting = 0

        def __init__(self):
            self.queue = [encode_message(Ack(1), 7), encode_message(Ack(2), 8)]

        def write(self, data):
            return len(data)

        def read(self, size=1):
            return self.queue.pop(0) if self.queue else b""

    reply = SerialLink(Scripted(), timeout=1).transact(encode_message(Reset(2), 8))
    assert reply.seq == 8 and decode_payload(reply) == Ack(2)


def test_rehearsal_setup_mock_fpga_listens_emulator_connects():
    # Same as: `python -m emulator.mock_fpga --listen N` + `qctrl-emulator --port socket://127.0.0.1:N`
    server = socket.create_server(("127.0.0.1", 0))
    url = f"socket://127.0.0.1:{server.getsockname()[1]}"
    holder = {}

    def emulator_side():
        holder["port"] = open_port(url)
        holder["service"] = SerialService(holder["port"], QubitEmulator(seed=8))
        holder["service"].run()

    thread = threading.Thread(target=emulator_side, daemon=True)
    thread.start()
    sock, _ = server.accept()
    fpga_port = _SocketPort(sock)
    # Deliberately no wait for the emulator to finish opening its port: sync() must cope
    # with the first RESET being dropped (pyserial clears its input buffer on open).
    fpga = MockFPGA(SerialLink(fpga_port, timeout=0.5))
    try:
        fpga.sync(attempts=5)
        ones = 0
        for _ in range(100):
            fpga.reset()
            fpga.pulse(0, 10)
            ones += fpga.readout()
        assert ones >= 95  # X gate
    finally:
        holder["service"].stop()
        thread.join(timeout=2)
        holder["port"].close()
        fpga_port.close()
        server.close()


# ---------------------------------------------------------------- Rabi sweep


def test_rabi_sweep_matches_theory_and_finds_the_pi_pulse():
    result = rabi_sweep(local_fpga(seed=9), range(0, 21, 2), shots=400)
    assert pi_pulse_length(result) == 10
    theory = RabiResult.theory(result.durations)
    assert np.allclose(result.exact, theory, atol=1e-3)
    # Shot noise: every point within 4 standard errors (plus a little for readout misclassification).
    assert np.all(np.abs(result.measured - theory) <= 4 * np.sqrt(0.25 / 400) + 0.01)
