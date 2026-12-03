"""serial_service tests: a fake port for byte-level timing cases, plus one end-to-end run
through real pyserial (socket:// transport) with the test playing the FPGA."""

import socket
import threading

import pytest
import serial

from emulator.emulator import QubitEmulator, classify_iq
from emulator.protocol import (
    Ack,
    Error,
    ErrorCode,
    FrameParser,
    IQData,
    Pulse,
    Readout,
    Reset,
    decode_payload,
    encode_message,
)
from emulator.serial_service import BAUDRATE, SerialService, main, open_port

X = Pulse(2, 0, 0, 0, 0, 32767, 10)


class FakeSerial:
    """Delivers queued byte chunks one read() at a time; records everything written."""

    def __init__(self):
        self.chunks: list[bytes] = []
        self.written = bytearray()

    def arrive(self, *chunks: bytes) -> None:
        self.chunks.extend(chunks)

    @property
    def in_waiting(self) -> int:
        return len(self.chunks[0]) if self.chunks else 0

    def read(self, size: int = 1) -> bytes:
        if not self.chunks:
            return b""  # a real port returns empty after its read timeout
        chunk = self.chunks.pop(0)
        if len(chunk) > size:
            chunk, rest = chunk[:size], chunk[size:]
            self.chunks.insert(0, rest)
        return chunk

    def write(self, data: bytes) -> int:
        self.written += data
        return len(data)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make_service():
    port, clock = FakeSerial(), FakeClock()
    return SerialService(port, QubitEmulator(seed=3), clock=clock), port, clock


def drain(service, port, steps=None):
    """Step until every queued chunk has been read (plus one idle step)."""
    for _ in range(steps or len(port.chunks) + 1):
        service.step()


def replies(port):
    frames = FrameParser().feed(bytes(port.written))
    return [(f.seq, decode_payload(f)) for f in frames]


SESSION = encode_message(Reset(1), 10) + encode_message(X, 11) + encode_message(Readout(3, 10, 0, 8), 12)


# ------------------------------------------------------------------ fake port


def test_reset_pulse_readout_session():
    service, port, _ = make_service()
    port.arrive(SESSION)
    drain(service, port)
    (s1, r1), (s2, r2), (s3, r3) = replies(port)
    assert (s1, r1) == (10, Ack(1))
    assert (s2, r2) == (11, Ack(2))
    assert s3 == 12 and isinstance(r3, IQData) and r3.event_id == 3 and len(r3.samples) == 8
    assert classify_iq(r3.samples) == 1  # what the FPGA readout processor would decide after an X
    assert service.stats == {"frames": 3, "errors_sent": 0, "partials_dropped": 0}


def test_byte_at_a_time_delivery_gives_the_same_answers():
    service_a, port_a, _ = make_service()
    port_a.arrive(SESSION)
    drain(service_a, port_a)

    service_b, port_b, _ = make_service()
    port_b.arrive(*[bytes([b]) for b in SESSION])
    drain(service_b, port_b)
    assert port_b.written == port_a.written  # same seed, same bytes out


def test_frames_split_at_awkward_boundaries():
    service, port, _ = make_service()
    port.arrive(SESSION[:3], SESSION[3:30], SESSION[30:31], SESSION[31:])
    drain(service, port)
    assert [seq for seq, _ in replies(port)] == [10, 11, 12]


def test_crc_failure_gets_error_1_and_the_next_frame_still_works():
    service, port, _ = make_service()
    bad = bytearray(encode_message(X, 20))
    bad[12] ^= 0x40
    port.arrive(bytes(bad) + encode_message(Readout(5, 0, 0, 4), 21))
    drain(service, port)
    (s1, r1), (s2, r2) = replies(port)
    assert (s1, r1) == (20, Error(0, ErrorCode.CRC_FAILURE))
    assert s2 == 21 and isinstance(r2, IQData)
    assert service.emulator.measurements == [0]  # the corrupted X pulse never reached the qubit
    assert service.stats["errors_sent"] == 1


def test_invalid_field_reply_is_counted():
    service, port, _ = make_service()
    port.arrive(encode_message(Pulse(7, 0, 0, 0, 0, 32767, 10), 1) + encode_message(Pulse(8, 5, 0, 0, 0, 32767, 10), 2))
    drain(service, port)
    assert replies(port)[1] == (2, Error(8, ErrorCode.INVALID_TIME))
    assert service.stats["errors_sent"] == 1


def test_garbage_on_the_line_is_ignored():
    service, port, _ = make_service()
    port.arrive(b"\x00\x13\x37\xAA", encode_message(Reset(1), 1))
    drain(service, port)
    assert replies(port) == [(1, Ack(1))]


def test_stale_partial_frame_is_dropped_after_2_s_and_line_recovers():
    service, port, clock = make_service()
    frame = encode_message(X, 4)
    port.arrive(frame[:9])
    service.step()
    clock.now = 1.99
    service.step()
    assert service.stats["partials_dropped"] == 0  # not yet: still inside the 2 s window
    clock.now = 2.0
    service.step()
    assert service.stats["partials_dropped"] == 1 and port.written == b""  # dropped, nothing sent

    # Had the stale bytes stayed buffered, this RESET would have been misparsed.
    port.arrive(encode_message(Reset(9), 5))
    drain(service, port)
    assert replies(port) == [(5, Ack(9))]
    assert service.emulator.probability_one == 0.0


def test_slow_partial_frame_completes_if_bytes_keep_coming():
    service, port, clock = make_service()
    frame = encode_message(X, 4)
    for k, b in enumerate(frame):
        clock.now = 1.5 * k  # 1.5 s between bytes: never 2 s of silence
        port.arrive(bytes([b]))
        service.step()
    assert replies(port) == [(4, Ack(2))]
    assert service.stats["partials_dropped"] == 0


def test_idle_line_with_empty_buffer_never_counts_as_a_timeout():
    service, _, clock = make_service()
    for t in range(10):
        clock.now = float(t)
        service.step()
    assert service.stats["partials_dropped"] == 0


# ------------------------------------------------------------ real pyserial path


def test_open_port_uses_115200_8n1_no_flow_control():
    port = open_port("loop://")
    try:
        assert port.baudrate == BAUDRATE == 115200
        assert (port.bytesize, port.parity, port.stopbits) == (8, serial.PARITY_NONE, 1)
        assert not (port.xonxoff or port.rtscts or port.dsrdtr)
    finally:
        port.close()


def test_end_to_end_over_pyserial_socket_transport():
    # The test plays the FPGA: it listens on a TCP socket; the service connects through
    # pyserial's socket:// URL, exactly as it would open COM5.
    server = socket.create_server(("127.0.0.1", 0))
    url = f"socket://127.0.0.1:{server.getsockname()[1]}"
    holder, ready = {}, threading.Event()

    def serve():
        holder["port"] = open_port(url)
        holder["service"] = SerialService(holder["port"], QubitEmulator(seed=1))
        ready.set()
        holder["service"].run()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    fpga, _ = server.accept()
    # pyserial's socket:// open() clears its input buffer after connecting, so anything
    # sent before open_port() returns can be dropped. Wait until the port is fully open.
    assert ready.wait(timeout=5)
    fpga.settimeout(2.0)  # the spec's response timeout
    parser = FrameParser()

    def transact(msg, seq):
        fpga.sendall(encode_message(msg, seq))
        while True:  # one request outstanding: wait for exactly one reply
            got = parser.feed(fpga.recv(4096))
            if got:
                (frame,) = got
                return frame.seq, decode_payload(frame)

    try:
        assert transact(Reset(1), 1) == (1, Ack(1))
        assert transact(Pulse(2, 0, 0, 0, 0, 32767, 5), 2) == (2, Ack(2))  # X/2
        ones = 0
        for shot in range(200):
            assert transact(Reset(10 + shot), 3)[1] == Ack(10 + shot)
            transact(Pulse(20, 0, 0, 0, 0, 32767, 5), 4)
            seq, iq = transact(Readout(30, 5, 0, 8), 5)
            assert seq == 5 and isinstance(iq, IQData)
            ones += classify_iq(iq.samples)
        assert 0.35 <= ones / 200 <= 0.65  # X/2 -> about half the shots read 1
    finally:
        holder["service"].stop()
        thread.join(timeout=2)
        holder["port"].close()
        fpga.close()
        server.close()
    assert not thread.is_alive()


# ------------------------------------------------------------------------ CLI


def test_cli_requires_a_port():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_cli_rejects_unphysical_t2():
    with pytest.raises(SystemExit) as exc:
        main(["--port", "loop://", "--t1-us", "10", "--t2-us", "30"])
    assert exc.value.code == 2


def test_cli_lists_ports(capsys):
    assert main(["--list-ports"]) == 0
