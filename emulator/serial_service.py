"""pyserial event loop connecting the emulator to the FPGA over UART B.

The service moves bytes, nothing else: UART delivers an unframed stream, so it feeds
whatever arrives into a ``FrameParser``, hands each complete frame to the emulator and
writes the response straight back. Rejected frames (bad CRC, oversized LEN) get an
ERROR frame. A partial frame that receives no more bytes for ``frame_timeout`` seconds
is discarded silently, since the FPGA has already timed out on it and will RESET.

Run it with ``qctrl-emulator --port COM5`` (or ``python -m emulator.serial_service``).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from typing import Callable, Protocol

from .emulator import QubitEmulator
from .monitor import ShotMonitor, qiskit_p1
from .protocol import Frame, FrameParser, MsgType, ProtocolError, decode_payload

log = logging.getLogger("qctrl.serial")

BAUDRATE = 115200
FRAME_TIMEOUT_S = 2.0  # spec: 2 s response timeout
READ_TIMEOUT_S = 0.05  # how long one read() may block; keeps the loop responsive to stop()


class SerialLike(Protocol):
    """The part of ``serial.Serial`` the service uses; tests provide a fake."""

    @property
    def in_waiting(self) -> int: ...

    def read(self, size: int = 1) -> bytes: ...

    def write(self, data: bytes) -> int | None: ...


def open_port(port: str) -> "SerialLike":
    """Open a UART at 115200 8N1, no flow control. ``port`` may be a COM name or a pyserial URL."""
    import serial  # imported here so tests and the emulator do not need a serial driver

    return serial.serial_for_url(
        port,
        baudrate=BAUDRATE,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        xonxoff=False,
        rtscts=False,
        dsrdtr=False,
        timeout=READ_TIMEOUT_S,
    )


class SerialService:
    def __init__(
        self,
        port: SerialLike,
        emulator: QubitEmulator,
        *,
        frame_timeout: float = FRAME_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        monitor: ShotMonitor | None = None,
    ) -> None:
        self.port = port
        self.monitor = monitor
        self.emulator = emulator
        self.frame_timeout = frame_timeout
        self._clock = clock
        self._parser = FrameParser()
        self._last_rx = clock()
        self._stop = threading.Event()
        self.stats = {"frames": 0, "errors_sent": 0, "partials_dropped": 0}

    def step(self) -> None:
        """Read what is available (blocking at most the port's read timeout) and answer it."""
        data = self.port.read(self.port.in_waiting or 1)
        now = self._clock()

        if data:
            self._last_rx = now
            for item in self._parser.feed(data):
                if isinstance(item, Frame):
                    self._answer_frame(item)
                else:
                    log.warning("rejected frame (seq=%s): %s", item.seq, item)
                    self._send(self.emulator.error_frame(item))
                    self.stats["errors_sent"] += 1
        elif self._parser.pending and now - self._last_rx >= self.frame_timeout:
            log.warning("dropping %d B partial frame after %.1f s of silence", self._parser.pending, self.frame_timeout)
            self._parser.reset()
            self.stats["partials_dropped"] += 1

    def run(self) -> None:
        """Serve until ``stop()`` is called (from another thread or a signal handler)."""
        log.info("serving qubit emulator")
        while not self._stop.is_set():
            self.step()

    def stop(self) -> None:
        self._stop.set()

    def _answer_frame(self, frame: Frame) -> None:
        self.stats["frames"] += 1
        before = len(self.emulator.measurements)
        reply = self.emulator.handle_frame(frame)
        if not reply:
            log.warning("seq=%d FPGA reported %s %s; not answered", frame.seq, _type_name(frame.type), frame.payload.hex(" "))
            return
        reply_type = MsgType(reply[2]).name
        log.info("seq=%d %s -> %s", frame.seq, _type_name(frame.type), reply_type)
        if len(self.emulator.measurements) > before:
            # Local verification log only: the bit is never sent to the FPGA.
            log.info("seq=%d measured bit %d (logged locally, not sent)", frame.seq, self.emulator.measurements[-1])
        if reply_type == "ERROR":
            self.stats["errors_sent"] += 1
        self._send(reply)  # answer first: the FPGA is waiting
        if self.monitor is not None:
            self._show(frame, reply)

    def _show(self, frame: Frame, reply: bytes) -> None:
        (reply_frame,) = FrameParser().feed(reply)
        try:
            self.monitor.observe(decode_payload(frame), decode_payload(reply_frame))
        except ProtocolError:
            pass  # a malformed request was already answered with ERROR; nothing to count
        except Exception:
            log.exception("monitor failed; continuing without it")
            self.monitor = None

    def _send(self, data: bytes) -> None:
        self.port.write(data)


def _type_name(t: int) -> str:
    try:
        return MsgType(t).name
    except ValueError:
        return f"0x{t:02X}"


# ------------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QCTRL-7020 qubit emulator on UART B")
    ap.add_argument("--port", help="serial port (e.g. COM5) or pyserial URL")
    ap.add_argument("--seed", type=int, default=None, help="RNG seed for reproducible runs")
    ap.add_argument(
        "--qubits", type=int, choices=[1, 2], default=1, help="2 enables qubit 1 (channel 1) and the CZ coupler (channel 2)"
    )
    ap.add_argument("--t1-us", type=float, default=None, help="T1 relaxation time in microseconds (default: ideal)")
    ap.add_argument("--t2-us", type=float, default=None, help="T2 dephasing time in microseconds, <= 2*T1")
    ap.add_argument(
        "--monitor", action="store_true", help="show P(1) per pulse program next to Qiskit's prediction (live in a terminal)"
    )
    ap.add_argument("--list-ports", action="store_true", help="list serial ports and exit")
    ap.add_argument("-v", "--verbose", action="store_true", help="log every frame")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(message)s")

    if args.list_ports:
        from serial.tools import list_ports

        for p in list_ports.comports():
            print(f"{p.device}\t{p.description}")
        return 0
    if not args.port:
        ap.error("--port is required (use --list-ports to find it)")

    us = 1e-6
    try:
        emulator = QubitEmulator(
            seed=args.seed,
            n_qubits=args.qubits,
            t1=None if args.t1_us is None else args.t1_us * us,
            t2=None if args.t2_us is None else args.t2_us * us,
        )
    except ValueError as err:
        ap.error(str(err))

    monitor = None
    if args.monitor:
        # Redrawing would fight with -v log lines and is useless in a file: then print only the final table.
        monitor = ShotMonitor(live=sys.stdout.isatty() and not args.verbose)
        if monitor.live:
            os.system("")  # makes older Windows consoles interpret ANSI codes
        qiskit_p1((), 0)  # import Qiskit now: it takes seconds, and the FPGA only waits 2 s for a reply
    import serial

    try:
        port = open_port(args.port)
    except (serial.SerialException, ValueError) as err:
        print(f"Cannot open {args.port}: {err}\nUse --list-ports to see what is connected.", file=sys.stderr)
        return 1
    service = SerialService(port, emulator, monitor=monitor)
    print(f"Emulator listening on {args.port} at {BAUDRATE} 8N1. Ctrl+C to stop.")
    try:
        service.run()
    except KeyboardInterrupt:
        pass
    except serial.SerialException as err:
        print(f"Lost {args.port} (adapter unplugged?): {err}", file=sys.stderr)
        return 1
    finally:
        port.close()
        if monitor is not None and monitor.rows:
            print(f"\n{monitor.table()}\n")
        print(f"Stopped. {service.stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
