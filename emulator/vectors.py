"""Golden test vectors for the FPGA testbenches, generated from the emulator's own code.

    python -m emulator.vectors        # rewrites vectors/

If the RTL reproduces these files, its samples, frames and classifier match the emulator bit
for bit. File formats are described in vectors/README.md. Everything here is deterministic
(no random numbers), and a test fails if the committed files drift from the code.
"""

from __future__ import annotations

from pathlib import Path

from .emulator import LUT, classify_iq, pulse_samples
from .protocol import Ack, Error, ErrorCode, IQData, Pulse, Readout, Reset, encode_message

VECTOR_DIR = Path(__file__).resolve().parent.parent / "vectors"

# (freq_word, start_phase, gain, duration, why it is here)
PULSE_CASES = [
    (0, 0, 32767, 10, "X"),
    (0, 16, 32767, 10, "Y"),
    (0, 0, 32767, 5, "X/2"),
    (0, 48, 32767, 5, "-Y/2 (second half of H)"),
    (1, 0, 32767, 64, "every LUT address once"),
    (31, 63, 32767, 64, "largest K, address wraps on the first step"),
    (5, 7, 12345, 40, "partial gain: negative products must floor, not truncate"),
    (3, 32, 1, 32, "gain 1: negative samples floor to -1, positive ones to 0"),
    (0, 0, 0, 4, "zero gain"),
    (0, 0, 32767, 1, "shortest pulse"),
]

# (I samples, why it is here). Q is ignored by the V1 classifier.
READOUT_CASES = [
    ([13107] * 8, "clean 1 (+0.4)"),
    ([-13107] * 8, "clean 0 (-0.4)"),
    ([100, -100], "sum = 0 counts as 1"),
    ([100, -101], "sum = -1 is 0"),
    ([-32768] * 64, "most negative sum, -2^21: needs a 22-bit signed accumulator"),
    ([32767] * 64, "most positive sum"),
    ([-20000, 9000, 9000, 9000], "first sample disagrees with the sum"),
    ([5], "single sample"),
]
READOUT_Q = -3277  # constant Q filler (-0.1)


def _h16(value: int) -> str:
    return f"{value & 0xFFFF:04X}"


def _lines(lines) -> str:
    return "\n".join(lines) + "\n"


def _session() -> list[tuple[str, str, bytes]]:
    """(direction, description, frame) for one X-gate shot, then an ERROR reply."""
    iq = [(13107 + d, 3277 - d) for d in (0, 900, -1200, 300, -2500, 4000, -50, 7)]
    return [
        ("FPGA->PY", "RESET", encode_message(Reset(1), 0)),
        ("PY->FPGA", "ACK", encode_message(Ack(1), 0)),
        ("FPGA->PY", "PULSE X at tick 0", encode_message(Pulse(2, 0, 0, 0, 0, 32767, 10), 1)),
        ("PY->FPGA", "ACK", encode_message(Ack(2), 1)),
        ("FPGA->PY", "READOUT 8 samples at tick 10", encode_message(Readout(3, 10, 0, 8), 2)),
        ("PY->FPGA", f"IQ_DATA (classifies as {classify_iq(iq)})", encode_message(IQData(3, iq), 2)),
        ("FPGA->PY", "PULSE in the past (tick 0)", encode_message(Pulse(4, 0, 0, 0, 0, 32767, 10), 3)),
        ("PY->FPGA", "ERROR 3, invalid time", encode_message(Error(4, ErrorCode.INVALID_TIME), 3)),
    ]


def build() -> dict[str, str]:
    """File name -> content for every vector file."""
    pulse_iq = []
    for k, phase, gain, duration, _ in PULSE_CASES:
        i, q = pulse_samples(k, phase, gain, duration)
        pulse_iq += [_h16(int(a)) + _h16(int(b)) for a, b in zip(i, q)]

    session = _session()

    def stream(direction: str) -> str:
        return _lines(f"{b:02X}" for d, _, frame in session if d == direction for b in frame)

    return {
        "sine_lut.mem": _lines(_h16(int(v)) for v in LUT),
        "pulse_cases.mem": _lines(
            f"{k:02X}{phase:02X}{_h16(gain)}{duration:04X} // {why}" for k, phase, gain, duration, why in PULSE_CASES
        ),
        "pulse_iq.mem": _lines(pulse_iq),
        "readout_cases.mem": _lines(
            f"{len(i_vals):02X}{classify_iq([(i, 0) for i in i_vals]):02X} // {why}" for i_vals, why in READOUT_CASES
        ),
        "readout_iq.mem": _lines(_h16(i) + _h16(READOUT_Q) for i_vals, _ in READOUT_CASES for i in i_vals),
        "session_fpga_tx.mem": stream("FPGA->PY"),
        "session_fpga_rx.mem": stream("PY->FPGA"),
        "session.txt": _lines(f"{d}  {what}\n    {frame.hex(' ').upper()}" for d, what, frame in session),
    }


def write(directory: Path = VECTOR_DIR) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in build().items():
        path = directory / name
        path.write_text(text, encoding="ascii", newline="\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for p in write():
        print(f"wrote {p}")
