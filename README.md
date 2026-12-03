# QCTRL-7020

An FPGA quantum controller (Zynq-7020 / AX7020) paired with a Python superconducting-qubit emulator.
The controller sends pulse descriptors over UART; the emulator rebuilds the exact fixed-point samples,
evolves the qubit state, and returns noisy I/Q readout samples that the FPGA integrates and classifies.

```
Host PC ──UART A──► FPGA sequencer ──UART B──► Python qubit emulator
                                   ◄──UART B── (noisy I/Q readout)
```

See [docs/Outline_Quantum_Computing.md](docs/Outline_Quantum_Computing.md) for the project outline and
[docs/Quantum_Controller_Software_Specification.pdf](docs/Quantum_Controller_Software_Specification.pdf) for the interface contract.

## Layout

| Path | Contents |
|---|---|
| `emulator/` | Python side: `protocol.py`, `emulator.py`, `serial_service.py` |
| `tests/` | pytest suite (mock FPGA packets, Qiskit cross-checks) |
| `fpga/` | RTL and testbenches (hardware partner) |
| `docs/` | Outline and specification |

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
pytest
```

## Running the emulator

Connect the CP2102 adapter for UART B, find its COM port, then start the emulator:

```
qctrl-emulator --list-ports
qctrl-emulator --port COM5 --seed 1 -v
```

`-v` logs every frame and each measured bit. The bit is logged locally for verification only and is never sent to the FPGA.
A partial frame followed by 2 s of silence is discarded. `--port` also accepts pyserial URLs such as `socket://host:port`.

## Roadmap

- [ ] Phase 1: finalize interface spec
- [x] Phase 2: `protocol.py` (framing, CRC-16), `emulator.py` (pulse reconstruction, evolution, readout), tests
- [ ] Phase 3: `serial_service.py`, end-to-end on hardware
- [ ] Phase 4: Rabi sweep, T1/T2, CNOT/Bell state
