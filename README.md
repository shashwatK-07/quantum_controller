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
| `vectors/` | Golden test vectors for the RTL testbenches ([format](vectors/README.md)) |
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

### Live monitor

Add `--monitor` to see each pulse program's measured P(1) next to Qiskit's prediction, updated as shots arrive:

```
qctrl-emulator --port COM5 --monitor
```

It works from the UART traffic alone, so it needs no changes on the FPGA. Shots are grouped by the pulses sent since the last RESET. The check column follows the acceptance rule in spec section 07: at least 1000 shots and at most 0.05 error. Qiskit comes with the `dev` extras; without it, those columns show `-`. Programs with a nonzero frequency word have no fixed-axis gate to compare with and also show `-`.

## Rehearsing without the board

`emulator/mock_fpga.py` plays the FPGA's role. It sends the same frames, follows the same timing rules and classifies readout with `sum(I) >= 0`. Run it in two terminals:

```
python -m emulator.mock_fpga --listen 5000
qctrl-emulator --port socket://127.0.0.1:5000 -v
```

It runs the demo gates (X, X/2, H) and prints P(1) for each. Add `--acceptance --shots 1000` for the full acceptance table from the spec. Run `python -m emulator.mock_fpga` with no arguments to use an in-process emulator instead.

## Experiments and figures

Every figure goes through the full protocol path: mock FPGA → frames → emulator → noisy I/Q → classification.

```
python experiments/plots.py rabi     # docs/figures/rabi_sweep.png
python experiments/plots.py all
```

![Rabi oscillation](docs/figures/rabi_sweep.png)

### Detuning and readout calibration

`detuning` drives the qubit off resonance with the frequency word K. The oscillation gets faster and shallower, so a π pulse stops flipping the qubit.

![Rabi chevron](docs/figures/detuning.png)

`readout` prepares |0⟩ and |1⟩, then compares the V1 rule `sum(I) >= 0` with a calibrated boundary that also uses Q. The V1 rule already meets the 99% target with a single sample.

![Readout calibration](docs/figures/readout.png)

### Decoherence (T1/T2)

By default the qubit is ideal, as in the V1 spec. Pass T1 and T2 to add energy relaxation and dephasing. T2 must be at most 2·T1.

```
qctrl-emulator --port COM5 --t1-us 20 --t2-us 15
```

The T1 and Ramsey experiments measure these values back through the protocol (`python experiments/plots.py decoherence`):

![T1 and Ramsey](docs/figures/decoherence.png)

### Two qubits: CZ, CNOT and Bell state (proposed extension)

`--qubits 2` enables qubit 1 on channel 1 and a CZ coupler on channel 2. CNOT is built as H·CZ·H on the target. The wire contract is proposed in [docs/Spec_Addendum_Two_Qubit.md](docs/Spec_Addendum_Two_Qubit.md) and still needs agreement with the hardware partner. V1 behavior is unchanged by default.

```
qctrl-emulator --port COM5 --qubits 2
python -m emulator.mock_fpga --bell          # in-process rehearsal, including a Bell state
python experiments/plots.py bell
```

![Bell state](docs/figures/bell_state.png)

## Roadmap

- [ ] Phase 1: finalize interface spec
- [x] Phase 2: `protocol.py` (framing, CRC-16), `emulator.py` (pulse reconstruction, evolution, readout), tests
- [ ] Phase 3: end-to-end on hardware (`serial_service.py`, the live monitor and golden vectors are ready; the board is not connected yet)
- [x] Phase 4: Rabi sweep, detuning, readout calibration, T1/T2, CNOT/Bell state (software side; two-qubit wire contract still to be agreed)
