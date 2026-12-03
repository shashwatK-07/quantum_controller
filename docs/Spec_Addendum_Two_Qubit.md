# Spec addendum: two-qubit extension (proposal, V1.1 draft)

**Status:** Proposal. Nothing here is in force until both partners agree. It extends the *Quantum Controller Software Specification* V1.0 draft. It does not change the frame format, CRC, message types, payload layouts or error codes.
**Compatibility:** A V1 controller keeps working unchanged. The emulator runs in single-qubit V1 mode by default and enables this extension only when started with `--qubits 2`.

## 1. Channel assignment

The `channel` field (u8) already exists in PULSE and READOUT. V1 requires it to be 0. This extension gives it meaning:

| Channel | PULSE meaning | READOUT meaning |
|---|---|---|
| 0 | Drive qubit 0 (exactly as in V1) | Read qubit 0 |
| 1 | Drive qubit 1 (same pulse model as qubit 0) | Read qubit 1 |
| 2 | Coupler pulse: CZ-type interaction between qubits 0 and 1 | Invalid (error 2) |
| ≥ 3 | Invalid (error 2) | Invalid (error 2) |

A single-qubit emulator answers any channel other than 0 with ERROR code 2 and leaves its state unchanged, as V1 requires.

## 2. Coupler pulse (channel 2)

- **Waveform:** rectangular and unmodulated. The FPGA holds the coupler at `amplitude` for `duration` samples. There is no LUT and no I/Q.
- **Fields:** `freq_word` and `start_phase` **must be 0**. Anything else is ERROR code 2. This keeps one wire encoding per pulse.
- **Gain:** 0–32767, the same rule as the drive. Negative gain is invalid.
- **Model:** H/ℏ = Ω · (amplitude/32768) · |11⟩⟨11|, with the same Ω = 2π × 2.5 MHz as the drive. Each sample adds a phase of Ω · (amplitude/32768) · 20 ns to |11⟩ and leaves |00⟩, |01⟩ and |10⟩ unchanged.
- **Calibration point:** 10 samples at gain 32767 give a conditional phase of π (to within 3 × 10⁻⁵ rad). That is a CZ gate, using the same "10 samples = π" scale as an X pulse.

## 3. Timing

- One logical timeline is shared by all channels. Every PULSE (on any channel) and every READOUT must have `tick` ≥ the end of the previous event, or the emulator returns ERROR code 3.
- **Simultaneous pulses on different channels are not supported** in this version. Gates on different qubits are sent one after another.
- READOUT is instantaneous in logical time, as in V1. To read both qubits, send READOUT on channel 0 and then on channel 1, both at the same tick. Each one collapses only its own qubit.

## 4. Gate recipes (all at gain 32767, K = 0)

| Gate | Pulses (channel: phase index / samples) |
|---|---|
| X on qubit *q* | q: 0 / 10 |
| H on qubit *q* | q: 0 / 10, then q: 48 / 5 |
| CZ | 2: 0 / 10 |
| CNOT (control *c*, target *t*) | H on *t*, CZ, H on *t* |
| Bell state (\|00⟩ + \|11⟩)/√2 | H on 0, then CNOT(0 → 1) |

## 5. Acceptance tests (two-qubit)

Reset before each test.

| Test | Expected |
|---|---|
| CNOT truth table, both directions, all four inputs | Deterministic output; P(correct) ≥ 0.999 |
| CZ on (\|00⟩+\|01⟩+\|10⟩+\|11⟩)/2 | Only \|11⟩ changes sign; fidelity ≥ 0.999 vs Qiskit `cz` |
| Bell state | Statevector fidelity ≥ 0.999 vs Qiskit `h(0); cx(0,1)` |
| Bell shots (≥ 1000) | P(00), P(11) within 0.05 of 0.5; qubits agree in ≥ 99% of shots |

## 6. Decoherence (emulator setting, no wire change)

The emulator can model T1 relaxation and T2 dephasing (`--t1-us`, `--t2-us`, with T2 ≤ 2·T1). This changes only the physics. Idle gaps between events now cost fidelity, which the ideal V1 model never did. It changes nothing on the wire.

## 7. Decisions for the hardware partner

1. Can the RTL drive a third output (the coupler) as a plain DC level for `duration` samples? If the coupler would instead be modulated, sections 1–2 need revising.
2. Is a single shared timeline acceptable, or do you want parallel pulses on different channels later? Parallel pulses would need a rule for overlapping events.
3. Should the readout processor classify each qubit with its own threshold? The emulator currently uses the same I/Q centers for both qubits.
