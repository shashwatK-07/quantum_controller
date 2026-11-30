# Final Project Outline: Quantum Computing

**Project:** QCTRL-7020, an FPGA quantum controller with a Python superconducting-qubit emulator
**Roles:** Hardware partner (FPGA/RTL, pulse sequencing, readout) · Shashwat (Python qubit emulator, protocol, verification)

---

## 1. Research Question

**How are operations performed on superconducting qubits, and how are those qubits measured?**

Every superconducting quantum computer depends on a classical controller. It times microwave pulses that rotate the qubit, then reads the qubit's state back from a noisy analog signal. If we build both halves (a real FPGA controller and a simulated qubit), we can show the full control-and-readout loop that quantum computing research relies on.

---

## 2. Background and Scope

### a) What we know

- A superconducting qubit is a two-level system with a transition frequency of about 5 GHz. A microwave pulse at that frequency drives **Rabi oscillations**, which rotate the qubit's state on the Bloch sphere.
- Gates come from pulse parameters:
  - The **rotation angle** is set by amplitude × duration. A π pulse is an X gate, and a π/2 pulse creates an equal superposition.
  - The **pulse phase** sets the rotation axis: 0° gives X and 90° gives Y.
  - A **detuned** pulse (frequency offset from resonance) does not fully flip the qubit.
- Measurement is **probabilistic**: P(1) = |ψ₁|². Real hardware reads the qubit through a resonator, which returns noisy I/Q samples. The controller integrates those samples and classifies them as 0 or 1.

### b) What we need to learn

- How to reconstruct the FPGA's fixed-point pulse samples in software exactly, and evolve the qubit state with them.
- How to model readout realistically: Gaussian I/Q noise, a classification threshold, and the resulting readout fidelity.
- How research controllers like QICK structure pulse generation and readout, so our design follows real practice.

### c) What we will cover

- Single-qubit gates: X, Y, X/2, Y/2, and H built from X followed by −Y/2.
- Gate sequences and simple identities, such as X·X = I and H·H = I.
- Simulated dispersive readout with noise, and classification on the FPGA.
- A **Rabi oscillation sweep**: P(1) plotted against pulse duration, which is the standard first experiment on a real qubit.

### d) What we will leave out (for now)

- Physical qubits, dilution refrigerators and RF hardware. The qubit is simulated in Python.
- Multi-qubit gates (CNOT), decoherence (T1/T2) and shaped pulses (e.g., Gaussian/DRAG). These are **stretch goals**.
- Shor's algorithm. Even factoring 15 needs more qubits and gates than this system supports.

---

## 3. Approach

### System architecture

```
Host PC ──UART A──► FPGA sequencer ──UART B──► Python qubit emulator
                    (AX7020)        ◄──UART B── (simulated I/Q readout)
                         │
                         └─► FPGA readout processor: integrates I/Q → bit → host
```

- **FPGA (Zynq-7020, 50 MHz, 20 ns/sample):** generates I/Q pulse samples from a 64-entry sine look-up table (LUT) in Q1.15 fixed point. It sends compact **pulse descriptors** over UART (frequency word, phase, amplitude, duration), then integrates the returned readout samples and classifies them.
- **Python emulator:** decodes each descriptor, rebuilds the exact digital samples, and evolves the state vector ψ with H/ℏ = (Ω/2)(I·X + Q·Y), where Ω = 2π × 2.5 MHz. On a readout request, it samples and collapses ψ, then returns **noisy I/Q samples**, never the bit itself.
- **Link:** binary UART frames at 115200 baud (8N1) with sync bytes and a CRC-16. Message types are PULSE, READOUT, IQ_DATA, RESET, ACK and ERROR. The full contract is in the *Quantum Controller Software Specification*.
- **Why descriptors:** streaming raw samples would need about 1.6 Gb/s, far beyond what UART can carry. Sending the pulse parameters and rebuilding the samples in software gives an identical waveform.

### Verification

| Test | Pulse (phase index / samples) | Expected P(1) |
|---|---|---|
| Reset | none | 0 |
| X | 0 / 10 | ≈ 1 |
| Y | 16 / 10 | ≈ 1 |
| X/2 | 0 / 5 | ≈ 0.5 |
| X then X | 0/10, 0/10 | ≈ 0 |
| H | 0/10, 48/5 | ≈ 0.5 |
| H then H | (0/10, 48/5) × 2 | ≈ 0 |

**Pass criteria**
- Statevector fidelity of at least 0.999 against **Qiskit**.
- Over 1000 or more shots, measured probabilities within 0.05 of the expected values.
- Readout classification accuracy of at least 99%.
- Correct handling of bad CRCs, malformed frames and partial frames.

---

## 4. Sources

1. Stefanazzi et al., *The QICK (Quantum Instrumentation Control Kit): Readout and Control for Qubits and Detectors*, Review of Scientific Instruments (2022).
2. QICK official technical documentation.
3. QuTiP documentation: *Solving Problems with Time-Dependent Hamiltonians*.
4. Krantz et al., *A Quantum Engineer's Guide to Superconducting Qubits*, Applied Physics Reviews (2019). Covers gates, Rabi drive and dispersive readout.
5. Qiskit documentation, used as the reference simulator.

---

## 5. Plan and Timeline

| Phase | Hardware partner | Shashwat (software) |
|---|---|---|
| **1. Agree on interface** | Finalize the spec together: packet format, numeric formats, test cases | ← same |
| **2. Build in parallel** | RTL: LUT pulse generator, sequencer, UART framing, readout integrator; simulate in testbench | `protocol.py` (framing, CRC), `emulator.py` (pulse reconstruction, evolution, readout), `test_emulator.py` (mock FPGA packets + Qiskit checks) |
| **3. Integrate** | Run on the AX7020; connect over UART B | `serial_service.py` (pyserial event loop); run the acceptance tests end to end |
| **4. Extend (if time)** | Readout calibration; frequency detuning | Rabi sweep plot; T1/T2 decay; two-qubit CNOT → Bell state |

### Presentation and demo

1. **Explain:** what a quantum controller is, and how pulses become gates on a superconducting qubit.
2. **Live demo:**
   - Send X, X/2 and H pulses from the FPGA, then show the emulator's state evolve and the resulting readout statistics.
   - Show the measured probabilities next to Qiskit's.
3. **Highlight:** a Rabi oscillation plot generated entirely by our controller, the same experiment used to calibrate real qubits.
