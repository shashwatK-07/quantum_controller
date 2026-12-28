# Golden vectors for the RTL testbenches

These files say exactly what the Python emulator expects from the FPGA. They follow the V1.0 draft specification, sections 03–06. Load the `.mem` files with `$readmemh`; the `//` comments are legal there.

Do not edit them by hand. Regenerate with `python -m emulator.vectors`. The test suite checks that the committed files match the code.

| File | One line per | Format (hex) |
|---|---|---|
| `sine_lut.mem` | LUT address 0–63 | `VVVV`, signed Q1.15. Use this in place of the hand-entered LUT. |
| `pulse_cases.mem` | pulse | `KKPPGGGGDDDD`: frequency word, start phase, gain, duration |
| `pulse_iq.mem` | sample | `IIIIQQQQ`: all samples of the first pulse, then the second, and so on |
| `readout_cases.mem` | readout | `NNBB`: sample count, expected bit |
| `readout_iq.mem` | sample | `IIIIQQQQ`: concatenated in the same order as the cases |
| `session_fpga_tx.mem` | UART byte | Everything the FPGA sends in one example session |
| `session_fpga_rx.mem` | UART byte | Everything the FPGA receives in that session |
| `session.txt` | frame | The same session, in order and readable |

The session is one X-gate shot (RESET, PULSE, READOUT), followed by a pulse that is deliberately sent in the past and gets ERROR 3. The FPGA must wait for each reply before it sends the next frame.

## Common mistakes these catch

- **Rounding:** `(gain * LUT) >> 15` is an arithmetic shift, so negative products round toward minus infinity. In Verilog, use `>>>` on a signed 32-bit product.
- **Cosine:** I uses address `(addr + 16) % 64`, and Q uses `addr`.
- **LUT peak:** +1.0 does not fit in Q1.15, so address 16 is `7FFF`. Address 48 is `8000`.
- **Accumulator width:** 64 samples of −32768 sum to −2²¹, which needs 22 signed bits.
- **Threshold:** a sum of exactly 0 classifies as 1.
- **Byte order:** every multibyte field on the wire is little-endian, including the CRC.
