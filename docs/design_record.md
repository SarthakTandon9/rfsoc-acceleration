# C2 step core: design record

Living record of the sub-microsecond attention-BiLSTM core for the emitter models. Started
2026-12-14. Target model C2(b) = `six_emitter_attention_bilstm_handover/C2_500us/section_029`
(input 1, hidden 82 per direction, 4 bidirectional layers, lookback 4, additive attention,
598,109 parameters, scaler 539.394 nm / 0.0933 nm). Goal: correct inference in under 1 µs on the
fabric path of an RFSoC 4x2 at a 300 MHz ceiling.

## Status (2026-12-18)

| config (K DSP lanes, J LUT columns per row-pair) | issue slots per 82-column matvec | cycles (Verilator, start → y_valid) | at 300 MHz | at 250 MHz | exactness |
| --- | ---: | ---: | ---: | ---: | --- |
| K=11, J=0 | 8 | 371 | 1.24 µs | 1.48 µs | 86/86 windows exact |
| K=11, J=3 | 6 | 303 | 1.01 µs | 1.21 µs | 86/86 windows exact |
| **K=11, J=6** | 5 | **272** | **0.91 µs** | 1.09 µs | 86/86 windows exact |

"Exact" means every output word equals the bit-exact integer reference (`scripts/ref/qref.py`)
over all 86 rolling windows of the section; the reference deviates from the float model by at
most 2.5 pm (rule: 9.4 pm, a tenth of a spectrometer pixel; see `precision_study.md`).
300 MHz is the design clock; the cycle counts are simulation. The row-pair (the replicated
block, 328 copies) has been synthesized out of context in Vivado at 3.333 ns; the full core has not.

### Row-pair synthesis (Vivado OOC, 3.333 ns, C2(b) FAST, run s3, 2026-12-18)

| J | WNS (post-synth) | DSP48E2 | LUTs (logic) | LUTRAM (RAM32M16) | CARRY8 | FDRE | LUTs × 328 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | +0.684 ns | 11 | 1,143 | 12 | 39 | 312 | 375k |
| 3 | +0.684 ns | 11 | 1,603 | 12 | 73 | 395 | 526k |
| 6 | +0.684 ns | 11 | 1,823 | 12 | 111 | 480 | 598k |

Timing closes at every J with margin; area does not: the device has 425k LUTs, and the arrays
alone exceed it at J=3 and J=6 (cells, attention tail and control add roughly 40k). The s3 run
already includes the first area pass (input carried on the operand bus for op X instead of DSP
input muxes; one alignment shift per row sum after the tree instead of per lane; borrows counted
once; 20-bit lane partials). The second pass, verified exact in simulation and not yet
synthesized, folds bias and the second projection half into the stored projection entry (stage 2
adds one word, one LUTRAM read port), makes the op-X shift a per-direction constant, and sizes
lane partials from the generator's bound (16 bits for FAST). The remaining lever that keeps the
cycle count is the reduction tree; the one that costs cycles is cascading lane pairs through the
DSP PCIN port (one extra cycle per step, 272 → 288, 0.96 µs).

Other sections on the same generator and RTL (K=11, J=6), all windows exact:

| section | format | H / L / S | ROM slots | cycles | at 300 MHz |
| --- | --- | --- | ---: | ---: | ---: |
| C2(a) 103 | ACC, PF 16 (6.5 pm vs float) | 145 / 2 / 9 | 55 | 435 | 1.45 µs |
| C2(c) 032 | FAST (4.3 pm) | 151 / 3 / 7 | 82 | 524 | 1.75 µs |
| A2 (all) | WIDE | | | rejected by the packing guard | |

The A2 sections need the WIDE format (12-bit hidden state); with 8-bit weights the packed field is
19 bits and a lane's partial sum (5 slots × 127 × 2047) overflows it. Options for them: unpacked
lanes (one product per DSP, twice the issue slots) or a 10-bit hidden state with wider weights;
not needed for the C2 target and deferred.

## Numerics (FAST format)

6-bit symmetric weights with a per-tensor power-of-two scale; hidden state Q1.7; cell Q4.12;
gate values 9-bit (sigmoid Q0.9 unsigned, tanh Q1.8); pre-activations Q5.14; direct-lookup
sigmoid/tanh with an 11-bit index on [-16, 16) and tanh(c) on [-8, 8); exact integer dot products;
truncating alignment shifts; gate products rounded half up; softmax by an exp table (2^11 on
[0, 16), 16-bit values) and a normalized reciprocal table (12-bit mantissa) with one multiply;
output Q.15 normalized. Layer-0 inputs are 18-bit Q5.13 (the DSP B port).

## Architecture

Two direction arrays (forward, backward), each: 164 row-pairs × (11 DSP lanes + J LUT columns),
82 gate cells, a static schedule ROM, and an operand mux. One attention/output unit.

- **Row-pair** (`row_pair.sv`): a DSP lane multiplies the packed word A = w1·2^21 + w0 (the two
  rows' weights for one column, 21-bit field = 27 − WB) by the 8-bit activation and accumulates
  over the op's slots in P; LUT columns multiply two further weights per column in LUTs and enter
  a DSP lane's C port as a packed word. After the last slot: each lane is unpacked (low field +
  borrow-corrected high field; the generator asserts that a lane's partial sum fits the field),
  two two-stage trees (24-bit) sum the K lanes per row, then a per-op alignment shift,
  then pre = result + bias + projection halves (HID) or the result goes to the projection RAM
  (PROJ, X) or out (ATTE, ATTQ). Weights are constants in a per-row-pair ROM indexed by the
  schedule's ROM slot (≤ 128 slots). The projection RAM is double-buffered by layer parity.
- **Gate cell** (`gate_cell.sv`): four lookups, c' = round((f·c + (i·g ≪ 4)) ≫ 9) in a DSP pair,
  tanh(c') lookup, h = round(o·tanh(c') ≫ 10) in a DSP. Six cycles; every stage holds its value
  with its valid so h stays stable for the next matvec.
- **Schedule** (`gen.py`): earliest-deadline-first list scheduling of all ops (X, HID, PROJ, ATTE,
  ATTEQ) with the RTL's latencies: schedule word register → DSP A/B → M → P (3) + two tree stages
  including the pre-add (2) = 6 to a result; + 6 (cell) = 12 to the next step's operand. The first step of every
  layer has h = 0, so its matvec slot computes the late half of the input projection (the other
  direction's output at that timestep, available only at the layer boundary) directly; the early
  half comes from the projection RAM. Stored per-timestep outputs are readable one cycle after h.
- **Attention/output** (`attn_tail.sv`): collects E_d(t) and Q_d from both arrays; after both
  ATTEQ results: u_t = tanh(E_0(t) + E_1(t) + Q_0 + Q_1 + b) for all t at once (4 × 164 lookups),
  v·u_t (LUT products, two-level tree) and fc·enc_t, then max, exp, Σe, Σ e·s, reciprocal,
  multiply, round, + fc_b: 16 cycles from the later ATTEQ result to y_valid.

Where the 272 cycles go (J=6): X 4 + first step 12; layers: steps of 5 + 12 = 17 (ideal
4 × (1 + 12 + 3 × 17) = 256); projection pressure costs about 10 cycles of chain delay; tail
ATTEQ 5 + 6 + 16 = 27. Half-wise alignment: projection halves and the four attention terms are
truncated to Q.PF separately before being added (the reference models the same order).

## Resource expectations (estimates; row-pair measured above)

DSPs: 2 × 164 × 11 = 3,608 lanes + 3 per cell × 164 = 492 ≈ 4,100 (96 %). LUTs (J=6): LUT
multipliers 2 × 328 × 6 × ~25 ≈ 100k, reduction trees 10 × 40-bit × 328 ≈ 130k, weight ROMs
(97–61 slots × 11 × 12 bits per row-pair) ≈ 60–90k, cells/attention/control ~50k: 340–370k
(80–87 %) — the J=6 point is at the edge of what routes; J=3 (~280k) and J=0 (~230k) are the
fallbacks. BRAM: gate lookups 164, cell tanh 41, attention 164, exp/recip 2 ≈ 370 (34 %).

## Timing risks at 3.33 ns

1. Operand mux (12:1 on the registered schedule word) → 164 DSP B registers per value: relies on
   synthesis replicating the mux and registers (`max_fanout`); fallback is one register stage
   (+1 cycle per step and projection ≈ +20 cycles).
2. BRAM lookups in one cycle (address from the pre register, data into the next register): if the
   clock-to-out does not fit, the output register costs +1 per lookup (two lookups on the chain:
   +32 cycles).
3. The 24-bit three-input adders of tree stage 1 and the 7-operand add of stage 2 (sum + bias +
   projection halves): if it does not fit 3.33 ns, split it back into a pre register (+1 per step
   and per projection ≈ +18 cycles).
4. The LUT multipliers (6 × 8 signed) in one cycle.

## Flow

```
make gen MODEL=c2b FMT=fast K=11 J=6        # ROMs, schedule, tables, vectors
make test ...                                # Verilator, all windows exact, prints cycles
make lint ...
make synth CFG=c2b_fast_k11_j6 TOP=row_pair PERIOD=3.333 RUN=s1   # Linux/Vivado: the critical block first
make synth CFG=c2b_fast_k11_j6 TOP=c2_top PERIOD=3.333 RUN=s1 [PRIM=1]
```

## RTL coding rules (UG949/UG901), applied 2026-12-14

- Synchronous, active-high reset, on control only: sequencer, window counter, tag and valid
  pipelines, tail flags. No reset on any data register (DSP P, products, trees, pre, cell state,
  stored outputs, projection RAM): every data register is qualified by a valid/clear instead, so
  it can pack into DSP/BRAM/SRL primitives and no reset net crosses the data path.
- Weight ROMs store two 6-bit weights per DSP lane (the packing borrow pre-applied); the 27-bit A
  operand is formed by wiring. Distributed ROM (`rom_style`), read straight into the DSP A register.
- Schedule in block ROM (`rom_style = "block"`), read with one register (the schedule word).
- Lookup tables marked `rom_style = "block"`, read in one cycle into the next register.
- One tag pipeline per array (not per row-pair), `max_fanout` on the schedule word, the tag and
  the hidden state so synthesis replicates them for the 164-way fan-out.
- Projection RAMs as distributed RAM; DSP cells as the inferable `p <= (first ? 0 : p) + m + c`
  pattern with an explicit DSP48E2 instantiation available under `DSP48E2_PRIM`.
- Verified unchanged after the pass: C2(b) 290 / 380 cycles (J=6 / J=0), C2(c) 535, C2(a) 447.

## Lessons from the noise-channel design (rfsoc-bilstm-synth)

Wide LUT adder trees and an unregistered 2,048-wide broadcast were the LUT and timing hogs; 87 %
LUT failed routing, 49 % routed. Those shaped the registered-word/combinational-operand split,
the 40-bit (not 54-bit) trees and the J parameter here.
