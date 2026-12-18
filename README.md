# rfsoc-acceleration: sub-microsecond attention-BiLSTM inference on RFSoC 4x2

A fixed-model ("baked weights") accelerator for the emitter attention-BiLSTM forecasters of the
six-emitter handover, built for batch-one latency. First target: C2(b) (section 029: hidden 82,
4 bidirectional layers, lookback 4). Status and architecture: `docs/design_record.md`; numerics
and the acceptance rule: `docs/precision_study.md`.

| section | format | core cycles (Verilator) | at 300 MHz | exact vs reference |
| --- | --- | ---: | ---: | --- |
| C2(b) 029 | FAST | 272 | 0.91 µs | 86/86 windows |
| C2(a) 103 | ACC | 435 | 1.45 µs | 81/81 |
| C2(c) 032 | FAST | 524 | 1.75 µs | 83/83 |

(K=11 DSP lanes, J=6 LUT columns per row-pair; 300 MHz is the design clock, not yet synthesized.)

```
make gen  MODEL=c2b FMT=fast K=11 J=6     # ROMs, static schedule, tables, test vectors -> build/<cfg>/
make test MODEL=c2b FMT=fast K=11 J=6     # Verilator: every window of the section exact; prints cycles
make lint ...
make sweep                                 # precision study tables
make synth CFG=c2b_fast_k11_j6 TOP=row_pair PERIOD=3.333 RUN=s1    # Linux + Vivado 2022.2 (then TOP=c2_top)
```

Layout: `models/<name>/` exported weights and fixtures (`scripts/ref/export_handover.py`),
`scripts/ref/qref.py` bit-exact reference, `scripts/gen/gen.py` generator, `source/` RTL,
`testbench/`, `scripts/vivado/synth.tcl`. Needs Python 3 with NumPy (PyTorch only for the export).
