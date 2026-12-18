# Precision study: how much arithmetic loss is acceptable, and why

All numbers from `scripts/ref/qref.py` (the bit-exact integer reference the RTL must match word
for word) against the float64 model, on every rolling window of a section (86 for C2(b)), and
from `scripts/ref/precision_sweep.py`. Date 2026-12-14.

## The acceptance rule

The spectrometer quantizes every measured zero-phonon-line wavelength to one CCD pixel,
**0.0937 nm**. The models' own one-step forecast errors are 0.03 to 0.25 nm (C2(b): 0.0697 nm
test RMSE, persistence 0.0952 nm). A hardware deviation from the float model that stays below
**a tenth of a pixel, 9.4 pm**, over every window of the section cannot move a prediction across
a pixel boundary and changes the test RMSE by well under 1 % (errors add in quadrature:
sqrt(69.7² + 9.4²) = 70.3 pm, +0.9 % in the worst case). Rule:

> max |y_hw − y_float| ≤ 9.4 pm (0.1 pixel) on all windows, and test RMSE within 1 % of float.

The rule is stated in picometres, not normalized units, because the per-section scaler differs
(C2(b): 1 pixel = 1.00 normalized; A2(a): 1 pixel = 0.24 normalized).

The loss is acknowledged: the hardware is faithful to a tenth of a pixel, not to float32. The
noise-channel design in `rfsoc-bilstm-synth` was faithful to 1e-5 normalized with 18-bit
weights; that costs ~2.5× the multiplier count and is the correctness anchor design point, not
the fast one.

## Formats

| name | weights | hidden state | cell | gate values | pre-activation | lookups (pre / cell) |
| --- | --- | --- | --- | --- | --- | --- |
| **FAST** | 6-bit symmetric, per-tensor power-of-two scale | 8-bit Q1.7 | 16-bit Q4.12 | 9-bit | Q5.14 | 2^11 bins on [-16,16) / [-8,8) |
| ACC | 7-bit | 10-bit Q1.9 | 16-bit | 9-bit | Q5.14 | 2^11 |
| WIDE | 8-bit | 12-bit Q1.11 | 18-bit Q4.14 | 10-bit | Q5.16 | 2^12 |

Nonlinearities are direct lookups (bin center, no interpolation). Exp over 4 scores uses a
2^11 lookup on [0,16); the softmax division is a normalized reciprocal lookup (12-bit mantissa)
and one multiply. Dot products are exact; alignment shifts truncate; gate products round half up.

## C2(b) (section 029, 1 pixel = 1.00 normalized)

| format | max abs dev (normalized) | max abs dev (pm) | test RMSE fixed / float (nm) | change |
| --- | ---: | ---: | --- | ---: |
| fast | 0.0284 | 2.65 | 0.0694 / 0.0697 | -0.48 % |
| fast, 8-bit gates | 0.0573 | 5.34 | 0.0698 / 0.0697 | +0.17 % |
| fast, pf 12 | 0.0337 | 3.14 | 0.0693 / 0.0697 | -0.56 % |
| fast, 5-bit weights | 0.0403 | 3.76 | 0.0688 / 0.0697 | -1.29 % |
| fast, 4-bit weights | 0.1928 | 17.99 **fails** | 0.0649 / 0.0697 | -6.84 % |
| fast, 7-bit hidden | 0.0442 | 4.13 | 0.0691 / 0.0697 | -0.85 % |
| fast, 14-bit cell | 0.0292 | 2.72 | 0.0690 / 0.0697 | -0.98 % |
| fast, 10-bit lookups | 0.0388 | 3.62 | 0.0692 / 0.0697 | -0.77 % |
| fast, 12-bit lookups | 0.0197 | 1.84 | 0.0696 / 0.0697 | -0.10 % |
| acc | 0.0303 | 2.82 | 0.0696 / 0.0697 | -0.08 % |
| wide | 0.0154 | 1.44 | 0.0695 / 0.0697 | -0.22 % |

Earlier float-emulation sweeps (same section) also excluded: hard sigmoid/tanh (max deviation
1.59 normalized = 149 pm: a different model, even though its test RMSE happens to be lower) and
magnitude or bank-balanced pruning of W_hh without retraining (25 %: 30 pm; 50 %: 117 pm).

## Other sections (FAST / ACC / WIDE, max deviation in pm; rule 9.4 pm)

| section | seq / hidden / layers | FAST | ACC | WIDE | chosen |
| --- | --- | ---: | ---: | ---: | --- |
| C2(b) 029 | 4 / 82 / 4 | 2.65 | 2.82 | 1.44 | FAST |
| C2(a) 103 | 9 / 145 / 2 | 14.2 **fails** | 8.7 | 6.0 | ACC (hardware-faithful half-wise alignment: 8.7 pm) |
| C2(c) 032 | 7 / 151 / 3 | 4.3 | | | FAST |
| A2(a) 059 | 3 / 70 / 1 | 30.8 **fails** | 22.8 **fails** | 5.7 | WIDE |
| A2(b) 017 | 9 / 152 / 3 | 59.5 **fails** | 36.5 **fails** | 27.0 **fails** | needs > WIDE |
| A2(c) 089 | 9 / 60 / 4 | 12.6 **fails** | 15.4 **fails** | 5.4 | WIDE |

The A2 sections have scalers 3–5× wider (sd 0.32–0.44 nm), so the same normalized deviation is
3–5× more picometres; they need the wider format, and A2(b) needs a format wider than WIDE or a
relaxed rule. Format is therefore a per-model choice made by this script, and the paper reports
the deviation per model.
