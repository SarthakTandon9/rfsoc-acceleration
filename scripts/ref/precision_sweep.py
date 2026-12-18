"""Precision study: evaluate named formats (and ad-hoc variants) of the bit-exact reference on one
or more exported models; prints a Markdown table of max |y_q - y_float| (normalized and pm) and
the test RMSE change. Used to write docs/precision_study.md."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qref  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

VARIANTS = {
    "fast": {},
    "fast, 8-bit gates": dict(gb=8),
    "fast, pf 12": dict(pf=12),
    "fast, 5-bit weights": dict(wb=5),
    "fast, 4-bit weights": dict(wb=4),
    "fast, 7-bit hidden": dict(hb=7, hf=6),
    "fast, 14-bit cell": dict(cb=14, cf=10),
    "fast, 10-bit lookups": dict(ib=10, cib=10),
    "fast, 12-bit lookups": dict(ib=12, cib=12),
    "acc": None,
    "wide": None,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["c2b"])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    a = ap.parse_args()
    for name in a.models:
        print(f"\n### {name}\n")
        print("| format | max abs dev (normalized) | max abs dev (pm) | test RMSE fixed / float (nm) | change |")
        print("| --- | ---: | ---: | --- | ---: |")
        for v in a.variants:
            kw = VARIANTS[v]
            fmt = qref.FORMATS[v] if kw is None else qref.Format(**{**qref.FAST.__dict__, **kw, "name": v})
            m = qref.Model(ROOT / "models" / name, fmt)
            worst, rq, rf = qref.evaluate(m)
            pm = worst * m.sd * 1e3
            flag = "" if pm <= 9.37 else " **fails**"
            print(f"| {v} | {worst:.4f} | {pm:.2f}{flag} | {rq:.4f} / {rf:.4f} | {(rq / rf - 1) * 100:+.2f} % |")


if __name__ == "__main__":
    main()
