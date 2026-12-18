"""Compare an RTL debug trace (c2_top_tb built with -DDEBUG, first window) with the reference step by step."""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qref
ROOT = Path(__file__).resolve().parents[2]
model, fmt, trace = sys.argv[1], sys.argv[2], sys.argv[3]
m = qref.Model(ROOT / "models" / model, qref.FORMATS[fmt])
t, xn, a = m.windows()[0]; xi = [m.quant_input(v) for v in xn]; tr = {}; m.forward(xi, tr)
S = m.S; ref = {}; cnt = {}
for st in tr["steps"]:
    d = 1 if st["dir"] else 0; l = st["layer"]; i = cnt.get((d, l), 0); cnt[(d, l)] = i + 1
    ref[(d, l, i if d == 0 else S - 1 - i)] = st
seen = set(); bad = 0
for ln in open(trace):
    mm = re.match(r"RTL d(\d) HID l(\d) t(\d+) pre\[0:4\] (-?\d+) (-?\d+) (-?\d+) (-?\d+)", ln)
    if mm:
        key = (int(mm[1]), int(mm[2]), int(mm[3]))
        if key in seen or key not in ref: continue
        seen.add(key); vals = [int(x) for x in mm.groups()[3:7]]; rv = [int(x) for x in ref[key]["pre"][:4]]
        ok = vals == rv; bad += not ok
        if not ok or len(seen) <= 2: print(f"d{key[0]} l{key[1]} t{key[2]}: RTL {vals} ref {rv} {'OK' if ok else 'DIFF'}")
    mm = re.match(r"RTL tail t(\d) score (-?\d+) sdot (-?\d+)", ln)
    if mm and int(mm[1]) < S and len(seen) >= len(ref):
        tt = int(mm[1]); print(f"tail t{tt}: RTL score {mm[2]} sdot {mm[3]} ref score {tr['scores'][tt]} sdot {tr['s_terms'][tt]}")
        if tt == S - 1: break
print(f"{len(seen)} steps compared, {bad} differ; ref y_fixed {tr['y_fixed']} ({tr['y_fixed'] & 0xFFFFFFFF:08X})")
