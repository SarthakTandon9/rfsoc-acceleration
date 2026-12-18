"""Dump the reference's intermediate values for one window (debug aid for the RTL)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qref
ROOT = Path(__file__).resolve().parents[2]
model, fmt, idx = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = qref.Model(ROOT / "models" / model, qref.FORMATS[fmt])
t, xn, actual = m.windows()[idx]
xi = [m.quant_input(v) for v in xn]
tr = {}
y_fixed, yf, y_nm = m.forward(xi, tr)
print("window target", t, "x ints", xi)
for st in tr["steps"]:
    print(f"step l{st['layer']} {'bwd' if st['dir'] else 'fwd'}: pre[0:4] {list(st['pre'][:4])} pre[H:H+2] {list(st['pre'][m.H:m.H+2])} gates i[0:2] {list(st['gates'][0][:2])} f {list(st['gates'][1][:2])} g {list(st['gates'][2][:2])} o {list(st['gates'][3][:2])} c[0:3] {list(st['c'][:3])} h[0:4] {list(st['h'][:4])}")
print("enc[0][0:4]", list(tr["enc"][0][:4]), "enc[0][H:H+2]", list(tr["enc"][0][m.H:m.H+2]))
for tt in range(m.S): print(f"t{tt}: Ef[0:3] {list(tr['Ef'][tt][:3])} Eb[0:3] {list(tr['Eb'][tt][:3])} u_pre[0:3] {list(tr['u_pre'][tt][:3])} u[0:3] {list(tr['u'][tt][:3])} s_term {tr['s_terms'][tt]}")
print("Qf[0:3]", list(tr["Qf"][:3]), "Qb[0:3]", list(tr["Qb"][:3]), "battn[0:3]", list(m.q["attn_b"][:3]))
print("scores", tr["scores"], "e", tr["e"], "den", tr["den"], "num", tr["num"], "y_fixed", tr["y_fixed"], "yf", tr["yf"], "hex", f"{tr['y_fixed'] & 0xFFFFFFFF:08X}")
