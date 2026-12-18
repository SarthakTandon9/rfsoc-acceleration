"""Bit-exact integer reference for the C2 step core.

Every operation here is an integer operation the RTL performs in the same order with the same
rounding; the RTL must match this reference word for word. A Format describes the numerics:

  wb       weight bits (symmetric: values in [-(2^(wb-1)-1), 2^(wb-1)-1]), per-tensor power-of-two scale
  hb/hf    hidden-state bits / fraction bits (h in Q(hb-hf).hf)
  cb/cf    cell bits / fraction bits
  gb       gate value bits: sigmoid as unsigned Q0.gb (max 2^gb - 1), tanh as signed Q1.(gb-1)
  pf       pre-activation fraction bits before the lookup index is taken
  ib       lookup index bits for sigmoid/tanh of the pre-activation (range [-16, 16))
  cib      lookup index bits for tanh of the cell (range [-8, 8))
  eb       exp table value bits (exp(-(max - s)) as unsigned Q0.eb), exp index bits = ib on [0, 16)
  rb       reciprocal mantissa bits

Gate products (f*c, i*g, o*tanh(c)) are rounded half-up to the destination fraction; dot products
are exact; alignment shifts truncate (arithmetic shift right) so the RTL needs no rounding adders
on the chain. The softmax/output uses y = (sum_t e_t * s_t) * recip(sum_t e_t) with a normalized
reciprocal table, s_t = fc . enc_t (precomputed per timestep); fc bias is added at the end.

Float path (`forward_float`) is the float64 model for comparison; `Model.load` reads
models/<name>/ written by export_handover.py.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------------------------
# formats
@dataclass(frozen=True)
class Format:
    name: str
    wb: int
    hb: int
    hf: int
    cb: int
    cf: int
    gb: int
    pf: int
    ib: int
    cib: int
    eb: int = 16
    rb: int = 12
    # projection/attention weight bits (off the chain; may be wider)
    wb_proj: int | None = None
    # cross-lane reduction: the recurrent dot product is accumulated exactly per lane (lane k owns
    # columns k, k+cpc, k+2cpc, ...) and each lane sum is truncated to lane_pf fraction bits before the
    # lanes are added. cpc = 0 means one exact sum (no lane structure).
    cpc: int = 0
    lane_pf: int = 0

    @property
    def wbp(self) -> int:
        return self.wb_proj or self.wb


FAST = Format("fast", wb=6, hb=8, hf=7, cb=16, cf=12, gb=9, pf=14, ib=11, cib=11)   # frozen 2026-12-14: 0.028 on c2b
ACC = Format("acc", wb=7, hb=10, hf=9, cb=16, cf=12, gb=9, pf=16, ib=11, cib=11)   # pf >= wb-1 + hf: left-shift alignment only
WIDE = Format("wide", wb=8, hb=12, hf=11, cb=18, cf=14, gb=10, pf=19, ib=12, cib=12, eb=18, rb=14)
FORMATS = {f.name: f for f in (FAST, ACC, WIDE)}


def sat(v: int, bits: int) -> int:
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return lo if v < lo else hi if v > hi else v


def rsh_round(v: int, s: int) -> int:
    """Round half up (toward +inf) arithmetic shift."""
    if s <= 0:
        return v << (-s)
    return (v + (1 << (s - 1))) >> s


def rsh_trunc(v: int, s: int) -> int:
    return v >> s if s >= 0 else v << (-s)


def quant_weights(w: np.ndarray, bits: int):
    """Symmetric per-tensor quantization: returns (int array, fraction bits)."""
    mx = float(np.abs(w).max())
    lim = (1 << (bits - 1)) - 1
    frac = bits - 1 - int(math.ceil(math.log2(mx + 1e-30)))
    # largest frac with round(mx * 2^frac) <= lim
    while round(mx * 2 ** frac) > lim:
        frac -= 1
    while round(mx * 2 ** (frac + 1)) <= lim:
        frac += 1
    q = np.clip(np.round(w * 2 ** frac), -lim, lim).astype(np.int64)
    return q, frac


# ----------------------------------------------------------------------------------------------
# lookup tables (exactly what gen.py writes)
def sigmoid_table(fmt: Format):
    n = 1 << fmt.ib
    step = 32.0 / n   # [-16, 16)
    vals = [min((1 << fmt.gb) - 1, int(round((1 / (1 + math.exp(-((i - n // 2 + 0.5) * step)))) * (1 << fmt.gb)))) for i in range(n)]
    return vals


def tanh_table(fmt: Format, bits: int, rng: float):
    n = 1 << bits
    step = 2 * rng / n
    lim = (1 << (fmt.gb - 1)) - 1
    return [max(-lim, min(lim, int(round(math.tanh((i - n // 2 + 0.5) * step) * (1 << (fmt.gb - 1)))))) for i in range(n)]


def exp_table(fmt: Format):
    n = 1 << fmt.ib
    step = 16.0 / n   # argument d = max - s in [0, 16)
    return [int(round(math.exp(-((i + 0.5) * step)) * ((1 << fmt.eb) - 1))) for i in range(n)]


def recip_table(fmt: Format):
    """recip of a normalized mantissa m in [1, 2): index = top rb bits below the leading one."""
    n = 1 << fmt.rb
    return [int(round((1 << (fmt.rb + fmt.rb)) / (1.0 + (i + 0.5) / n))) for i in range(n)]


class Tables:
    def __init__(self, fmt: Format):
        self.fmt = fmt
        self.sig = sigmoid_table(fmt)
        self.tanh_pre = tanh_table(fmt, fmt.ib, 16.0)
        self.tanh_cell = tanh_table(fmt, fmt.cib, 8.0)
        self.exp = exp_table(fmt)
        self.recip = recip_table(fmt)

    def idx_pre(self, pre: int) -> int:
        """pre in Q.pf; index over [-16, 16) with 2^ib bins."""
        s = self.fmt.pf + 5 - self.fmt.ib   # bins of width 32 / 2^ib = 2^(5 - ib)
        i = rsh_trunc(pre, s) + (1 << (self.fmt.ib - 1))
        return 0 if i < 0 else (1 << self.fmt.ib) - 1 if i >= (1 << self.fmt.ib) else i

    def idx_cell(self, c: int) -> int:
        s = self.fmt.cf + 4 - self.fmt.cib  # [-8, 8)
        i = rsh_trunc(c, s) + (1 << (self.fmt.cib - 1))
        return 0 if i < 0 else (1 << self.fmt.cib) - 1 if i >= (1 << self.fmt.cib) else i

    def sigmoid(self, pre: int) -> int:
        return self.sig[self.idx_pre(pre)]

    def tanh(self, pre: int) -> int:
        return self.tanh_pre[self.idx_pre(pre)]

    def tanh_c(self, c: int) -> int:
        return self.tanh_cell[self.idx_cell(c)]

    def expneg(self, d: int, df: int) -> int:
        """exp(-d), d >= 0 in Q.df, index over [0, 16)."""
        s = df + 4 - self.fmt.ib
        i = rsh_trunc(d, s)
        return 0 if i >= (1 << self.fmt.ib) else self.exp[i]


# ----------------------------------------------------------------------------------------------
class Model:
    def __init__(self, path: Path, fmt: Format = FAST):
        self.dir = Path(path)
        self.man = json.loads((self.dir / "manifest.json").read_text())
        self.H, self.L, self.S = self.man["hidden"], self.man["layers"], self.man["seq_len"]
        self.mean, self.sd = self.man["scaler_mean_nm"], self.man["scaler_std_nm"]
        self.fmt = fmt
        self.t = Tables(fmt)
        self.w = {}
        for k, shape in self.man["tensors"].items():
            arr = np.loadtxt(self.dir / f"{k}.csv", delimiter=",", dtype=np.float64).reshape(shape)
            self.w[k] = arr
        self.obs = np.load(self.dir / "observations_nm.npy")
        self._quantize()

    # ---------------------------------------------------------------- quantized parameters
    def _quantize(self):
        f, H = self.fmt, self.H
        self.q = {}
        for l in range(self.L):
            for sfx in ("", "_reverse"):
                self.q[f"hh{l}{sfx}"] = quant_weights(self.w[f"encoder_lstm.weight_hh_l{l}{sfx}"], f.wb)
                self.q[f"ih{l}{sfx}"] = quant_weights(self.w[f"encoder_lstm.weight_ih_l{l}{sfx}"], f.wbp)
                b = self.w[f"encoder_lstm.bias_ih_l{l}{sfx}"] + self.w[f"encoder_lstm.bias_hh_l{l}{sfx}"]
                self.q[f"b{l}{sfx}"] = np.round(b * 2 ** f.pf).astype(np.int64)
        self.q["attn"] = quant_weights(self.w["attention.attn.weight"], f.wbp)       # [2H, 4H]
        self.q["attn_b"] = np.round(self.w["attention.attn.bias"] * 2 ** f.pf).astype(np.int64)
        self.q["v"] = quant_weights(self.w["attention.v.weight"][0], f.wbp)
        self.q["fc"] = quant_weights(self.w["fc_out.weight"][0], f.wbp)
        self.fc_b = float(self.w["fc_out.bias"][0])
        # input: normalized x as an 18-bit DSP operand Q5.13 (range +-16)
        self.xf = 13

    # ---------------------------------------------------------------- scalar helpers
    def quant_input(self, xnorm: float) -> int:
        return sat(int(math.floor(xnorm * 2 ** self.xf)), 18)

    @staticmethod
    def dot(a, w) -> int:
        return int(np.dot(np.asarray(a, dtype=np.int64), np.asarray(w, dtype=np.int64)))

    # ---------------------------------------------------------------- one LSTM step for one direction
    def step(self, l: int, sfx: str, x_terms: np.ndarray, h: np.ndarray, c: np.ndarray, trace=None):
        """x_terms: the input-projection contribution per row, already in Q.pf (int64[4H]).
        h: int64[H] in Q.hf; c: int64[H] in Q.cf. Returns (h_new, c_new)."""
        f, H, t = self.fmt, self.H, self.t
        whh, whh_f = self.q[f"hh{l}{sfx}"]
        bias = self.q[f"b{l}{sfx}"]
        if f.cpc:
            # per-lane exact partial sums, truncated to lane_pf fraction bits, then summed (the RTL tree width)
            full = whh_f + f.hf
            rec_pf = np.zeros(4 * H, dtype=np.int64)
            for lane in range(f.cpc):
                part = whh[:, lane::f.cpc] @ h[lane::f.cpc]
                rec_pf += np.array([rsh_trunc(int(v), full - f.lane_pf) for v in part], dtype=np.int64)
            rec_al = np.array([rsh_trunc(int(v), f.lane_pf - f.pf) for v in rec_pf], dtype=np.int64)
        else:
            rec = whh @ h                                   # exact, Q.(whh_f + hf)
            rec_al = np.array([rsh_trunc(int(v), whh_f + f.hf - f.pf) for v in rec], dtype=np.int64)
        pre = rec_al + x_terms + bias
        i_pre, f_pre, g_pre, o_pre = pre[:H], pre[H:2 * H], pre[2 * H:3 * H], pre[3 * H:]
        ig = np.array([t.sigmoid(int(v)) for v in i_pre], dtype=np.int64)
        fg = np.array([t.sigmoid(int(v)) for v in f_pre], dtype=np.int64)
        gg = np.array([t.tanh(int(v)) for v in g_pre], dtype=np.int64)
        og = np.array([t.sigmoid(int(v)) for v in o_pre], dtype=np.int64)
        # c' = f*c + i*g in one DSP pair: f Q0.gb * c Q.cf has gb+cf fraction bits; i*g (2gb-1) is pre-shifted
        # left by cf-gb+1 to the same fraction; the sum is rounded once to Q.cf (the DSP's C port holds 2^(gb-1)).
        sh_ig = f.cf - f.gb + 1
        c_new = np.array([sat(rsh_round(int(fg[k]) * int(c[k]) + ((int(ig[k]) * int(gg[k])) << sh_ig), f.gb), f.cb)
                          for k in range(H)], dtype=np.int64)
        tc = np.array([t.tanh_c(int(v)) for v in c_new], dtype=np.int64)
        h_new = np.array([sat(rsh_round(int(og[k]) * int(tc[k]), 2 * f.gb - 1 - f.hf), f.hb) for k in range(H)], dtype=np.int64)
        if trace is not None:
            trace.append(dict(layer=l, dir=sfx, pre=pre.copy(), gates=(ig, fg, gg, og), c=c_new.copy(), h=h_new.copy()))
        return h_new, c_new

    def input_terms(self, l: int, sfx: str, inp: np.ndarray, in_frac: int) -> np.ndarray:
        """W_ih . inp aligned to Q.pf (truncating). For layers > 0 the hardware computes the forward-half
        and backward-half products separately and aligns each before adding, so the reference does too."""
        wih, wih_f = self.q[f"ih{l}{sfx}"]
        sh = wih_f + in_frac - self.fmt.pf
        if l == 0:
            v = wih @ inp
            return np.array([rsh_trunc(int(x), sh) for x in v], dtype=np.int64)
        H = self.H
        vf = wih[:, :H] @ inp[:H]
        vb = wih[:, H:] @ inp[H:]
        return np.array([rsh_trunc(int(a), sh) + rsh_trunc(int(b), sh) for a, b in zip(vf, vb)], dtype=np.int64)

    # ---------------------------------------------------------------- full inference
    def forward(self, x_ints: list[int], trace: dict | None = None):
        """x_ints: S quantized normalized inputs (Q.xf). Returns (y_norm_fixed Q.yf, yf, y_nm_float)."""
        f, H, S, L, t = self.fmt, self.H, self.S, self.L, self.t
        steps = [] if trace is not None else None
        inp = np.array(x_ints, dtype=np.int64).reshape(S, 1)
        in_frac = self.xf
        for l in range(L):
            outs = {}
            for sfx in ("", "_reverse"):
                h = np.zeros(H, dtype=np.int64)
                c = np.zeros(H, dtype=np.int64)
                hs = [None] * S
                order = range(S) if sfx == "" else range(S - 1, -1, -1)
                for tt in order:
                    xt = self.input_terms(l, sfx, inp[tt], in_frac)
                    h, c = self.step(l, sfx, xt, h, c, steps)
                    hs[tt] = h
                outs[sfx] = np.stack(hs)
            inp = np.concatenate((outs[""], outs["_reverse"]), axis=1)   # [S, 2H], Q.hf
            in_frac = f.hf
        enc = inp
        q = np.concatenate((outs[""][-1], outs["_reverse"][0]))           # query: terminal states
        wa, wa_f = self.q["attn"]
        We, Wq = wa[:, :2 * H], wa[:, 2 * H:]
        sh = wa_f + f.hf - f.pf
        al = lambda vec: np.array([rsh_trunc(int(x), sh) for x in vec], dtype=np.int64)
        # the four attention terms are produced by the two arrays (own halves) and aligned separately
        Qf, Qb = al(Wq[:, :H] @ q[:H]), al(Wq[:, H:] @ q[H:])
        v, v_f = self.q["v"]
        fc, fc_f = self.q["fc"]
        scores, s_terms, u_pres, us = [], [], [], []
        for tt in range(S):
            Ef_t, Eb_t = al(We[:, :H] @ enc[tt][:H]), al(We[:, H:] @ enc[tt][H:])
            u_pre = Ef_t + Eb_t + Qf + Qb + self.q["attn_b"]
            u = np.array([t.tanh(int(x)) for x in u_pre], dtype=np.int64)  # Q1.(gb-1)
            u_pres.append(u_pre); us.append(u)
            scores.append(self.dot(u, v))                                   # Q.(v_f + gb - 1)
            s_terms.append(self.dot(enc[tt], fc))                           # Q.(fc_f + hf)
        sf = v_f + f.gb - 1
        mx = max(scores)
        e = [t.expneg(mx - s, sf) for s in scores]                          # Q0.eb
        den = sum(e)
        num = sum(ei * si for ei, si in zip(e, s_terms))                    # Q.(eb + fc_f + hf)
        # normalized reciprocal of den (den > 0): den = m * 2^k with m in [1,2) represented with rb mantissa bits
        k = den.bit_length() - 1
        mant_idx = ((den << f.rb) >> k) & ((1 << f.rb) - 1)                 # fraction bits of m = den / 2^k
        r = t.recip[mant_idx]                                               # ~ 2^(2 rb) / m
        # y = num / den = num * r / 2^(2 rb + k); den carries the 2^eb of e, so the result is Q.(fc_f + hf)
        yf = fc_f + f.hf
        y = rsh_round(num * r, 2 * f.rb + k)
        y_fixed = y + int(round(self.fc_b * 2 ** yf))
        y_norm = y_fixed / 2 ** yf
        y_nm = y_norm * self.sd + self.mean
        if trace is not None:
            Ef = [al(We[:, :H] @ enc[tt][:H]) for tt in range(S)]
            Eb = [al(We[:, H:] @ enc[tt][H:]) for tt in range(S)]
            trace.update(steps=steps, enc=enc, scores=scores, e=e, den=den, num=num, y_fixed=y_fixed, yf=yf,
                         u_pre=u_pres, u=us, s_terms=s_terms, Ef=Ef, Eb=Eb, Qf=Qf, Qb=Qb)
        return y_fixed, yf, y_nm

    # ---------------------------------------------------------------- float64 model (same parameters, no quantization)
    def forward_float(self, xnorm: list[float]) -> float:
        H, S, L, w = self.H, self.S, self.L, self.w
        sig = lambda z: 1 / (1 + np.exp(-z))
        inp = np.array(xnorm, dtype=np.float64).reshape(S, 1)
        for l in range(L):
            outs = {}
            for sfx in ("", "_reverse"):
                wih, whh = w[f"encoder_lstm.weight_ih_l{l}{sfx}"], w[f"encoder_lstm.weight_hh_l{l}{sfx}"]
                b = w[f"encoder_lstm.bias_ih_l{l}{sfx}"] + w[f"encoder_lstm.bias_hh_l{l}{sfx}"]
                h = np.zeros(H); c = np.zeros(H); hs = [None] * S
                for tt in (range(S) if sfx == "" else range(S - 1, -1, -1)):
                    pre = wih @ inp[tt] + whh @ h + b
                    i, fgt, g, o = np.split(pre, 4)
                    c = sig(fgt) * c + sig(i) * np.tanh(g)
                    h = sig(o) * np.tanh(c)
                    hs[tt] = h
                outs[sfx] = np.stack(hs)
            inp = np.concatenate((outs[""], outs["_reverse"]), axis=1)
        enc = inp
        q = np.concatenate((outs[""][-1], outs["_reverse"][0]))
        u = np.tanh(np.concatenate((enc, np.tile(q, (S, 1))), axis=1) @ w["attention.attn.weight"].T + w["attention.attn.bias"])
        sc = u @ w["attention.v.weight"][0]
        e = np.exp(sc - sc.max()); e /= e.sum()
        return float((e @ enc) @ w["fc_out.weight"][0] + w["fc_out.bias"][0])

    # ---------------------------------------------------------------- windows of the section
    def windows(self):
        """All rolling windows (target frame t = S+1..90): (t, normalized inputs, actual nm)."""
        S = self.S
        xn = (self.obs - self.mean) / self.sd
        return [(t, list(xn[t - 1 - S:t - 1]), float(self.obs[t - 1])) for t in range(S + 1, len(self.obs) + 1)]

    def test_targets(self):
        return [int(r["local_target"]) for r in csv.DictReader((self.dir / "rolling_predictions.csv").open())]


def evaluate(model: Model):
    """Max |y_fixed - y_float| over all windows (normalized), and test RMSE of both (nm)."""
    worst = 0.0
    yq, yfl, act = [], [], []
    tests = set(model.test_targets())
    for t, xn, actual in model.windows():
        y_fixed, yf, y_nm = model.forward([model.quant_input(v) for v in xn])
        y_float = model.forward_float(xn)
        worst = max(worst, abs(y_fixed / 2 ** yf - y_float))
        if t in tests:
            yq.append(y_nm); yfl.append(y_float * model.sd + model.mean); act.append(actual)
    yq, yfl, act = map(np.array, (yq, yfl, act))
    return worst, float(np.sqrt(np.mean((yq - act) ** 2))), float(np.sqrt(np.mean((yfl - act) ** 2)))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="c2b")
    ap.add_argument("--format", default="fast", choices=sorted(FORMATS))
    a = ap.parse_args()
    m = Model(Path(__file__).resolve().parents[2] / "models" / a.model, FORMATS[a.format])
    worst, rq, rf = evaluate(m)
    print(f"{a.model} {a.format}: max |y_q - y_float| = {worst:.4f} normalized = {worst * m.sd * 1e3:.3f} pm; "
          f"test RMSE fixed {rq:.4f} nm, float {rf:.4f} nm ({(rq / rf - 1) * 100:+.2f}%)")
