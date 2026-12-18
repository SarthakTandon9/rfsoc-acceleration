"""Generator for the C2 step core.

Reads models/<name>/ (export_handover.py) and the format from scripts/ref/qref.py, and writes
build/<name>_<fmt>_k<K>_j<J>/:
  params.json                dimensions, format, lane geometry, pipeline latencies, schedule length
  rom_d{d}_p{p}.mem          per direction d (0 fwd, 1 bwd) and row-pair p: one line per ROM slot,
                             K packed 27-bit DSP words (w1<<FIELD | w0 masked) and J*2 LUT-lane
                             6-bit weights, concatenated MSB-first (see pack_rom_line)
  bias_d{d}.mem              per direction: 4H rows x L layers of Q.pf biases (and attention bias)
  sched_d{d}.mem             static issue schedule, one 64-bit word per cycle (see encode_sched)
  sig.mem / tanh_pre.mem / tanh_cell.mem / exp.mem / recip.mem   lookup tables
  xw_d{d}.mem                layer-0 input weights per row (for op X)
  vectors.csv, stream.csv    test vectors from qref (all windows; the streamed section)

The static schedule is built by list scheduling with the RTL's pipeline latencies (constants in
this file, mirrored in c2_pkg.sv) and asserts that every operand is ready when issued; the
testbench re-checks the same readiness in simulation.

Lane geometry (per direction): NRP = 2H row-pairs (rows 2p, 2p+1 of the 4H gate rows); each row-pair
has K DSP lanes and J LUT lanes; a matvec over C columns takes ceil(C / (K + J)) issue slots; in slot s
lane j multiplies column s*(K+J) + j. The DSP accumulates over the slots of one op; the LUT lanes'
products enter DSP lanes 0..J-1 through the C port.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ref"))
import qref  # noqa: E402

AW = 27

def field_bits(wb: int) -> int:
    """Packed field width: A = w1 * 2^FIELD + w0 must fit the 27-bit port with |w1| < 2^(wb-1)."""
    return AW - wb

# pipeline latencies (cycles), mirrored in c2_pkg.sv ----------------------------------------------
LAT_ISSUE_TO_P = 3     # schedule word register -> DSP A/B registers -> M -> P
LAT_TREE = 2           # K-way reduction of packed P words
LAT_PRE = 0            # bias + projection halves are added in the tree's second stage
LAT_GATE = 1           # lookup
LAT_CELL = 2           # gates -> m -> c'
LAT_TANHC = 1
LAT_HMUL = 2           # o * tanh(c) -> h (P register, also the replicated B operands)
LAT_RESULT = LAT_ISSUE_TO_P + LAT_TREE + LAT_PRE          # issue of last slot -> pre/result register valid
LAT_STEP_H = LAT_RESULT + LAT_GATE + LAT_CELL + LAT_TANHC + LAT_HMUL   # last slot -> new h usable as operand

# ops (mirrored in c2_pkg.sv)
OP_NOP, OP_HID, OP_PROJ, OP_X, OP_ATTE, OP_ATTQ, OP_VDOT, OP_SDOT = range(8)
OP_NAMES = ["NOP", "HID", "PROJ", "X", "ATTE", "ATTQ", "VDOT", "SDOT"]
# operand bus sources (what the B ports see), mirrored in c2_pkg.sv
SRC_H, SRC_OWN_T, SRC_OTH_T, SRC_X, SRC_U, SRC_ENC, SRC_ZERO = range(7)
SRC_NAMES = ["H", "OWN_T", "OTH_T", "X", "U", "ENC", "ZERO"]


def pack_word(w1: int, w0: int, wb: int) -> int:
    """Compact ROM word for one DSP lane: {w1', w0} with w1' = w1 - [w0 < 0], each wb bits two's complement.
    The RTL forms the 27-bit A operand by wiring: A = {w1', sext(w0)} which equals w1 * 2^FIELD + w0."""
    w1p = w1 - (1 if w0 < 0 else 0)
    lim = 1 << (wb - 1)
    assert -lim <= w1p < lim and -lim <= w0 < lim
    return ((w1p & ((1 << wb) - 1)) << wb) | (w0 & ((1 << wb) - 1))


def encode_sched(valid, op, rom_slot, src, t, half, dest_t, last, first, layer=0, clr=0, shift=0, acc=0) -> int:
    """valid[0] op[3:1] rom[11:4] src[15:12] t[19:16] half[20] dest_t[24:21] last[25] first[26] layer[28:27] clr[29]
    shift[33:30] acc[34] (PROJ: add to the entry already holding the other half)"""
    assert 0 <= rom_slot < 256 and 0 <= t < 16 and 0 <= dest_t < 16 and 0 <= layer < 4
    return (int(valid) | (op << 1) | (rom_slot << 4) | (src << 12) | (t << 16) | (half << 20) | (dest_t << 21)
            | (int(last) << 25) | (int(first) << 26) | (layer << 27) | (int(clr) << 29) | ((shift & 0xF) << 30) | (int(acc) << 34))


class Gen:
    def __init__(self, model: qref.Model, K: int, J: int):
        self.m = model
        self.f = model.fmt
        self.K, self.J = K, J
        self.FIELD = field_bits(self.f.wb)
        self.CPC = K + J
        self.H, self.L, self.S = model.H, model.L, model.S
        self.R = 4 * self.H
        self.NRP = self.R // 2
        assert self.R % 2 == 0
        self.I = math.ceil(self.H / self.CPC)                 # slots for an H-column matvec
        self.I2 = math.ceil(2 * self.H / self.CPC)            # slots for a 2H-column matvec (attention rows)
        self.rom = {0: {}, 1: {}}                             # rom[d][slot_id] -> matrix [R, CPC] of int weights for that slot
        self.slot_names = {0: [], 1: []}

    # ---------------------------------------------------------------- ROM slots
    def add_x_slot(self, d: int, wih0: np.ndarray) -> int:
        """Layer-0 input weights: lane 0 of each row-pair gets w[r0], lane 1 gets w[r1], unpacked."""
        sid = len(self.slot_names[d])
        self.slot_names[d].append("X")
        self.rom[d][sid] = ("X", wih0[:, 0].astype(np.int64))
        return sid

    def add_matvec(self, d: int, name: str, W: np.ndarray) -> list[int]:
        """W: [rows <= R, cols] integer weights. Returns the ROM slot ids (one per column block)."""
        rows, cols = W.shape
        assert rows <= self.R
        n = math.ceil(cols / self.CPC)
        ids = []
        for s in range(n):
            blk = np.zeros((self.R, self.CPC), dtype=np.int64)
            c0 = s * self.CPC
            w = W[:, c0:c0 + self.CPC]
            blk[:rows, :w.shape[1]] = w
            sid = len(self.slot_names[d])
            self.slot_names[d].append(f"{name}[{s}]")
            self.rom[d][sid] = blk
            ids.append(sid)
        return ids

    def build_roms(self):
        m, H, L = self.m, self.H, self.L
        self.slots = {}
        for d, sfx in ((0, ""), (1, "_reverse")):
            self.slots[(d, "X")] = self.add_x_slot(d, m.q[f"ih0{sfx}"][0])
            for l in range(L):
                whh, _ = m.q[f"hh{l}{sfx}"]
                self.slots[(d, "HID", l)] = self.add_matvec(d, f"HID{l}", whh)
                if l > 0:
                    wih, _ = m.q[f"ih{l}{sfx}"]              # [R, 2H]: columns 0..H-1 forward outputs, H..2H-1 backward
                    self.slots[(d, "PROJF", l)] = self.add_matvec(d, f"PROJF{l}", wih[:, :H])
                    self.slots[(d, "PROJB", l)] = self.add_matvec(d, f"PROJB{l}", wih[:, H:])
            # attention: array d multiplies its own direction's half of enc / q
            wa, _ = m.q["attn"]                             # [2H, 4H] = [We_f | We_b | Wq_f | Wq_b] each [2H, H]
            e_half = wa[:, d * H:(d + 1) * H]
            q_half = wa[:, 2 * H + d * H:2 * H + (d + 1) * H]
            self.slots[(d, "ATTE")] = self.add_matvec(d, "ATTE", e_half)                        # rows 0..2H-1
            self.slots[(d, "ATTEQ")] = self.add_matvec(d, "ATTEQ", np.concatenate((e_half, q_half)))  # rows 0..2H-1 E, 2H..4H-1 Q
        self.n_slots = max(len(self.slot_names[0]), len(self.slot_names[1]))
        assert self.n_slots <= 256
        self.check_pack_guard()

    def check_pack_guard(self):
        """The low packed field of a DSP lane must hold its op's partial sum: sum over the op's slots of
        |w0 * h| < 2^(FIELD-1) with |h| < 2^(hb-1) (ops are consecutive slot ids of one matvec)."""
        hmax = (1 << (self.f.hb - 1)) - 1
        xmax = (1 << 17) - 1
        lim = min(1 << (self.FIELD - 1), 1 << 19)        # packed field and the 20-bit lane partials in the RTL
        worst = 0
        for d in (0, 1):
            for name, ids in self.slots.items():
                if name[0] != d or not isinstance(ids, list):
                    continue
                stack = np.stack([np.abs(self.rom[d][i]) for i in ids])      # [slots, R, CPC]
                per_lane = stack[:, :, :self.K].sum(axis=0) * hmax           # [R, K] (LUT columns enter C separately)
                worst = max(worst, int(per_lane.max()))
            wx = np.abs(self.rom[d][self.slots[(d, "X")]][1]).max() * xmax
            if wx >= (1 << (AW + 17)):
                raise SystemExit("X products exceed the P width")
        if worst >= lim:
            raise SystemExit(f"packed field overflow: worst per-lane partial {worst} >= 2^{self.FIELD - 1}; "
                             f"this format/geometry needs a narrower hidden state or unpacked lanes")
        self.pack_worst = worst
        self.lrw = max(16, worst.bit_length() + 2)        # per-lane partial width in the RTL (sign + guard)

    # ---------------------------------------------------------------- schedule
    def build_schedule(self):
        """Static issue schedule per direction by earliest-deadline-first list scheduling.
        Availability: a HID step's h is usable LAT_STEP_H cycles after its last slot; a PROJ/ATTE/X
        result is usable LAT_RESULT cycles after its last slot. Deadlines come from an ideal chain in
        which every step issues as soon as its h dependency allows."""
        I, S, L = self.I, self.S, self.L
        order = {0: list(range(S)), 1: list(range(S - 1, -1, -1))}
        # ---- ops: name -> dict(d, op, src, t, rom, half, dest_t, layer, clr, nslots, deps[list of names], deadline)
        ops = {}

        f, m = self.f, self.m
        wf = {k: v[1] for k, v in m.q.items() if isinstance(v, tuple)}

        def add(name, **kw):
            ops[name] = dict(name=name, deps=[], **kw)
            return name

        def shift_hid(d, l):
            return f.pf - (wf[f"hh{l}{'_reverse' if d else ''}"] + f.hf)

        def shift_proj(dt, l):
            return f.pf - (wf[f"ih{l}{'_reverse' if dt else ''}"] + f.hf)

        def shift_x(d):
            return f.pf - (wf[f"ih0{'_reverse' if d else ''}"] + m.xf)

        shift_att = f.pf - (wf["attn"] + f.hf)
        for key, v in wf.items():
            if key.startswith(("hh", "ih", "attn")) and f.pf - (v + f.hf) < 0:
                raise SystemExit(f"format pf={f.pf} too small for tensor {key} (fraction {v}): alignment would truncate")

        for d in (0, 1):
            for t in range(S):
                add(f"X d{d} t{t}", d=d, op=OP_X, src=SRC_X, t=t, rom=self.slots[(d, "X")], half=0, dest_t=t, layer=0, clr=0, nslots=1, lat=LAT_RESULT, shift=shift_x(d))
        for l in range(L):
            for d in (0, 1):
                prev = None
                for t in order[d]:
                    first = prev is None
                    if first and l == 0:
                        # layer 0, first step: no recurrent term; the input term is in projection half 0
                        name = add(f"HID d{d} l{l} t{t}", d=d, op=OP_HID, src=SRC_ZERO, t=t, rom=self.slots[(d, "HID", l)][0], half=0, dest_t=t,
                                   layer=l, clr=1, nslots=1, lat=LAT_STEP_H, shift=shift_hid(d, l))
                        ops[name]["deps"].append(f"X d{d} t{t}")
                    elif first:
                        # first step of layer l: h = 0, so the matvec slot computes the late projection half directly
                        # (the other direction's output at t, available only now); the early half comes from the RAM
                        late = "PROJB" if d == 0 else "PROJF"
                        name = add(f"HID d{d} l{l} t{t}", d=d, op=OP_HID, src=SRC_OTH_T, t=t, rom=self.slots[(d, late, l)][0], half=d, dest_t=t,
                                   layer=l, clr=1, nslots=I, lat=LAT_STEP_H, shift=shift_proj(d, l))
                        ops[name]["deps"] += [f"PROJ dt{d} l{l} t{t} half{d}", f"HID d{1 - d} l{l - 1} t{t}"]
                    else:
                        name = add(f"HID d{d} l{l} t{t}", d=d, op=OP_HID, src=SRC_H, t=t, rom=self.slots[(d, "HID", l)][0], half=0, dest_t=t,
                                   layer=l, clr=0, nslots=I, lat=LAT_STEP_H, shift=shift_hid(d, l))
                        ops[name]["deps"] += ([f"X d{d} t{t}"] if l == 0 else [f"PROJ dt{d} l{l} t{t} half0", f"PROJ dt{d} l{l} t{t} half1"]) + [prev]
                    prev = name
                    if l + 1 < L:
                        for dt in (0, 1):
                            if dt != d and t == order[dt][0]:
                                continue            # fused into the first step of layer l+1 of direction dt
                            half = d
                            src = SRC_OWN_T if dt == d else SRC_OTH_T
                            wname = "PROJF" if d == 0 else "PROJB"
                            pn = add(f"PROJ dt{dt} l{l + 1} t{t} half{half}", d=dt, op=OP_PROJ, src=src, t=t, rom=self.slots[(dt, wname, l + 1)][0],
                                     half=half, dest_t=t, layer=l + 1, clr=0, nslots=I, lat=LAT_RESULT, shift=shift_proj(dt, l + 1))
                            ops[pn]["deps"].append(name)
                    else:
                        late = (d == 0 and t == S - 1) or (d == 1 and t == 0)
                        if late:
                            an = add(f"ATTEQ d{d} t{t}", d=d, op=OP_ATTQ, src=SRC_OWN_T, t=t, rom=self.slots[(d, "ATTEQ")][0], half=d, dest_t=t, layer=l, clr=0, nslots=I, lat=LAT_RESULT, shift=shift_att)
                        else:
                            an = add(f"ATTE d{d} t{t}", d=d, op=OP_ATTE, src=SRC_OWN_T, t=t, rom=self.slots[(d, "ATTE")][0], half=d, dest_t=t, layer=l, clr=0, nslots=I, lat=LAT_RESULT, shift=shift_att)
                        ops[an]["deps"].append(name)
        # ---- ideal chain times -> deadlines
        ideal = {}
        for d in (0, 1):
            c = LAT_RESULT + 1
            for l in range(L):
                for k, t in enumerate(order[d]):
                    n = 1 if k == 0 else I
                    ideal[f"HID d{d} l{l} t{t}"] = c
                    c += n + LAT_STEP_H
        # ops that read the per-timestep output store (own_t / oth_t) see a step's output one cycle after h itself
        for o in ops.values():
            if o["src"] in (SRC_OWN_T, SRC_OTH_T):
                o["extra"] = o.get("extra", 0) + 1
        for n, o in ops.items():
            if o["op"] == OP_HID:
                o["deadline"] = ideal[n]
            elif o["op"] == OP_PROJ:
                o["deadline"] = ideal[f"HID d{o['d']} l{o['layer']} t{o['t']}"] - LAT_RESULT
            elif o["op"] == OP_X:
                o["deadline"] = ideal[f"HID d{o['d']} l0 t{o['t']}"] - LAT_RESULT
            else:
                o["deadline"] = 10 ** 6 + (0 if o["op"] == OP_ATTQ else 1)   # tail work: lowest priority, ATTEQ first
        # ---- list scheduling, cycle by cycle, per direction
        ready_at = {}          # op name -> cycle its result is usable
        issued = {}            # op name -> cycle of first slot
        busy_until = {0: -1, 1: -1}
        pending = {0: [n for n, o in ops.items() if o["d"] == 0], 1: [n for n, o in ops.items() if o["d"] == 1]}
        sched = {0: [], 1: []}
        cycle = 0
        while pending[0] or pending[1]:
            progressed = False
            for d in (0, 1):
                if cycle <= busy_until[d] or not pending[d]:
                    continue
                cands = []
                for n in pending[d]:
                    o = ops[n]
                    if all(dep in ready_at and ready_at[dep] + o.get("extra", 0) <= cycle for dep in o["deps"]):
                        cands.append(n)
                if not cands:
                    continue
                n = min(cands, key=lambda n: (ops[n]["deadline"], n))
                o = ops[n]
                for k in range(o["nslots"]):
                    sched[d].append(dict(o, cycle=cycle + k, slot_idx=k, first=(k == 0), last=(k == o["nslots"] - 1)))
                busy_until[d] = cycle + o["nslots"] - 1
                ready_at[n] = cycle + o["nslots"] - 1 + o["lat"]
                issued[n] = cycle
                pending[d].remove(n)
                progressed = True
            cycle += 1
            if cycle >= 100000:
                for d in (0, 1):
                    for n in pending[d]:
                        missing = [dep for dep in ops[n]["deps"] if dep not in ready_at]
                        print("STUCK", n, "missing deps:", missing, "unknown:", [m for m in missing if m not in ops])
                raise AssertionError("scheduler stuck")
        # projection entries {direction, layer, t}: the second write adds to the first (which also carries the bias)
        for d in (0, 1):
            for l in range(1, L):
                for t in range(S):
                    halves = [n for n in (f"PROJ dt{d} l{l} t{t} half0", f"PROJ dt{d} l{l} t{t} half1") if n in ops]
                    halves.sort(key=lambda n: issued[n])
                    for i, n in enumerate(halves):
                        ops[n]["acc"] = int(i > 0)
        for r in sched[0] + sched[1]:
            r["acc"] = ops[r["name"]].get("acc", 0)
        att_last = max(ready_at[n] for n in ops if n.startswith("ATTE"))
        # attn_tail: q_ok (1) + usum (1) + u (1) + products (1) + tree (2) + softmax/output (10)
        self.total_cycles = att_last + 1 + 1 + 1 + 1 + 2 + 10
        self.sched = sched
        self.ops, self.ready_at, self.issued, self.ideal = ops, ready_at, issued, ideal
        self.h_ready = {k: v for k, v in ready_at.items() if k.startswith("HID")}
        return sched, self.total_cycles

    # ---------------------------------------------------------------- output files
    def write(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        m, f = self.m, self.f
        # per row-pair ROMs: one line per slot id: K DSP words (27b) then J*2 LUT weights (wb bits), MSB first
        wbits = f.wb
        for d in (0, 1):
            nslot = len(self.slot_names[d])
            for p in range(self.NRP):
                lines = []
                for sid in range(nslot):
                    blk = self.rom[d][sid]
                    word = 0
                    if isinstance(blk, tuple):                      # X slot: single weights in lanes 0 and 1 (w1 = 0)
                        wx = blk[1]
                        lanes = [pack_word(0, int(wx[2 * p]), wbits), pack_word(0, int(wx[2 * p + 1]), wbits)] + [0] * (self.K - 2)
                        for j in range(self.K):
                            word = (word << (2 * wbits)) | lanes[j]
                        word <<= 2 * self.J * wbits
                        width = 2 * self.K * wbits + 2 * self.J * wbits
                        lines.append(f"{word:0{(width + 3) // 4}X}")
                        continue
                    r0, r1 = blk[2 * p], blk[2 * p + 1]
                    for j in range(self.K):
                        word = (word << (2 * wbits)) | pack_word(int(r1[j]), int(r0[j]), wbits)
                    for j in range(self.J):
                        c = self.K + j
                        word = (word << wbits) | (int(r1[c]) & ((1 << wbits) - 1))
                        word = (word << wbits) | (int(r0[c]) & ((1 << wbits) - 1))
                    width = 2 * self.K * wbits + 2 * self.J * wbits
                    lines.append(f"{word:0{(width + 3) // 4}X}")
                (out / f"rom_d{d}_p{p}.mem").write_text("\n".join(lines) + "\n")
        # biases: one file per row-pair, 2L entries ordered {layer, half} (Q.pf, 24-bit)
        for d, sfx in ((0, ""), (1, "_reverse")):
            bl = [m.q[f"b{l}{sfx}"] for l in range(self.L)]
            for p in range(self.NRP):
                lines = [f"{int(bl[l][2 * p + half]) & 0xFFFFFF:06X}" for l in range(self.L) for half in (0, 1)]
                (out / f"bias_d{d}_p{p}.mem").write_text("\n".join(lines) + "\n")
        # tables
        t = m.t
        (out / "sig.mem").write_text("\n".join(f"{v:03X}" for v in t.sig) + "\n")
        (out / "tanh_pre.mem").write_text("\n".join(f"{v & 0x3FF:03X}" for v in t.tanh_pre) + "\n")
        (out / "tanh_cell.mem").write_text("\n".join(f"{v & 0x3FF:03X}" for v in t.tanh_cell) + "\n")
        (out / "exp.mem").write_text("\n".join(f"{v:05X}" for v in t.exp) + "\n")
        (out / "recip.mem").write_text("\n".join(f"{v:08X}" for v in t.recip) + "\n")
        # schedule
        for d in (0, 1):
            words = ["0"] * (self.total_cycles + 1)
            for r in self.sched[d]:
                words[r["cycle"]] = f"{encode_sched(1, r['op'], r['rom'] + r['slot_idx'], r['src'], r['t'], r['half'], r['dest_t'], r['last'], r['first'], r['layer'], r['clr'], r['shift'], r.get('acc', 0)):016X}"
            words = [w if w != "0" else "0" * 16 for w in words]
            (out / f"sched_d{d}.mem").write_text("\n".join(words) + "\n")
        # v (score) and fc weights for the tail, 2H each, two's complement WB_PROJ bits
        (out / "v.mem").write_text("\n".join(f"{int(x) & 0xFF:02X}" for x in m.q["v"][0]) + "\n")
        (out / "fc.mem").write_text("\n".join(f"{int(x) & 0xFF:02X}" for x in m.q["fc"][0]) + "\n")
        # attention bias (2H rows, Q.pf)
        (out / "attn_bias.mem").write_text("\n".join(f"{int(b) & 0xFFFFFF:06X}" for b in m.q["attn_b"]) + "\n")
        # params
        wf = {k: v[1] for k, v in m.q.items() if isinstance(v, tuple)}
        params = dict(model=m.man["name"], section=m.man["section"], H=self.H, L=self.L, S=self.S, R=self.R, NRP=self.NRP,
                      K=self.K, J=self.J, CPC=self.CPC, I=self.I, I2=self.I2, FIELD=self.FIELD, AW=AW,
                      fmt=f.name, WB=f.wb, WB_PROJ=f.wbp, HB=f.hb, HF=f.hf, CB=f.cb, CF=f.cf, GB=f.gb, PF=f.pf, IB=f.ib, CIB=f.cib, EB=f.eb, RB=f.rb,
                      XF=m.xf, NSLOT=self.n_slots, SCHED_LEN=self.total_cycles + 1, TOTAL_CYCLES=self.total_cycles,
                      LAT=dict(issue_to_p=LAT_ISSUE_TO_P, tree=LAT_TREE, pre=LAT_PRE, gate=LAT_GATE, cell=LAT_CELL, tanhc=LAT_TANHC, hmul=LAT_HMUL,
                               result=LAT_RESULT, step_h=LAT_STEP_H),
                      wfrac={k: v[1] for k, v in m.q.items() if isinstance(v, tuple)},
                      scaler=dict(mean_nm=m.mean, sd_nm=m.sd), fc_b=m.fc_b,
                      VF=wf["v"] + f.gb - 1, SF=wf["fc"] + f.hf, FC_B_FIXED=int(round(m.fc_b * 2 ** (wf["fc"] + f.hf))),
                      LRW=self.lrw, XSH0=-(f.pf - (wf["ih0"] + m.xf)), XSH1=-(f.pf - (wf["ih0_reverse"] + m.xf)),
                      slot_names={d: self.slot_names[d] for d in (0, 1)})
        (out / "params.json").write_text(json.dumps(params, indent=1))
        # schedule listing for humans
        with (out / "schedule.txt").open("w") as fh:
            for d in (0, 1):
                fh.write(f"== direction {d}\n")
                for r in sorted(self.sched[d], key=lambda r: r["cycle"]):
                    if r["first"]:
                        fh.write(f"  c{r['cycle']:4d}: {r['name']}  ({OP_NAMES[r['op']]}, src {SRC_NAMES[r['src']]}, rom {r['rom']})\n")
            fh.write(f"total cycles (issue of first X to y valid): {self.total_cycles}\n")
            for k in sorted(self.h_ready, key=lambda n: self.issued[n]):
                fh.write(f"  {k}: issued {self.issued[k]} (ideal {self.ideal[k]}), h ready {self.h_ready[k]}\n")

    def write_vectors(self, out: Path):
        m = self.m
        with (out / "vectors.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["target", "x_hex", "y_fixed_hex", "yf", "y_nm"])
            for t, xn, actual in m.windows():
                xi = [m.quant_input(v) for v in xn]
                y_fixed, yf, y_nm = m.forward(xi)
                w.writerow([t, " ".join(f"{v & 0xFFFFFF:06X}" for v in xi), f"{y_fixed & 0xFFFFFFFF:08X}", yf, f"{y_nm:.9f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="c2b")
    ap.add_argument("--format", default="fast", choices=sorted(qref.FORMATS))
    ap.add_argument("--k", type=int, default=11)
    ap.add_argument("--j", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    m = qref.Model(ROOT / "models" / a.model, qref.FORMATS[a.format])
    g = Gen(m, a.k, a.j)
    g.build_roms()
    g.build_schedule()
    out = a.out or ROOT / "build" / f"{a.model}_{a.format}_k{a.k}_j{a.j}"
    g.write(out)
    g.write_vectors(out)
    print(f"{out}: H {g.H} L {g.L} S {g.S} rows {g.R} row-pairs {g.NRP} K {g.K} J {g.J} -> {g.I} slots per H-matvec; "
          f"{g.n_slots} ROM slots; schedule {g.total_cycles} cycles")


if __name__ == "__main__":
    main()
