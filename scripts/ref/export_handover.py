"""Export one section of the six-emitter handover into models/<name>/: float32 weight CSVs (one
file per tensor, C row-major), manifest.json (hyperparameters, scaler in nm, tensor shapes,
checkpoint hash) and the fixtures (observations_nm.npy, rolling/validation predictions). Needs
torch and the handover's model_definition.py. Verifies strict loading and the archived test values."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HANDOVER = ROOT.parent / "BiLSTM - Yuheng" / "six_emitter_attention_bilstm_handover"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="C2_500us/section_029")
    ap.add_argument("--name", default="c2b")
    a = ap.parse_args()
    sys.path.insert(0, str(HANDOVER))
    from model_definition import AttentionBiLSTMModel
    src = HANDOVER / a.section
    out = ROOT / "models" / a.name
    out.mkdir(parents=True, exist_ok=True)
    saved = torch.load(src / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    p = saved["best"]["params"]
    cfg = json.loads((src / "best_config.json").read_text())
    model = AttentionBiLSTMModel(1, p["hidden"], p["layers"], p["dropout"])
    model.load_state_dict(saved["state"], strict=True)
    model.eval()
    shapes = {}
    for k, v in saved["state"].items():
        arr = v.detach().cpu().numpy().astype(np.float32)
        shapes[k] = list(arr.shape)
        np.savetxt(out / f"{k}.csv", arr.reshape(arr.shape[0], -1), delimiter=",", fmt="%.9e")
    for f in ("observations_nm.npy", "rolling_predictions.csv", "validation_predictions.csv", "selection_seal.json", "best_config.json"):
        shutil.copy(src / f, out / f)
    # replay check against the archived test values
    obs = np.load(src / "observations_nm.npy")
    mean, sd, L = cfg["scaler_mean_nm"], cfg["scaler_std_nm"], p["seq_len"]
    worst = 0.0
    with torch.no_grad():
        for r in csv.DictReader((src / "rolling_predictions.csv").open()):
            t = int(r["local_target"])
            x = torch.tensor(((obs[t - 1 - L:t - 1] - mean) / sd).astype(np.float32)).reshape(1, L, 1)
            y = float(model(x)[0]) * sd + mean
            worst = max(worst, abs(y - float(r["BiLSTM_nm"])))
    man = dict(name=a.name, section=a.section, hidden=p["hidden"], layers=p["layers"], seq_len=p["seq_len"],
               dropout=p["dropout"], scaler_mean_nm=mean, scaler_std_nm=sd, n_parameters=cfg["n_parameters"],
               tensors=shapes, checkpoint_sha256=hashlib.sha256((src / "best_checkpoint.pt").read_bytes()).hexdigest(),
               replay_max_abs_diff_nm=worst, frames=dict(train=[1, 72], validation=[73, 81], test=[82, 90]))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"exported {a.section} -> {out}: hidden {p['hidden']} layers {p['layers']} seq {p['seq_len']}, replay vs archived {worst:.2e} nm")


if __name__ == "__main__":
    main()
