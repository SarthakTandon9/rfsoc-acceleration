"""Print the Vivado -generic list for a build directory's params.json (used by scripts/vivado/*.tcl)."""
import json, sys
p = json.load(open(sys.argv[1] + "/params.json"))
g = dict(H=p["H"], L=p["L"], S=p["S"], K=p["K"], J=p["J"], WB=p["WB"], NSLOT=p["NSLOT"], SCHED_LEN=p["SCHED_LEN"], XF=p["XF"], PF=p["PF"],
         GB=p["GB"], IB=p["IB"], CB=p["CB"], CF=p["CF"], CIB=p["CIB"], HB=p["HB"], HF=p["HF"], EB=p["EB"], RB=p["RB"], WBP=p["WB_PROJ"],
         VF=p["VF"], SF=p["SF"], FC_B=p["FC_B_FIXED"], LRW=p["LRW"], XSH0=p["XSH0"], XSH1=p["XSH1"])
print(" ".join(f"{k}={v}" for k, v in g.items()))
