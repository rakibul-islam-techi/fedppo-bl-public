import json, sys, numpy as np
import os
sys.path.insert(0, os.environ.get("FEDPPO_CODE", "A:/fedppo-r3h"))
import stats_common as sc
R = os.environ.get("FEDPPO_RUNS", "A:/fedppo-r3h/runs/r3h")
def load(p): return json.load(open(f"{R}/{p}"))
def row_summary(rows, delta=1e-3):
    v, n, _ = sc.count_matrices(rows)
    pooled = 100 * v.sum() / n.sum()
    _, lo, hi = sc.bootstrap_rate(v, n)
    meet = sc.seeds_meeting(v, n, delta) if v.shape[0] > 1 else None
    f = lambda k, kk: float(np.mean([r[k][kk] for r in rows]))
    drop = 100 * sum(c["n_drop"] for r in rows for c in r["per_cell"]) / n.sum()
    return dict(rate=pooled, lo=100*lo, hi=100*hi, meet=(meet["point"], meet["cp"], meet["boot"]) if meet else None,
                dmean=f("delivered", "mean"), dp99=f("delivered", "p99"), amean=f("all_tasks", "mean"),
                med_n=float(np.median([r["median_n"] for r in rows])), drop=drop, late=pooled-drop,
                seedmed=[r["median_n"] for r in rows], iqr=[r["n_iqr"] for r in rows], S=v.shape[0], tasks=int(n.sum()))
out = {}
for point, f in (("B", "B/main_comparison_common.json"), ("A", "A/main_comparison_common.json"),
                 ("B_scratch", "B_scratch/main_comparison_common.json"),
                 ("B_xi3", "B/common_xi1e-3.json"), ("B_xi2", "B/common_xi1e-2.json")):
    d = load(f); out[point] = {}
    for arm, rows in d.items():
        if rows: out[point][arm] = row_summary(rows)
for point in ("B", "A"):
    out[f"{point}_mc"] = {arm: row_summary(rows) for arm, rows in load(f"{point}_mc/mc_common.json").items()}
for nm in ("-30", "-20", "-10"):
    for p in ("B", "A"):
        out[f"csi_{p}{nm}"] = {arm: row_summary(rows) for arm, rows in load(f"csi/{p}_nmse{nm}.json").items() if rows}
def cmp(point, a, b):
    d = load({"B": "B/main_comparison_common.json", "A": "A/main_comparison_common.json"}[point])
    va, na, _ = sc.count_matrices(d[a]); vb, nb, _ = sc.count_matrices(d[b])
    c = sc.compare_counts(va, na, vb, nb); return c
pairs = {}
for a, b in [("FedPPO-QR", "Heuristic-deadline-n"), ("FedPPO-QR", "FedPPO-Mean"), ("FedPPO-QR", "Local-QR"),
             ("FedPPO-QR", "Heuristic-adaptive-n"), ("FedPPO-QR-adaptive", "Heuristic-deadline-n"),
             ("Centralized-QR", "FedPPO-QR"), ("FedPPO-Mean", "Heuristic-deadline-n"), ("Local-QR", "Heuristic-deadline-n"),
             ("FedAvg-DDQN", "Heuristic-deadline-n"), ("OMA-deadline-n", "Heuristic-deadline-n")]:
    c = cmp("B", a, b)
    if c: pairs[f"{a} - {b}"] = {k: c[k] for k in ("d", "lo", "hi", "worse", "S", "p", "per_seed")}
out["pairs_B"] = pairs
out["pairs_A"] = {f"{a} - {b}": {k: c[k] for k in ("d", "lo", "hi", "worse", "S", "p", "per_seed")}
                  for a, b in [("FedPPO-QR", "Heuristic-deadline-n"), ("FedPPO-QR", "FedPPO-Mean"), ("OMA-deadline-n", "Heuristic-deadline-n")]
                  for c in [cmp("A", a, b)] if c}
for point in ("B", "A"):
    d = load(f"{point}/main_comparison_common.json"); ref = d["Heuristic-deadline-n"][0]
    out[f"lat_{point}"] = {arm: dict(mean=[r["delivered"]["mean"] - ref["delivered"]["mean"] for r in rows],
                                     p99=[r["delivered"]["p99"] - ref["delivered"]["p99"] for r in rows])
                           for arm, rows in d.items() if rows and len(rows) > 1}
tr = {}
for point in ("B", "A"):
    for arm in ("FedPPO-QR", "FedPPO-Mean", "Centralized-QR", "FedAvg-DDQN"):
        seeds = []
        for s in range(10):
            try: c = load(f"{point}/ckpt/curve_{arm}_{s}.json")
            except FileNotFoundError: continue
            v = np.array(c["viol_trace"], float); mu = np.array(c["mu_trace"], float)
            if v.size == 0 or len(c.get("std_n_trace") or []) == 0:
                continue
            seeds.append(dict(last10=100*float(v[-10:].mean()), cap=int((mu >= 50 - 1e-9).sum()), mu_end=float(mu[-1]),
                              std0=float(c["std_n_trace"][0]) if c["std_n_trace"][0] is not None else None,
                              std_end=float(c["std_n_trace"][-1]) if c["std_n_trace"][-1] is not None else None))
        if seeds: tr[f"{point}:{arm}"] = seeds
out["train"] = tr
out["sens"] = load("sens/sens_r3.json")
out["sanity"] = {k: load(f"sanity_B/results/{k}.json") for k in ("sanity_check_B_sm", "sanity_check_B_n600_sm", "sanity_check_B_ls-2_sm", "sanity_check_B_ls-2_n600_sm")}
json.dump(out, open("numbers.json", "w"), indent=1, default=float)
print("ok")
