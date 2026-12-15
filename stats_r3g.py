from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import stats_common as sc

RULE = "Heuristic-deadline-n"


def is_rule(k):
    return k.startswith(("Heuristic", "OMA-"))


def common_report(data, hypotheses, delta=1e-3, margin_pp=0.05):
    mats = {k: sc.count_matrices(rows) for k, rows in data.items() if rows and "per_cell" in rows[0]}
    L = [f"{'arm':24s}{'seeds':>6s}{'rate %':>10s}{'95% CI %':>24s}{'tasks':>10s}"]
    for k, (v, n, _) in mats.items():
        m, lo, hi = sc.bootstrap_rate(v, n)
        L.append(f"{k:24s}{'-' if is_rule(k) else v.shape[0]:>6}{100 * m:10.3f}   "
                 f"[{100 * lo:8.3f}, {100 * hi:8.3f}]{int(n.sum()):10d}")
    L.append(f"\nseeds meeting delta = {100 * delta:g}% (point / Clopper-Pearson / cell bootstrap)")
    for k, (v, n, _) in mats.items():
        if not is_rule(k):
            r = sc.seeds_meeting(v, n, delta)
            L.append(f"{k:24s}{r['point']:4d}{r['cp']:4d}{r['boot']:4d}  of {v.shape[0]}")
    ps, txt = [], []
    for h, a, b in hypotheses:
        if a not in mats or (b != "delta" and b not in mats):
            ps.append(1.0); txt.append((h, f"{a} - {b}: not available"))
        elif b == "delta":
            ar = sc.absolute_reliability(*mats[a][:2], delta)
            ps.append(ar["p"])
            txt.append((h, f"{a} meets delta = {100 * delta:g}% (absolute): pooled {100 * ar['pooled']:.4f}%, "
                           f"one-sided 95% two-way bootstrap bound {100 * ar['upper']:.4f}%, seeds below delta "
                           f"{sum(x <= delta for x in ar['per_seed'])}/{ar['S']}, one-sided sign-flip p {ar['p']:.4f}"))
        elif b == RULE:
            ni = sc.noninferiority(*mats[a][:2], *mats[b][:2], margin_pp)
            ps.append(ni["p_ni"])
            txt.append((h, f"{a} - {b} (relative, margin +{margin_pp:g} pp): {ni['d']:+.4f} pp [{ni['lo']:+.4f}, "
                           f"{ni['hi']:+.4f}], worse {ni['worse']}/{ni['S']}, "
                           f"{'non-inferior' if ni['non_inferior'] else 'non-inferiority not shown'}, "
                           f"one-sided sign-flip p {ni['p_ni']:.4f}"))
        else:
            r = sc.compare_counts(*mats[a][:2], *mats[b][:2])
            ps.append(r["p"] if np.isfinite(r["p"]) else 1.0)
            txt.append((h, f"{a} - {b}: {r['d']:+.4f} pp [{r['lo']:+.4f}, {r['hi']:+.4f}], worse "
                           f"{r['worse']}/{r['S']}, two-sided sign-flip p {r['p']:.4f}"))
    adj = sc.holm([x if np.isfinite(x) else 1.0 for x in ps])
    L.append(f"\nhypotheses, Holm over {len(ps)}; greedy policies on held-out cells, training rollouts not used")
    for (h, t), pa in zip(txt, adj):
        L.append(f"{h:5s}{t}; Holm p {pa:.4f}")
    if RULE in data:
        L.append(f"\ndelivered latency minus {RULE}, ms (descriptive): mean, k worse, p; p99, k worse, p")
        ref = data[RULE][0]["delivered"]
        for k, rows in data.items():
            if is_rule(k) or k not in mats:
                continue
            cols = []
            for key in ("mean", "p99"):
                r = sc.paired_vs_reference([x["delivered"][key] for x in rows], ref[key])
                cols.append(f"{r['mean']:9.4f} {r['worse']}/{r['S']} {r['p']:.4f}")
            L.append(f"{k:24s}{'   '.join(cols)}")
    return "\n".join(L) + "\n"


def csi_report(folder, plan):
    L = [f"{'point':6s}{'NMSE dB':>8s}  {'arm':24s}{'rate %':>9s}{'95% CI %':>22s}"]
    for point in ("B", "A"):
        for db in plan["nmse_db"]:
            p = Path(folder) / f"{point}_nmse{db}.json"
            if not p.exists():
                L.append(f"{point:6s}{db:8d}  missing {p.name}")
                continue
            data = json.load(open(p))
            for k, rows in data.items():
                if not rows or "per_cell" not in rows[0]:
                    continue
                v, n, _ = sc.count_matrices(rows)
                m, lo, hi = sc.bootstrap_rate(v, n)
                L.append(f"{point:6s}{db:8d}  {k:24s}{100 * m:9.3f}  [{100 * lo:7.3f}, {100 * hi:7.3f}]")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--common", default=None)
    ap.add_argument("--csi", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="r3g_plan.json", help="plan file next to this script")
    a = ap.parse_args()
    plan = json.load(open(Path(__file__).resolve().parent / a.plan))
    if a.common:
        text = common_report(json.load(open(a.common)), plan["hypotheses"], plan["delta"], plan.get("margin_pp", 0.05))
    else:
        text = csi_report(a.csi, plan)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
