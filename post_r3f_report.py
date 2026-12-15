from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

import stats_common as sc
from sanity_check import b_suffix

RULE = "Heuristic-deadline-n"
CEN = "Centralized-QR"


def curves(ckpt, key, seeds, mu_max):
    out = {}
    for s in seeds:
        p = Path(ckpt) / f"curve_{key}_{s}.json"
        if p.exists():
            d = json.load(open(p))
            mu, v = d.get("mu_trace", []), d.get("viol_trace", [])
            out[s] = dict(cap=int(sum(m >= mu_max for m in mu)), rounds=len(mu),
                          viol_last10=float(np.mean(v[-10:])) if v else float("nan"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3e", required=True)
    ap.add_argument("--r3f", required=True)
    ap.add_argument("--quick", action="store_true", help="smoke run: the rule identity is not required")
    a = ap.parse_args()
    r3e, r3f = Path(a.r3e), Path(a.r3f)
    here = Path(__file__).resolve().parent
    plan = json.load(open(here / "r3f_plan.json"))
    delta, mu_max = plan["delta"], plan["mu_max"]
    E = json.load(open(r3e / "v3" / "main_comparison_common.json"))
    F = json.load(open(r3f / "cen_sm" / "main_comparison_common.json"))
    L, J = [], {}

    same_rule = json.dumps(E.get(RULE), sort_keys=True) == json.dumps(F.get(RULE), sort_keys=True)
    valid = same_rule or a.quick
    J["rule_identical"] = same_rule
    L.append("r3f report: post-hoc correction of the pooled arms (R3.md, entry of 1 Dec 2026)")
    L.append(f"r3f block sha256 {plan['r3f_block_sha256']}")
    L.append(f"rule row of r3f identical to r3e: {'yes' if same_rule else 'NO'}"
             + ("  (quick run, not required)" if a.quick and not same_rule else ""))
    L.append("VALID" if valid else "INVALID: the r3f evaluation does not reproduce the r3e rule row")

    arms = {"Centralized-QR r3e (48 steps/round)": E[CEN],
            "Centralized-QR r3f (12 steps/round)": F[CEN],
            "FedPPO-QR r3e": E["FedPPO-QR"], RULE: F[RULE]}
    mats = {k: sc.count_matrices(rows) for k, rows in arms.items()}
    L.append("\n=== Common cells, task-pooled total violation rate (drops included) ===")
    L.append(f"{'arm':40s}{'rate %':>10s}{'95% CI %':>24s}{'seeds meeting delta (point/CP/boot)':>38s}")
    J["rates"] = {}
    for k, (v, n, _) in mats.items():
        m, lo, hi = sc.bootstrap_rate(v, n)
        meet = "-" if k == RULE else "{point}/{cp}/{boot} of {S}".format(S=v.shape[0], **sc.seeds_meeting(v, n, delta))
        L.append(f"{k:40s}{100 * m:10.3f}   [{100 * lo:8.3f}, {100 * hi:8.3f}]{meet:>38s}")
        J["rates"][k] = dict(rate=m, lo=lo, hi=hi)

    L.append("\n=== Per-seed differences, descriptive and unadjusted (pp; exact two-sided sign-flip test) ===")
    L.append(f"{'comparison':62s}{'diff pp':>9s}{'95% CI pp':>22s}{'k worse':>9s}{'p':>9s}")
    J["diffs"] = {}
    for a_, b_ in (("Centralized-QR r3f (12 steps/round)", RULE),
                   ("Centralized-QR r3f (12 steps/round)", "FedPPO-QR r3e"),
                   ("Centralized-QR r3e (48 steps/round)", RULE)):
        r = sc.compare_counts(*mats[a_][:2], *mats[b_][:2])
        if r is None:
            L.append(f"{a_ + ' - ' + b_:62s}  not available (seeds not paired)")
            continue
        L.append(f"{a_ + ' - ' + b_:62s}{r['d']:9.3f}   [{r['lo']:8.3f}, {r['hi']:8.3f}]"
                 f"{str(r['worse']) + '/' + str(r['S']):>9s}{r['p']:9.4f}")
        J["diffs"][f"{a_} - {b_}"] = r

    L.append(f"\n=== Latency, descriptive: per-seed delivered difference from {RULE}, ms ===")
    ref = F[RULE][0]["delivered"]
    J["latency"] = {}
    for k in ("Centralized-QR r3e (48 steps/round)", "Centralized-QR r3f (12 steps/round)", "FedPPO-QR r3e"):
        cols = []
        for key in ("mean", "p99"):
            r = sc.paired_vs_reference([x["delivered"][key] for x in arms[k]], ref[key])
            cols.append(f"{key} {r['mean']:+.4f} ({r['worse']}/{r['S']} worse, p {r['p']:.4f})")
            J["latency"][f"{k} {key}"] = r
        L.append(f"{k:40s}" + "; ".join(cols))

    L.append(f"\n=== Training: rounds with mu at the cap {mu_max:g}, and rollout violation of the last 10 rounds ===")
    seeds = range(plan["seeds"])
    ce = curves(r3e / "v3" / "ckpt", CEN, seeds, mu_max)
    cf = curves(r3f / "cen_sm" / "ckpt", CEN, seeds, mu_max)
    J["training"] = dict(r3e=ce, r3f=cf)
    L.append(f"{'seed':>4s}{'r3e cap':>10s}{'r3e last10 %':>14s}{'r3f cap':>10s}{'r3f last10 %':>14s}")
    for s in seeds:
        e, f = ce.get(s), cf.get(s)
        fe = f"{e['cap']:>6d}/{e['rounds']:<3d}{100 * e['viol_last10']:14.3f}" if e else f"{'-':>10s}{'-':>14s}"
        ff = f"{f['cap']:>6d}/{f['rounds']:<3d}{100 * f['viol_last10']:14.3f}" if f else f"{'-':>10s}{'-':>14s}"
        L.append(f"{s:4d}{fe}{ff}")
    L.append(f"seeds with any round at the cap: r3e {sum(x['cap'] > 0 for x in ce.values())}/{len(ce)}, "
             f"r3f {sum(x['cap'] > 0 for x in cf.values())}/{len(cf)}")

    L.append("\n=== Batch B at point B (tuning cells 11100-11109), pass: every seed within +0.05 pp of best static n_k ===")
    J["batch_b"] = {}
    for ls in plan["batch_b_log_std_n"]:
        for tag, folder, suf in (("r3e", r3e / "sanity_B" / "results", b_suffix(ls)),
                                 ("r3f", r3f / "sanity_B_sm" / "results", b_suffix(ls) + "_sm")):
            p = folder / f"sanity_check_B{suf}.json"
            if not p.exists():
                L.append(f"log std {ls:g} {tag}: {p.name} missing")
                continue
            d = json.load(open(p))
            rows = "; ".join(f"seed {r['seed']}: {r['viol_total']:.4f}% (median n {r['median_n']:.0f})"
                             for r in d["rows"])
            L.append(f"log std {ls:g} {tag} {'(48 steps)' if tag == 'r3e' else '(12 steps)'}: "
                     f"{'PASSED' if d['passed'] else 'FAILED'}, best static n* {d['n_star']} at "
                     f"{d['static_viol_total']:.4f}%; {rows}")
            J["batch_b"][f"{tag} ls{ls:g}"] = dict(passed=d["passed"], n_star=d["n_star"],
                                                   static=d["static_viol_total"], rows=d["rows"])
    L.append("\nThe r3e rows and the pre-registered verdict (C1-C5) are unchanged; every r3f row is post hoc.")
    J["valid"] = valid
    text = "\n".join(L) + "\n"
    (r3f / "r3f_report.txt").write_text(text, encoding="utf-8")
    json.dump(J, open(r3f / "r3f_report.json", "w"), indent=2, default=float)
    print(text, end="")
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
