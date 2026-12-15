from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import stats_common as sc

CODE = Path(__file__).resolve().parent
RULE = "Heuristic-deadline-n"
HYP = (("H1", "FedPPO-QR", RULE), ("H2", "FedPPO-QR", "FedPPO-Mean"), ("H3", "FedPPO-QR", "Local-QR"))
MARK_A, MARK_B = "<!-- prereg:start -->", "<!-- prereg:end -->"


def prereg_sha256(md_text):
    t = md_text.replace("\r\n", "\n")
    if MARK_A not in t or MARK_B not in t:
        return None
    body = t.split(MARK_A, 1)[1].split(MARK_B, 1)[0].strip()
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def rows_identical(files, arms):
    det, ok = {}, True
    for arm in arms:
        vals = {}
        for f in files:
            if Path(f).exists():
                d = json.load(open(f))
                if arm in d:
                    vals[str(f)] = json.dumps(d[arm], sort_keys=True)
        same = len(files) >= 2 and len(vals) == len(files) and len(set(vals.values())) == 1
        det[arm] = dict(files=sorted(vals), identical=same)
        ok &= same
    return ok, det


def mu_cap_rounds(ckpt, seeds, mu_max):
    out = {}
    for s in seeds:
        p = Path(ckpt) / f"curve_FedPPO-QR_{s}.json"
        if p.exists():
            mu = json.load(open(p)).get("mu_trace", [])
            out[s] = (int(sum(m >= mu_max for m in mu)), len(mu))
    return out


def criteria(data, delta, margin_pp, alpha, mu_caps):
    mats = {k: sc.count_matrices(r) for k, r in data.items() if r and "per_cell" in r[0]}
    res = {}
    tests = [(h, a, b, sc.compare_counts(*mats[a][:2], *mats[b][:2]) if a in mats and b in mats else None)
             for h, a, b in HYP]
    adj = sc.holm([t["p"] if t and np.isfinite(t["p"]) else 1.0 for *_, t in tests])
    res["C1"] = [dict(h=h, a=a, b=b, available=t is not None, holm_p=float(pa),
                      significant=bool(t is not None and pa < alpha), **(t or {}))
                 for (h, a, b, t), pa in zip(tests, adj)]
    if "FedPPO-QR" in mats and RULE in mats:
        t = sc.compare_counts(*mats["FedPPO-QR"][:2], *mats[RULE][:2])
        verdict = "non-inferior" if t["hi"] <= margin_pp else "non-inferiority not shown"
        if t["lo"] > 0:
            verdict += "; worse than the rule (lower bound > 0)"
        res["C2"] = dict(diff_pp=t["d"], lo=t["lo"], hi=t["hi"], margin_pp=margin_pp, verdict=verdict)
    else:
        res["C2"] = dict(verdict="not available")
    if "FedPPO-QR" in mats:
        v, n, _ = mats["FedPPO-QR"]
        m, lo, hi = sc.bootstrap_rate(v, n)
        sm = sc.seeds_meeting(v, n, delta)
        res["C3"] = dict(rate_pct=100 * m, lo_pct=100 * lo, hi_pct=100 * hi, seeds=int(v.shape[0]),
                         seeds_meeting_boot=sm["boot"], seeds_meeting_cp=sm["cp"], seeds_meeting_point=sm["point"],
                         arm_meets=bool(hi <= delta))
    else:
        res["C3"] = dict(arm_meets=False, verdict="not available")
    at_cap = [s for s, (c, r) in mu_caps.items() if r and c > r / 2]
    res["C4"] = dict(rounds_at_cap={str(s): list(x) for s, x in mu_caps.items()}, seeds_at_cap=at_cap,
                     wording="not available" if not mu_caps else
                     ("constrained (primal-dual)" if not at_cap else "fixed penalty mu = mu_max"))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/r3e")
    a = ap.parse_args()
    root = Path(a.root)
    plan = json.load(open(CODE / "lab_plan.json"))
    delta, margin, alpha = plan["delta"], plan["margin_pp"], plan["alpha"]
    h = prereg_sha256((CODE / "R3.md").read_text(encoding="utf-8"))
    hash_ok = h == plan["prereg_sha256"]
    id_main, det_main = rows_identical([root / d / "main_comparison_common.json" for d in ("tier0", "v3", "v1")], [RULE])
    id_xi = True
    det_xi = {}
    for x in plan["xi"]:
        ok, det = rows_identical([root / d / f"common_xi{x}.json" for d in ("tier0", "v3")], [RULE, "Heuristic-tuned-n"])
        id_xi &= ok
        det_xi[x] = det
    valid = hash_ok and id_main and id_xi
    v3p = root / "v3" / "main_comparison_common.json"
    if not v3p.exists():
        raise SystemExit(f"{v3p} is missing: run the v3_eval step first")
    data = json.load(open(v3p))
    mu_max = plan.get("mu_max", 50.0)
    seeds = list(range(len(data.get("FedPPO-QR", []))))
    res = criteria(data, delta, margin, alpha, mu_cap_rounds(root / "v3" / "ckpt", seeds, mu_max))

    L = [f"Confirmation report, selected variant {plan['selected_variant']} (pre-registered criteria of R3.md)",
         f"pre-registration sha256 {h}: {'matches' if hash_ok else 'DOES NOT MATCH'} lab_plan.json",
         f"rule rows identical (tier0, v3, v1): {'yes' if id_main else 'NO'}; xi files (tier0, v3): "
         f"{'yes' if id_xi else 'NO'}",
         "VALID" if valid else "INVALID: no claim may be drawn from this run", ""]
    L.append(f"C1  Holm over H1-H3, alpha {alpha:g} (sign-flip on per-seed differences, pp)")
    for t in res["C1"]:
        if not t["available"]:
            L.append(f"    {t['h']} {t['a']} - {t['b']}: not available")
            continue
        L.append(f"    {t['h']} {t['a']} - {t['b']}: {t['d']:+.4f} pp [{t['lo']:+.4f}, {t['hi']:+.4f}], "
                 f"{t['worse']}/{t['S']} seeds worse, p {t['p']:.4f}, Holm p {t['holm_p']:.4f}: "
                 f"{'significant' if t['significant'] else 'not significant'}")
    c2 = res["C2"]
    L.append(f"C2  non-inferiority to {RULE}, margin +{margin:g} pp: " +
             (f"{c2['diff_pp']:+.4f} pp [{c2['lo']:+.4f}, {c2['hi']:+.4f}] -> {c2['verdict']}"
              if "diff_pp" in c2 else c2["verdict"]))
    c3 = res["C3"]
    if "rate_pct" in c3:
        L.append(f"C3  meets delta = {100 * delta:g}%: pooled {c3['rate_pct']:.4f}% [{c3['lo_pct']:.4f}, "
                 f"{c3['hi_pct']:.4f}] -> arm {'meets' if c3['arm_meets'] else 'does not meet'} delta; seeds "
                 f"meeting by cell bootstrap {c3['seeds_meeting_boot']}/{c3['seeds']} (CP, not deciding: "
                 f"{c3['seeds_meeting_cp']}/{c3['seeds']})")
    else:
        L.append("C3  not available")
    c4 = res["C4"]
    L.append(f"C4  dual wording: {c4['wording']}; rounds at the cap per seed {c4['rounds_at_cap']}")
    L.append("C5  " + ("valid" if valid else "INVALID"))

    L.append(f"\nLatency (descriptive), per-seed delivered difference from {RULE}, ms")
    if RULE in data:
        ref = data[RULE][0]["delivered"]
        for arm in ("FedPPO-QR", "FedPPO-Mean", "Local-QR", "Centralized-QR", "FedPPO-QR-adaptive"):
            if arm in data:
                parts = []
                for key in ("mean", "p99"):
                    r = sc.paired_vs_reference([x["delivered"][key] for x in data[arm]], ref[key])
                    parts.append(f"{key} {r['mean']:+.4f} ({r['worse']}/{r['S']} worse, p {r['p']:.4f})")
                L.append(f"    {arm:22s}" + "; ".join(parts))
    v1p = root / "v1" / "main_comparison_common.json"
    if v1p.exists():
        d1 = json.load(open(v1p))
        if "FedPPO-QR" in d1 and RULE in d1:
            m1 = {k: sc.count_matrices(d1[k]) for k in ("FedPPO-QR", RULE)}
            r = sc.bootstrap_rate(*m1["FedPPO-QR"][:2])
            t = sc.compare_counts(*m1["FedPPO-QR"][:2], *m1[RULE][:2])
            L.append(f"\nV1 disclosure row (descriptive): FedPPO-QR {100 * r[0]:.4f}% [{100 * r[1]:.4f}, "
                     f"{100 * r[2]:.4f}]; minus rule {t['d']:+.4f} pp [{t['lo']:+.4f}, {t['hi']:+.4f}], "
                     f"{t['worse']}/{t['S']} seeds worse")
    t0 = root / "tier0" / "r3_stats_common.txt"
    L.append(f"\nTier 0 (r3d, joint control, uninformed start; descriptive): see {t0}")
    for f in sorted((root / "sanity_B" / "results").glob("sanity_check_B*.json")):
        d = json.load(open(f))
        L.append(f"Batch B {f.name} (descriptive): {'PASSED' if d['passed'] else 'FAILED'}, best static n* "
                 f"{d['n_star']} at {d['static_viol_total']:.4f}%, seeds "
                 + ", ".join(f"{r['seed']}: {r['viol_total']:.4f}% (median n {r['median_n']:.0f})" for r in d["rows"]))
    text = "\n".join(L) + "\n"
    print(text, end="")
    (root / "confirmation.txt").write_text(text, encoding="utf-8")
    json.dump(dict(valid=valid, prereg_sha256=h, prereg_match=hash_ok, identity=dict(main=det_main, xi=det_xi),
                   criteria=res), open(root / "confirmation.json", "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
