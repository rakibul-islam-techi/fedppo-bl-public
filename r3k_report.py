from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import stats_common as sc

RULE = "Heuristic-deadline-n"


def load(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else {}


def load_parts(d, pattern):
    out = {}
    for f in sorted(Path(d).glob(pattern)):
        for arm, rows in json.load(open(f)).items():
            out.setdefault(arm, []).extend(rows)
    return out


def counts(rows):
    v = np.array([[c["n_viol"] for c in r["per_cell"]] for r in rows], float)
    n = np.array([[c["n_tasks"] for c in r["per_cell"]] for r in rows], float)
    return v, n


def summary(rows, delta):
    v, n = counts(rows)
    rate, lo, hi = (100 * x for x in sc.bootstrap_rate(v, n))
    res = dict(rate=rate, lo=lo, hi=hi, viol=int(v.sum()), tasks=int(n.sum()),
               mean=float(np.mean([r["delivered"]["mean"] for r in rows])),
               p99=float(np.mean([r["delivered"]["p99"] for r in rows])),
               all_mean=float(np.mean([r["all_tasks"]["mean"] for r in rows])))
    if len(rows) > 1:
        m = sc.seeds_meeting(v, n, delta)
        res["seeds"] = f"{m['point']}/{m['cp']}/{m['boot']}"
    return res


def contrast(a, b):
    va, na = counts(a)
    vb, nb = counts(b)
    c = sc.compare_counts(va, na, vb, nb)
    if c is None:
        return None
    lat = [ra["delivered"]["mean"] - rb["delivered"]["mean"] for ra, rb in zip(a, b)] if len(b) == len(a) else []
    return dict(mean=c["d"], lo=c["lo"], hi=c["hi"], worse=c["worse"], S=c["S"], p=c["p"],
                dmean_ms=float(np.mean(lat)) if lat else None)


def fmt_sum(name, s):
    seeds = s.get("seeds", "-")
    return (f"  {name:22s} {s['rate']:8.4f} [{s['lo']:.4f}, {s['hi']:.4f}] {s['viol']:7d}/{s['tasks']:<9d} "
            f"{seeds:>8s} {s['mean']:8.4f} {s['p99']:8.4f} {s['all_mean']:8.4f}")


def fmt_con(name, c):
    if c is None:
        return f"  {name:44s} (cannot pair)"
    dm = "" if c["dmean_ms"] is None else f"  dmean {1000 * c['dmean_ms']:+.2f} us"
    return (f"  {name:44s} {c['mean']:+.4f} pp [{c['lo']:+.4f}, {c['hi']:+.4f}]  worse {c['worse']}/{c['S']}"
            f"  p {c['p']:.3f}{dm}")


HEAD = (f"  {'arm':22s} {'rate %':>8} {'95% interval':>18} {'viol/tasks':>17} {'seeds':>8} {'mean ms':>8} "
        f"{'p99 ms':>8} {'all ms':>8}")


def factorial_block(title, base, new, delta, out, js, key):
    arms = {"QR (quantile, weight)": base.get("FedPPO-QR"), "QR-noweight (quantile, no weight)":
            new.get("FedPPO-QR-noweight"), "Mean-weight (scalar, weight)": new.get("FedPPO-Mean-weight"),
            "Mean (scalar, no weight)": base.get("FedPPO-Mean")}
    out.append(f"\n{title}\n{HEAD}")
    js[key] = {"arms": {}, "contrasts": {}}
    for name, rows in arms.items():
        if rows:
            s = summary(rows, delta)
            js[key]["arms"][name] = s
            out.append(fmt_sum(name.split(" ")[0], s))
        else:
            out.append(f"  {name}: missing")
    if base.get(RULE):
        s = summary(base[RULE], delta)
        js[key]["arms"]["Deadline rule"] = s
        out.append(fmt_sum("Deadline rule", s))
    pairs = [("weight | quantile critic: QR - QR-noweight", "FedPPO-QR", base, "FedPPO-QR-noweight", new),
             ("weight | scalar critic: Mean-weight - Mean", "FedPPO-Mean-weight", new, "FedPPO-Mean", base),
             ("critic | weight: QR - Mean-weight", "FedPPO-QR", base, "FedPPO-Mean-weight", new),
             ("critic | no weight: QR-noweight - Mean", "FedPPO-QR-noweight", new, "FedPPO-Mean", base),
             ("both (H2): QR - Mean", "FedPPO-QR", base, "FedPPO-Mean", base)]
    out.append("  paired differences (descriptive, unadjusted):")
    for name, a, da, b, db in pairs:
        if da.get(a) and db.get(b):
            c = contrast(da[a], db[b])
            js[key]["contrasts"][name] = c
            out.append(fmt_con(name, c))
        else:
            out.append(f"  {name}: missing arm")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--r3h", required=True)
    ap.add_argument("--plan", default="r3k_plan.json")
    a = ap.parse_args()
    plan = json.load(open(Path(__file__).resolve().parent / a.plan))
    delta = plan["delta"]
    d, r3h = Path(a.dir), Path(a.r3h)
    out = [f"r3k report (post-hoc, descriptive; delta = {100 * delta:g}%). Columns: pooled rate, bootstrap "
           f"interval, violations/tasks, seeds meeting delta (pooled/CP/bootstrap), delivered mean and p99, "
           f"mean over all tasks with drops censored."]
    js = {}
    for pt, name in (("B", "short processing"), ("A", "NR processing")):
        factorial_block(f"===== factorial, {name}, common cells =====", load(r3h / pt / "main_comparison_common.json"),
                        load(d / f"fac_{pt}" / "factorial_common.json"), delta, out, js, f"factorial_{pt}")
    factorial_block("===== factorial, short processing, 100 further cells =====",
                    load_parts(r3h / "B_mc", "mc_part_seed*.json"), load_parts(d / "fac_B", "mc_part_seed*.json"),
                    delta, out, js, "factorial_B_mc")
    for s in plan["stage"]:
        sd = d / f"stage_{s['tag']}"
        new, base = load(sd / "stage_common.json"), load(sd / "base_common.json")
        key = f"stage_{s['tag']}"
        js[key] = {"arms": {}, "contrasts": {}}
        out.append(f"\n===== {s['label']} (common cells) =====\n{HEAD}")
        for arm, rows in (("QR retrained", new.get("FedPPO-QR-stage")), ("QR (r3h weights)", base.get("FedPPO-QR")),
                          ("Deadline rule", base.get(RULE)), ("OMA rule", base.get("OMA-deadline-n"))):
            if rows:
                sm = summary(rows, delta)
                js[key]["arms"][arm] = sm
                out.append(fmt_sum(arm, sm))
        if new.get("FedPPO-QR-stage") and base.get("FedPPO-QR"):
            c = contrast(new["FedPPO-QR-stage"], base["FedPPO-QR"])
            js[key]["contrasts"]["retrained - r3h weights"] = c
            out.append(fmt_con("retrained - r3h weights", c))
        if new.get("FedPPO-QR-stage") and base.get(RULE):
            c = contrast(new["FedPPO-QR-stage"], base[RULE])
            js[key]["contrasts"]["retrained - deadline rule"] = c
            out.append(fmt_con("retrained - deadline rule", c))
    for pt, name in (("B", "short processing"), ("A", "NR processing")):
        base = load(r3h / pt / "main_comparison_common.json")
        for s in plan["model_eval"]:
            res = load(d / "model" / f"{pt}_{s['tag']}.json")
            key = f"model_{pt}_{s['tag']}"
            js[key] = {"arms": {}, "baseline": {}}
            out.append(f"\n===== {name}: {s['label']} (common cells, r3h weights) =====\n{HEAD}")
            for arm in plan["model_eval_arms"]:
                if res.get(arm):
                    sm = summary(res[arm], delta)
                    js[key]["arms"][arm] = sm
                    out.append(fmt_sum(arm, sm))
                if base.get(arm):
                    js[key]["baseline"][arm] = summary(base[arm], delta)
                    out.append(fmt_sum("  (principal model)", js[key]["baseline"][arm]))
    (d / "r3k_report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    json.dump(js, open(d / "r3k_report.json", "w"), indent=2)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
