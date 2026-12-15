from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import stats
import stats_common as sc


def clopper_pearson(k, n, level=0.95):
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def merge(d):
    out = {}
    for p in sorted(d.glob("mc_part_*.json"), key=lambda p: p.name):
        for arm, rows in json.load(open(p)).items():
            out.setdefault(arm, []).extend(rows)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--plan", default="r3h_plan.json")
    ap.add_argument("--out", default="mc_report.txt")
    a = ap.parse_args()
    plan = json.load(open(Path(__file__).resolve().parent / a.plan))
    delta = plan["delta"]
    d = Path(a.dir)
    data = merge(d)
    json.dump(data, open(d / "mc_common.json", "w"), indent=1)
    lines = [f"Large Monte Carlo evaluation, cells {plan['mc_cells'][0]}-{plan['mc_cells'][1]}, "
             f"{plan['episodes']} episodes per cell; delta = {100 * delta:g}%.",
             "Rate: task-pooled. CP: exact 95% interval treating tasks as independent. Boot: 95% "
             "percentile interval resampling seeds and cells (cells only for a rule).", ""]
    lines.append(f"{'arm':22s} {'tasks':>9} {'viol':>6} {'rate %':>8} {'CP 95% %':>19} {'boot 95% %':>19} "
                 f"{'seeds<=d pt/CP/boot':>20} {'mean ms':>8} {'p99 ms':>8}")
    mats = {}
    for arm, rows in data.items():
        v, n, cells = sc.count_matrices(rows)
        mats[arm] = (v, n)
        k, N = int(v.sum()), int(n.sum())
        lo, hi = clopper_pearson(k, N)
        _, blo, bhi = sc.bootstrap_rate(v, n)
        meet = sc.seeds_meeting(v, n, delta) if v.shape[0] > 1 else None
        ms = f"{meet['point']}/{meet['cp']}/{meet['boot']} of {v.shape[0]}" if meet else "rule"
        mean = np.mean([r["delivered"]["mean"] for r in rows])
        p99 = np.mean([r["delivered"]["p99"] for r in rows])
        lines.append(f"{arm:22s} {N:9d} {k:6d} {100 * k / N:8.4f} [{100 * lo:7.4f}, {100 * hi:7.4f}] "
                     f"[{100 * blo:7.4f}, {100 * bhi:7.4f}] {ms:>20} {mean:8.4f} {p99:8.4f}")
    if "FedPPO-QR" in mats:
        lines += ["", "FedPPO-QR minus arm (percentage points): pooled difference with its two-way "
                      "bootstrap interval, seeds worse, exact sign-flip p (descriptive)."]
        va, na = mats["FedPPO-QR"]
        for arm, (vb, nb) in mats.items():
            if arm == "FedPPO-QR":
                continue
            c = sc.compare_counts(va, na, vb, nb)
            if c is None:
                continue
            lines.append(f"  vs {arm:20s} {c['d']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]  "
                         f"worse in {c['worse']}/{c['S']}, p = {c['p']:.3f}")
        qr_lat = [r["delivered"]["mean"] for r in data["FedPPO-QR"]]
        for arm in data:
            if arm != "FedPPO-QR" and len(data[arm]) == 1:
                r = sc.paired_vs_reference(qr_lat, data[arm][0]["delivered"]["mean"])
                lines.append(f"  mean delivered latency vs {arm}: {r['mean']:+.4f} ms, higher in "
                             f"{r['worse']}/{r['S']} seeds, p = {r['p']:.3f}")
    txt = "\n".join(lines)
    print(txt)
    (d / a.out).write_text(txt + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
