from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

ARMS = ["FedPPO-QR", "FedPPO-Mean", "Heuristic-deadline-n", "OMA-deadline-n"]


def pooled(rows):
    v = sum(int(c["n_viol"]) for r in rows for c in r["per_cell"])
    t = sum(int(c["n_tasks"]) for r in rows for c in r["per_cell"])
    return 100.0 * v / t


def line(name, rows, delta_pct):
    per_seed = [r["viol_total"] for r in rows]
    meet = sum(v <= delta_pct for v in per_seed)
    mean = np.mean([r["delivered"]["mean"] for r in rows])
    p99 = np.mean([r["delivered"]["p99"] for r in rows])
    return (f"  {name:24s} {pooled(rows):9.4f} {min(per_seed):8.4f} {max(per_seed):8.4f} "
            f"{meet:3d}/{len(rows):<3d} {mean:8.4f} {p99:8.4f}")


def table(title, path, arms, delta_pct, out):
    d = json.load(open(path))
    out.append(f"\n{title}  ({Path(path).name})")
    out.append(f"  {'arm':24s} {'viol %':>9} {'min':>8} {'max':>8} {'<=d':>7} {'mean ms':>8} {'p99 ms':>8}")
    for a in arms:
        if a in d and d[a]:
            out.append(line(a, d[a], delta_pct))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base-B", required=True)
    ap.add_argument("--base-A", required=True)
    ap.add_argument("--plan", default="r3i_plan.json")
    a = ap.parse_args()
    plan = json.load(open(Path(__file__).resolve().parent / a.plan))
    dpct = 100.0 * plan["delta"]
    d = Path(a.dir)
    out = [f"r3i robustness report (descriptive; delta = {dpct:g}%). Rates pooled over all tasks of all "
           f"seeds; min/max over seeds; <=d counts seeds at or below delta; latencies of delivered tasks."]
    for point, base in (("B", a.base_B), ("A", a.base_A)):
        out.append(f"\n===== point {point} =====")
        table(f"[{point}] baseline (r3h)", base, ARMS, dpct, out)
        for s in plan["settings"]:
            p = d / "sens" / f"{point}_{s['tag']}.json"
            if p.exists():
                table(f"[{point}] {s['label']}", p, ARMS, dpct, out)
            else:
                out.append(f"\n[{point}] {s['label']}: missing {p.name}")
    fl = d / "fl" / "main_comparison_common.json"
    if fl.exists():
        out.append("\n===== federation (point B) =====")
        table("[B] full participation, B = 5 (r3h)", a.base_B, ["FedPPO-QR"], dpct, out)
        table("[B] partial participation and more clients", fl, ["FedPPO-QR-part3", "FedPPO-QR-B10"], dpct, out)
        base = json.load(open(a.base_B))["FedPPO-QR"]
        other = json.load(open(fl))
        for arm in ("FedPPO-QR-part3", "FedPPO-QR-B10"):
            if arm in other:
                dv = [o["viol_total"] - b["viol_total"] for o, b in zip(other[arm], base)]
                dm = [(o["delivered"]["mean"] - b["delivered"]["mean"]) for o, b in zip(other[arm], base)]
                out.append(f"  {arm} - FedPPO-QR per seed: violation {np.mean(dv):+.4f} pp "
                           f"(worse in {sum(x > 0 for x in dv)}/{len(dv)}), mean latency {np.mean(dm):+.4f} ms")
    txt = "\n".join(out)
    print(txt)
    (d / "r3i_report.txt").write_text(txt + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
