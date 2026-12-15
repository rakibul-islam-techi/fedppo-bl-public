import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

os.environ["FEDPPO_MODEL"] = "r3"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FLOORS = (1e-6, 1e-5, 1e-4, 1e-3)
NR_GRID = (288, 864, 1728)
TMAX_A = (0.5e-3, 0.6e-3, 0.7e-3, 0.8e-3, 1.0e-3)
COMMON = list(range(10))
MC_CHUNKS = [list(range(100 + 10 * j, 110 + 10 * j)) for j in range(10)]


def _cfg(point, tmax=None, oma=False):
    from config import full_config, nr_point_overrides
    cfg = full_config()
    if point == "A":
        cfg = dataclasses.replace(cfg, **(nr_point_overrides() if tmax is None else nr_point_overrides(tmax)))
    if oma:
        cfg = dataclasses.replace(cfg, access="oma")
    return cfg


def _job(job):
    import numpy as np
    from evaluate_arms import evaluate
    from rl import heuristic_fixed_n_action, heuristic_deadline_n_action
    kind = job[0]
    if kind == "floor":
        _, point, floor, cells = job
        cfg = _cfg(point)
        fn = lambda e, s, df: heuristic_deadline_n_action(e, cfg, pv_floor=floor)
        r = evaluate(fn, cfg, 0, 30, cells)
        return job, dict(per_cell=r["per_cell"], n_tasks=r["n_tasks"], viol_total=r["viol_total"],
                         mean=r["delivered"]["mean"], p99=r["delivered"]["p99"],
                         all_tasks_mean=r["all_tasks"]["mean"], median_n=r.get("median_n"))
    if kind in ("grid", "gridxi"):
        _, par, nk = job
        cfg = _cfg("A", par) if kind == "grid" else dataclasses.replace(_cfg("A"), sic_residual=par)
        fn = lambda e, s, df: heuristic_fixed_n_action(e, cfg, nk)
        r = evaluate(fn, cfg, 0, 50, COMMON)
        return job, dict(viol_total=r["viol_total"], drop_rate=r["drop_rate"],
                         late=r["viol_total"] - r["drop_rate"], n_tasks=r["n_tasks"])
    if kind == "oma":
        _, point = job
        from sim_core import AerialEdgeEnv, oma_airtime_uses
        cfg = _cfg(point, oma=True)
        uses, air = [], []
        for cell in COMMON:
            env = AerialEdgeEnv(cfg, 0, 10_000 + 100 + cell)
            for _ in range(30):
                env.reset()
                for _ in range(cfg.steps_per_episode):
                    _, _, _, info = env.step(heuristic_deadline_n_action(env, cfg))
                    n = env.n_dev
                    na = oma_airtime_uses(np.asarray(info["n_block"][:n], float), n, cfg)
                    uses.extend(list(na / n)); air.extend(list(na))
        return job, dict(median_uses_per_device=float(np.median(uses)),
                         iqr_uses_per_device=[float(np.percentile(uses, 25)), float(np.percentile(uses, 75))],
                         median_airtime_uses=float(np.median(air)))
    raise ValueError(kind)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=str(Path("runs") / "r3j"))
    ap.add_argument("--quick", action="store_true", help="smoke test: one cell, one floor")
    ap.add_argument("--xi-grid", action="store_true", help="only the xi rows of check 2, merged into r3j.json")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.xi_grid:
        import multiprocessing as mp
        jobs = [("gridxi", xi, nk) for xi in (1e-3, 1e-2) for nk in NR_GRID]
        jobs += [("floor", p, 1e-3, COMMON) for p in ("B", "A")]
        with mp.get_context("spawn").Pool(max(1, a.workers)) as pool:
            res = pool.map(_job, jobs, chunksize=1)
        f = out / "r3j.json"
        d = json.load(open(f))
        for job, r in res:
            if job[0] == "floor":
                d.setdefault("floor_1e-3_table_rows", {})[job[1]] = dict(
                    viol_total=r["viol_total"], all_tasks_mean_ms=r["all_tasks_mean"],
                    delivered_p99_ms=r["p99"], median_n=r["median_n"])
                print(f"  floor 1e-3 {job[1]}: {r['viol_total']:.4f}%  all-task mean {r['all_tasks_mean']:.4f}  "
                      f"p99 {r['p99']:.4f}  median n {r['median_n']}")
                continue
            d["nr_grid_A"].setdefault(f"T_max 0.7 ms, xi {job[1]:g}", {})[f"fixed n={job[2]}"] = r
        json.dump(d, open(f, "w"), indent=1)
        for job, r in res:
            if job[0] == "floor":
                continue
            print(f"  xi {job[1]:g}  fixed n={job[2]:5d} {r['viol_total']:8.4f} {r['drop_rate']:8.4f} {r['late']:8.4f}")
        print(f"merged into {f}")
        return 0
    jobs = []
    if a.quick:
        jobs = [("floor", "B", 1e-6, [0]), ("grid", 0.7e-3, 864), ("oma", "B")]
    else:
        for point in ("B", "A"):
            for fl in FLOORS:
                jobs.append(("floor", point, fl, COMMON))
                jobs += [("floor", point, fl, ch) for ch in MC_CHUNKS]
        jobs += [("grid", t, nk) for t in TMAX_A for nk in NR_GRID]
        jobs += [("oma", "B"), ("oma", "A")]
    t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(max(1, a.workers)) as pool:
        res = pool.map(_job, jobs, chunksize=1)

    floor = {}
    grid, oma = {}, {}
    for job, r in res:
        if job[0] == "floor":
            _, point, fl, cells = job
            key = "mc" if cells[0] >= 100 else "common"
            d = floor.setdefault(point, {}).setdefault(f"{fl:g}", {}).setdefault(key, dict(per_cell=[], parts=[]))
            d["per_cell"] += r["per_cell"]
            d["parts"].append(dict(n_tasks=r["n_tasks"], mean=r["mean"], p99=r["p99"]))
        elif job[0] == "grid":
            grid.setdefault(f"T_max {1e3 * job[1]:g} ms", {})[f"fixed n={job[2]}"] = r
        else:
            oma[job[1]] = r
    for point in floor:
        for fl in floor[point]:
            for key, d in floor[point][fl].items():
                v = sum(c["n_viol"] for c in d["per_cell"]); n = sum(c["n_tasks"] for c in d["per_cell"])
                w = [p["n_tasks"] for p in d["parts"]]
                d["n_viol"], d["n_tasks"], d["viol_total"] = v, n, 100.0 * v / n
                d["mean_delivered_ms"] = sum(p["mean"] * k for p, k in zip(d["parts"], w)) / sum(w)
                if len(d["parts"]) == 1:
                    d["p99_delivered_ms"] = d["parts"][0]["p99"]
    res_json = dict(note="post-hoc, descriptive; not part of the r3h or r3i registration",
                    floor_sweep=floor, nr_grid_A=grid, oma_uses=oma, minutes=(time.time() - t0) / 60)
    json.dump(res_json, open(out / "r3j.json", "w"), indent=1)

    print("\nDeadline rule by error floor (violation %, mean delivered latency ms; p99 on common cells)")
    for point in floor:
        for fl, dd in floor[point].items():
            for key in ("common", "mc"):
                if key in dd:
                    d = dd[key]
                    p99 = f"  p99 {d['p99_delivered_ms']:.4f}" if "p99_delivered_ms" in d else ""
                    print(f"  {point} floor {fl:>6s} {key:6s} {d['n_viol']:6d}/{d['n_tasks']:7d} = "
                          f"{d['viol_total']:.4f}%  mean {d['mean_delivered_ms']:.4f}{p99}")
    print("\nPoint A, constant n_k at the symbol boundaries (violation %, dropped %, late %)")
    for case, d in grid.items():
        for k, r in d.items():
            print(f"  {case:14s} {k:12s} {r['viol_total']:8.4f} {r['drop_rate']:8.4f} {r['late']:8.4f}")
    print("\nOMA rule, channel uses per device after the floor (common cells)")
    for p, r in oma.items():
        print(f"  {p}: median {r['median_uses_per_device']:.0f} per device, IQR "
              f"{r['iqr_uses_per_device'][0]:.0f}-{r['iqr_uses_per_device'][1]:.0f}; "
              f"median airtime {r['median_airtime_uses']:.0f} channel uses")
    print(f"\nwrote {out / 'r3j.json'} in {res_json['minutes']:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
