from __future__ import annotations
import argparse
import dataclasses
import json
import os
import numpy as np


def _job(args):
    cfg_dict, rule, nk, sd = args
    from config import Config
    from evaluate_arms import evaluate
    from rl import heuristic_fixed_n_action, heuristic_adaptive_n_action, heuristic_deadline_n_action
    cfg = Config(**cfg_dict)
    if rule == "adaptive":
        fn = lambda e, s, df: heuristic_adaptive_n_action(e, cfg, 1e-2)
    elif rule == "deadline":
        fn = lambda e, s, df: heuristic_deadline_n_action(e, cfg)
    else:
        fn = lambda e, s, df: heuristic_fixed_n_action(e, cfg, nk)
    r = evaluate(fn, cfg, sd, cfg.eval_episodes)
    late = r["viol_total"] - r["drop_rate"]
    return dict(access=cfg.access, rule=rule, n_k=nk, seed=sd, viol_total=r["viol_total"],
                late=late, drop_rate=r["drop_rate"], median_n=r["median_n"],
                mean_deliv=r["delivered"]["mean"], p99_deliv=r["delivered"]["p99"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--grid", type=float, nargs="+",
                    default=[150, 300, 450, 600, 750, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000])
    ap.add_argument("--access", nargs="+", default=["noma", "oma"], choices=["noma", "oma"])
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="override Config fields, e.g. --set deadline_s=0.5e-3 packet_bits=800,1600")
    ap.add_argument("--out", default="operating_point.json")
    a = ap.parse_args()

    os.environ["FEDPPO_MODEL"] = "r3"
    from config import full_config, describe
    base = full_config()
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        cur = getattr(base, k)
        if isinstance(cur, tuple):
            over[k] = tuple(type(cur[0])(float(x)) for x in v.split(","))
        elif isinstance(cur, bool):
            over[k] = v.lower() in ("1", "true", "yes")
        else:
            over[k] = type(cur)(float(v)) if isinstance(cur, (int, float)) else v
    if over:
        from config import check
        base = dataclasses.replace(base, **over)
        check(base)
    seeds = a.seeds or base.seeds
    if a.episodes:
        base = dataclasses.replace(base, eval_episodes=a.episodes)
    grid = sorted({int(x) for x in a.grid if base.n_min <= x <= base.n_max} | {base.n_min, base.n_max})

    jobs = []
    for acc in a.access:
        c = dataclasses.replace(base, access=acc).as_dict()
        jobs += [(c, "static", nk, sd) for nk in grid for sd in range(seeds)]
        jobs += [(c, rule, None, sd) for rule in ("adaptive", "deadline") for sd in range(seeds)]
    print(describe(base))
    print(f"{len(jobs)} evaluations, {seeds} seeds x {base.eval_episodes} episodes each", flush=True)
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.workers) as pool:
            rows = list(pool.imap(_job, jobs, chunksize=1))
    else:
        rows = [_job(j) for j in jobs]

    summary = []
    for acc in a.access:
        keys = [("static", nk) for nk in grid] + [("adaptive", None), ("deadline", None)]
        for rule, nk in keys:
            rs = [r for r in rows if r["access"] == acc and r["rule"] == rule and r["n_k"] == nk]
            m = lambda f: float(np.mean([r[f] for r in rs]))
            summary.append(dict(access=acc, rule=rule, n_k=nk, seeds=len(rs),
                                viol_total=m("viol_total"), late=m("late"), drop_rate=m("drop_rate"),
                                median_n=float(np.median([r["median_n"] for r in rs])),
                                mean_deliv=m("mean_deliv"), p99_deliv=m("p99_deliv"),
                                viol_total_seeds=[r["viol_total"] for r in rs]))

    print(f"\n{'access':6s} {'rule':9s} {'n_k':>6s} {'total %':>9s} {'late %':>8s} {'drop %':>8s} "
          f"{'med n':>7s} {'mean ms':>8s} {'p99 ms':>7s}")
    for s in summary:
        nk = "-" if s["n_k"] is None else str(s["n_k"])
        print(f"{s['access']:6s} {s['rule']:9s} {nk:>6s} {s['viol_total']:9.3f} {s['late']:8.3f} "
              f"{s['drop_rate']:8.3f} {s['median_n']:7.0f} {s['mean_deliv']:8.3f} {s['p99_deliv']:7.3f}")
    for acc in a.access:
        st = [s for s in summary if s["access"] == acc and s["rule"] == "static"]
        best = min(st, key=lambda s: s["viol_total"])
        binds = any(s["late"] > 0 for s in st)
        interior = base.n_min < best["n_k"] < base.n_max
        print(f"{acc}: best static n_k = {best['n_k']} ({best['viol_total']:.3f}%); late deliveries "
              f"{'occur' if binds else 'never occur'}; optimum is {'interior' if interior else 'at a bound'}")
    json.dump(dict(config=base.as_dict(), grid=grid, summary=summary, rows=rows),
              open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
