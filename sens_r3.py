import argparse
import dataclasses
import json
import os
import sys

os.environ["FEDPPO_MODEL"] = "r3"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import nr_point_overrides

A = nr_point_overrides()

CASES = [
    ("preset", {}),
    ("t_fb = 0.1 ms", dict(t_fb_s=0.1e-3)),
    ("t_fb = 0.25 ms", dict(t_fb_s=0.25e-3)),
    ("t_fb = 0.4 ms", dict(t_fb_s=0.4e-3)),
    ("xi = 1e-3", dict(sic_residual=1e-3)),
    ("xi = 1e-2", dict(sic_residual=1e-2)),
    ("independent HARQ attempts", dict(harq_combining="none")),
    ("noise figure 0 dB", dict(noise_figure_db=0.0)),
    ("P = 10 dBm", dict(pmax_dbm=10.0)),
    ("A: NR timing, T_max 0.7 ms", A),
    ("A: xi = 1e-3", dict(A, sic_residual=1e-3)),
    ("A: xi = 1e-2", dict(A, sic_residual=1e-2)),
    ("A: independent HARQ attempts", dict(A, harq_combining="none")),
    ("A: T_max 0.5 ms", nr_point_overrides(0.5e-3)),
    ("A: T_max 0.6 ms", nr_point_overrides(0.6e-3)),
    ("A: T_max 0.8 ms", nr_point_overrides(0.8e-3)),
    ("A: T_max 1.0 ms", nr_point_overrides(1.0e-3)),
]
GRID = (600, 900, 1050, 1200, 1350, 1500, 2000, 2500, 3000)


def _job(job):
    case, over, rule, nk, episodes = job
    from config import full_config
    from evaluate_arms import evaluate
    from rl import heuristic_fixed_n_action, heuristic_deadline_n_action
    cfg = dataclasses.replace(full_config(), **over)
    if rule == "oma":
        cfg = dataclasses.replace(cfg, access="oma")
    if rule == "fixed":
        fn = lambda e, s, df: heuristic_fixed_n_action(e, cfg, nk)
    else:
        fn = lambda e, s, df: heuristic_deadline_n_action(e, cfg)
    r = evaluate(fn, cfg, 0, episodes, range(10))
    return case, rule, nk, dict(viol_total=r["viol_total"], drop_rate=r["drop_rate"],
                                late=r["viol_total"] - r["drop_rate"], n_tasks=r["n_tasks"],
                                mean=r["delivered"]["mean"], p99=r["delivered"]["p99"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="sens_r3.json")
    a = ap.parse_args()
    jobs = []
    for case, over in CASES:
        jobs += [(case, over, "fixed", nk, a.episodes) for nk in GRID]
        jobs += [(case, over, "deadline", None, a.episodes), (case, over, "oma", None, a.episodes)]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(max(1, a.workers)) as pool:
        rows = pool.map(_job, jobs)
    out = {}
    for case, rule, nk, r in rows:
        key = f"fixed n={nk}" if rule == "fixed" else rule
        out.setdefault(case, {})[key] = r
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"\n{'case':28s}{'best fixed n':>14s}{'viol %':>10s}{'n_max %':>10s}"
          f"{'deadline %':>12s}{'OMA %':>10s}")
    for case, _ in CASES:
        d = out[case]
        fx = {int(k.split("=")[1]): v for k, v in d.items() if k.startswith("fixed")}
        best = min(fx, key=lambda n: fx[n]["viol_total"])
        print(f"{case:28s}{best:14d}{fx[best]['viol_total']:10.4f}{fx[3000]['viol_total']:10.3f}"
              f"{d['deadline']['viol_total']:12.4f}{d['oma']['viol_total']:10.4f}")
    print(f"\nviolation rate, % of tasks; wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
