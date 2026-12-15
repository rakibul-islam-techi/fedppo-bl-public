import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DELTA = 1e-3
SEL_RATE = 100.0 * DELTA / 2
COMMON = list(range(10))
TUNE = list(range(1000, 1010))
MC_CHUNKS = [list(range(100 + 10 * j, 110 + 10 * j)) for j in range(10)]
SHIFTS = [round(-0.05 * i, 2) for i in range(15)]
LEVELS = (-0.2, -0.3, -0.4, -0.5, -0.6)
TAUS = (2.5e-4, 5e-4, 1e-3)
STEPS = (0.01, 0.03, 0.1)
EP = 30
CODE = ("config.py", "sim_core.py", "rl.py", "evaluate_arms.py", "r3l_diag.py")


def _env(point, learned):
    os.environ["FEDPPO_MODEL"] = "r3" if point == "B" else "r3_nr"
    for k in ("FEDPPO_VARIANT", "FEDPPO_PIPELINE", "FEDPPO_OVERLAP", "FEDPPO_FBL_LOGN",
              "FEDPPO_CSI_PILOTS", "FEDPPO_CSI_RX", "FEDPPO_CSI_NMSE_DB"):
        os.environ.pop(k, None)
    if learned:
        os.environ["FEDPPO_VARIANT"] = "V3:-2"
        os.environ["FEDPPO_PIPELINE"] = "r3h"


def _cfg(point, learned=False):
    _env(point, learned)
    from config import full_config, strip_variant
    cfg = full_config()
    return cfg if learned else strip_variant(cfg)


def _summ(r):
    v = sum(c["n_viol"] for c in r["per_cell"]); n = sum(c["n_tasks"] for c in r["per_cell"])
    return dict(n_viol=v, n_tasks=n, rate=100.0 * v / n, all_mean=r["all_tasks"]["mean"],
                deliv_mean=r["delivered"]["mean"], deliv_p99=r["delivered"]["p99"],
                median_n=r["median_n"], per_cell=r["per_cell"])


def _shift_policy(cfg, shift):
    from rl import heuristic_deadline_n_action
    D = cfg.max_devices

    def fn(env, s, df):
        a = heuristic_deadline_n_action(env, cfg); k = env.n_dev
        a[3 * D:3 * D + k] += shift
        return a
    return fn


def _two_level_policy(cfg, s_weak, s_strong):
    import numpy as np
    from rl import heuristic_deadline_n_action
    D = cfg.max_devices

    def fn(env, s, df):
        a = heuristic_deadline_n_action(env, cfg); k = env.n_dev
        g = np.log10(env.gain_obs[:k] + 1e-30)
        a[3 * D:3 * D + k] += np.where(g < np.median(g), s_weak, s_strong)
        return a
    return fn


class OuterLoop:

    def __init__(self, cfg, tau, step):
        self.cfg, self.tau, self.step, self.d = cfg, tau, step, 0.0
        self.trace = []

    def __call__(self, env, s, df):
        import numpy as np
        from rl import heuristic_deadline_n_action
        if not getattr(env, "_r3l_wrapped", False):
            inner = env.step

            def step(a, _inner=inner, _self=self):
                out = _inner(a)
                v = np.asarray(out[3]["violated"], bool)
                _self.d += _self.step * int(v.sum()) - _self.step * _self.tau / (1 - _self.tau) * int((~v).sum())
                _self.d = float(min(max(_self.d, -3.0), 3.0))
                return out
            env.step = step
            env._r3l_wrapped = True
        D = self.cfg.max_devices
        a = heuristic_deadline_n_action(env, self.cfg); k = env.n_dev
        a[3 * D:3 * D + k] += self.d
        self.trace.append(self.d)
        return a


def _job(job):
    import numpy as np
    from evaluate_arms import evaluate
    kind = job[0]
    if kind == "resid":
        _, point, arm, sd, eps = job
        import torch
        cfg = _cfg(point, learned=True)
        if arm == "FedPPO-Mean":
            cfg = dataclasses.replace(cfg, n_quantiles=1, lambda_cvar=0.0)
        rule_cfg = _cfg(point)
        _env(point, learned=True)
        from rl import CVaRPPOAgent, heuristic_deadline_n_action
        from sim_core import AerialEdgeEnv
        D = cfg.max_devices
        p = Path(HERE) / "runs" / "r3h" / point / "ckpt" / f"agent_{arm}_{sd}.pt"
        d = torch.load(p, map_location="cpu", weights_only=False)
        if d.get("variant", "") != cfg.variant:
            raise SystemExit(f"{p}: variant {d.get('variant')!r} != {cfg.variant!r}")
        fresh = CVaRPPOAgent(cfg, sd)
        ag = CVaRPPOAgent(cfg, sd)
        ag.actor.load_state_dict(d["actor"])
        A, F, R, A0 = [], [], [], []
        for cell in (COMMON if eps > 0 else [0]):
            env = AerialEdgeEnv(cfg, 0, 10_000 + 100 + cell)
            for _ in range(max(eps, 1)):
                s = env.reset(); df, _ = env.device_features()
                for _ in range(cfg.steps_per_episode):
                    k = env.n_dev
                    a = ag.act_greedy(s, df)
                    a0 = fresh.act_greedy(s, df)
                    rl_ = heuristic_deadline_n_action(env, rule_cfg)
                    A.extend(a[3 * D:3 * D + k].tolist()); A0.extend(a0[3 * D:3 * D + k].tolist())
                    R.extend(rl_[3 * D:3 * D + k].tolist()); F.extend(np.asarray(df)[:k].tolist())
                    s, _, _, _ = env.step(a); df, _ = env.device_features()
        A, A0, R, F = map(np.asarray, (A, A0, R, F))
        cors = [abs(float(np.corrcoef(A, F[:, j])[0, 1])) if F[:, j].std() > 0 and A.std() > 0 else 0.0
                for j in range(F.shape[1])]
        mean_a = float(A.mean())
        rep = _summ(evaluate(_shift_policy(rule_cfg, mean_a), rule_cfg, 0, EP if eps > 0 else 2,
                             COMMON if eps > 0 else [0]))
        rep.pop("per_cell")
        return job, dict(decisions=int(A.size), fresh_max_abs=float(np.abs(A0).max()), mean=mean_a,
                         sd=float(A.std()), p05=float(np.percentile(A, 5)), p95=float(np.percentile(A, 95)),
                         share_negative=float((A < 0).mean()), max_abs_corr=float(max(cors)),
                         var_ratio=float(A.var() / R.var()) if R.var() > 0 else float("nan"),
                         rule_logit_sd=float(R.std()), replay=rep)
    if kind == "shift":
        _, point, shift, cells = job
        cfg = _cfg(point)
        return job, _summ(evaluate(_shift_policy(cfg, shift), cfg, 0, EP, cells))
    if kind == "two":
        _, sw, ss, cells = job
        cfg = _cfg("B")
        return job, _summ(evaluate(_two_level_policy(cfg, sw, ss), cfg, 0, EP, cells))
    if kind == "olla":
        _, tau, step, cells = job
        cfg = _cfg("B")
        pol = OuterLoop(cfg, tau, step)
        warm = _summ(evaluate(pol, cfg, 0, EP, TUNE)); warm.pop("per_cell")
        d_warm = pol.d; pol.trace = []
        test = _summ(evaluate(pol, cfg, 0, EP, cells))
        tr = np.asarray(pol.trace)
        return job, dict(warm=warm, d_after_warm=d_warm, d_end=pol.d, d_mean=float(tr.mean()),
                         d_min=float(tr.min()), d_max=float(tr.max()), test=test)
    raise ValueError(kind)


def _pool(jobs, workers):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(max(1, workers)) as pool:
        return pool.map(_job, jobs, chunksize=1)


def _merge(parts):
    pc = [c for p in parts for c in p["per_cell"]]
    v = sum(c["n_viol"] for c in pc); n = sum(c["n_tasks"] for c in pc)
    w = [p["n_tasks"] for p in parts]
    return dict(n_viol=v, n_tasks=n, rate=100.0 * v / n,
                all_mean=sum(p["all_mean"] * k for p, k in zip(parts, w)) / sum(w),
                deliv_mean=sum(p["deliv_mean"] * k for p, k in zip(parts, w)) / sum(w),
                chunk_rates=[p["rate"] for p in parts])


def _select(rows, key):
    ok = [r for r in rows if r["tune"]["rate"] <= SEL_RATE]
    return min(ok, key=lambda r: (r["tune"]["all_mean"], key(r))) if ok else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=str(Path(HERE) / "runs" / "r3l"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    md5 = {f: hashlib.md5(open(Path(HERE) / f, "rb").read()).hexdigest() for f in CODE}
    t0 = time.time()
    seeds = [0] if a.quick else list(range(10))
    eps = 0 if a.quick else 3
    shifts = SHIFTS[::7] if a.quick else SHIFTS
    levels = LEVELS[1:3] if a.quick else LEVELS
    taus, steps = ((1e-3,), (0.1,)) if a.quick else (TAUS, STEPS)
    eval_sets = [("common", COMMON)] + ([] if a.quick else [(f"mc{j}", ch) for j, ch in enumerate(MC_CHUNKS)])

    jobs = [("resid", p, arm, sd, eps) for p in ("B", "A") for arm in ("FedPPO-QR", "FedPPO-Mean") for sd in seeds]
    jobs += [("shift", p, s, TUNE) for p in ("B", "A") for s in shifts]
    jobs += [("shift", p, 0.0, cells) for p in ("B", "A") for _, cells in eval_sets]
    jobs += [("two", sw, ss, TUNE) for sw in levels for ss in levels]
    jobs += [("olla", tau, st, cells) for tau in taus for st in steps for _, cells in eval_sets]
    res = _pool(jobs, a.workers)
    import pickle
    pickle.dump(res, open(out / "r3l_raw1.pkl", "wb"))

    resid, shift_tune, rule_eval, two_tune, olla = {}, {}, {}, {}, {}
    for job, r in res:
        if job[0] == "resid":
            resid.setdefault(job[1], {}).setdefault(job[2], {})[str(job[3])] = r
        elif job[0] == "shift" and job[3] == TUNE:
            shift_tune.setdefault(job[1], []).append(dict(shift=job[2], tune=r))
        elif job[0] == "shift":
            rule_eval.setdefault(job[1], []).append((job[3], r))
        elif job[0] == "two":
            two_tune[(job[1], job[2])] = dict(s_weak=job[1], s_strong=job[2], tune=r)
        else:
            olla.setdefault(f"tau {job[1]:g}, step {job[2]:g}", []).append((job[3], r))
    for p in shift_tune:
        for row in shift_tune[p]:
            row["tune"].pop("per_cell")

    sel = {p: _select(shift_tune[p], lambda r: -abs(r["shift"])) for p in shift_tune}
    two_rows = list(two_tune.values())
    for row in two_rows:
        row["tune"].pop("per_cell")
    sel_two = _select(two_rows, lambda r: 0.0)
    jobs2 = []
    for p, row in sel.items():
        if row is not None:
            jobs2 += [("shift", p, row["shift"], cells) for _, cells in eval_sets]
    if sel_two is not None:
        jobs2 += [("two", sel_two["s_weak"], sel_two["s_strong"], cells) for _, cells in eval_sets]
    res2 = _pool(jobs2, a.workers) if jobs2 else []
    pickle.dump(res2, open(out / "r3l_raw2.pkl", "wb"))

    def split(pairs):
        com = [r for c, r in pairs if c == COMMON]
        mc = [r for c, r in pairs if c != COMMON]
        o = dict(common={k: v for k, v in com[0].items() if k != "per_cell"} | dict(per_cell=com[0]["per_cell"]))
        if mc:
            o["further"] = _merge(mc)
        return o

    rule = {p: split(v) for p, v in rule_eval.items()}
    tuned = {}
    for p, row in sel.items():
        if row is None:
            continue
        pairs = [(j[3], r) for j, r in res2 if j[0] == "shift" and j[1] == p]
        tuned[p] = dict(shift=row["shift"], tune=row["tune"], **split(pairs))
    two = None
    if sel_two is not None:
        pairs = [(j[3], r) for j, r in res2 if j[0] == "two"]
        two = dict(s_weak=sel_two["s_weak"], s_strong=sel_two["s_strong"], tune=sel_two["tune"], **split(pairs))
    olla_out = {}
    for key, pairs in olla.items():
        com = [r for c, r in pairs if c == COMMON][0]
        mc = [r for c, r in pairs if c != COMMON]
        o = dict(warm=com["warm"], d_after_warm=com["d_after_warm"],
                 common=dict(com["test"], d_mean=com["d_mean"], d_min=com["d_min"], d_max=com["d_max"]))
        o["common"].pop("per_cell", None)
        if mc:
            o["further"] = _merge([r["test"] for r in mc])
            o["further"]["d_max_over_blocks"] = max(r["d_max"] for r in mc)
        olla_out[key] = o
    olla_sel = min((k for k, o in olla_out.items() if o["warm"]["rate"] <= SEL_RATE),
                   key=lambda k: olla_out[k]["warm"]["all_mean"], default=None)

    stored = {}
    for p in ("B", "A"):
        f = Path(HERE) / "runs" / "r3h" / p / "main_comparison_common.json"
        if f.exists():
            d = json.load(open(f))
            for arm in ("FedPPO-QR", "FedPPO-Mean"):
                if arm in d:
                    stored.setdefault(p, {})[arm] = [
                        dict(rate=100.0 * sum(c["n_viol"] for c in x["per_cell"]) / sum(c["n_tasks"] for c in x["per_cell"]),
                             all_mean=x["all_tasks"]["mean"], median_n=x["median_n"]) for x in d[arm]]

    J = dict(note="post hoc, descriptive; outside the r3h, r3i and r3k registrations", quick=a.quick,
             code_md5=md5, selection=f"lowest tuning all-task mean with tuning rate <= {SEL_RATE:g}%",
             residual=resid, stored_r3h=stored, rule=rule, shift_grid=shift_tune, tuned_shift=tuned,
             two_level_grid=two_rows, two_level=two, outer_loop=olla_out, outer_loop_selected=olla_sel,
             minutes=(time.time() - t0) / 60)
    json.dump(J, open(out / "r3l.json", "w"), indent=1)
    rep = report(J)
    open(out / "r3l_report.txt", "w").write(rep)
    print(rep)
    return 0


def report(J):
    L = []
    w = L.append
    w(f"r3l report ({'QUICK' if J['quick'] else 'full'}); {J['note']}; {J['minutes']:.1f} min")
    w("code md5: " + ", ".join(f"{k} {v[:8]}" for k, v in J["code_md5"].items()))
    w("\n1-2. Learned residual (logit) per seed and replay of rule + mean residual (common cells)")
    for p, arms in J["residual"].items():
        for arm, seeds in arms.items():
            st = J["stored_r3h"].get(p, {}).get(arm)
            for sd, r in sorted(seeds.items(), key=lambda x: int(x[0])):
                s = st[int(sd)] if st else None
                ref = f" | r3h {s['rate']:.4f}% {s['all_mean']:.5f} n {s['median_n']:.0f}" if s else ""
                w(f"  {p} {arm:11s} seed {sd}: fresh {r['fresh_max_abs']:.1e}  mean {r['mean']:+.3f}  sd {r['sd']:.3f}  "
                  f"neg {100 * r['share_negative']:.1f}%  |corr| {r['max_abs_corr']:.2f}  sd/rule sd {r['sd'] / r['rule_logit_sd']:.4f} | "
                  f"replay {r['replay']['rate']:.4f}% {r['replay']['all_mean']:.5f} n {r['replay']['median_n']:.0f}{ref}")
    w("\nRule (shift 0): violations / tasks")
    for p, d in J["rule"].items():
        line = f"  {p} common {d['common']['n_viol']}/{d['common']['n_tasks']} {d['common']['rate']:.4f}% mean {d['common']['all_mean']:.5f}"
        if "further" in d:
            line += f"; further {d['further']['n_viol']}/{d['further']['n_tasks']} {d['further']['rate']:.4f}% mean {d['further']['all_mean']:.5f}"
        w(line)
    w(f"\n3. Rule + constant shift; {J['selection']}")
    for p, rows in J["shift_grid"].items():
        w(f"  {p} tuning: " + "; ".join(f"{r['shift']:+.2f} {r['tune']['rate']:.4f}% {r['tune']['all_mean']:.5f}"
                                         for r in sorted(rows, key=lambda r: -r["shift"])))
    for p, t in J["tuned_shift"].items():
        line = f"  {p} selected {t['shift']:+.2f}: common {t['common']['n_viol']}/{t['common']['n_tasks']} {t['common']['rate']:.4f}% mean {t['common']['all_mean']:.5f} n {t['common']['median_n']:.0f}"
        if "further" in t:
            line += f"; further {t['further']['rate']:.4f}% mean {t['further']['all_mean']:.5f}"
        w(line)
    w("\n4. Two-level shift by channel strength (short processing)")
    for r in sorted(J["two_level_grid"], key=lambda r: r["tune"]["all_mean"]):
        w(f"  weak {r['s_weak']:+.1f} strong {r['s_strong']:+.1f}: tuning {r['tune']['rate']:.4f}% {r['tune']['all_mean']:.5f}")
    t = J["two_level"]
    if t:
        line = f"  selected weak {t['s_weak']:+.1f} strong {t['s_strong']:+.1f}: common {t['common']['rate']:.4f}% mean {t['common']['all_mean']:.5f}"
        if "further" in t:
            line += f"; further {t['further']['rate']:.4f}% mean {t['further']['all_mean']:.5f}"
        w(line)
    w("\n5. Outer loop on the rule (short processing): warm-up on tuning cells, then online")
    for k, o in J["outer_loop"].items():
        line = (f"  {k:24s} warm {o['warm']['rate']:.4f}% d {o['d_after_warm']:+.2f} | common {o['common']['rate']:.4f}% "
                f"mean {o['common']['all_mean']:.5f} d [{o['common']['d_min']:+.2f}, {o['common']['d_max']:+.2f}]")
        if "further" in o:
            cr = o["further"]["chunk_rates"]
            line += (f" | further {o['further']['rate']:.4f}% mean {o['further']['all_mean']:.5f} "
                     f"blocks <= 0.1%: {sum(x <= 0.1 for x in cr)}/{len(cr)}")
        w(line)
    w(f"  selected by warm-up: {J['outer_loop_selected']}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
