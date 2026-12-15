from __future__ import annotations
import argparse
import dataclasses
import json
import math
import os
import time
from pathlib import Path
import numpy as np

CELLS = list(range(1000, 1010))
LOG_STDS = (-0.8, -1.2, -2.0, -3.0, -4.0)
DELTA_PCT = 0.10
DIFF_PP = 0.05
NOISE_SEED = 20261130
ORDER = ("V1", "V2", "V3")


def base_config():
    if os.environ.get("FEDPPO_VARIANT"):
        raise SystemExit("unset FEDPPO_VARIANT: the pilot applies the variants itself")
    os.environ["FEDPPO_MODEL"] = "r3"
    from config import full_config
    return full_config()


def variant_config(spec, **kw):
    from config import variant_overrides
    return dataclasses.replace(base_config(), **variant_overrides(spec), **kw)


def tag_of(spec):
    return spec.replace(":", "_")


def summarize(r):
    return dict(viol_total=r["viol_total"], drop_rate=r["drop_rate"], n_tasks=r["n_tasks"],
                median_n=r["median_n"], per_cell=r["per_cell"])


def cmd_noise(a):
    from evaluate_arms import evaluate
    from rl import heuristic_deadline_n_action
    base = base_config()
    v1 = variant_config("V1")
    D = base.max_devices
    rule = evaluate(lambda e, s, df: heuristic_deadline_n_action(e, base), base, 0, a.episodes, CELLS)
    zero = evaluate(lambda e, s, df: np.zeros(4 * D), v1, 0, a.episodes, CELLS)
    print(f"tuning cells 11100-11109, {a.episodes} episodes per cell")
    print(f"  deadline rule             total {rule['viol_total']:8.4f}%  drops {rule['drop_rate']:8.4f}%")
    print(f"  V1 zero action            total {zero['viol_total']:8.4f}%  "
          f"(identical per-cell counts: {zero['per_cell'] == rule['per_cell']})")
    rows = []
    for i, (heads, ls) in enumerate([(h, x) for h in ("all", "n") for x in LOG_STDS]):
        mask = np.zeros(4 * D)
        mask[(D if heads == "all" else 3 * D):] = 1.0
        rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, i]))
        sd = math.exp(ls)
        r = evaluate(lambda e, s, df: rng.normal(0.0, sd, 4 * D) * mask, v1, 0, a.episodes, CELLS)
        rows.append(dict(heads=heads, log_std=ls, std=sd, **summarize(r)))
        print(f"  noise on {heads:3s} heads, log std {ls:5.1f} (std {sd:.4f}): total "
              f"{r['viol_total']:8.4f}%  drops {r['drop_rate']:8.4f}%", flush=True)

    def pick(heads):
        ok = [r["log_std"] for r in rows if r["heads"] == heads and r["viol_total"] <= DELTA_PCT]
        return (max(ok), True) if ok else (min(LOG_STDS), False)
    (l_all, f_all), (l_n, f_n) = pick("all"), pick("n")
    print(f"\nL*  (all heads) = {l_all:g}{'' if f_all else '  (no value keeps the rule at <= 0.1%: the exploring policy cannot be feasible)'}")
    print(f"L_n* (n head)   = {l_n:g}{'' if f_n else '  (no value keeps the rule at <= 0.1%: the exploring policy cannot be feasible)'}")
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(cells=[11100 + c - 1000 for c in CELLS], episodes=a.episodes, rule=summarize(rule),
                   v1_zero=summarize(zero), rows=rows, L_all=l_all, L_all_feasible=f_all,
                   L_n=l_n, L_n_feasible=f_n), open(out / "noise.json", "w"), indent=2)
    print(f"wrote {out / 'noise.json'}")
    return 0


def resolve(spec, d):
    if spec not in ("V2", "V3"):
        return spec
    p = Path(d) / "noise.json"
    if not p.exists():
        raise SystemExit(f"{spec} needs a log std: run `pilot_r3.py noise` first or pass {spec}:<log std>")
    nz = json.load(open(p))
    return f"{spec}:{nz['L_all'] if spec == 'V2' else nz['L_n']:g}"


def _train_one(job):
    spec, sd, rounds, threads, d = job
    import torch
    torch.set_num_threads(max(1, threads))
    from sim_core import AerialEdgeEnv
    from train import train_ppo
    cfg = variant_config(spec, fed_rounds=rounds)
    D = cfg.max_devices
    hook_tr = dict(dev_n_rule=[], std_ctrl=[], std_n=[])

    def hook(rnd, ag):
        env = AerialEdgeEnv(cfg, 0, 20_000 + sd)
        dev = []
        for _ in range(2):
            s = env.reset(); df, _ = env.device_features()
            for _ in range(cfg.steps_per_episode):
                act = ag.act_greedy(s, df)
                n_l = env._decode_action(act)[4]
                n_r = env._decode_action(np.zeros_like(act))[4]
                dev.append(float(np.mean(np.abs(n_l - n_r))))
                s, _, _, _ = env.step(act); df, _ = env.device_features()
        std = ag.actor.log_std.detach().clamp(-4, 2).exp()
        hook_tr["dev_n_rule"].append(float(np.mean(dev)))
        hook_tr["std_ctrl"].append(float(std[D:3 * D].mean()))
        hook_tr["std_n"].append(float(std[3 * D:].mean()))

    t0 = time.time()
    ag, reward, _, _ = train_ppo(cfg, sd, mode="fed", round_hook=hook)
    dt = time.time() - t0
    ck = Path(d) / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": ag.actor.state_dict(), "critic": ag.critic.state_dict(), "variant": cfg.variant},
               ck / f"agent_{tag_of(spec)}_{sd}.pt")
    json.dump(dict(variant=spec, seed=sd, rounds=rounds, seconds=dt, reward=np.asarray(reward).tolist(),
                   mu_trace=list(ag._mu_trace), rollout_viol=list(ag._viol_trace),
                   deployed_viol_val=list(ag._val_trace), std_n_trace=list(ag._std_n_trace), **hook_tr),
              open(ck / f"curve_{tag_of(spec)}_{sd}.json", "w"))
    print(f"  [done] {spec} seed {sd}: {rounds} rounds in {dt / 60:.1f} min, final mu {ag._mu_trace[-1]:.2f}, "
          f"rollout viol {100 * ag._viol_trace[-1]:.3f}%, mean |n - n_rule| {hook_tr['dev_n_rule'][-1]:.1f}",
          flush=True)
    return spec, sd, dt


def _pool(jobs, workers):
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            return list(pool.imap_unordered(_train_one, jobs))
    return [_train_one(j) for j in jobs]


def cmd_train(a):
    specs = [resolve(v, a.dir) for v in a.variants]
    threads = max(1, (os.cpu_count() or 2) // max(1, a.workers))
    ck = Path(a.dir) / "ckpt"
    jobs = [(v, sd, a.rounds, threads, a.dir) for v in specs for sd in a.seeds
            if not (ck / f"agent_{tag_of(v)}_{sd}.pt").exists()]
    print(f"variants {' '.join(specs)}, seeds {a.seeds}, {a.rounds} rounds: {len(jobs)} jobs to run on "
          f"{min(a.workers, max(1, len(jobs)))} worker(s), {threads} thread(s) each", flush=True)
    _pool(jobs, a.workers)
    return 0


def cmd_probe(a):
    threads = max(1, (os.cpu_count() or 2) // max(1, a.workers))
    _, _, dt = _train_one((resolve(a.variant, a.dir), a.seed, 2, threads, str(Path(a.dir) / "probe")))
    per_round = dt / 2
    waves = math.ceil(a.jobs / max(1, a.workers))
    proj = {r: waves * r * per_round / 60 for r in (150, 100)}
    print(f"\n{per_round:.2f} s per round; {a.jobs} jobs on {a.workers} worker(s) = {waves} waves: "
          f"projected {proj[150]:.0f} min at 150 rounds, {proj[100]:.0f} min at 100 rounds (training only)")
    use = 150 if proj[150] <= a.limit else 100
    print(f"use --rounds {use} (limit {a.limit:g} min)")
    json.dump(dict(seconds_per_round=per_round, jobs=a.jobs, workers=a.workers, projected_min=proj,
                   rounds=use), open(Path(a.dir) / "probe.json", "w"), indent=2)
    return 0


def cmd_gate(a):
    import torch
    from evaluate_arms import evaluate
    from rl import CVaRPPOAgent, heuristic_deadline_n_action
    base = base_config()
    ck = Path(a.dir) / "ckpt"
    rule = evaluate(lambda e, s, df: heuristic_deadline_n_action(e, base), base, 0, a.episodes, CELLS)
    found = {}
    for p in sorted(ck.glob("agent_*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        spec, sd = d.get("variant", ""), int(p.stem.rsplit("_", 1)[1])
        if spec.split(":")[0] in ORDER:
            found.setdefault(spec, []).append((sd, p, d))
    L = [f"Pilot gate: deployed mean-action policy on tuning cells 11100-11109, {a.episodes} episodes per "
         f"cell, paired with Heuristic-deadline-n on the same environment seeds (sandbox numbers if run here)",
         f"Heuristic-deadline-n: total {rule['viol_total']:.4f}%  drops {rule['drop_rate']:.4f}%  "
         f"({rule['n_tasks']} tasks)",
         f"pass: (a) every seed <= {DELTA_PCT:.2f}%, (b) mean paired difference <= +{DIFF_PP:.2f} pp", ""]
    rows, verdict = [], {}
    for spec in sorted(found, key=lambda s: (ORDER.index(s.split(":")[0]), s)):
        cfg = variant_config(spec)
        vrows = []
        for sd, p, d in sorted(found[spec], key=lambda x: x[0]):
            ag = CVaRPPOAgent(cfg, sd)
            ag.actor.load_state_dict(d["actor"])
            dev = []

            def pol(e, s, df):
                act = ag.act_greedy(s, df)
                dev.append(float(np.mean(np.abs(e._decode_action(act)[4]
                                                - e._decode_action(np.zeros_like(act))[4]))))
                return act
            r = evaluate(pol, cfg, sd, a.episodes, CELLS)
            curve = ck / f"curve_{tag_of(spec)}_{sd}.json"
            tr = json.load(open(curve)) if curve.exists() else {}
            row = dict(variant=spec, seed=sd, diff_pp=r["viol_total"] - rule["viol_total"],
                       dev_n_rule=float(np.mean(dev)), traces=tr, **summarize(r))
            vrows.append(row)
            mu = tr.get("mu_trace", [float("nan")])
            L.append(f"  {spec:10s} seed {sd}: total {r['viol_total']:8.4f}%  drops {r['drop_rate']:8.4f}%  "
                     f"diff {row['diff_pp']:+8.4f} pp  mean |n - n_rule| {row['dev_n_rule']:7.1f}  "
                     f"median n {r['median_n']:.0f}  final mu {mu[-1]:.2f}  rounds at cap "
                     f"{sum(m >= cfg.mu_max for m in mu)}/{len(mu)}")
        pa = all(x["viol_total"] <= DELTA_PCT for x in vrows)
        md = float(np.mean([x["diff_pp"] for x in vrows]))
        dv = float(np.mean([x["dev_n_rule"] for x in vrows]))
        verdict[spec] = dict(a=pa, b=md <= DIFF_PP, mean_diff_pp=md, mean_dev_n_rule=dv,
                             seeds=[x["seed"] for x in vrows])
        L.append(f"  {spec}: (a) {'yes' if pa else 'no'}, (b) mean diff {md:+.4f} pp -> "
                 f"{'yes' if md <= DIFF_PP else 'no'}; {'PASS' if pa and md <= DIFF_PP else 'FAIL'}"
                 f"{'; mean |n - n_rule| < 10: learning adds nothing to the rule' if dv < 10 else ''}")
        L.append("")
        rows += vrows
    sel = next((s for s in sorted(verdict, key=lambda s: ORDER.index(s.split(":")[0]))
                if verdict[s]["a"] and verdict[s]["b"]), None)
    L.append(f"selected variant: {sel}" if sel else
             "no variant passes: Plan 1 (Tier 0, text, pilot rows labelled sandbox)")
    text = "\n".join(L) + "\n"
    print(text, end="")
    out = Path(a.dir)
    (out / "gate.txt").write_text(text, encoding="utf-8")
    json.dump(dict(cells=[11100 + c - 1000 for c in CELLS], episodes=a.episodes, rule=summarize(rule),
                   rows=rows, verdict=verdict, selected=sel), open(out / "pilot_rows.json", "w"), indent=2)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["noise", "probe", "train", "gate"])
    ap.add_argument("--dir", default="pilot")
    ap.add_argument("--episodes", type=int, default=None,
                    help="episodes per tuning cell (noise: 10, gate: 30)")
    ap.add_argument("--variants", nargs="+", default=list(ORDER))
    ap.add_argument("--variant", default="V1", help="probe: variant to time")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 5, 7])
    ap.add_argument("--seed", type=int, default=2, help="probe: seed to time")
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=9, help="probe: number of training jobs to project")
    ap.add_argument("--limit", type=float, default=85.0, help="probe: wall-time limit in minutes")
    a = ap.parse_args()
    if a.episodes is None:
        a.episodes = 10 if a.cmd == "noise" else 30
    return dict(noise=cmd_noise, probe=cmd_probe, train=cmd_train, gate=cmd_gate)[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
