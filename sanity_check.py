from __future__ import annotations
import argparse
import dataclasses
import json
import os
from pathlib import Path
import numpy as np


def sanity_config(base, rounds=None, mean_bound=8.0):
    cfg = dataclasses.replace(base, name="sanity", fixed_controls=True, gamma=0.0,
                              latency_weight=0.0, kappa_violation=1.0, dual_lr=0.0,
                              n_quantiles=1, lambda_cvar=0.0, mean_bound=mean_bound)
    if rounds:
        cfg = dataclasses.replace(cfg, fed_rounds=rounds)
    return cfg


TUNING_CELLS = list(range(1000, 1010))


def sanity_b_config(base, rounds=None, mean_bound=8.0, log_std_n=-0.8, step_match=False, start_n=0.0):
    return dataclasses.replace(sanity_config(base, rounds, mean_bound), init_log_std_n=log_std_n,
                               pooled_step_match=step_match, init_n=float(start_n))


def train_population_viol(policy_fn, cfg, seed, episodes, offset=777777):
    from sim_core import AerialEdgeEnv
    v = t = 0
    for b in range(cfg.n_abs):
        ref = AerialEdgeEnv(cfg, b, seed * 100 + b)
        env = AerialEdgeEnv(cfg, b, seed * 100 + b + offset)
        env.n_dev, env.Lk, env.ck, env.workload, env.Pk, env.rate_req = (
            ref.n_dev, ref.Lk, ref.ck, ref.workload, ref.Pk, ref.rate_req)
        for _ in range(episodes):
            s = env.reset(); df, _ = env.device_features()
            for _ in range(cfg.steps_per_episode):
                s, _, _, info = env.step(policy_fn(env, s, df)); df, _ = env.device_features()
                v += int(info["violated"].sum()); t += int(info["violated"].size)
    return 100.0 * v / t


def train_population_best(cfg, seed, episodes, step=100):
    from rl import heuristic_fixed_n_action
    c0 = dataclasses.replace(cfg, init_n=0.0)
    grid = list(range(int(c0.n_min), int(c0.n_max) + 1, step))
    if grid[-1] != int(c0.n_max):
        grid.append(int(c0.n_max))
    rates = {n: train_population_viol(lambda e, s, df, n=n: heuristic_fixed_n_action(e, c0, n), c0, seed,
                                      episodes) for n in grid}
    n_best = min(grid, key=lambda n: (rates[n], n))
    return n_best, rates[n_best]


def b_suffix(log_std_n, start_n=0.0):
    return ("" if log_std_n == -0.8 else f"_ls{log_std_n:g}") + (f"_n{start_n:g}" if start_n > 0 else "")


def _one_b(job):
    cfg_dict, sd, threads, episodes, tag = job
    import torch
    torch.set_num_threads(max(1, threads))
    from config import Config
    from train import train_ppo
    from evaluate_arms import evaluate
    cfg = Config(**cfg_dict)
    agent, reward, _, _ = train_ppo(cfg, sd, mode="pooled")
    Path("ckpt").mkdir(exist_ok=True)
    torch.save({"actor": agent.actor.state_dict(), "critic": agent.critic.state_dict()},
               Path("ckpt") / f"agent_sanity_B{tag}_{sd}.pt")
    r = evaluate(lambda e, s, df: agent.act_greedy(s, df), cfg, sd, episodes, TUNING_CELLS)
    tp = train_population_viol(lambda e, s, df: agent.act_greedy(s, df), cfg, sd, 20)
    tn, tb = train_population_best(cfg, sd, 20)
    std_n = float(agent.actor.log_std.detach()[3 * cfg.max_devices:].clamp(-4, 2).exp().mean())
    return dict(seed=sd, median_n=r["median_n"], n_iqr=r["n_iqr"], viol_total=r["viol_total"],
                train_pop_viol=tp, train_pop_best_n=tn, train_pop_best_viol=tb,
                drop_rate=r["drop_rate"], reward_first=float(reward[0]), reward_last=float(reward[-1]),
                viol_trace=list(agent._viol_trace), final_std_logit_n=std_n)


def main_b(a) -> int:
    if os.environ.get("FEDPPO_VARIANT"):
        raise SystemExit("unset FEDPPO_VARIANT: the point-B sanity check runs without a variant")
    os.environ["FEDPPO_MODEL"] = "r3"
    from config import full_config, describe
    from evaluate_arms import evaluate, tune_fixed_n
    from rl import heuristic_fixed_n_action
    base = full_config()
    cfg = sanity_b_config(base, a.rounds, a.mean_bound, a.log_std_n, a.step_match, a.start_n)
    tag = b_suffix(a.log_std_n, a.start_n) + ("_sm" if a.step_match else "")
    print(describe(cfg))
    print(f"sanity check at point B: single agent, n_k only, gamma = 0, reward = -violation share, "
          f"actor mean bound {cfg.mean_bound:g}, initial log std of n {cfg.init_log_std_n:g}, "
          f"pooled minibatch {cfg.minibatch * (cfg.n_abs if cfg.pooled_step_match else 1)}, "
          f"{cfg.fed_rounds} rounds, {a.seeds} seeds; "
          f"evaluation on tuning cells 11100-11109, {a.episodes} episodes each", flush=True)
    n_star = tune_fixed_n(base, cells=TUNING_CELLS, episodes=a.episodes)
    ref = evaluate(lambda e, s, df: heuristic_fixed_n_action(e, base, n_star), base, 0, a.episodes,
                   TUNING_CELLS)
    print(f"best static n_k on the tuning cells: {n_star}, total {ref['viol_total']:.3f}%", flush=True)
    threads = max(1, (os.cpu_count() or 2) // max(1, a.workers))
    jobs = [(cfg.as_dict(), sd, threads, a.episodes, tag) for sd in range(a.seeds)]
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
            rows = list(pool.imap(_one_b, jobs))
    else:
        rows = [_one_b(j) for j in jobs]
    ok_all = True
    print(f"\n{'seed':>4} {'median n':>9} {'train %':>8} {'train n* %':>11} {'opt':>5} "
          f"{'tuning %':>9} {'tuning n* %':>12} {'gen':>5} {'std(logit n)':>13}")
    for r in rows:
        ok_opt = r["train_pop_viol"] <= r["train_pop_best_viol"] + 0.05
        ok_gen = r["viol_total"] <= ref["viol_total"] + 0.05
        r["passed_opt"], r["passed_gen"] = bool(ok_opt), bool(ok_gen)
        r["passed"] = bool(ok_opt)
        ok_all &= ok_opt
        print(f"{r['seed']:>4} {r['median_n']:9.0f} {r['train_pop_viol']:8.3f} "
              f"{r['train_pop_best_viol']:7.3f} ({r['train_pop_best_n']}) {'PASS' if ok_opt else 'FAIL':>5} "
              f"{r['viol_total']:9.3f} {ref['viol_total']:12.3f} {'PASS' if ok_gen else 'FAIL':>5} "
              f"{r['final_std_logit_n']:13.3f}")
    print(f"\nsanity check at point B {'PASSED' if ok_all else 'FAILED'} (optimization: the trained policy on "
          f"its own training populations within +0.05 pp of the best constant there); the tuning-cell "
          f"comparison with the best static n_k = {n_star} is reported as generalization")
    Path("results").mkdir(exist_ok=True)
    json.dump(dict(config=cfg.as_dict(), passed=bool(ok_all), n_star=n_star, static_viol_total=ref["viol_total"],
                   static_drop_rate=ref["drop_rate"], episodes=a.episodes, rows=rows),
              open(f"results/sanity_check_B{tag}.json", "w"), indent=2)
    print(f"wrote results/sanity_check_B{tag}.json")
    return 0 if ok_all else 1


def _one(job):
    cfg_dict, sd, threads = job
    import torch
    torch.set_num_threads(max(1, threads))
    from config import Config
    from train import train_ppo
    from evaluate_arms import evaluate
    from rl import heuristic_fixed_n_action
    cfg = Config(**cfg_dict)
    agent, reward, _, _ = train_ppo(cfg, sd, mode="pooled")
    Path("ckpt").mkdir(exist_ok=True)
    torch.save({"actor": agent.actor.state_dict(), "critic": agent.critic.state_dict()},
               Path("ckpt") / f"agent_sanity_{sd}.pt")
    r = evaluate(lambda e, s, df: agent.act_greedy(s, df), cfg, sd, cfg.eval_episodes)
    ref = evaluate(lambda e, s, df: heuristic_fixed_n_action(e, cfg, cfg.n_max), cfg, sd,
                   cfg.eval_episodes)
    std_n = float(agent.actor.log_std.detach()[3 * cfg.max_devices:].clamp(-4, 2).exp().mean())
    return dict(seed=sd, median_n=r["median_n"], n_iqr=r["n_iqr"], viol_total=r["viol_total"],
                nmax_viol_total=ref["viol_total"], reward_first=float(reward[0]),
                reward_last=float(reward[-1]), viol_trace=list(agent._viol_trace),
                final_std_logit_n=std_n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--mean-bound", type=float, default=8.0,
                    help="bound on the actor mean (0 = unbounded, as in the R2 runs)")
    ap.add_argument("--point", choices=["R2", "B"], default="R2",
                    help="R2: optimum n_max in the R2 model (default); B: interior optimum at point B")
    ap.add_argument("--episodes", type=int, default=30, help="--point B: episodes per tuning cell")
    ap.add_argument("--log-std-n", type=float, default=-0.8,
                    help="--point B: initial log std of the blocklength exploration noise")
    ap.add_argument("--start-n", type=float, default=0.0,
                    help="--point B: start the blocklength logit at l(start-n) (0 = the midpoint)")
    ap.add_argument("--step-match", action="store_true",
                    help="--point B: pooled minibatch x n_abs, the same number of gradient steps per "
                         "round as one federated client (outputs tagged _sm)")
    a = ap.parse_args()
    if a.point == "B":
        return main_b(a)

    os.environ["FEDPPO_MODEL"] = "r2"
    from config import full_config, describe
    cfg = sanity_config(full_config(), a.rounds, a.mean_bound)
    print(describe(cfg))
    print(f"sanity check: single agent, n_k only, gamma = 0, reward = -violation share, "
          f"actor mean bound {cfg.mean_bound:g}, {cfg.fed_rounds} rounds, {a.seeds} seeds", flush=True)
    threads = max(1, (os.cpu_count() or 2) // max(1, a.workers))
    jobs = [(cfg.as_dict(), sd, threads) for sd in range(a.seeds)]
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
            rows = list(pool.imap(_one, jobs))
    else:
        rows = [_one(j) for j in jobs]

    ok_all = True
    print(f"\n{'seed':>4} {'median n':>9} {'IQR':>13} {'total %':>9} {'n_max rule %':>13} "
          f"{'std(logit n)':>13}  result")
    for r in rows:
        ok = r["median_n"] >= cfg.n_max - 50 and r["viol_total"] <= r["nmax_viol_total"] + 0.1
        ok_all &= ok
        print(f"{r['seed']:>4} {r['median_n']:9.0f} {str([round(x) for x in r['n_iqr']]):>13} "
              f"{r['viol_total']:9.3f} {r['nmax_viol_total']:13.3f} {r['final_std_logit_n']:13.3f}  "
              f"{'PASS' if ok else 'FAIL'}")
    print(f"\nsanity check {'PASSED' if ok_all else 'FAILED'}: the pipeline "
          f"{'recovers' if ok_all else 'does not recover'} the known optimum n_k = n_max = {cfg.n_max}")
    Path("results").mkdir(exist_ok=True)
    json.dump(dict(config=cfg.as_dict(), passed=bool(ok_all), rows=rows),
              open("results/sanity_check.json", "w"), indent=2)
    print("wrote results/sanity_check.json")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
