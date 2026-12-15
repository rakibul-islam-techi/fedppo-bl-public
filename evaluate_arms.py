from __future__ import annotations
import argparse, dataclasses, json, sys
from pathlib import Path
import numpy as np

def cvar_ru(x, alpha=0.95):
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    k = n * (1.0 - alpha)
    m = int(np.floor(k))
    top = x[n - m:].sum() if m > 0 else 0.0
    frac = k - m
    nxt = x[n - m - 1] if frac > 0 else 0.0
    return float((top + frac * nxt) / k)


def evaluate(policy_fn, cfg, env_seed, n_episodes, cells=None):
    from sim_core import AerialEdgeEnv
    from config import fixed_proc_time, airtime_s
    lat, drop, vio, eps, nb, raw = [], [], [], [], [], []
    infe, per_cell = [], []
    for cell in ([env_seed] if cells is None else list(cells)):
        env = AerialEdgeEnv(cfg, 0, 10_000 + 100 + cell)
        c_v, c_n, c_d = 0, 0, 0
        for _ in range(n_episodes):
            s = env.reset(); df, _ = env.device_features()
            for _ in range(cfg.steps_per_episode):
                a = policy_fn(env, s, df)
                s, _, _, info = env.step(a); df, _ = env.device_features()
                lat.append(info["latencies"]); drop.append(info["dropped"])
                vio.append(info["violated"]); eps.append(info["mean_eps"])
                nb.append(info["n_block"])
                raw.append(np.where(info["dropped"], info["t_tx"], info["t_tx"] + info["t_comp"]))
                infe.append(fixed_proc_time(cfg) + airtime_s(cfg, cfg.n_min) + info["t_comp"]
                            > cfg.deadline_s)
                c_v += int(np.sum(info["violated"])); c_n += int(info["violated"].size)
                c_d += int(np.sum(info["dropped"]))
        per_cell.append(dict(cell=int(cell), n_tasks=c_n, n_viol=c_v, n_drop=c_d))
    lat = np.concatenate(lat) * 1e3
    raw = np.concatenate(raw) * 1e3
    drop = np.concatenate(drop)
    vio = np.concatenate(vio)
    nb = np.concatenate(nb)
    deliv = raw[~drop]

    def st(x):
        if x.size == 0:
            return dict(p99=float("nan"), p999=float("nan"), cvar=float("nan"),
                        mean=float("nan"))
        return dict(p99=float(np.percentile(x, 99)), p999=float(np.percentile(x, 99.9)),
                    cvar=cvar_ru(x, 0.95), mean=float(x.mean()))
    return dict(
        n_tasks=int(lat.size),
        viol_total=100.0 * float(vio.mean()),
        viol_reported=100.0 * float(np.mean(lat > 1e3 * cfg.deadline_s)),
        drop_rate=100.0 * float(np.mean(drop)),
        cap_rate=100.0 * float(np.mean(raw > 1e3 * cfg.latency_cap_mult * cfg.deadline_s)),
        viol_delivered=100.0 * float(np.mean(deliv > 1e3 * cfg.deadline_s)) if deliv.size else float("nan"),
        median_eps=float(np.median(eps)),
        median_n=float(np.median(nb)),
        n_iqr=[float(np.percentile(nb, 25)), float(np.percentile(nb, 75))],
        delivered=st(deliv), all_tasks=st(lat),
        infeasible_rate=100.0 * float(np.mean(np.concatenate(infe))),
        per_cell=per_cell,
    )


EXTRA = {"local": ("Local-QR", "agent_local_{s}_{b}.pt", {}),
         "qr_adaptive": ("FedPPO-QR-adaptive", "agent_qr_adaptive_{s}.pt", dict(adaptive_alpha=True)),
         "part3": ("FedPPO-QR-part3", "agent_part3_{s}.pt", dict(clients_per_round=3)),
         "scale10": ("FedPPO-QR-B10", "agent_scale10_{s}.pt", dict(n_abs=10)),
         "qr_nw": ("FedPPO-QR-noweight", "agent_qr_nw_{s}.pt", dict(lambda_cvar=0.0)),
         "mean_w": ("FedPPO-Mean-weight", "agent_mean_w_{s}.pt", dict(n_quantiles=1, weight_scalar_critic=True)),
         "qr_dec": ("FedPPO-QR-stage", "agent_qr_dec_{s}.pt", {})}


def mean_rows(rows):
    out = {}
    for k, v in rows[0].items():
        if k == "per_cell":
            out[k] = [dict(cell=c["cell"], **{f: int(sum(r[k][i][f] for r in rows))
                                             for f in ("n_tasks", "n_viol", "n_drop")})
                      for i, c in enumerate(v)]
        elif isinstance(v, dict):
            out[k] = {kk: float(np.mean([r[k][kk] for r in rows])) for kk in v}
        elif isinstance(v, list):
            out[k] = [float(np.mean([r[k][i] for r in rows])) for i in range(len(v))]
        else:
            out[k] = float(np.mean([r[k] for r in rows]))
    return out


def tune_fixed_n(cfg, step=100, cells=range(1000, 1010), episodes=None):
    from rl import heuristic_fixed_n_action
    episodes = episodes or min(30, cfg.eval_episodes)
    grid = list(range(int(cfg.n_min), int(cfg.n_max) + 1, step))
    if grid[-1] != int(cfg.n_max):
        grid.append(int(cfg.n_max))
    best_n, best_v = None, None
    for n in grid:
        r = evaluate(lambda e, s, df: heuristic_fixed_n_action(e, cfg, n), cfg, 0, episodes, list(cells))
        if best_v is None or r["viol_total"] < best_v:
            best_n, best_v = n, r["viol_total"]
    return best_n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--out", default="main_comparison.json")
    ap.add_argument("--cells", type=int, default=0,
                    help="0: each seed on its own held-out cell (Table II); K > 0: every policy on "
                         "the same K held-out cells, each deterministic rule once, and no fixed-n block")
    ap.add_argument("--cell-offset", type=int, default=0,
                    help="with --cells K: evaluate cells 10100 + offset + c, c < K (the large Monte Carlo "
                         "evaluation uses offset 100, cells 10200-10299, disjoint from training, tuning "
                         "and the common cells)")
    ap.add_argument("--seed-list", default="",
                    help="comma-separated training seeds of the learned arms (default: 0..seeds-1)")
    ap.add_argument("--arms", default=None,
                    help="comma-separated arm names to evaluate (default: all)")
    ap.add_argument("--xi", type=float, default=None,
                    help="residual SIC fraction for every arm (default: the preset's sic_residual)")
    ap.add_argument("--extra", default="",
                    help="comma-separated extra learned arms: local (agent_local_<s>_<b>.pt, mean "
                         "over clients), qr_adaptive (agent_qr_adaptive_<s>.pt)")
    a = ap.parse_args()
    if a.cell_offset and a.cells <= 0:
        raise SystemExit("--cell-offset needs --cells K > 0")
    if a.cell_offset and a.cell_offset < 100:
        raise SystemExit("--cell-offset below 100 would overlap the common cells 10100-10199")
    cells = list(range(a.cell_offset, a.cell_offset + a.cells)) if a.cells > 0 else None
    wanted = None if a.arms is None else set(x for x in a.arms.split(",") if x)
    extra = [x for x in a.extra.split(",") if x]
    for x in extra:
        if x not in EXTRA:
            raise SystemExit(f"--extra: unknown arm {x!r}; choose from {', '.join(EXTRA)}")

    def want(tag):
        return wanted is None or tag in wanted

    import torch
    from config import full_config, describe, strip_variant
    from rl import CVaRPPOAgent, heuristic_action, heuristic_adaptive_n_action, heuristic_fixed_n_action

    base = full_config()
    if a.xi is not None:
        base = dataclasses.replace(base, sic_residual=a.xi)
    a.episodes = a.episodes or base.eval_episodes
    a.seeds = a.seeds or base.seeds
    seed_list = [int(x) for x in a.seed_list.split(",") if x] or list(range(a.seeds))
    base = dataclasses.replace(base, eval_episodes=a.episodes)
    learned = base
    base = strip_variant(base)
    print(describe(learned), flush=True)
    if learned.variant:
        print(f"learned arms under variant {learned.variant}; DDQN and rules without it", flush=True)
    ck = Path(a.ckpt)

    def load_ppo(cfg, p, sd):
        d = torch.load(p, map_location="cpu", weights_only=False)
        if d.get("variant", "") != cfg.variant:
            raise SystemExit(f"{p} was trained under variant {d.get('variant', '')!r}, evaluated under "
                             f"{cfg.variant!r}: set FEDPPO_VARIANT accordingly")
        ag = CVaRPPOAgent(cfg, sd)
        ag.actor.load_state_dict(d["actor"])
        if "critic" in d:
            ag.critic.load_state_dict(d["critic"])
        return ag

    ARMS = {
        "FedPPO-QR":      {},
        "FedPPO-Mean":    dict(n_quantiles=1, lambda_cvar=0.0),
        "Centralized-QR": {},
    }
    out = {}
    order_rows = {}

    def gain_order(act, env, cfg):
        act = np.array(act, copy=True)
        D = cfg.max_devices
        act[D:2 * D] = heuristic_action(env, strip_variant(cfg))[D:2 * D]
        return act

    from rl import DDQNAgent
    rows = []
    for sd in (seed_list if want("FedAvg-DDQN") else []):
        p = ck / f"agent_FedAvg-DDQN_{sd}.pt"
        if not p.exists():
            print(f"  [skip] {p} not found"); continue
        ddqn = DDQNAgent(base, sd)
        ddqn.q.load_state_dict(torch.load(p, map_location="cpu",
                                          weights_only=False)["q"])
        ddqn.eps = 0.0
        r = evaluate(lambda e, s, df: ddqn.act(s, e)[0], base, sd, a.episodes, cells)
        rows.append(r)
        print(f"  {'FedAvg-DDQN':16s} seed {sd}: total {r['viol_total']:6.2f}%  "
              f"reported {r['viol_reported']:6.2f}%  drops {r['drop_rate']:6.2f}%")
    if rows:
        out["FedAvg-DDQN"] = rows

    for tag, over in ARMS.items():
        cfg = dataclasses.replace(learned, **over) if over else learned
        rows = []
        for sd in (seed_list if want(tag) or want(f"{tag}-gain-order") else []):
            p = ck / f"agent_{tag}_{sd}.pt"
            if not p.exists():
                print(f"  [skip] {p} not found"); continue
            ag = load_ppo(cfg, p, sd)
            if want(tag):
                r = evaluate(lambda e, s, df: ag.act_greedy(s, df), cfg, sd, a.episodes, cells)
                rows.append(r)
                print(f"  {tag:16s} seed {sd}: total {r['viol_total']:6.2f}%  "
                      f"reported {r['viol_reported']:6.2f}%  drops {r['drop_rate']:6.2f}%")
            if tag in ("FedPPO-QR", "FedPPO-Mean") and want(f"{tag}-gain-order"):
                r = evaluate(lambda e, s, df: gain_order(ag.act_greedy(s, df), e, cfg), cfg, sd,
                             a.episodes, cells)
                order_rows.setdefault(f"{tag}-gain-order", []).append(r)
        if rows:
            out[tag] = rows

    for x in extra:
        tag, fname, over = EXTRA[x]
        if not want(tag):
            continue
        cfg = dataclasses.replace(learned, **over)
        rows = []
        for sd in seed_list:
            if x == "local":
                paths = [ck / fname.format(s=sd, b=b) for b in range(cfg.n_abs)]
            else:
                paths = [ck / fname.format(s=sd)]
            if not all(p.exists() for p in paths):
                print(f"  [skip] {tag} seed {sd}: {', '.join(str(p) for p in paths if not p.exists())} not found")
                continue
            per_client = []
            for p in paths:
                ag = load_ppo(cfg, p, sd)
                per_client.append(evaluate(lambda e, s, df: ag.act_greedy(s, df), cfg, sd, a.episodes, cells))
            r = per_client[0] if len(per_client) == 1 else mean_rows(per_client)
            rows.append(r)
            print(f"  {tag:16s} seed {sd}: total {r['viol_total']:6.2f}%  "
                  f"reported {r['viol_reported']:6.2f}%  drops {r['drop_rate']:6.2f}%")
        if rows:
            out[tag] = rows

    rules = [("Heuristic", lambda e, s, df: heuristic_action(e, base)),
             ("Heuristic-adaptive-n",
              lambda e, s, df: heuristic_adaptive_n_action(e, base, 1e-2)),
             ("Heuristic-nmax",
              lambda e, s, df: heuristic_fixed_n_action(e, base, base.n_max))]
    if want("Heuristic-tuned-n"):
        n_tuned = tune_fixed_n(base)
        print(f"  tuned fixed blocklength (chosen on cells 11100-11109, not the test cells): n_k = {n_tuned}")
        rules.append(("Heuristic-tuned-n", lambda e, s, df: heuristic_fixed_n_action(e, base, n_tuned)))
    if not base.rate_split:
        from rl import heuristic_deadline_n_action
        rules.append(("Heuristic-deadline-n", lambda e, s, df: heuristic_deadline_n_action(e, base)))
        oma = dataclasses.replace(base, access="oma")
        if want("OMA-tuned-n"):
            n_tuned_oma = tune_fixed_n(oma)
            print(f"  tuned fixed blocklength under OMA: n_k = {n_tuned_oma}")
            rules.append(("OMA-tuned-n", lambda e, s, df: heuristic_fixed_n_action(e, oma, n_tuned_oma), oma))
        rules.append(("OMA-deadline-n", lambda e, s, df: heuristic_deadline_n_action(e, oma), oma))
    for rule in rules:
        tag, fn = rule[0], rule[1]
        if not want(tag):
            continue
        cfg_rule = rule[2] if len(rule) > 2 else base
        rows = []
        for sd in (range(a.seeds) if cells is None else [0]):
            r = evaluate(fn, cfg_rule, sd, a.episodes, cells)
            rows.append(r)
            label = f"seed {sd}" if cells is None else f"{len(cells)} cells"
            print(f"  {tag:20s} {label}: total {r['viol_total']:6.2f}%  "
                  f"reported {r['viol_reported']:6.2f}%  drops {r['drop_rate']:6.2f}%")
        out[tag] = rows
    out.update(order_rows)

    json.dump(out, open(a.out, "w"), indent=2)

    if cells is not None:
        summary(out)
        print(f"\nwrote {a.out}")
        return 0

    fixed = {}
    for nk in (350, 500, 800):
        fixed[f"n{nk}"] = [evaluate(lambda e, s, df, nk=nk: heuristic_fixed_n_action(e, base, nk),
                                    base, sd, a.episodes) for sd in range(a.seeds)]
        print(f"  Heuristic, n_k fixed at {nk}: total "
              f"{np.mean([r['viol_total'] for r in fixed[f'n{nk}']]):6.2f}%", flush=True)
    Path("results").mkdir(exist_ok=True)
    json.dump(fixed, open("results/heuristic_fixed_n.json", "w"), indent=2)

    summary(out)
    print(f"\nwrote {a.out}")
    return 0


def summary(out):
    print(f"\n{'arm':22s}{'viol_total':>12}{'viol_reported':>15}{'drop_rate':>11}"
          f"{'p99 deliv':>11}{'med eps':>10}")
    for tag, rows in out.items():
        m = lambda k: np.mean([r[k] for r in rows])
        print(f"{tag:22s}{m('viol_total'):12.2f}{m('viol_reported'):15.2f}"
              f"{m('drop_rate'):11.2f}"
              f"{np.mean([r['delivered']['p99'] for r in rows]):11.3f}"
              f"{np.median([r['median_eps'] for r in rows]):10.2e}")


if __name__ == "__main__":
    raise SystemExit(main())
