from __future__ import annotations
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import numpy as np

CODE = Path(__file__).resolve().parent
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def plan_hash():
    plan = json.load(open(CODE / "r3h_plan.json"))
    t = (CODE / "R3.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    a, b = "<!-- r3h:start -->", "<!-- r3h:end -->"
    h = hashlib.sha256(t.split(a, 1)[1].split(b, 1)[0].strip().encode("utf-8")).hexdigest()
    check("r3h block hash equals r3h_plan.json", h == plan["r3h_block_sha256"], h[:16])


def pipeline_flag():
    import config
    saved = os.environ.pop("FEDPPO_PIPELINE", None)
    os.environ["FEDPPO_MODEL"] = "r3"
    c0 = config.full_config()
    os.environ["FEDPPO_PIPELINE"] = "r3h"
    c1 = config.full_config()
    if saved is None:
        os.environ.pop("FEDPPO_PIPELINE")
    else:
        os.environ["FEDPPO_PIPELINE"] = saved
    check("pipeline unset: guard off, per-ABS reward", c0.kl_target == 0.0 and c0.reward_norm == "abs")
    check("pipeline r3h: guard 0.02, lr cap 3e-4 (the r3e rate), task reward",
          c1.kl_target == 0.02 and c1.lr_actor_max == 3e-4 == c1.lr_actor and c1.reward_norm == "task"
          and c1.kl_max_rejects == 20)
    return c1


def reward_norm(cfg):
    from sim_core import AerialEdgeEnv
    from rl import heuristic_deadline_n_action
    from config import strip_variant
    rc = strip_variant(cfg)
    worst = 0.0
    for seed in range(5):
        env = AerialEdgeEnv(rc, 0, 4242 + seed)
        env.reset()
        for _ in range(20):
            _, r, _, info = env.step(heuristic_deadline_n_action(env, rc))
            lat, vio = info["latencies"], info["violated"]
            m_bar = 0.5 * (rc.devices_per_abs[0] + rc.devices_per_abs[1])
            ref = -(rc.latency_weight * lat.sum() / rc.deadline_s + env.mu * vio.sum()) / m_bar
            worst = max(worst, abs(r - ref))
    check("task-normalized reward equals -(sum T/T_max + mu sum chi)/m_bar", worst < 1e-12, f"max err {worst:.1e}")


def kl_estimator():
    rng = np.random.default_rng(0)
    m0, s0, m1, s1 = 0.0, 0.135, 0.03, 0.14
    a = rng.normal(m0, s0, 2_000_000)
    lr = (-0.5 * ((a - m1) / s1) ** 2 - np.log(s1)) - (-0.5 * ((a - m0) / s0) ** 2 - np.log(s0))
    x = (np.exp(lr) - 1.0) - lr
    exact = np.log(s1 / s0) + (s0 ** 2 + (m0 - m1) ** 2) / (2 * s1 ** 2) - 0.5
    se = x.std() / np.sqrt(len(x))
    check("E_old[(rho-1) - log rho] = KL(old || new)", abs(x.mean() - exact) < 4 * se,
          f"MC {x.mean():.6f} +- {se:.6f}, exact {exact:.6f}")


def guard_invariant(cfg):
    import torch
    from rl import CVaRPPOAgent
    from sim_core import AerialEdgeEnv
    from train import collect_ppo
    c = dataclasses.replace(cfg, episodes_per_round=4)
    ag = CVaRPPOAgent(c, 0)
    env = AerialEdgeEnv(c, 0, 99)
    batch, _, _ = collect_ppo(ag, env, c)
    S = torch.as_tensor(np.array(batch["s"]), dtype=torch.float32)
    DF = torch.as_tensor(np.array(batch["df"]), dtype=torch.float32)
    MK = ag._dim_mask(np.array(batch["m"]))
    A = torch.as_tensor(np.array(batch["a"]), dtype=torch.float32)
    LP = torch.as_tensor(np.array(batch["logp"]), dtype=torch.float32)
    worst = 0.0
    for _ in range(3):
        ag.update(batch)
        with torch.no_grad():
            lr = (ag.actor.dist(S, DF).log_prob(A) * MK).sum(-1) - LP
            kl = float(((lr.exp() - 1.0) - lr).mean()) / max(float(MK.sum(-1).mean()), 1.0)
        worst = max(worst, kl)
        batch, _, _ = collect_ppo(ag, env, c)
        S = torch.as_tensor(np.array(batch["s"]), dtype=torch.float32)
        DF = torch.as_tensor(np.array(batch["df"]), dtype=torch.float32)
        MK = ag._dim_mask(np.array(batch["m"]))
        A = torch.as_tensor(np.array(batch["a"]), dtype=torch.float32)
        LP = torch.as_tensor(np.array(batch["logp"]), dtype=torch.float32)
    check("per-entry KL of each update <= 1.5 x target", worst <= 1.5 * c.kl_target + 1e-9,
          f"max {worst:.5f}, limit {1.5 * c.kl_target:.5f}")


def tail_weight_identity():
    from scipy import integrate, stats
    from scipy.optimize import brentq
    sig, c, kap, beta = 0.5, 0.3, 4.0, 0.05
    r_of = lambda a: -(a - c) ** 2
    pdf = lambda a, th: stats.norm.pdf(a, th, sig)
    Er = lambda th: integrate.quad(lambda a: r_of(a) * pdf(a, th), -np.inf, np.inf)[0]

    def G(th, q):
        d = np.sqrt(-q)
        f = lambda a: (r_of(a) - q) * pdf(a, th)
        return integrate.quad(f, -np.inf, c - d)[0] + integrate.quad(f, c + d, np.inf)[0]

    def P(th, q):
        d = np.sqrt(-q)
        return stats.norm.cdf(c - d, th, sig) + stats.norm.sf(c + d, th, sig)

    def cvar(th):
        qb = brentq(lambda q: P(th, q) - beta, -50, -1e-12)
        return qb + G(th, qb) / beta

    rng = np.random.default_rng(1)
    a = rng.normal(0.0, sig, 4_000_000)
    r = r_of(a)
    q0, b0 = np.quantile(r, beta), r.mean()
    g = (1 + kap * (r <= q0)) * (r - b0) * a / sig ** 2
    h = 1e-4
    d = lambda f: (f(h) - f(-h)) / (2 * h)
    pred = d(Er) + kap * (beta * d(cvar) + (q0 - b0) * d(lambda t: P(t, q0)))
    se = g.std() / np.sqrt(len(g))
    check("tail-weighted gradient = grad[E r + zeta((1-a) CVaR - E[(b - q) 1{r <= q}])]",
          abs(g.mean() - pred) < 4 * se, f"MC {g.mean():.5f} +- {se:.5f}, formula {pred:.5f}")


def train_population(cfg):
    from sim_core import AerialEdgeEnv
    from sanity_check import train_population_viol
    seen = []

    def pol(env, s, df):
        seen.append((env.abs_id, env.n_dev, tuple(env.Lk), tuple(env.ck)))
        from rl import heuristic_fixed_n_action
        return heuristic_fixed_n_action(env, dataclasses.replace(cfg, init_n=0.0), 1200)

    c = dataclasses.replace(cfg, variant="", bl_residual="none", fixed_controls=True)
    train_population_viol(pol, c, 3, 1)
    ok = True
    for b in range(c.n_abs):
        ref = AerialEdgeEnv(c, b, 3 * 100 + b)
        rows = [x for x in seen if x[0] == b]
        ok &= bool(rows) and all(x[1] == ref.n_dev and x[2] == tuple(ref.Lk) and x[3] == tuple(ref.ck)
                                 for x in rows)
    check("training-population evaluation uses the training devices, packets and intensities", ok)


def main() -> int:
    os.environ.setdefault("FEDPPO_MODEL", "r3")
    plan_hash()
    cfg = pipeline_flag()
    reward_norm(cfg)
    kl_estimator()
    os.environ["FEDPPO_VARIANT"] = "V3:-2"
    import config
    os.environ["FEDPPO_PIPELINE"] = "r3h"
    guard_invariant(config.full_config())
    os.environ.pop("FEDPPO_VARIANT")
    tail_weight_identity()
    train_population(config.full_config())
    print(f"\ncheck_r3h: {'all checks passed' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
