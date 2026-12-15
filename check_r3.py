import dataclasses
import json
import math
from pathlib import Path
import numpy as np

from config import (Config, airtime_s, r3_overrides, worst_case_latency, check, nr_point_overrides,
                    nr_symbol_s, feedback_time, fixed_proc_time, deadline_harq_limit, harq_budget)
from sim_core import AerialEdgeEnv, block_error
from evaluate_arms import evaluate
from rl import heuristic_action, heuristic_adaptive_n_action, CVaRPPOAgent
from train import dual_step

results = []


def report(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")


class Draws:
    def __init__(self, seq):
        self.seq = list(seq)

    def random(self):
        return self.seq.pop(0)


def two_device_env(cfg, g, n_block):
    env = AerialEdgeEnv(cfg, 0, 0)
    env.n_dev = 2
    env.Lk = np.array([300.0, 300.0])
    env.ck = np.array([1000.0, 1000.0])
    env.workload = env.Lk * env.ck
    env.Pk = np.full(2, env.pmax)
    env.gain = np.array(g, dtype=float)
    return env, np.array(n_block, dtype=float)


def close(a, b, tol=1e-12):
    return abs(a - b) <= tol * max(1.0, abs(b))


class Recorder:
    def __init__(self, rng):
        self.rng, self.log = rng, []

    def random(self, size=None):
        x = self.rng.random(size)
        self.log.append(x)
        return x


def Qf(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def eps_eq6(g, L, n):
    V = 1.0 - (1.0 + g) ** -2
    return Qf(math.sqrt(n / V) * (math.log2(1.0 + g) - L / n) / math.log2(math.e))


def ref_air(cfg, nb):
    if not cfg.nr_airtime:
        return nb / cfg.bandwidth_hz
    ts = (2048 + 144) * 64 / 2 / (480e3 * 4096)
    for d in (2, 4, 7, 14):
        if nb <= (d - 1) * 288:
            return d * ts
    raise ValueError(nb)


def reference_step(cfg, env, action, gain, draws, mu):
    D, n = cfg.max_devices, env.n_dev
    W, N, tfb = cfg.bandwidth_hz, harq_budget(cfg), feedback_time(cfg)
    N0W = 10 ** ((cfg.noise_psd_dbm_hz + 10 * math.log10(W) + cfg.noise_figure_db) / 10.0)
    chase = cfg.harq_combining == "chase"
    xi = cfg.sic_residual
    P = 10 ** (cfg.pmax_dbm / 10.0)
    q = list(action[D:2 * D][:n])
    fl = list(action[2 * D:3 * D][:n])
    if cfg.heuristic_offset:
        lg = [math.log10(gain[k] + 1e-30) for k in range(n)]
        ld = [math.log(env.workload[k]) for k in range(n)]
        q = [q[k] - (lg[k] - sum(lg) / n) for k in range(n)]
        fl = [fl[k] + (ld[k] - sum(ld) / n) for k in range(n)]
    seq = sorted(range(n), key=lambda u: q[u])
    m = max(fl); e = [math.exp(x - m) for x in fl]
    f = [(cfg.cpu_floor / n + (1 - cfg.cpu_floor) * x / sum(e)) * cfg.fmax_hz for x in e]
    nb = [min(max(round(cfg.n_min + (cfg.n_max - cfg.n_min) / (1.0 + math.exp(-action[3 * D + k]))),
                  cfg.n_min), cfg.n_max) for k in range(n)]
    rx = [P * gain[k] for k in range(n)]
    L = list(env.Lk)
    t_tx, drop = [0.0] * n, [False] * n
    if cfg.access == "oma":
        u = np.stack([np.asarray(d).ravel() for d in draws[:N]], axis=1) if chase \
            else draws[0].reshape(n, N)
        for k in range(n):
            air = max(nb[k], cfg.oma_min_uses * n)
            nu = round(air / n)
            g1 = rx[k] / (N0W / n)
            if chase:
                A, drop[k], prev = N, True, 1.0
                for j in range(N):
                    ej = eps_eq6((j + 1) * g1, L[k], nu)
                    if u[k, j] < 1.0 - min(1.0, ej / prev):
                        A, drop[k] = j + 1, False
                        break
                    prev = ej
            else:
                ek = eps_eq6(g1, L[k], nu)
                ok = [u[k, j] < 1.0 - ek for j in range(N)]
                A = ok.index(True) + 1 if any(ok) else N
                drop[k] = not any(ok)
            t_tx[k] = ref_air(cfg, air) + (A - 1) * (ref_air(cfg, air) + tfb)
    else:
        it = iter([float(x) for x in draws])
        active = set(range(n))
        decoded = set()
        last_eps = {}
        S = 0.0
        for r in range(N):
            act = [k for k in seq if k in active]
            if not act:
                break
            done_now = set()
            for j, k in enumerate(act):
                nz = N0W / (r + 1) if chase else N0W
                if cfg.overlap_interference:
                    t_idx = np.arange(int(round(nb[k])))
                    I_t = np.zeros(t_idx.size)
                    for u in act:
                        if u == k:
                            continue
                        w = 1.0 if u not in done_now else xi
                        I_t += w * rx[u] * (t_idx < nb[u])
                    if chase:
                        for u in decoded:
                            I_t += xi * rx[u] * (t_idx < nb[u])
                    gt = rx[k] / (I_t + nz)
                    C = float(np.sum(np.log2(1 + gt)))
                    Vn = float(np.sum(1 - (1 + gt) ** -2))
                    ek = 0.5 * math.erfc(((C - L[k]) / (math.sqrt(Vn) * math.log2(math.e))) / math.sqrt(2))
                else:
                    interf = sum(rx[u] for u in act if u != k and u not in done_now)
                    resid = xi * sum(rx[u] for u in act if u != k and u in done_now)
                    if chase:
                        resid += xi * sum(rx[u] for u in decoded)
                    ek = eps_eq6(rx[k] / (interf + resid + nz), L[k], nb[k])
                pf = min(1.0, ek / last_eps.get(k, 1.0)) if chase else ek
                last_eps[k] = ek
                tk = S + ref_air(cfg, max(nb[u] for u in act[:j + 1]))
                if next(it) < 1.0 - pf:
                    done_now.add(k); active.discard(k); t_tx[k] = tk
                elif r == N - 1:
                    drop[k] = True; active.discard(k); t_tx[k] = tk
            decoded |= done_now
            S += ref_air(cfg, max(nb[u] for u in act)) + tfb
    t_tx = [x + fixed_proc_time(cfg) for x in t_tx]
    T = [(math.inf if cfg.drop_latency == "inf" else t_tx[k]) if drop[k]
         else t_tx[k] + L[k] * env.ck[k] / f[k] for k in range(n)]
    viol = [drop[k] or T[k] > cfg.deadline_s for k in range(n)]
    cap = cfg.latency_cap_mult * cfg.deadline_s
    lat = [min(x, cap) for x in T]
    reward = -(cfg.latency_weight * sum(lat) / n / cfg.deadline_s + mu * sum(viol) / n)
    return dict(t_tx=t_tx, drop=drop, lat=lat, viol=viol, reward=reward)


def compare_with_equations(cfg, label, policy, steps=400):
    env = AerialEdgeEnv(cfg, 0, 4242)
    env.mu = 3.7
    rng = np.random.default_rng(7)
    worst = dict(t=0.0, lat=0.0, rew=0.0, flags=0)
    for _ in range(steps):
        if env.rng.random() < 0.05:
            env.reset()
        a = policy(env, rng)
        gain = env.gain.copy()
        env.rng_dec = Recorder(env.rng_dec.rng if isinstance(env.rng_dec, Recorder) else env.rng_dec)
        _, r, _, info = env.step(a)
        ref = reference_step(cfg, env, a, gain, env.rng_dec.log, env.mu)
        worst["t"] = max(worst["t"], float(np.max(np.abs(np.array(ref["t_tx"]) - info["t_tx"]))))
        worst["lat"] = max(worst["lat"], float(np.max(np.abs(np.array(ref["lat"]) - info["latencies"]))))
        worst["rew"] = max(worst["rew"], abs(ref["reward"] - r))
        worst["flags"] += int(np.sum(np.array(ref["drop"]) != info["dropped"])
                              + np.sum(np.array(ref["viol"]) != info["violated"]))
    ok = worst["t"] < 1e-15 and worst["lat"] < 1e-15 and worst["rew"] < 1e-12 and worst["flags"] == 0
    report(f"{label}: simulator equals the written equations ({steps} intervals)", ok,
           f"max |dT_tx| {worst['t']:.1e} s, max |dlatency| {worst['lat']:.1e} s, "
           f"max |dreward| {worst['rew']:.1e}, flag mismatches {worst['flags']}")


def deadline_rule_ref(env, cfg):
    n, W, tfb = env.n_dev, cfg.bandwidth_hz, feedback_time(cfg)
    N0W = 10 ** ((cfg.noise_psd_dbm_hz + 10 * math.log10(W) + cfg.noise_figure_db) / 10.0)
    P = 10 ** (cfg.pmax_dbm / 10.0)
    lg = [math.log10(env.gain[k] + 1e-30) for k in range(n)]
    pos = {u: i for i, u in enumerate(sorted(range(n), key=lambda u: -(lg[u] - sum(lg) / n)))}
    ld = [math.log(env.workload[k]) for k in range(n)]
    fl = [x - sum(ld) / n for x in ld]
    e = [math.exp(x - max(fl)) for x in fl]
    f = [(cfg.cpu_floor / n + (1 - cfg.cpu_floor) * x / sum(e)) * cfg.fmax_hz for x in e]
    rx = [P * env.gain[k] for k in range(n)]
    NH = harq_budget(cfg)
    grid = list(range(cfg.n_min, cfg.n_max + 1, 10))
    pvt, budget = {}, {}
    for k in range(n):
        later = sum(rx[u] for u in range(n) if pos[u] > pos[k])
        earlier = sum(rx[u] for u in range(n) if pos[u] < pos[k])
        budget[k] = cfg.deadline_s - fixed_proc_time(cfg) - env.Lk[k] * env.ck[k] / f[k]
        for nb in grid:
            for m in range(1, NH + 1):
                pvt[k, nb, m] = max(eps_eq6(rx[k] / (later + cfg.sic_residual * earlier + N0W / m),
                                            env.Lk[k], nb), 1e-6)
    if cfg.rule_timing != "sync":
        best = []
        for k in range(n):
            top, arg = None, None
            for nb in grid:
                m = min(max(math.floor((budget[k] - ref_air(cfg, nb)) / (ref_air(cfg, nb) + tfb)) + 1, 0), NH)
                pv = pvt[k, nb, m] if m >= 1 else 1.0
                if top is None or pv < top:
                    top, arg = pv, nb
            best.append(arg)
        return best, [pos[k] for k in range(n)], f
    caps = grid[::5] + ([grid[-1]] if grid[-1] not in grid[::5] else [])
    seq = sorted(range(n), key=lambda u: pos[u])
    top_total, best = None, None
    for L in caps:
        Pmax, total, ch = 0, 0.0, {}
        for k in seq:
            top, arg = None, None
            for nb in grid:
                if nb > L:
                    break
                m = math.floor((budget[k] - ref_air(cfg, max(nb, Pmax))) / (ref_air(cfg, L) + tfb)) + 1
                m = min(max(m, 0), NH)
                pv = pvt[k, nb, m] if m >= 1 else 1.0
                if top is None or pv < top:
                    top, arg = pv, nb
            ch[k] = arg; total += top; Pmax = max(Pmax, arg)
        if top_total is None or total < top_total:
            top_total, best = total, [ch[k] for k in range(n)]
    return best, [pos[k] for k in range(n)], f


def final_revision_checks(cfg):
    import contextlib, io, os, subprocess, sys, tempfile, torch
    from config import variant_overrides, strip_variant
    from rl import (bl_residual_logit, heuristic_fixed_n_action, heuristic_deadline_n_action,
                    DiscreteActionBook)
    import stats_common as sc
    D = cfg.max_devices
    v1 = dataclasses.replace(cfg, **variant_overrides("V1"))

    lo, hi = cfg.n_min, cfg.n_max
    trip, env = [], AerialEdgeEnv(cfg, 0, 3)
    for nk in range(lo, hi + 1, 10):
        p = min(max((nk - lo) / (hi - lo), 1e-4), 1 - 1e-4)
        hand = math.log(p / (1 - p))
        a = np.zeros(4 * D); a[3 * D:] = hand
        trip.append(close(float(bl_residual_logit(cfg, nk)), hand)
                    and round(lo + (hi - lo) / (1 + math.exp(-hand))) == nk
                    and np.all(env._decode_action(a)[4] == nk))
    l150 = float(bl_residual_logit(cfg, 150))
    report("residual logit l(n): every n in {150, 160, ..., 3000} decodes back to n; l(150) = -9.2102",
           all(trip) and abs(l150 - (-9.2102)) < 5e-5 and len(trip) == 286, f"l(150) = {l150:.5f}")

    same, ref_ok, steps = True, True, 0
    for cell in (0, 5, 9):
        eb, ev = AerialEdgeEnv(cfg, 0, 10_100 + cell), AerialEdgeEnv(v1, 0, 10_100 + cell)
        for _ in range(25):
            ab = heuristic_deadline_n_action(eb, cfg)
            _, _, ob, fb, nbb = eb._decode_action(ab)
            _, _, ov, fv, nbv = ev._decode_action(np.zeros(4 * D))
            nb_ref, pos_ref, f_ref = deadline_rule_ref(ev, v1)
            same &= bool(np.array_equal(ob, ov) and np.array_equal(fb, fv) and np.array_equal(nbb, nbv))
            ref_ok &= (nbv.astype(int).tolist() == nb_ref and ov.tolist() == pos_ref
                       and all(close(fv[k], f_ref[k]) for k in range(ev.n_dev)))
            _, _, _, ib = eb.step(ab); _, _, _, iv = ev.step(np.zeros(4 * D))
            same &= bool(np.array_equal(ib["latencies"], iv["latencies"]))
            steps += 1
    report("V1: zero action gives the deadline rule's n_k, order and CPU shares (cells 10100, 10105, 10109)",
           same, f"{steps} intervals, identical to heuristic_deadline_n_action under the preset")
    report("V1: zero action equals a scalar re-implementation of the deadline rule", ref_ok)

    ag0, ag1 = CVaRPPOAgent(cfg, 11), CVaRPPOAgent(v1, 11)
    torch.manual_seed(11)
    sd_, h = AerialEdgeEnv.STATE_DIM, cfg.hidden
    ref = [torch.nn.Linear(sd_, h), torch.nn.Linear(h, h), torch.nn.Linear(h + 4, h), torch.nn.Linear(h, 4)]
    names = ["body.0", "body.2", "dev_head.0", "dev_head.2"]
    st0, st1 = ag0.actor.state_dict(), ag1.actor.state_dict()
    unchanged = all(torch.equal(st0[f"{nm}.{w}"], getattr(l, w)) for nm, l in zip(names, ref)
                    for w in ("weight", "bias"))
    ls_ref = torch.tensor([-1.2] * (3 * D) + [-0.8] * D)
    unchanged &= torch.equal(st0["log_std"], ls_ref)
    zero_last = (float(st1["dev_head.2.weight"].abs().sum()) == 0.0 and float(st1["dev_head.2.bias"].abs().sum()) == 0.0
                 and all(torch.equal(st0[k], st1[k]) for k in st0 if not k.startswith("dev_head.2"))
                 and all(torch.equal(x, y) for x, y in zip(ag0.critic.state_dict().values(),
                                                           ag1.critic.state_dict().values())))
    g = np.random.default_rng(1)
    greedy0 = all(np.all(ag1.act_greedy(g.normal(0, 3, sd_).astype(np.float32),
                                        g.normal(0, 3, (D, 4)).astype(np.float32)) == 0.0) for _ in range(20))
    report("V1: last layer of the per-device head starts at zero, so act_greedy is exactly 0; body, "
           "first head layer and critic are those of the default", zero_last and greedy0)
    report("flag off: actor parameters equal a hand-built network from the same torch seed, log std -1.2/-0.8",
           unchanged)

    ag2 = CVaRPPOAgent(dataclasses.replace(cfg, init_log_std_ctrl=-3.0, init_log_std_n=-2.0), 0)
    _, std = ag2.actor(torch.zeros(1, sd_), torch.zeros(1, D, 4))
    std = std.detach().numpy().ravel()
    o2, o3 = variant_overrides("V2:-3"), variant_overrides("V3:-2")
    report("initial stds: e^-3 = 0.049787 on order/CPU/rho entries, e^-2 = 0.135335 on blocklength entries; "
           "V2:L sets both, V3:L the blocklength one and fixed controls",
           np.allclose(std[:3 * D], 0.049787, atol=5e-7) and np.allclose(std[3 * D:], 0.135335, atol=5e-7)
           and o2["init_log_std_ctrl"] == o2["init_log_std_n"] == -3.0 and o3["fixed_controls"]
           and o3["init_log_std_n"] == -2.0 and "init_log_std_ctrl" not in o3,
           f"std {std[0]:.6f}, {std[-1]:.6f}")

    env = AerialEdgeEnv(v1, 0, 5)
    raised = 0
    for fn in (lambda: heuristic_action(env, v1), lambda: heuristic_fixed_n_action(env, v1, 900),
               lambda: heuristic_adaptive_n_action(env, v1), lambda: heuristic_deadline_n_action(env, v1),
               lambda: DiscreteActionBook(v1)):
        try:
            fn()
        except ValueError:
            raised += 1
    v3 = dataclasses.replace(cfg, **variant_overrides("V3:-2"))
    report("rules and the DDQN action book refuse bl_residual; strip_variant gives them the preset",
           raised == 5 and strip_variant(v3) == cfg and strip_variant(cfg) == cfg
           and strip_variant(v3).bl_residual == "none", f"{raised} of 5 raised")

    env_r, env_v = AerialEdgeEnv(cfg, 0, 11_100), AerialEdgeEnv(v1, 0, 11_100)
    static_ok, tiny_ok = True, True
    rng_n = np.random.default_rng(0)
    for _ in range(10):
        lg = np.log10(env_v.gain + 1e-30)
        pos = np.argsort(np.argsort(-lg))
        noise_n = np.zeros(4 * D); noise_n[3 * D:] = rng_n.normal(0, 0.45, D)
        _, _, o_n, f_n, _ = env_v._decode_action(noise_n)
        _, _, o_r, f_r, n_r = env_r._decode_action(heuristic_deadline_n_action(env_r, cfg))
        tiny = np.zeros(4 * D); tiny[D:] = rng_n.normal(0, math.exp(-30), 3 * D)
        _, _, o_t, f_t, n_t = env_v._decode_action(tiny)
        static_ok &= bool(np.array_equal(o_n, pos) and np.array_equal(o_n, o_r) and np.array_equal(f_n, f_r))
        tiny_ok &= bool(np.array_equal(o_t, o_r) and np.allclose(f_t, f_r, rtol=1e-12) and np.array_equal(n_t, n_r))
        a0 = heuristic_deadline_n_action(env_r, cfg)
        env_r.step(a0); env_v.step(np.zeros(4 * D))
    report("noise screen: noise on the blocklength head alone keeps the static order and CPU shares; "
           "noise of std e^-30 on all heads leaves the rule unchanged", static_ok and tiny_ok)

    d10 = np.ones(10)
    alt = np.array([1.0, -1.0] * 5)
    report("sign-flip test: d = +1 on 10 seeds gives p = 2/1024 = 0.001953; alternating +-1 gives 1; "
           "d = (1, 2, 3) gives 2/8",
           close(sc.sign_flip_test(d10), 0.001953125) and sc.sign_flip_test(alt) == 1.0
           and close(sc.sign_flip_test([1.0, 2.0, 3.0]), 0.25) and sc.k_worse(alt) == 5,
           f"p = {sc.sign_flip_test(d10):.6f}")
    report("Holm: [0.01, 0.04, 0.03] -> [0.03, 0.06, 0.06]",
           np.allclose(sc.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06], atol=1e-15))
    u3000, u2900 = sc.clopper_pearson_upper(0, 3000), sc.clopper_pearson_upper(0, 2900)
    report("Clopper-Pearson one-sided 95%: 0 of 3000 gives 0.099808% (meets 0.1%), 0 of 2900 gives "
           "0.103248% (does not); equals 1 - 0.05^(1/n)",
           abs(100 * u3000 - 0.099808) < 5e-7 and abs(100 * u2900 - 0.103248) < 5e-7
           and close(u3000, 1 - 0.05 ** (1 / 3000), 1e-9) and u3000 <= 1e-3 < u2900,
           f"{100 * u3000:.6f}%, {100 * u2900:.6f}%")
    nz = np.array([[100.0, 200.0, 300.0], [150.0, 250.0, 350.0]])
    z0 = sc.bootstrap_rate(np.zeros_like(nz), nz)
    c0 = sc.bootstrap_rate(0.02 * nz, nz)
    r1, r2 = sc.bootstrap_rate([[1.0, 3.0]], [[10.0, 10.0]]), sc.bootstrap_rate([[1.0, 3.0]], [[10.0, 10.0]])
    dz = sc.bootstrap_diff(0.02 * nz, nz, 0.02 * nz[:1], nz[:1])
    report("bootstrap: zeros give [0, 0]; constant rate c gives [c, c]; cells {0.1, 0.3} give [0.1, 0.3] "
           "around 0.2; same rng, same interval; equal arms give a zero difference",
           z0 == (0.0, 0.0, 0.0) and all(close(x, 0.02) for x in c0)
           and close(r1[0], 0.2) and close(r1[1], 0.1) and close(r1[2], 0.3) and r1 == r2
           and all(abs(x) < 1e-15 for x in dz), f"{r1}")
    sm = sc.seeds_meeting([[0.0, 0.0], [0.0, 5.0]], [[1500.0, 1500.0], [1500.0, 1500.0]], 1e-3)
    report("seeds meeting delta: point, Clopper-Pearson and cell-bootstrap counts on a two-seed example",
           (sm["point"], sm["cp"], sm["boot"]) == (1, 1, 1), f"{sm['point']}, {sm['cp']}, {sm['boot']}")

    from evaluate_arms import mean_rows
    rule_fn = lambda e, s, df: heuristic_deadline_n_action(e, cfg)
    both = evaluate(rule_fn, cfg, 0, 2, [0, 1])
    single = evaluate(rule_fn, cfg, 0, 2, [0])["per_cell"] + evaluate(rule_fn, cfg, 0, 2, [1])["per_cell"]
    other = evaluate(rule_fn, cfg, 1, 2, [0, 1])
    rows2 = [dict(viol_total=1.0, n_iqr=[1.0, 3.0], delivered=dict(p99=2.0),
                  per_cell=[dict(cell=0, n_tasks=10, n_viol=1, n_drop=0)]),
             dict(viol_total=3.0, n_iqr=[3.0, 5.0], delivered=dict(p99=4.0),
                  per_cell=[dict(cell=0, n_tasks=10, n_viol=3, n_drop=2)])]
    mr = mean_rows(rows2)
    report("common cells: cells=[0, 1] gives the per-cell counts of two single-cell runs; the seed does not "
           "enter (rule rows of seeds 0 and 1 identical); client rows are averaged, counts summed",
           both["per_cell"] == single and json.dumps(both) == json.dumps(other)
           and sum(c["n_tasks"] for c in both["per_cell"]) == both["n_tasks"]
           and mr["viol_total"] == 2.0 and mr["n_iqr"] == [2.0, 4.0] and mr["delivered"]["p99"] == 3.0
           and mr["per_cell"] == [dict(cell=0, n_tasks=20, n_viol=4, n_drop=2)])

    here = Path(__file__).resolve().parent
    outs = {}
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "ckpt").mkdir()
        for key, extra_args, var in (("plain", [], ""), ("xi0", ["--xi", "0"], ""), ("variant", [], "V3:-2")):
            envv = dict(os.environ, FEDPPO_MODEL="r3", FEDPPO_QUICK="0")
            envv.pop("FEDPPO_VARIANT", None)
            if var:
                envv["FEDPPO_VARIANT"] = var
            subprocess.run([sys.executable, str(here / "evaluate_arms.py"), "--ckpt", "ckpt", "--seeds", "2",
                            "--episodes", "1", "--cells", "2", "--arms", "Heuristic-deadline-n,OMA-deadline-n",
                            "--out", f"{key}.json", *extra_args], cwd=tmp, env=envv, check=True,
                           capture_output=True)
            outs[key] = (Path(tmp) / f"{key}.json").read_bytes()
        fixed_n = (Path(tmp) / "results").exists()
    report("evaluate_arms.py: --xi 0 and FEDPPO_VARIANT=V3:-2 give byte-identical rule rows; with --cells "
           "each rule is one row and the fixed-n block is skipped",
           outs["plain"] == outs["xi0"] == outs["variant"] and not fixed_n
           and all(len(v) == 1 for v in json.loads(outs["plain"]).values()))

    from train import train_ppo
    tiny = dataclasses.replace(cfg, n_abs=2, hidden=16, n_quantiles=5, episodes_per_round=1,
                               steps_per_episode=4, fed_rounds=2, eval_episodes=4, minibatch=8, local_epochs=1)
    calls = []

    def hook(rnd, ag):
        e = AerialEdgeEnv(tiny, 0, 20_000)
        s_ = e.reset(); df_, _ = e.device_features()
        e.step(ag.act_greedy(s_, df_))
        calls.append(rnd)
    with contextlib.redirect_stdout(io.StringIO()):
        a_plain, *_ = train_ppo(tiny, 3, mode="fed")
        a_hook, *_ = train_ppo(tiny, 3, mode="fed", round_hook=hook)
    report("train_ppo round hook: called once per round and leaves the trained parameters unchanged",
           calls == [0, 1] and all(torch.equal(x, y) for x, y in zip(a_plain.actor.state_dict().values(),
                                                                     a_hook.actor.state_dict().values())))


def lab_checks(cfg):
    import tempfile, torch
    import stats_common as sc
    from sanity_check import sanity_config, sanity_b_config, b_suffix
    from r3_stats import common_report
    from confirm_r3e import prereg_sha256, criteria, rows_identical
    from lab_r3e import folder
    D = cfg.max_devices

    sb = sanity_b_config(cfg, 150, 8.0, -2.0)
    _, std = CVaRPPOAgent(sb, 0).actor(torch.zeros(1, AerialEdgeEnv.STATE_DIM), torch.zeros(1, D, 4))
    std = std.detach().numpy().ravel()
    report("sanity check at B: --log-std-n -2 starts the blocklength std at e^-2 = 0.135335, other entries "
           "and every other field unchanged; the default -0.8 is the earlier configuration; output tags",
           np.allclose(std[3 * D:], 0.135335, atol=5e-7) and np.allclose(std[:3 * D], math.exp(-1.2), atol=5e-7)
           and dataclasses.replace(sb, init_log_std_n=-0.8) == sanity_config(cfg, 150, 8.0)
           and sanity_b_config(cfg, 150) == sanity_config(cfg, 150)
           and b_suffix(-0.8) == "" and b_suffix(-2.0) == "_ls-2", f"std n {std[-1]:.6f}")

    r = sc.paired_vs_reference([1.1, 1.2, 0.9], 1.0)
    pc = lambda v: [dict(cell=c, n_tasks=1000, n_viol=x, n_drop=0) for c, x in enumerate(v)]
    synth = {"FedPPO-QR": [dict(per_cell=pc([0, 0]), delivered=dict(mean=m, p99=m + 0.1)) for m in (1.1, 1.2, 0.9)],
             "Heuristic-deadline-n": [dict(per_cell=pc([0, 0]), delivered=dict(mean=1.0, p99=1.1))]}
    txt = common_report(synth)
    line = [l for l in txt.splitlines() if l.startswith("FedPPO-QR") and "2/3" in l]
    report("latency block: per-seed differences (0.1, 0.2, -0.1) ms give mean 0.0667, 2 of 3 worse, "
           "sign-flip p = 6/8 = 0.75, for the delivered mean and p99",
           close(r["mean"], 0.2 / 3) and r["worse"] == 2 and close(r["p"], 0.75)
           and len(line) == 1 and line[0].count("0.0667") == 2 and line[0].count("0.7500") == 2)

    md = (Path(__file__).resolve().parent / "R3.md").read_text(encoding="utf-8")
    plan = json.load(open(Path(__file__).resolve().parent / "lab_plan.json"))
    import hashlib
    body = md.split("<!-- prereg:start -->")[1].split("<!-- prereg:end -->")[0].strip()
    report("pre-registration: the sha256 of the marked R3.md block matches lab_plan.json, ignores CRLF and "
           "changes with the text; the plan selects V3:-2 with V1 as the disclosure row",
           prereg_sha256(md) == plan["prereg_sha256"] == hashlib.sha256(body.encode()).hexdigest()
           and prereg_sha256(md.replace("\n", "\r\n")) == plan["prereg_sha256"]
           and prereg_sha256(md.replace("+0.05 percentage points", "+0.10 percentage points")) != plan["prereg_sha256"]
           and plan["selected_variant"] == "V3:-2" and plan["disclosure_variant"] == "V1",
           plan["prereg_sha256"][:16])

    rule = [dict(per_cell=pc([0, 0]))]
    good = {"FedPPO-QR": [dict(per_cell=pc([0, 0]))] * 3, "Heuristic-deadline-n": rule}
    bad = {"FedPPO-QR": [dict(per_cell=pc([5, 5]))] * 3, "Heuristic-deadline-n": rule}
    g = criteria(good, 1e-3, 0.05, 0.05, {0: (50, 100), 1: (0, 100), 2: (10, 100)})
    b = criteria(bad, 1e-3, 0.05, 0.05, {0: (60, 100), 1: (0, 100), 2: (0, 100)})
    report("confirmation criteria on hand-made counts: zero excess is non-inferior and meets delta (3 of 3 "
           "seeds); +0.5 pp on every seed is worse, misses delta, H1 p = 2/8, Holm p = 3 x 0.25 with H2, H3 "
           "missing; mu at the cap in 60 of 100 rounds forces the fixed-penalty wording, 50 of 100 does not",
           g["C2"]["verdict"] == "non-inferior" and g["C3"]["arm_meets"] and g["C3"]["seeds_meeting_boot"] == 3
           and g["C4"]["wording"] == "constrained (primal-dual)"
           and b["C2"]["verdict"] == "non-inferiority not shown; worse than the rule (lower bound > 0)"
           and close(b["C2"]["diff_pp"], 0.5) and not b["C3"]["arm_meets"] and b["C3"]["seeds_meeting_boot"] == 0
           and close(b["C1"][0]["p"], 0.25) and close(b["C1"][0]["holm_p"], 0.75) and not b["C1"][1]["available"]
           and b["C4"]["wording"] == "fixed penalty mu = mu_max")

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for name, val in (("a", 1), ("b", 1), ("c", 2)):
            json.dump({"Heuristic-deadline-n": [{"x": val}]}, open(t / f"{name}.json", "w"))
        same, _ = rows_identical([t / "a.json", t / "b.json"], ["Heuristic-deadline-n"])
        miss, _ = rows_identical([t / "a.json", t / "b.json", t / "missing.json"], ["Heuristic-deadline-n"])
        diff, _ = rows_identical([t / "a.json", t / "c.json"], ["Heuristic-deadline-n"])
        folder(t, "v3", "V3:-2")
        folder(t, "v3", "V3:-2")
        try:
            folder(t, "v3", "V1")
            refused = False
        except SystemExit:
            refused = True
    report("lab sequence: rule rows compared across files (equal, missing file fails, unequal), a folder "
           "started under one variant refuses another", same and not miss and not diff and refused)


def main():
    base = Config()
    arch_p = Path(__file__).resolve().parent / "runs" / "sec3_tharq0.125ms" / "main_comparison.json"
    if not arch_p.exists():
        print(f"[NOT RUN] R2 archive {arch_p} is missing: copy this folder over the R2 repository "
              f"(which contains runs/) to run the two R2-reproduction checks; they are not counted.")
    else:
        arch = json.load(open(arch_p))
        for tag, fn in (("Heuristic", lambda e, s, df: heuristic_action(e, base)),
                        ("Heuristic-adaptive-n", lambda e, s, df: heuristic_adaptive_n_action(e, base, 1e-2))):
            r = evaluate(fn, base, 0, base.eval_episodes)
            ref = arch[tag][0]
            report(f"R2 defaults reproduce the archived {tag}, seed 0",
                   r["viol_total"] == ref["viol_total"] and r["drop_rate"] == ref["drop_rate"]
                   and r["median_n"] == ref["median_n"], f"{r['viol_total']:.6f}% vs {ref['viol_total']:.6f}%")

    cfg = dataclasses.replace(Config(), **r3_overrides())
    W, tfb = cfg.bandwidth_hz, cfg.t_fb_s
    order = np.array([0, 1])
    g = [3e-9, 1e-9]
    nb = [600, 1200]

    env, n_block = two_device_env(cfg, g, nb)
    rx = env.gain * env.Pk
    N = env.noise
    env.rng_dec = Draws([0.0, 0.0])
    phy, A, drop, t = env.transmit_single(order, n_block)
    g0, g1 = rx[0] / (rx[1] + N), rx[1] / N
    report("consistent: both decoded in round 1, SINRs",
           close(phy["gamma1"][0], g0) and close(phy["gamma1"][1], g1))
    report("consistent: both decoded in round 1, times",
           close(t[0], 600 / W) and close(t[1], 1200 / W) and A.ravel().tolist() == [1, 1]
           and not drop.any(), f"t = {t * 1e3} ms")
    e0 = float(block_error(g0, 300 / 600, 600))
    report("consistent: first-attempt error follows Eq. (6)", close(phy["eps1"][0], e0))

    env, n_block = two_device_env(cfg, g, nb)
    env.rng_dec = Draws([1.0, 0.0, 0.0])
    phy, A, drop, t = env.transmit_single(order, n_block)
    g1_fail = rx[1] / (rx[0] + N)
    t0 = (1200 / W + tfb) + 600 / W
    report("consistent: device 1 sees failed device 0 as interference",
           close(phy["gamma1"][1], g1_fail), f"gamma = {phy['gamma1'][1]:.4f}, rx1/(rx0+N) = {g1_fail:.4f}")
    report("consistent: device 1 is decoded when its own codeword is received",
           close(t[1], 1200 / W), f"{t[1] * 1e3:.4f} ms")
    report("consistent: retransmission round starts after the longest codeword plus t_fb",
           close(t[0], t0) and A.ravel().tolist() == [2, 1], f"{t[0] * 1e3:.4f} ms, expected {t0 * 1e3:.4f}")

    env, n_block = two_device_env(cfg, g, nb)
    env.rng_dec = Draws([1.0, 0.0, 1.0, 1.0, 1.0])
    phy, A, drop, t = env.transmit_single(order, n_block)
    t0 = (1200 / W + tfb) + 3 * (600 / W + tfb) - tfb
    report("consistent: drop after N_HARQ rounds, recorded at its last attempt",
           drop.tolist() == [True, False] and close(t[0], t0) and A.ravel().tolist() == [4, 1],
           f"{t[0] * 1e3:.4f} ms, expected {t0 * 1e3:.4f}")

    env, n_block = two_device_env(cfg, g, nb)
    env.rng_dec = Draws([0.0, 0.0])
    phy, A, drop, t = env.transmit_single(np.array([1, 0]), n_block)
    report("consistent: reversed order decodes device 1 first, and device 0 waits for its longer codeword",
           close(phy["gamma1"][1], rx[1] / (rx[0] + N)) and close(phy["gamma1"][0], rx[0] / N)
           and close(t[0], 1200 / W))

    oma = dataclasses.replace(cfg, access="oma")
    env, n_block = two_device_env(oma, g, nb)
    phy, A, drop, t = env.transmit_single(order, n_block)
    nu = np.round(n_block / 2)
    report("OMA: SNR with noise over W/|M|, n_k/|M| channel uses",
           close(phy["gamma1"][0], rx[0] / (N / 2)) and close(phy["R1"][1], 300 / nu[1]))
    a_ = A.ravel()
    report("OMA: airtime n_k/W per attempt, retransmission n_k/W + t_fb",
           all(close(t[k], n_block[k] / W + (a_[k] - 1) * (n_block[k] / W + tfb)) for k in range(2)))

    ideal = dataclasses.replace(cfg, sic_model="ideal")
    env, n_block = two_device_env(ideal, g, nb)
    phy, A, drop, t = env.transmit_single(order, n_block)
    report("single codeword, ideal SIC: SINR counts only later devices",
           close(phy["gamma1"][0], rx[0] / (rx[1] + N)) and close(phy["gamma1"][1], rx[1] / N))

    from sim_core import harq_attempts_chase
    rng_mc = np.random.default_rng(5)
    eps_seq = np.tile(np.array([0.6, 0.2, 0.05, 0.01]), (200000, 1))
    A_mc, d_mc = harq_attempts_chase(rng_mc, eps_seq)
    fail_upto = [float(np.mean((A_mc > r) | d_mc)) for r in range(1, 4)]
    report("Chase HARQ (deterministic errors): all attempts up to r fail with probability "
           "eps_c(r), not the product of per-attempt errors",
           all(abs(fail_upto[r - 1] - eps_seq[0, r - 1]) < 4e-3 for r in range(1, 4))
           and abs(float(d_mc.mean()) - 0.01) < 1e-3,
           f"P(fail up to r) = {[round(x, 4) for x in fail_upto]} + drop {d_mc.mean():.4f} vs "
           f"{[float(x) for x in eps_seq[0]]}; product model would give drop {0.6 * 0.2 * 0.05 * 0.01:.1e}")
    from train import dual_signal
    lr, d = cfg.dual_lr, cfg.viol_target
    report("dual step: relative dual ascent mu + eta (v/delta - 1), projected on [0, mu_max], "
           "EMA of v",
           close(dual_step(cfg, 1.0, 3 * d), 1.0 + lr * 2.0)
           and dual_step(cfg, 0.01, 0.0) == 0.0
           and dual_step(cfg, cfg.mu_max - 0.01, 10 * d) == cfg.mu_max
           and dual_step(Config(), 3.0, 0.9) == 3.0
           and close(dual_signal(cfg, 0.004, 0.002), cfg.dual_ema * 0.004 + (1 - cfg.dual_ema) * 0.002)
           and dual_signal(cfg, None, 0.002) == 0.002,
           f"eta = {lr}, delta = {d}, mu_max = {cfg.mu_max}, ema = {cfg.dual_ema}")

    ag = CVaRPPOAgent(cfg, 0)
    m = ag._dim_mask(np.ones(cfg.max_devices)).numpy().ravel()
    D = cfg.max_devices
    report("no split: rho entries excluded from the likelihood",
           m[:D].sum() == 0 and m[D:].sum() == 3 * D)
    agf = CVaRPPOAgent(dataclasses.replace(cfg, fixed_controls=True), 0)
    m = agf._dim_mask(np.ones(D)).numpy().ravel()
    report("fixed controls: only blocklength entries in the likelihood",
           m[:3 * D].sum() == 0 and m[3 * D:].sum() == D)
    ag2 = CVaRPPOAgent(Config(), 0)
    report("R2 defaults: all action entries in the likelihood",
           ag2._dim_mask(np.ones(D)).numpy().sum() == 4 * D)

    import torch
    s = torch.zeros(1, AerialEdgeEnv.STATE_DIM)
    df = torch.zeros(1, D, 4)
    with torch.no_grad():
        for prm in ag.actor.parameters():
            prm.add_(5.0)
        mu_b, _ = ag.actor(s, df)
        ag2.actor.load_state_dict(ag.actor.state_dict())
        mu_u, _ = ag2.actor(s, df)
    report("R3 preset: actor mean bounded by mean_bound, R2 actor unbounded",
           float(mu_b.abs().max()) <= cfg.mean_bound and float(mu_u.abs().max()) > cfg.mean_bound,
           f"max |mu| {float(mu_b.abs().max()):.2f} vs unbounded {float(mu_u.abs().max()):.1f}")

    rand = lambda e, g: g.normal(0.0, 2.0, 4 * cfg.max_devices)
    heur = lambda e, g: heuristic_action(e, cfg)
    compare_with_equations(cfg, "NOMA, consistent SIC/HARQ, random actions", rand)
    compare_with_equations(cfg, "NOMA, consistent SIC/HARQ, static heuristic", heur)
    compare_with_equations(dataclasses.replace(cfg, pmax_dbm=0.0), "NOMA at 0 dBm (many retransmissions)", rand)
    compare_with_equations(oma, "OMA, random actions", rand)

    from rl import DiscreteActionBook
    env = AerialEdgeEnv(cfg, 0, 0)
    book = DiscreteActionBook(cfg)
    got = sorted({int(env._decode_action(book.to_action(i, env))[4][0]) for i in range(len(book))})
    report("R3 preset: DDQN blocklength levels map to the intended n_k",
           got == list(cfg.ddqn_n_levels) and len(book) == 4 * len(cfg.ddqn_n_levels),
           f"{got}, {len(book)} actions")
    env2 = AerialEdgeEnv(Config(), 0, 0)
    book2 = DiscreteActionBook(Config())
    got2 = sorted({int(env2._decode_action(book2.to_action(i, env2))[4][0]) for i in range(len(book2))})
    report("R2 defaults: DDQN action book unchanged", got2 == [287, 525, 763] and len(book2) == 36,
           f"{got2}, {len(book2)} actions")


    ts_hand = (2048 + 144) * 64 / 2 / (480e3 * 4096)
    nr = dataclasses.replace(Config(), **nr_point_overrides())
    report("NR timing: symbol, T_proc and t_0, t_fb match TS 38.211/38.214 and TR 37.910 by hand",
           close(nr_symbol_s(1), ts_hand) and abs(ts_hand * 1e6 - 35.677) < 1e-3
           and close(nr.t_proc1_s, 4.5 * ts_hand) and close(nr.t_proc2_s, 5.5 * ts_hand)
           and close(fixed_proc_time(nr), 5.0 * ts_hand) and close(feedback_time(nr), 11.0 * ts_hand)
           and abs(fixed_proc_time(nr) * 1e6 - 178.4) < 0.05 and abs(feedback_time(nr) * 1e6 - 392.4) < 0.05,
           f"T_sym {ts_hand * 1e6:.3f} us, t_0 {fixed_proc_time(nr) * 1e6:.1f} us, "
           f"t_fb {feedback_time(nr) * 1e6:.1f} us")
    report("HARQ budget: N_dl = 1 at point A (NR, 0.7 ms: no retransmission fits), 10 at point B so the budget stays 4",
           deadline_harq_limit(nr) == 1 and harq_budget(nr) == 1
           and deadline_harq_limit(cfg) == 10 and harq_budget(cfg) == 4
           and harq_budget(Config()) == Config().n_harq,
           f"A: {deadline_harq_limit(nr)}, B: {deadline_harq_limit(cfg)}, R2 budget {harq_budget(Config())}")

    nr1 = dataclasses.replace(Config(), **nr_point_overrides(1.0e-3))
    ts_ = ts_hand
    report("NR airtime: 288, 289, 864, 865, 1728, 1729 REs take 2, 4, 4, 7, 7, 14 OFDM symbols",
           all(close(airtime_s(nr, x), d * ts_) for x, d in
               ((288, 2), (289, 4), (864, 4), (865, 7), (1728, 7), (1729, 14), (3000, 14))))
    env, n_block = two_device_env(nr1, g, nb)
    env.rng_dec = Draws([1.0, 0.0, 0.0])
    phy, A, drop, t = env.transmit_single(order, n_block)
    t0n, tfn = fixed_proc_time(nr1), feedback_time(nr1)
    report("NR timing (1 ms): delivery at t_0 + 7 symbols (1200 REs); the retransmission of the 600-RE "
           "codeword starts t_fb after the longer codeword and lasts 4 symbols",
           close(t[1], t0n + 7 * ts_) and close(t[0], t0n + 7 * ts_ + tfn + 4 * ts_)
           and A.ravel().tolist() == [2, 1], f"{t * 1e3} ms")

    env, n_block = two_device_env(nr1, g, nb)
    env.rng_dec = Draws([1.0, 0.0, 1.0])
    phy, A, drop, t = env.transmit_single(order, n_block)
    report("NR timing: a device that fails both allowed transmissions is dropped after 2, not 4",
           drop.tolist() == [True, False] and A.ravel().tolist() == [2, 1])

    env = AerialEdgeEnv(cfg, 0, 77)
    env.rng_dec = Draws([1.0] * 64)
    a_drop = heuristic_action(env, cfg)
    _, r_d, _, info_d = env.step(a_drop)
    cap = cfg.latency_cap_mult * cfg.deadline_s
    env2 = AerialEdgeEnv(Config(), 0, 77)
    class _AllFail:
        def random(self, size=None):
            return np.ones(size) if size is not None else 1.0
    env2.rng_dec = _AllFail()
    _, _, _, info_r2 = env2.step(heuristic_action(env2, Config()))
    report("lost packet: in R3 every dropped task records the cap 3 T_max and counts as violation; "
           "R2 keeps its transmission time",
           info_d["dropped"].all() and np.allclose(info_d["latencies"], cap) and info_d["violated"].all()
           and info_r2["dropped"].all() and np.allclose(info_r2["latencies"], np.minimum(info_r2["t_tx"], 3 * Config().deadline_s)),
           f"R3 latency {info_d['latencies'][0] * 1e3:.3f} ms = 3 T_max; reward {r_d:.3f}")

    from rl import heuristic_deadline_n_action
    env = AerialEdgeEnv(nr, 0, 5)
    a_h = heuristic_deadline_n_action(env, nr)
    _, _, _, f_al, nb_h = env._decode_action(a_h)
    tc = env.Lk * env.ck / f_al
    ok_budget = bool(np.all((fixed_proc_time(nr) + airtime_s(nr, nb_h) + tc <= nr.deadline_s)
                            | (nb_h == nr.n_min)))
    report("deadline rule at point A: chosen codeword fits T_max - t_0 - T_comp (or is n_min)",
           ok_budget, f"n = {nb_h.astype(int).tolist()}")

    check(nr)
    wcn = worst_case_latency(nr)
    report("point A: every task ends within the control interval",
           wcn < nr.ctrl_interval_s and abs(wcn * 1e3 - 3.6779) < 1e-3, f"worst case {wcn * 1e3:.4f} ms")

    rand_nr = lambda e, g: g.normal(0.0, 2.0, 4 * nr.max_devices)
    compare_with_equations(nr, "point A (NR timing), random actions", rand_nr)
    compare_with_equations(dataclasses.replace(nr, access="oma"), "point A, OMA, random actions", rand_nr)

    check(cfg)
    wc = worst_case_latency(cfg)
    report("R3 preset: every task ends within the control interval",
           wc < cfg.ctrl_interval_s, f"worst case {wc * 1e3:.3f} ms < T_c = {cfg.ctrl_interval_s * 1e3:g} ms")

    final_revision_checks(cfg)
    lab_checks(cfg)

    print(f"\n{sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
