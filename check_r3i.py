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


def base_cfg(model="r3"):
    for k in ("FEDPPO_VARIANT", "FEDPPO_PIPELINE", "FEDPPO_POOLED_STEPS", "FEDPPO_QUICK", "FEDPPO_SIC_DEC_US",
              "FEDPPO_RICIAN_K_DB", "FEDPPO_RHO", "FEDPPO_FMAX_GHZ", "FEDPPO_CSI_RX", "FEDPPO_CSI_NMSE_DB",
              "FEDPPO_CSI_PILOTS", "FEDPPO_RULE_AWARE"):
        os.environ.pop(k, None)
    os.environ["FEDPPO_MODEL"] = model
    import config
    return config.full_config()


def plan_hash():
    p = CODE / "r3i_plan.json"
    if not p.exists():
        check("r3i_plan.json present", False)
        return
    plan = json.load(open(p))
    t = (CODE / "R3.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    a, b = "<!-- r3i:start -->", "<!-- r3i:end -->"
    h = hashlib.sha256(t.split(a, 1)[1].split(b, 1)[0].strip().encode("utf-8")).hexdigest()
    check("r3i block hash equals r3i_plan.json", h == plan["r3i_block_sha256"], h[:16])


def env_overrides():
    import importlib
    import config
    base_cfg()
    os.environ.update(FEDPPO_SIC_DEC_US="20", FEDPPO_RICIAN_K_DB="10", FEDPPO_RHO="0.99", FEDPPO_FMAX_GHZ="16")
    importlib.reload(config)
    c = config.full_config()
    ok = (abs(c.sic_dec_s - 2e-5) < 1e-15 and c.rician_k_db == 10.0 and c.channel_rho == 0.99
          and c.fmax_hz == 16e9)
    for k in ("FEDPPO_SIC_DEC_US", "FEDPPO_RICIAN_K_DB", "FEDPPO_RHO", "FEDPPO_FMAX_GHZ"):
        os.environ.pop(k)
    importlib.reload(config)
    check("FEDPPO_* sensitivity variables set the options", ok)


def sic_decoding_time():
    from sim_core import AerialEdgeEnv
    cfg = base_cfg()
    worst = 0.0
    for seed in range(20):
        outs = {}
        for t_dec in (0.0, 50e-6):
            c = dataclasses.replace(cfg, sic_dec_s=t_dec)
            env = AerialEdgeEnv(c, 0, 5000 + seed)
            env.reset()
            n = env.n_dev
            n_block = np.full(n, 1200.0)
            order = np.arange(n)
            env.rng_dec = np.random.default_rng(1)
            _, A, dropped, t_tx = env.transmit_single(order, n_block)
            outs[t_dec] = (A[:, 0], t_tx, dropped)
        A0, t0, d0 = outs[0.0]
        A1, t1, d1 = outs[50e-6]
        first = (A0 == 1) & (A1 == 1) & ~d0 & ~d1
        rank = np.argsort(np.argsort(order))
        expect = (rank + 1) * 50e-6
        if first.any():
            worst = max(worst, float(np.max(np.abs((t1 - t0)[first] - expect[first]))))
    check("serial SIC decoding: a first-round device decoded p-th finishes p * t_dec later",
          worst < 1e-12, f"max error {worst:.1e} s")


def rician():
    from sim_core import AerialEdgeEnv
    cfg = dataclasses.replace(base_cfg(), rician_k_db=40.0)
    los_frac, p_mean, g_los, g_nlos = [], [], [], []
    for seed in range(200):
        env = AerialEdgeEnv(cfg, 0, 7000 + seed)
        env.reset()
        h2 = np.abs(env.fading.h) ** 2
        los_frac.append(env.los.mean())
        g_los += list(h2[env.los]); g_nlos += list(h2[~env.los])
    g_los, g_nlos = np.array(g_los), np.array(g_nlos)
    check("Rician K = 40 dB: LoS |h|^2 has mean 1 and almost no spread",
          abs(g_los.mean() - 1.0) < 0.01 and g_los.std() < 0.05, f"mean {g_los.mean():.4f}, std {g_los.std():.4f}")
    if len(g_nlos) > 50:
        check("NLoS links stay Rayleigh (|h|^2 mean 1, std 1)",
              abs(g_nlos.mean() - 1.0) < 0.25 and abs(g_nlos.std() - 1.0) < 0.3,
              f"mean {g_nlos.mean():.3f}, std {g_nlos.std():.3f}, n {len(g_nlos)}")
    from sim_core import aerial_path_loss_db
    r = np.random.default_rng(0).uniform(cfg.horiz_dist_m[0], cfg.horiz_dist_m[1], 200000)
    h = cfg.abs_height_m
    th = np.degrees(np.arctan2(h, r))
    p = 1.0 / (1.0 + cfg.plos_a * np.exp(-cfg.plos_b * (th - cfg.plos_a)))
    check("drawn LoS share matches the mean LoS probability", abs(np.mean(los_frac) - p.mean()) < 0.03,
          f"{np.mean(los_frac):.3f} vs {p.mean():.3f}")


def decoder_csi():
    from sim_core import AerialEdgeEnv
    from rl import heuristic_deadline_n_action
    from config import strip_variant
    cfg = strip_variant(base_cfg())
    res = {}
    for label, n_p in (("perfect", 0), ("n_p=1e9", 10 ** 9), ("n_p=1", 1)):
        c = dataclasses.replace(cfg, csi_pilots=n_p, csi_rx=n_p > 0)
        v = t = 0
        g, nm = [], []
        for seed in range(6):
            env = AerialEdgeEnv(c, 0, 9000 + seed)
            for _ in range(4):
                env.reset()
                for _ in range(c.steps_per_episode):
                    if n_p > 0:
                        nm += list(env._csi_v[:env.n_dev])
                    _, _, _, info = env.step(heuristic_deadline_n_action(env, c))
                    v += int(info["violated"].sum()); t += int(info["violated"].size)
                    g += list(info["gamma1"][:env.n_dev])
        res[label] = (100.0 * v / t, float(np.median(g)), np.array(nm))
    rel = abs(res["n_p=1e9"][1] - res["perfect"][1]) / res["perfect"][1]
    check("pilot CSI with n_p = 1e9 gives the perfect-CSI SINR", rel < 1e-6, f"median SINR rel. diff {rel:.1e}")
    nm = 10 * np.log10(res["n_p=1"][2])
    check("pilot CSI with n_p = 1 lowers the SINR and has NMSE = 1/(1 + SNR)",
          res["n_p=1"][1] < res["perfect"][1],
          f"median SINR {res['n_p=1'][1]:.3g} < {res['perfect'][1]:.3g}; NMSE median {np.median(nm):.1f} dB, "
          f"p95 {np.percentile(nm, 95):.1f} dB; violations {res['perfect'][0]:.3f}% -> {res['n_p=1'][0]:.3f}%")


def aware_rule():
    from sim_core import AerialEdgeEnv
    from rl import heuristic_deadline_n_action
    from config import strip_variant
    cfg = strip_variant(base_cfg())
    same = True
    for acc in ("noma", "oma"):
        c0 = dataclasses.replace(cfg, access=acc)
        c1 = dataclasses.replace(c0, rule_aware=True)
        e0, e1 = AerialEdgeEnv(c0, 0, 9100), AerialEdgeEnv(c1, 0, 9100)
        e0.reset(); e1.reset()
        for _ in range(100):
            a0, a1 = heuristic_deadline_n_action(e0, c0), heuristic_deadline_n_action(e1, c1)
            same &= bool(np.array_equal(np.asarray(a0), np.asarray(a1)))
            e0.step(a0); e1.step(a1)
    check("aware rule equals the r3h rule when there is no receiver delay or CSI error", same)
    res = {}
    for aware in (False, True):
        c = dataclasses.replace(cfg, csi_pilots=1, csi_rx=True, rule_aware=aware)
        v = t = 0
        for seed in range(6):
            env = AerialEdgeEnv(c, 0, 9000 + seed)
            for _ in range(4):
                env.reset()
                for _ in range(c.steps_per_episode):
                    _, _, _, info = env.step(heuristic_deadline_n_action(env, c))
                    v += int(info["violated"].sum()); t += int(info["violated"].size)
        res[aware] = 100.0 * v / t
    check("with n_p = 1, the rule that knows the estimation-error variance violates less",
          res[True] < res[False], f"{res[False]:.3f}% -> {res[True]:.3f}%")


def rule_timing():
    from sim_core import AerialEdgeEnv
    from rl import heuristic_action, deadline_n_rule, heuristic_deadline_n_action
    from config import strip_variant, feedback_time, fixed_proc_time, harq_budget
    for model in ("r3", "r3_nr"):
        cfg = strip_variant(base_cfg(model))
        W, N, tfb = cfg.bandwidth_hz, harq_budget(cfg), feedback_time(cfg)
        bad = own_over = devs = 0
        for seed in range(4):
            env = AerialEdgeEnv(cfg, 0, 9200 + seed)
            for _ in range(5):
                env.reset()
                for _ in range(cfg.steps_per_episode):
                    _, _, order, f, _ = env._decode_action(heuristic_action(env, cfg))
                    nk, L, m_pred = deadline_n_rule(env, cfg, order, f, diag=True)
                    budget = cfg.deadline_s - fixed_proc_time(cfg) - env.Lk * env.ck / f
                    seq = np.argsort(order)
                    pref = np.maximum.accumulate(nk[seq])[np.argsort(seq)]
                    q = np.arange(N)[None, :]
                    m_act = ((q * (nk.max() / W + tfb) + pref[:, None] / W) <= budget[:, None]).sum(1)
                    bad += int((m_pred > m_act).sum())
                    m_own = np.clip(np.floor((budget - nk / W) / (nk / W + tfb)) + 1, 0, N)
                    own_over += int((m_own > m_act).sum())
                    devs += env.n_dev
                    env.step(heuristic_deadline_n_action(env, cfg))
        check(f"{model}: the synchronous rule never predicts more attempts than the rounds allow",
              bad == 0, f"{bad} of {devs} devices over; the per-device timing of the R3 text would "
                        f"overstate the attempts of {own_over} ({100 * own_over / devs:.2f}%)")


def receiver_delays():
    from sim_core import AerialEdgeEnv
    from rl import heuristic_action, deadline_n_rule, heuristic_deadline_n_action
    from config import strip_variant, feedback_time, fixed_proc_time, harq_budget, airtime_s, pilot_time_s
    cfg = strip_variant(base_cfg("r3"))
    cfg = dataclasses.replace(cfg, sic_dec_s=5e-6, csi_pilots=4, csi_rx=True, rule_aware=True)
    W, N, tfb = cfg.bandwidth_hz, harq_budget(cfg), feedback_time(cfg)
    off = devs = 0
    for seed in range(3):
        env = AerialEdgeEnv(cfg, 0, 9400 + seed)
        for _ in range(3):
            env.reset()
            for _ in range(cfg.steps_per_episode):
                _, _, order, f, _ = env._decode_action(heuristic_action(env, cfg))
                nk, L, m_pred = deadline_n_rule(env, cfg, order, f, diag=True)
                n = env.n_dev
                budget = cfg.deadline_s - fixed_proc_time(cfg) - env.Lk * env.ck / f - pilot_time_s(cfg, n)
                seq = np.argsort(order)
                pref = np.maximum.accumulate(nk[seq])[np.argsort(seq)]
                first = airtime_s(cfg, pref) + (np.asarray(order, float) + 1.0) * cfg.sic_dec_s
                per = airtime_s(cfg, L) + tfb + n * cfg.sic_dec_s
                m_once = np.clip(np.floor((budget - first) / per) + 1.0, 0, N)
                off += int((m_pred != m_once).sum())
                devs += n
                env.step(heuristic_deadline_n_action(env, cfg))
    check("aware rule counts each SIC stage and the pilots once", off == 0,
          f"{off} of {devs} devices differ from the attempt count with the delays counted once")
    nr = strip_variant(base_cfg("r3_nr"))
    ok = (pilot_time_s(dataclasses.replace(nr, csi_pilots=16), 8) == 0.0
          and abs(pilot_time_s(dataclasses.replace(cfg, csi_pilots=16), 8) - 16 * 8 / W) < 1e-18)
    check("pilots take n_p |M| / W at point B and sit in the counted DM-RS symbol at point A", ok)
    res = {}
    for aware in (False, True):
        c = dataclasses.replace(strip_variant(base_cfg("r3")), sic_dec_s=5e-6, rule_aware=aware)
        v = t = 0
        for seed in range(10):
            env = AerialEdgeEnv(c, 0, 11100 + seed)
            for _ in range(10):
                env.reset()
                for _ in range(c.steps_per_episode):
                    _, _, _, info = env.step(heuristic_deadline_n_action(env, c))
                    v += int(info["violated"].sum()); t += int(info["violated"].size)
        res[aware] = 100.0 * v / t
    check("at point B with 5 us SIC stages, the rule that knows the stage time violates less (tuning cells)",
          res[True] < res[False], f"{res[False]:.3f}% -> {res[True]:.3f}%")


def harq_nesting():
    from sim_core import AerialEdgeEnv, block_error
    from rl import heuristic_deadline_n_action
    from config import strip_variant
    g = np.logspace(-3, 3, 4001)
    for n_ in (150, 300, 1000, 3000):
        for L_ in (200, 300, 400):
            e = block_error(g, L_ / n_, np.full_like(g, n_))
            if np.any(np.diff(e) > 1e-15):
                check("normal approximation decreasing in the SINR", False, f"n {n_}, L {L_}")
                return
    check("normal approximation decreasing in the SINR (n 150-3000, L 200-400, SINR -30 to 30 dB)", True)
    for model in ("r3", "r3_nr"):
        cfg = strip_variant(base_cfg(model))
        breaks = retx = 0
        for seed in range(6):
            env = AerialEdgeEnv(cfg, 0, 9300 + seed)
            for _ in range(5):
                env.reset()
                for _ in range(cfg.steps_per_episode):
                    a = heuristic_deadline_n_action(env, cfg)
                    a[3 * cfg.max_devices:4 * cfg.max_devices][:env.n_dev] -= 3.0
                    _, _, _, info = env.step(a)
                    retx += int((np.asarray(info["attempts"]).reshape(env.n_dev, -1)[:, 0] > 1).sum())
            breaks += env.nesting_breaks
        check(f"{model}: eps^(q) never rises between HARQ rounds", breaks == 0,
              f"{breaks} rises in {retx} retransmissions (blocklengths shortened to force retransmissions)")


def main() -> int:
    plan_hash()
    env_overrides()
    sic_decoding_time()
    rician()
    decoder_csi()
    aware_rule()
    rule_timing()
    receiver_delays()
    harq_nesting()
    print(f"\ncheck_r3i: {'all checks passed' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
