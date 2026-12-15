from __future__ import annotations
import copy
import json
import os
import re
from dataclasses import replace
from pathlib import Path
import numpy as np

CODE = Path(__file__).resolve().parent
_n = [0, 0]


def report(name, ok, detail=""):
    _n[0] += 1
    _n[1] += bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def env_at(model, seed=10100, nmse=0.0):
    os.environ["FEDPPO_MODEL"] = model
    from config import full_config
    from sim_core import AerialEdgeEnv
    cfg = replace(full_config(), csi_nmse=nmse)
    return cfg, AerialEdgeEnv(cfg, 0, seed)


def main() -> int:
    for k in ("FEDPPO_VARIANT", "FEDPPO_CSI_NMSE_DB"):
        os.environ.pop(k, None)
    from lab_r3g import block_sha256
    import config as C
    import rl
    plan = json.load(open(CODE / "r3g_plan.json"))
    md = (CODE / "R3.md").read_text(encoding="utf-8")
    h = block_sha256(md)
    report("plan: the sha256 of the r3g block of R3.md matches r3g_plan.json and changes with the text",
           h == plan["r3g_block_sha256"] and block_sha256(md.replace("{-30, -20, -10}", "{-20, -10}")) != h,
           h[:16])

    ok = True
    for model in ("r3", "r3_nr"):
        cfg, env = env_at(model)
        for t in range(5):
            ok &= env.gain_obs is env.gain
            env.step(rl.heuristic_deadline_n_action(env, cfg))
    report("CSI: with NMSE 0 every controller sees the true gain object at points B and A", ok)

    cfg, env = env_at("r3")
    order, f = env.static_controls()
    n_block = np.full(env.n_dev, 900.0)
    st = env.rng_dec.bit_generator.state
    phy1 = env.transmit_single(order, n_block)[0]
    env.rng_dec.bit_generator.state = st
    env._gain_est = env.gain * 0.25
    phy2 = env.transmit_single(order, n_block)[0]
    report("CSI: decoding uses the true gain, not the estimate",
           np.allclose(phy1["gamma1"], phy2["gamma1"]) and np.allclose(phy1["eps1"], phy2["eps1"]))

    g_est = env.gain * np.exp(np.random.default_rng(1).normal(0, 0.3, env.n_dev))
    env._gain_est = g_est
    n1 = rl.deadline_n_rule(env, cfg, *env.static_controls())
    f1 = env.device_features()[0][:env.n_dev, 0]
    env2 = copy.deepcopy(env)
    env2.gain, env2._gain_est = g_est.copy(), None
    n2 = rl.deadline_n_rule(env2, cfg, *env2.static_controls())
    report("CSI: the deadline rule, the static order and the features act on the estimate",
           np.array_equal(n1, n2) and np.allclose(f1, np.log10(g_est + 1e-30))
           and np.array_equal(env.static_controls()[0], env2.static_controls()[0]))

    src = (CODE / "rl.py").read_text(encoding="utf-8")
    bad = re.findall(r"env\.gain(?!_obs)\b", src)
    report("CSI: rl.py never reads the true gain (every controller reads env.gain_obs)", not bad,
           f"{len(bad)} reads")

    v = 10 ** (-20 / 10)
    cfg, env = env_at("r3", nmse=v)
    rng = np.random.default_rng(5)
    h = (rng.normal(0, np.sqrt(.5), 200000) + 1j * rng.normal(0, np.sqrt(.5), 200000))
    env.fading.h = h
    env.large_scale = np.ones_like(h.real)
    env.rng_csi = np.random.default_rng(6)
    env._estimate_gain()
    s = np.sqrt(v / 2.0)
    rng2 = np.random.default_rng(6)
    e = rng2.normal(0, s, h.size) + 1j * rng2.normal(0, s, h.size)
    nmse = float(np.mean(np.abs(e) ** 2) / np.mean(np.abs(h) ** 2))
    report("CSI: the estimate is large_scale |h + e|^2 with E|e|^2 = NMSE E|h|^2",
           np.allclose(env._gain_est, np.abs(h + e) ** 2) and abs(nmse / v - 1) < 0.02,
           f"NMSE {10 * np.log10(nmse):.2f} dB for -20 dB")

    os.environ["FEDPPO_CSI_NMSE_DB"] = "-10"
    from config import full_config
    os.environ["FEDPPO_MODEL"] = "r3"
    c10 = full_config()
    os.environ.pop("FEDPPO_CSI_NMSE_DB")
    report("CSI: FEDPPO_CSI_NMSE_DB=-10 sets csi_nmse = 0.1", abs(c10.csi_nmse - 0.1) < 1e-12)

    cfg, _ = env_at("r3_nr")
    t0, tfb, W = C.fixed_proc_time(cfg), C.feedback_time(cfg), cfg.bandwidth_hz
    n2 = (cfg.deadline_s - t0 - tfb) / 2 * W
    report("point A: t_0 = 178.4 us, t_fb = 392.4 us, N_HARQ = 2, a second transmission fits only if n <= 645",
           abs(t0 * 1e6 - 178.385) < 0.01 and abs(tfb * 1e6 - 392.448) < 0.01
           and C.harq_budget(cfg) == 2 and int(np.floor(n2)) == 645 and abs(cfg.deadline_s - 0.7e-3) < 1e-12,
           f"t0 {t0 * 1e6:.1f} us, t_fb {tfb * 1e6:.1f} us, n <= {n2:.2f}")

    ev = (CODE / "evaluate_arms.py").read_text(encoding="utf-8")
    names = set(plan["arms_eval_A"]) | set(plan["arms_csi"])
    report("plan: every arm named in r3g_plan.json is an arm of evaluate_arms.py",
           all(f'"{a}"' in ev for a in names), ", ".join(sorted(names)))

    print(f"\n{_n[1]} of {_n[0]} checks passed")
    return 0 if _n[0] == _n[1] else 1


if __name__ == "__main__":
    raise SystemExit(main())
