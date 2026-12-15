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
    plan = json.load(open(CODE / "r3k_plan.json"))
    t = (CODE / "R3.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    a, b = "<!-- r3k:start -->", "<!-- r3k:end -->"
    ok = a in t and b in t
    h = hashlib.sha256(t.split(a, 1)[1].split(b, 1)[0].strip().encode("utf-8")).hexdigest() if ok else ""
    check("r3k block hash equals r3k_plan.json", ok and h == plan["r3k_block_sha256"], h[:16])


def cfg_for(model, **env):
    import config
    for k in ("FEDPPO_OVERLAP", "FEDPPO_FBL_LOGN", "FEDPPO_VARIANT", "FEDPPO_PIPELINE"):
        os.environ.pop(k, None)
    os.environ["FEDPPO_MODEL"] = model
    for k, v in env.items():
        os.environ[k] = v
    c = config.full_config()
    for k in env:
        os.environ.pop(k, None)
    return c


def rule_rate(cfg, episodes, cells=range(10)):
    from config import strip_variant
    from evaluate_arms import evaluate
    from rl import heuristic_deadline_n_action
    base = strip_variant(cfg)
    r = evaluate(lambda e, s, df: heuristic_deadline_n_action(e, base), base, 0, episodes, cells)
    v = sum(c["n_viol"] for c in r["per_cell"])
    n = sum(c["n_tasks"] for c in r["per_cell"])
    return v, n


def weight_used(cfg):
    from rl import CVaRPPOAgent
    from sim_core import AerialEdgeEnv
    from train import collect_ppo
    c = dataclasses.replace(cfg, episodes_per_round=4)
    ag = CVaRPPOAgent(c, 0)
    env = AerialEdgeEnv(c, 0, 99)
    batch, _, _ = collect_ppo(ag, env, c)
    ag._last_mean_w = None
    ag._last_tail_frac = None
    ag.update(batch)
    return ag._last_mean_w, ag._last_tail_frac


def main() -> int:
    plan_hash()
    import config
    d = config.Config()
    check("new switches off by default", d.fbl_logn is False and d.weight_scalar_critic is False)
    cB = cfg_for("r3")
    cA = cfg_for("r3_nr")
    check("principal models keep the overlap model", cB.overlap_interference and cA.overlap_interference)
    check("FEDPPO_OVERLAP=0 and FEDPPO_FBL_LOGN=1 set the switches",
          not cfg_for("r3", FEDPPO_OVERLAP="0").overlap_interference and cfg_for("r3", FEDPPO_FBL_LOGN="1").fbl_logn)

    quick = os.environ.get("FEDPPO_QUICK", "0") == "1"
    if not quick:
        vB, nB = rule_rate(cB, 30)
        check("deadline rule reproduces r3h under short processing", (vB, nB) == (4, 47520), f"{vB}/{nB}")
        vA, nA = rule_rate(cA, 30)
        check("deadline rule reproduces r3h under NR processing", (vA, nA) == (27, 47520), f"{vA}/{nA}")
    else:
        print("[skip] r3h reproduction (quick mode)")

    os.environ["FEDPPO_VARIANT"] = "V3:-2"
    os.environ["FEDPPO_PIPELINE"] = "r3h"
    os.environ["FEDPPO_MODEL"] = "r3"
    qr = config.full_config()
    os.environ.pop("FEDPPO_VARIANT"); os.environ.pop("FEDPPO_PIPELINE")
    mw, tf = weight_used(dataclasses.replace(qr, n_quantiles=1, weight_scalar_critic=True))
    check("scalar critic with weight_scalar_critic applies the tail weight",
          mw is not None and mw > 1.0 and tf is not None and 0.0 < tf < 0.2,
          f"mean weight {mw}, tail fraction {tf}")
    mw0, _ = weight_used(dataclasses.replace(qr, lambda_cvar=0.0))
    check("quantile critic with lambda_cvar = 0 applies no weight", mw0 is None, f"{mw0}")
    mwq, _ = weight_used(qr)
    check("FedPPO-QR still applies the weight", mwq is not None and mwq > 1.0, f"{mwq}")

    ep = 2 if quick else 30
    for model, label in (("r3", "short processing"), ("r3_nr", "NR processing")):
        v0, n0 = rule_rate(cfg_for(model), ep)
        v1, n1 = rule_rate(cfg_for(model, FEDPPO_OVERLAP="0"), ep)
        v2, n2 = rule_rate(cfg_for(model, FEDPPO_FBL_LOGN="1"), ep)
        check(f"full overlap is not more favourable for the deadline rule ({label})", v1 / n1 >= v0 / n0,
              f"{v1} vs {v0} violations of {n0}")
        check(f"the log2(n)/2 term is not less favourable for the deadline rule ({label})", v2 / n2 <= v0 / n0,
              f"{v2} vs {v0} violations of {n0}")
    print(f"\ncheck_r3k: {'all checks passed' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
