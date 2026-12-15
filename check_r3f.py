from __future__ import annotations
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PASS, FAIL = [], []


def ok(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}{'  ' + detail if detail else ''}", flush=True)


def block_sha(text, a, b):
    t = text.replace("\r\n", "\n")
    if a not in t or b not in t:
        return None
    return hashlib.sha256(t.split(a, 1)[1].split(b, 1)[0].strip().encode("utf-8")).hexdigest()


def main() -> int:
    for k in ("FEDPPO_VARIANT", "FEDPPO_POOLED_STEPS", "FEDPPO_QUICK"):
        os.environ.pop(k, None)
    os.environ["FEDPPO_MODEL"] = "r3"
    import config
    ok("option off by default", config.full_config().pooled_step_match is False)
    os.environ["FEDPPO_POOLED_STEPS"] = "match"
    ok("FEDPPO_POOLED_STEPS=match switches it on", config.full_config().pooled_step_match is True)
    os.environ.pop("FEDPPO_POOLED_STEPS")

    os.environ["FEDPPO_VARIANT"] = "V3:-2"
    import torch
    import rl
    import train
    base = dataclasses.replace(config.full_config(), fed_rounds=1, episodes_per_round=4)
    steps = {}
    orig = rl.CVaRPPOAgent.update

    def counted(self, batch, _tag=None):
        st = self.opt_a.state_dict()["state"]
        n0 = int(st[0]["step"]) if 0 in st else 0
        out = orig(self, batch)
        steps.setdefault(self._tag, []).append(int(self.opt_a.state_dict()["state"][0]["step"]) - n0)
        return out

    rl.CVaRPPOAgent.update = counted
    finals = {}
    for tag, mode, sm in (("fed", "fed", False), ("pooled", "pooled", False), ("pooled_sm", "pooled", True)):
        cfg = dataclasses.replace(base, pooled_step_match=sm)
        rl.CVaRPPOAgent._tag = tag
        agent, *_ = train.train_ppo(cfg, 0, mode=mode)
        finals[tag] = torch.cat([p.detach().flatten() for p in agent.actor.parameters()])
    rl.CVaRPPOAgent.update = orig
    fed = steps["fed"]
    ok("every federated client takes the same number of steps", len(set(fed)) == 1, f"{fed}")
    ok("step-matched pooled agent takes as many steps as one client",
       steps["pooled_sm"] == [fed[0]], f"pooled_sm {steps['pooled_sm']}, client {fed[0]}")
    ok("pooled agent without the option takes more steps than one client",
       steps["pooled"][0] > fed[0], f"pooled {steps['pooled']}, n_abs {base.n_abs}")

    rl.CVaRPPOAgent._tag = "repeat"
    again, *_ = train.train_ppo(dataclasses.replace(base, pooled_step_match=False), 0, mode="pooled")
    same = torch.equal(finals["pooled"], torch.cat([p.detach().flatten() for p in again.actor.parameters()]))
    ok("pooled training with the option off is deterministic and unchanged in construction", same)
    ok("step-matched pooled training differs from the unmatched run",
       not torch.equal(finals["pooled"], finals["pooled_sm"]))

    md = (HERE / "R3.md").read_text(encoding="utf-8")
    plan = json.load(open(HERE / "r3f_plan.json"))
    ok("r3f block of R3.md matches r3f_plan.json",
       block_sha(md, "<!-- r3f:start -->", "<!-- r3f:end -->") == plan["r3f_block_sha256"])
    ok("r3e pre-registration block unchanged",
       block_sha(md, "<!-- prereg:start -->", "<!-- prereg:end -->") == plan["r3e_prereg_sha256"])
    print(f"\ncheck_r3f: {len(PASS)}/{len(PASS) + len(FAIL)} passed")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
