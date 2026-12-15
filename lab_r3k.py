from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path
from lab_r3e import run, py, folder, CODE
from lab_r3i import run_parallel_env

STEPS = ["check", "fac_train_B", "fac_eval_B", "stage_train", "stage_eval", "model_B", "model_A",
         "fac_mc_B", "fac_train_A", "fac_eval_A", "report", "archive"]
ENV_KEYS = ("FEDPPO_VARIANT", "FEDPPO_MODEL", "FEDPPO_CSI_NMSE_DB", "FEDPPO_PIPELINE", "FEDPPO_POOLED_STEPS",
            "FEDPPO_SIC_DEC_US", "FEDPPO_RICIAN_K_DB", "FEDPPO_RHO", "FEDPPO_FMAX_GHZ", "FEDPPO_CSI_RX",
            "FEDPPO_CSI_PILOTS", "FEDPPO_RULE_AWARE", "FEDPPO_OVERLAP", "FEDPPO_FBL_LOGN")


def block_sha256(md):
    t = md.replace("\r\n", "\n")
    a, b = "<!-- r3k:start -->", "<!-- r3k:end -->"
    if a not in t or b not in t:
        return None
    return hashlib.sha256(t.split(a, 1)[1].split(b, 1)[0].strip().encode("utf-8")).hexdigest()


def archive(out):
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    code = {p.name: sha(p) for p in sorted(CODE.glob("*.py"))}
    code.update({n: sha(CODE / n) for n in ("R3.md", "r3k_plan.json")})
    res = {str(p.relative_to(out)).replace("\\", "/"): sha(p) for p in sorted(out.rglob("*"))
           if p.is_file() and p.suffix in (".json", ".txt") and p.name != "archive_manifest.json"}
    combined = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()
    json.dump(dict(code_sha256=code, code_combined_sha256=combined, results_sha256=res,
                   written=dt.datetime.now().isoformat(timespec="seconds")),
              open(out / "archive_manifest.json", "w"), indent=2)
    print(f"code combined sha256 {combined}; {len(res)} result files hashed -> archive_manifest.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3h", required=True, help="finished r3h run folder (with B\\ckpt and A\\ckpt)")
    ap.add_argument("--out", default="runs/r3k")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=None)
    ap.add_argument("--redo", nargs="+", choices=STEPS, default=[])
    a = ap.parse_args()
    for k in ENV_KEYS:
        if os.environ.get(k):
            raise SystemExit(f"unset {k}: lab_r3k.py sets it from r3k_plan.json")
    plan = json.load(open(CODE / "r3k_plan.json"))
    h = block_sha256((CODE / "R3.md").read_text(encoding="utf-8"))
    if h != plan["r3k_block_sha256"]:
        raise SystemExit(f"r3k block of R3.md has sha256 {h}, r3k_plan.json says {plan['r3k_block_sha256']}")
    r3h = Path(a.r3h).resolve()
    for p in (r3h / "B" / "ckpt", r3h / "A" / "ckpt", r3h / "B" / "main_comparison_common.json",
              r3h / "A" / "main_comparison_common.json"):
        if not p.exists():
            raise SystemExit(f"{p} not found: run lab_r3h.py to the end first")
    out = Path(a.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    state = dict(plan=plan, quick=a.quick, r3h=str(r3h))
    sp = out / "lab_state.json"
    if sp.exists():
        old = json.load(open(sp)); old.pop("started", None)
        if old != state:
            raise SystemExit(f"{out} was started with a different plan or r3h folder; use a new --out")
    else:
        json.dump(dict(state, started=dt.datetime.now().isoformat(timespec="seconds")), open(sp, "w"), indent=2)

    P = dict(plan)
    if a.quick:
        P.update(seeds=2, episodes=2)
    W = a.workers
    env0 = {k: v for k, v in os.environ.items()}
    env0.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
                FEDPPO_QUICK="1" if a.quick else "0", FEDPPO_PIPELINE=plan["pipeline"])
    var = plan["variant"]
    tagv = f"{var}|{plan['pipeline']}"
    env_pt = {"B": dict(env0, FEDPPO_MODEL="r3", FEDPPO_VARIANT=var),
              "A": dict(env0, FEDPPO_MODEL=plan["model_A"], FEDPPO_VARIANT=var)}
    common = ["--seeds", P["seeds"], "--episodes", P["episodes"], "--cells", P["cells"]]
    todo = a.only or STEPS
    t_all = time.time()
    for i, step in enumerate(STEPS):
        if step not in todo:
            continue
        done = out / "logs" / f"{step}.done"
        if done.exists() and step not in a.redo:
            print(f"[skip] {step}", flush=True)
            continue
        t0 = time.time()
        print(f"\n===== [{i + 1}/{len(STEPS)}] {step}  {dt.datetime.now():%Y-%m-%d %H:%M} =====", flush=True)
        with open(out / "logs" / f"{i + 1:02d}_{step}.log", "a", encoding="utf-8") as log:
            if step == "check":
                run(py("check_r3k.py"), CODE, {k: v for k, v in env0.items() if k != "FEDPPO_PIPELINE"}, log)
            elif step in ("fac_train_B", "fac_train_A"):
                pt = step[-1]
                d = folder(out, f"fac_{pt}", tagv)
                run(py("run_ablations.py", "factorial", "--seeds", P["seeds"], "--workers", W), d, env_pt[pt], log)
            elif step in ("fac_eval_B", "fac_eval_A"):
                pt = step[-1]
                d = folder(out, f"fac_{pt}", tagv)
                run(py("evaluate_arms.py", "--ckpt", "ckpt", *common, "--arms", ",".join(plan["factorial_arms"]),
                       "--extra", ",".join(plan["factorial_extra"]), "--out", "factorial_common.json"),
                    d, env_pt[pt], log)
            elif step == "stage_train":
                for s in plan["stage"]:
                    d = folder(out, f"stage_{s['tag']}", tagv)
                    env = dict(env_pt["B"], FEDPPO_SIC_DEC_US=str(s["us"]), FEDPPO_RULE_AWARE="1")
                    run(py("run_ablations.py", "plain", "--tag", "qr_dec", "--seeds", P["seeds"], "--workers", W),
                        d, env, log)
            elif step == "stage_eval":
                for s in plan["stage"]:
                    d = folder(out, f"stage_{s['tag']}", tagv)
                    env = dict(env_pt["B"], FEDPPO_SIC_DEC_US=str(s["us"]), FEDPPO_RULE_AWARE="1")
                    run(py("evaluate_arms.py", "--ckpt", "ckpt", *common, "--arms", "FedPPO-QR-stage",
                           "--extra", "qr_dec", "--out", "stage_common.json"), d, env, log)
                    run(py("evaluate_arms.py", "--ckpt", str(r3h / "B" / "ckpt"), *common,
                           "--arms", ",".join(plan["stage_base_arms"]), "--out", "base_common.json"), d, env, log)
            elif step in ("model_B", "model_A"):
                pt = step[-1]
                d = folder(out, "model", tagv)
                jobs = []
                for s in plan["model_eval"]:
                    name = f"{pt}_{s['tag']}.json"
                    if (d / name).exists():
                        print(f"[skip] {name} exists", flush=True)
                        continue
                    jobs.append((f"{pt}_{s['tag']}",
                                 py("evaluate_arms.py", "--ckpt", str(r3h / pt / "ckpt"), *common,
                                    "--arms", ",".join(plan["model_eval_arms"]), "--out", name),
                                 dict(env_pt[pt], **{k: str(v) for k, v in s["env"].items()})))
                run_parallel_env(jobs, d, log, W)
            elif step == "fac_mc_B":
                d = folder(out, "fac_B", tagv)
                lo = plan["mc_cells"][0] - 10100
                K = 3 if a.quick else plan["mc_cells"][1] - plan["mc_cells"][0] + 1
                jobs = []
                for sd in range(P["seeds"]):
                    name = f"mc_part_seed{sd:02d}.json"
                    if (d / name).exists():
                        continue
                    jobs.append((f"mc_seed{sd:02d}",
                                 py("evaluate_arms.py", "--ckpt", "ckpt", "--seeds", P["seeds"], "--episodes",
                                    P["episodes"], "--cells", K, "--cell-offset", lo, "--seed-list", sd,
                                    "--arms", ",".join(plan["factorial_arms"]),
                                    "--extra", ",".join(plan["factorial_extra"]), "--out", name),
                                 env_pt["B"]))
                run_parallel_env(jobs, d, log, W)
            elif step == "report":
                run(py("r3k_report.py", "--dir", out, "--r3h", r3h), CODE, env0, log)
            elif step == "archive":
                archive(out)
        done.write_text(dt.datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
        print(f"----- {step} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nrequested steps finished in {(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
