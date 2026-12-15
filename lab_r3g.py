from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import time
from pathlib import Path
from lab_r3e import run, py, folder, CODE

STEPS = ["check", "train_A", "eval_A", "stats_A", "csi_B", "csi_A", "csi_stats", "archive"]


def block_sha256(md):
    t = md.replace("\r\n", "\n")
    a, b = "<!-- r3g:start -->", "<!-- r3g:end -->"
    if a not in t or b not in t:
        return None
    return hashlib.sha256(t.split(a, 1)[1].split(b, 1)[0].strip().encode("utf-8")).hexdigest()


def evaluate(d, env, log, ckpt, P, arms, out_name):
    run(py("evaluate_arms.py", "--ckpt", ckpt, "--seeds", P["seeds"], "--episodes", P["episodes"],
           "--cells", P["cells"], "--arms", ",".join(arms), "--out", out_name), d, env, log)


def archive(out):
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    code = {p.name: sha(p) for p in sorted(CODE.glob("*.py"))}
    code.update({n: sha(CODE / n) for n in ("R3.md", "r3g_plan.json")})
    res = {str(p.relative_to(out)).replace("\\", "/"): sha(p) for p in sorted(out.rglob("*"))
           if p.is_file() and p.suffix in (".json", ".txt") and p.name != "archive_manifest.json"}
    json.dump(dict(code_sha256=code, results_sha256=res,
                   written=dt.datetime.now().isoformat(timespec="seconds")),
              open(out / "archive_manifest.json", "w"), indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3e", required=True, help="r3e run folder with v3/ckpt (read only)")
    ap.add_argument("--out", default="runs/r3g")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=None)
    ap.add_argument("--redo", nargs="+", choices=STEPS, default=[])
    a = ap.parse_args()
    for k in ("FEDPPO_VARIANT", "FEDPPO_MODEL", "FEDPPO_CSI_NMSE_DB"):
        if os.environ.get(k):
            raise SystemExit(f"unset {k}: lab_r3g.py sets it from r3g_plan.json")
    plan = json.load(open(CODE / "r3g_plan.json"))
    h = block_sha256((CODE / "R3.md").read_text(encoding="utf-8"))
    if h != plan["r3g_block_sha256"]:
        raise SystemExit(f"r3g block of R3.md has sha256 {h}, r3g_plan.json says {plan['r3g_block_sha256']}")
    r3e_ck = Path(a.r3e).resolve() / "v3" / "ckpt"
    if not r3e_ck.is_dir():
        raise SystemExit(f"{r3e_ck} not found")
    out = Path(a.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    state = dict(plan=plan, r3e=str(r3e_ck), quick=a.quick)
    sp = out / "lab_state.json"
    if sp.exists():
        old = json.load(open(sp)); old.pop("started", None)
        if old != state:
            raise SystemExit(f"{out} was started with a different plan or r3e folder; use a new --out")
    else:
        json.dump(dict(state, started=dt.datetime.now().isoformat(timespec="seconds")), open(sp, "w"), indent=2)

    P = dict(plan)
    if a.quick:
        P.update(seeds=3, episodes=2)
    W = a.workers
    env0 = {k: v for k, v in os.environ.items()}
    env0.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
                FEDPPO_QUICK="1" if a.quick else "0")
    env_A = dict(env0, FEDPPO_MODEL=plan["model_A"], FEDPPO_VARIANT=plan["variant"])
    env_B = dict(env0, FEDPPO_MODEL="r3", FEDPPO_VARIANT=plan["variant"])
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
                for s in ("check_model.py", "check_r3.py", "check_r3g.py"):
                    run(py(s), CODE, env0, log)
            elif step == "train_A":
                d = folder(out, "A", plan["variant"])
                for stage in plan["arms_train"]:
                    run(py("run_chunked.py", stage, "full", "--seeds", P["seeds"], "--workers", W), d, env_A, log)
            elif step == "eval_A":
                d = folder(out, "A", plan["variant"])
                evaluate(d, env_A, log, "ckpt", P, plan["arms_eval_A"], "main_comparison_common.json")
            elif step == "stats_A":
                d = folder(out, "A", plan["variant"])
                run(py("stats_r3g.py", "--common", "main_comparison_common.json", "--out", "r3g_stats_A.txt"),
                    d, env_A, log)
            elif step in ("csi_B", "csi_A"):
                d = folder(out, "csi", plan["variant"])
                point = step[-1]
                ck = str(r3e_ck) if point == "B" else str(out / "A" / "ckpt")
                env_p = env_B if point == "B" else env_A
                for db in plan["nmse_db"]:
                    name = f"{point}_nmse{db}.json"
                    if (d / name).exists():
                        print(f"[skip] {name} exists", flush=True)
                        continue
                    evaluate(d, dict(env_p, FEDPPO_CSI_NMSE_DB=str(db)), log, ck, P, plan["arms_csi"], name)
            elif step == "csi_stats":
                d = folder(out, "csi", plan["variant"])
                run(py("stats_r3g.py", "--csi", ".", "--out", "r3g_csi.txt"), d, env0, log)
            elif step == "archive":
                archive(out)
        done.write_text(dt.datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
        print(f"----- {step} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nrequested steps finished in {(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
