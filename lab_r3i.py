from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from lab_r3e import run, py, folder, CODE

STEPS = ["check", "sens_B", "sens_A", "fl_train", "fl_eval", "report", "archive"]


def run_parallel_env(jobs, cwd, log, workers):
    pending, running = list(jobs), []
    while pending or running:
        while pending and len(running) < workers:
            name, cmd, env = pending.pop(0)
            f = open(Path(cwd) / f"{name}.log", "w", encoding="utf-8")
            line = f"$ (cd {cwd}) python " + " ".join(str(c) for c in cmd[1:]) + f"   > {name}.log"
            print(line, flush=True); log.write(line + "\n"); log.flush()
            running.append((name, subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT), f))
        time.sleep(2)
        for item in list(running):
            name, p, f = item
            if p.poll() is not None:
                f.close()
                running.remove(item)
                msg = f"  {name} finished with code {p.returncode}"
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
                if p.returncode != 0:
                    for _, q, g in running:
                        q.kill(); g.close()
                    raise SystemExit(f"{name} failed; see {Path(cwd) / (name + '.log')}")


def block_sha256(md):
    t = md.replace("\r\n", "\n")
    a, b = "<!-- r3i:start -->", "<!-- r3i:end -->"
    if a not in t or b not in t:
        return None
    return hashlib.sha256(t.split(a, 1)[1].split(b, 1)[0].strip().encode("utf-8")).hexdigest()


def archive(out):
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    code = {p.name: sha(p) for p in sorted(CODE.glob("*.py"))}
    code.update({n: sha(CODE / n) for n in ("R3.md", "r3i_plan.json")})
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
    ap.add_argument("--out", default="runs/r3i")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=None)
    ap.add_argument("--redo", nargs="+", choices=STEPS, default=[])
    a = ap.parse_args()
    for k in ("FEDPPO_VARIANT", "FEDPPO_MODEL", "FEDPPO_CSI_NMSE_DB", "FEDPPO_PIPELINE", "FEDPPO_POOLED_STEPS",
              "FEDPPO_SIC_DEC_US", "FEDPPO_RICIAN_K_DB", "FEDPPO_RHO", "FEDPPO_FMAX_GHZ", "FEDPPO_CSI_RX",
              "FEDPPO_CSI_PILOTS", "FEDPPO_RULE_AWARE"):
        if os.environ.get(k):
            raise SystemExit(f"unset {k}: lab_r3i.py sets it from r3i_plan.json")
    plan = json.load(open(CODE / "r3i_plan.json"))
    h = block_sha256((CODE / "R3.md").read_text(encoding="utf-8"))
    if h != plan["r3i_block_sha256"]:
        raise SystemExit(f"r3i block of R3.md has sha256 {h}, r3i_plan.json says {plan['r3i_block_sha256']}")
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
        P.update(seeds=3, episodes=2)
    W = a.workers
    env0 = {k: v for k, v in os.environ.items()}
    env0.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
                FEDPPO_QUICK="1" if a.quick else "0", FEDPPO_PIPELINE=plan["pipeline"])
    var = plan["variant"]
    tagv = f"{var}|{plan['pipeline']}"
    env_pt = {"B": dict(env0, FEDPPO_MODEL="r3", FEDPPO_VARIANT=var),
              "A": dict(env0, FEDPPO_MODEL=plan["model_A"], FEDPPO_VARIANT=var)}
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
                run(py("check_r3i.py"), CODE, {k: v for k, v in env0.items() if k != "FEDPPO_PIPELINE"}, log)
            elif step in ("sens_B", "sens_A"):
                point = step[-1]
                d = folder(out, "sens", tagv)
                ck = str(r3h / point / "ckpt")
                jobs = []
                for s in plan["settings"]:
                    name = f"{point}_{s['tag']}.json"
                    if (d / name).exists():
                        print(f"[skip] {name} exists", flush=True)
                        continue
                    jobs.append((f"{point}_{s['tag']}",
                                 py("evaluate_arms.py", "--ckpt", ck, "--seeds", P["seeds"], "--episodes",
                                    P["episodes"], "--cells", P["cells"], "--arms", ",".join(plan["arms_sens"]),
                                    "--out", name),
                                 dict(env_pt[point], **{k: str(v) for k, v in s["env"].items()})))
                run_parallel_env(jobs, d, log, W)
            elif step == "fl_train":
                d = folder(out, "fl", tagv)
                run(py("run_ablations.py", "part", "--part", *plan["fl_part"], "--seeds", P["seeds"],
                       "--workers", W), d, env_pt["B"], log)
                run(py("run_ablations.py", "scale", "--abs", *plan["fl_abs"], "--seeds", P["seeds"],
                       "--workers", W), d, env_pt["B"], log)
            elif step == "fl_eval":
                d = folder(out, "fl", tagv)
                run(py("evaluate_arms.py", "--ckpt", "ckpt", "--seeds", P["seeds"], "--episodes", P["episodes"],
                       "--cells", P["cells"], "--arms", ",".join(plan["arms_fl"]),
                       "--extra", ",".join(plan["fl_extra"]), "--out", "main_comparison_common.json"),
                    d, env_pt["B"], log)
            elif step == "report":
                run(py("r3i_report.py", "--dir", out, "--base-B", r3h / "B" / "main_comparison_common.json",
                       "--base-A", r3h / "A" / "main_comparison_common.json"), CODE, env0, log)
            elif step == "archive":
                archive(out)
        done.write_text(dt.datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
        print(f"----- {step} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nrequested steps finished in {(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
