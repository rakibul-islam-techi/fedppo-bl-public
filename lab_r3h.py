from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from lab_r3e import run, py, folder, CODE, evaluate_common, evaluate_xi

STEPS = ["check", "sanity", "sens", "B_train", "B_eval", "B_stats", "B_mc", "S_train", "S_eval", "A_train",
         "A_eval", "A_stats", "A_mc", "csi_B", "csi_A", "csi_stats", "archive"]


def block_sha256(md):
    t = md.replace("\r\n", "\n")
    a, b = "<!-- r3h:start -->", "<!-- r3h:end -->"
    if a not in t or b not in t:
        return None
    return hashlib.sha256(t.split(a, 1)[1].split(b, 1)[0].strip().encode("utf-8")).hexdigest()


def evaluate(d, env, log, ckpt, P, arms, out_name, extra=None):
    ext = ["--extra", extra] if extra else []
    run(py("evaluate_arms.py", "--ckpt", ckpt, "--seeds", P["seeds"], "--episodes", P["episodes"],
           "--cells", P["cells"], "--arms", ",".join(arms), *ext, "--out", out_name), d, env, log)


def run_parallel(jobs, cwd, env, log, workers):
    pending, running = list(jobs), []
    while pending or running:
        while pending and len(running) < workers:
            name, cmd = pending.pop(0)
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


def monte_carlo(out, point, env, log, P, plan, workers, tagv):
    d = folder(out, f"{point}_mc", tagv)
    ck = str(out / point / "ckpt")
    lo = plan["mc_cells"][0] - 10100
    K = plan["mc_cells"][1] - plan["mc_cells"][0] + 1
    if P.get("quick"):
        K = 3
    common = ["--ckpt", ck, "--seeds", P["seeds"], "--episodes", P["episodes"], "--cells", K,
              "--cell-offset", lo]
    jobs = []
    for s in range(P["seeds"]):
        if not (d / f"mc_part_seed{s:02d}.json").exists():
            jobs.append((f"mc_seed{s:02d}", py("evaluate_arms.py", *common, "--seed-list", s,
                                              "--arms", ",".join(plan["mc_arms_learned"]),
                                              "--out", f"mc_part_seed{s:02d}.json")))
    if not (d / "mc_part_rules.json").exists():
        jobs.append(("mc_rules", py("evaluate_arms.py", *common, "--arms", ",".join(plan["mc_arms_rules"]),
                                    "--out", "mc_part_rules.json")))
    run_parallel(jobs, d, env, log, workers)
    run(py("mc_report.py", "--dir", d, "--plan", "r3h_plan.json", "--out", "mc_report.txt"), d, env, log)


def archive(out):
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    code = {p.name: sha(p) for p in sorted(CODE.glob("*.py"))}
    code.update({n: sha(CODE / n) for n in ("R3.md", "r3h_plan.json")})
    res = {str(p.relative_to(out)).replace("\\", "/"): sha(p) for p in sorted(out.rglob("*"))
           if p.is_file() and p.suffix in (".json", ".txt") and p.name != "archive_manifest.json"}
    combined = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()
    json.dump(dict(code_sha256=code, code_combined_sha256=combined, results_sha256=res,
                   written=dt.datetime.now().isoformat(timespec="seconds")),
              open(out / "archive_manifest.json", "w"), indent=2)
    print(f"code combined sha256 {combined}; {len(res)} result files hashed -> archive_manifest.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/r3h")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=None)
    ap.add_argument("--redo", nargs="+", choices=STEPS, default=[])
    a = ap.parse_args()
    for k in ("FEDPPO_VARIANT", "FEDPPO_MODEL", "FEDPPO_CSI_NMSE_DB", "FEDPPO_PIPELINE", "FEDPPO_POOLED_STEPS"):
        if os.environ.get(k):
            raise SystemExit(f"unset {k}: lab_r3h.py sets it from r3h_plan.json")
    plan = json.load(open(CODE / "r3h_plan.json"))
    h = block_sha256((CODE / "R3.md").read_text(encoding="utf-8"))
    if h != plan["r3h_block_sha256"]:
        raise SystemExit(f"r3h block of R3.md has sha256 {h}, r3h_plan.json says {plan['r3h_block_sha256']}")
    out = Path(a.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    state = dict(plan=plan, quick=a.quick)
    sp = out / "lab_state.json"
    if sp.exists():
        old = json.load(open(sp)); old.pop("started", None)
        if old != state:
            raise SystemExit(f"{out} was started with a different plan; use a new --out")
    else:
        json.dump(dict(state, started=dt.datetime.now().isoformat(timespec="seconds")), open(sp, "w"), indent=2)

    P = dict(plan)
    if a.quick:
        P.update(seeds=3, episodes=2, sanity_seeds=2, sanity_episodes=2, sens_episodes=2, quick=True)
    W = a.workers
    env0 = {k: v for k, v in os.environ.items()}
    env0.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
                FEDPPO_QUICK="1" if a.quick else "0", FEDPPO_PIPELINE=plan["pipeline"])
    var = plan["variant"]
    tagv = f"{var}|{plan['pipeline']}"
    env_B = dict(env0, FEDPPO_MODEL="r3", FEDPPO_VARIANT=var)
    env_A = dict(env0, FEDPPO_MODEL=plan["model_A"], FEDPPO_VARIANT=var)
    env_S = dict(env0, FEDPPO_MODEL="r3")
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
                for s in ("check_model.py", "check_r3.py", "check_r3h.py"):
                    run(py(s), CODE, env0 if s == "check_r3h.py" else {k: v for k, v in env0.items()
                                                                     if k != "FEDPPO_PIPELINE"}, log)
            elif step == "sanity":
                d = folder(out, "sanity_B", plan["pipeline"])
                from sanity_check import b_suffix
                for ls in P["sanity_log_std_n"]:
                    for sn in P["sanity_start_n"]:
                        res = d / "results" / f"sanity_check_B{b_suffix(ls, sn)}_sm.json"
                        if res.exists():
                            print(f"[skip] {res.name} exists", flush=True)
                            continue
                        run(py("sanity_check.py", "--point", "B", "--seeds", P["sanity_seeds"], "--workers",
                               min(W, P["sanity_seeds"]), "--episodes", P["sanity_episodes"], "--log-std-n", ls,
                               "--start-n", sn, "--step-match"), d, env_S, log, ok_codes=(0, 1))
                        if not res.exists():
                            raise SystemExit(f"sanity run did not write {res}")
            elif step == "sens":
                d = folder(out, "sens", plan["pipeline"])
                run(py("sens_r3.py", "--workers", W, "--episodes", P["sens_episodes"]), d, env0, log)
            elif step == "B_mc":
                monte_carlo(out, "B", env_B, log, P, plan, W, tagv)
            elif step == "A_mc":
                monte_carlo(out, "A", env_A, log, P, plan, W, tagv)
            elif step == "B_train":
                d = folder(out, "B", tagv)
                for stage in ("qr", "mean", "ddqn"):
                    run(py("run_chunked.py", stage, "full", "--seeds", P["seeds"], "--workers", W), d, env_B, log)
                run(py("run_chunked.py", "cen", "full", "--seeds", P["seeds"], "--workers", W), d,
                    dict(env_B, FEDPPO_POOLED_STEPS="match"), log)
                run(py("run_ablations.py", "local", "--seeds", P["seeds"], "--workers", W), d, env_B, log)
                run(py("run_adaptive_alpha.py", "--seeds", P["seeds"], "--workers", W), d, env_B, log)
            elif step == "B_eval":
                d = folder(out, "B", tagv)
                evaluate_common(d, env_B, log, "ckpt", P)
                evaluate_xi(d, env_B, log, "ckpt", P)
            elif step == "B_stats":
                d = folder(out, "B", tagv)
                run(py("r3_stats.py", "--common", "main_comparison_common.json"), d, env_B, log)
            elif step == "S_train":
                d = folder(out, "B_scratch", plan["pipeline"])
                run(py("run_chunked.py", "qr", "full", "--seeds", P["seeds"], "--workers", W), d, env_S, log)
            elif step == "S_eval":
                d = folder(out, "B_scratch", plan["pipeline"])
                evaluate(d, env_S, log, "ckpt", P, ["FedPPO-QR"], "main_comparison_common.json")
            elif step == "A_train":
                d = folder(out, "A", tagv)
                for stage in ("qr", "mean"):
                    run(py("run_chunked.py", stage, "full", "--seeds", P["seeds"], "--workers", W), d, env_A, log)
            elif step == "A_eval":
                d = folder(out, "A", tagv)
                evaluate(d, env_A, log, "ckpt", P, plan["arms_eval_A"], "main_comparison_common.json")
            elif step == "A_stats":
                d = folder(out, "A", tagv)
                run(py("stats_r3g.py", "--common", "main_comparison_common.json", "--out", "r3h_stats_A.txt",
                       "--plan", "r3h_plan.json"),
                    d, env_A, log)
            elif step in ("csi_B", "csi_A"):
                d = folder(out, "csi", tagv)
                point = step[-1]
                ck = str(out / point / "ckpt")
                env_p = env_B if point == "B" else env_A
                for db in plan["nmse_db"]:
                    name = f"{point}_nmse{db}.json"
                    if (d / name).exists():
                        print(f"[skip] {name} exists", flush=True)
                        continue
                    evaluate(d, dict(env_p, FEDPPO_CSI_NMSE_DB=str(db)), log, ck, P, plan["arms_csi"], name)
            elif step == "csi_stats":
                d = folder(out, "csi", tagv)
                run(py("stats_r3g.py", "--csi", ".", "--out", "r3h_csi.txt", "--plan", "r3h_plan.json"), d, env0, log)
            elif step == "archive":
                archive(out)
        done.write_text(dt.datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
        print(f"----- {step} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nrequested steps finished in {(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
