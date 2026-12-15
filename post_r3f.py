from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from lab_r3e import run, py, folder

CODE = Path(__file__).resolve().parent
STEPS = ["check", "plan", "sanity", "cen_train", "cen_eval", "report", "archive"]
RULE = "Heuristic-deadline-n"


def block_sha(text, a="<!-- r3f:start -->", b="<!-- r3f:end -->"):
    t = text.replace("\r\n", "\n")
    if a not in t or b not in t:
        return None
    return hashlib.sha256(t.split(a, 1)[1].split(b, 1)[0].strip().encode("utf-8")).hexdigest()


def archive(out):
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    code = {p.name: sha(p) for p in sorted(CODE.glob("*.py"))}
    code.update({n: sha(CODE / n) for n in ("R3.md", "lab_plan.json", "r3f_plan.json") if (CODE / n).exists()})
    res = {str(p.relative_to(out)).replace("\\", "/"): sha(p) for p in sorted(out.rglob("*"))
           if p.is_file() and p.suffix in (".json", ".txt") and p.name != "archive_manifest.json"}
    combined = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()
    json.dump(dict(code_sha256=code, code_combined_sha256=combined, results_sha256=res,
                   written=dt.datetime.now().isoformat(timespec="seconds")),
              open(out / "archive_manifest.json", "w"), indent=2)
    print(f"code combined sha256 {combined}; {len(res)} result files hashed -> archive_manifest.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3e", required=True, help="r3e run folder (read only)")
    ap.add_argument("--out", default="runs/r3f")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="FEDPPO_QUICK=1: 2 rounds, 3 seeds, 2 episodes")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=None)
    ap.add_argument("--redo", nargs="+", choices=STEPS, default=[])
    a = ap.parse_args()
    for k in ("FEDPPO_VARIANT", "FEDPPO_POOLED_STEPS"):
        if os.environ.get(k):
            raise SystemExit(f"unset {k}: post_r3f.py sets it per step from r3f_plan.json")
    plan = json.load(open(CODE / "r3f_plan.json"))
    r3e = Path(a.r3e).resolve()
    for need in (r3e / "v3" / "main_comparison_common.json", r3e / "sanity_B" / "results"):
        if not need.exists():
            raise SystemExit(f"{need} not found: --r3e must be the r3e run folder")
    out = Path(a.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    state = dict(plan=plan, r3e=str(r3e), quick=a.quick)
    sp = out / "lab_state.json"
    if sp.exists():
        old = json.load(open(sp))
        old.pop("started", None)
        if old != state:
            raise SystemExit(f"{out} was started with\n  {old}\nnow\n  {state}\nuse a new --out folder")
    else:
        json.dump(dict(state, started=dt.datetime.now().isoformat(timespec="seconds")), open(sp, "w"), indent=2)

    P = dict(plan)
    if a.quick:
        P.update(seeds=3, episodes=2, batch_b_seeds=min(3, plan["batch_b_seeds"]))
    W = a.workers
    env0 = {k: v for k, v in os.environ.items()
            if k not in ("FEDPPO_VARIANT", "FEDPPO_MODEL", "FEDPPO_QUICK", "FEDPPO_POOLED_STEPS")}
    env0.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    env_r3 = dict(env0, FEDPPO_MODEL="r3", FEDPPO_QUICK="1" if a.quick else "0")
    env_cen = dict(env_r3, FEDPPO_VARIANT=P["variant"], FEDPPO_POOLED_STEPS="match")
    variant_tag = P["variant"] + " pooled_step_match"

    todo = a.only or STEPS
    t_all = time.time()
    for i, step in enumerate(STEPS):
        if step not in todo:
            continue
        done = out / "logs" / f"{step}.done"
        if done.exists() and step not in a.redo:
            print(f"[skip] {step} (finished {done.read_text(encoding='utf-8').strip()})", flush=True)
            continue
        t0 = time.time()
        print(f"\n===== [{i + 1}/{len(STEPS)}] {step}  {dt.datetime.now():%Y-%m-%d %H:%M} =====", flush=True)
        with open(out / "logs" / f"{i + 1:02d}_{step}.log", "a", encoding="utf-8") as log:
            if step == "check":
                run(py("check_model.py"), CODE, env0, log)
                run(py("check_r3.py"), CODE, env0, log)
                run(py("check_r3f.py"), CODE, env0, log)
            elif step == "plan":
                h = block_sha((CODE / "R3.md").read_text(encoding="utf-8"))
                msg = f"r3f block sha256 {h}: {'matches' if h == plan['r3f_block_sha256'] else 'DOES NOT MATCH'} r3f_plan.json"
                print(msg, flush=True)
                log.write(msg + "\n")
                if h != plan["r3f_block_sha256"]:
                    raise SystemExit("R3.md r3f block was changed after registration: stopping")
            elif step == "sanity":
                d = folder(out, "sanity_B_sm", "pooled_step_match")
                from sanity_check import b_suffix
                for ls in P["batch_b_log_std_n"]:
                    res = d / "results" / f"sanity_check_B{b_suffix(ls)}_sm.json"
                    if res.exists():
                        print(f"[skip] {res.name} exists", flush=True)
                        continue
                    run(py("sanity_check.py", "--point", "B", "--seeds", P["batch_b_seeds"], "--workers",
                           min(W, P["batch_b_seeds"]), "--episodes", P["episodes"], "--log-std-n", ls,
                           "--step-match"), d, env_r3, log, ok_codes=(0, 1))
                    if not res.exists():
                        raise SystemExit(f"batch B at log std {ls} did not write {res}")
            elif step == "cen_train":
                d = folder(out, "cen_sm", variant_tag)
                (d / "ckpt").mkdir(exist_ok=True)
                run(py("run_chunked.py", "cen", "full", "--seeds", P["seeds"], "--workers", W), d, env_cen, log)
            elif step == "cen_eval":
                d = folder(out, "cen_sm", variant_tag)
                run(py("evaluate_arms.py", "--ckpt", "ckpt", "--seeds", P["seeds"], "--episodes", P["episodes"],
                       "--cells", P["cells"], "--arms", f"Centralized-QR,{RULE}",
                       "--out", "main_comparison_common.json"), d, env_cen, log)
                run(py("r3_stats.py", "--common", "main_comparison_common.json"), d, env_cen, log)
            elif step == "report":
                run(py("post_r3f_report.py", "--r3e", r3e, "--r3f", out, *(["--quick"] if a.quick else [])),
                    CODE, env0, log)
            elif step == "archive":
                archive(out)
        done.write_text(dt.datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
        print(f"----- {step} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nall requested steps finished in {(time.time() - t_all) / 3600:.2f} h; report: {out / 'r3f_report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
