from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
STEPS = ["check", "tier0", "batch_b", "v3_train", "v3_eval", "v1_train", "v1_eval", "identity",
         "confirm", "archive"]
RULE = "Heuristic-deadline-n"


def run(cmd, cwd, env, log, ok_codes=(0,)):
    line = f"$ (cd {cwd}) python " + " ".join(str(c) for c in cmd[1:])
    print(line, flush=True)
    log.write(line + "\n"); log.flush()
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    for ln in p.stdout:
        sys.stdout.write(ln); sys.stdout.flush()
        log.write(ln); log.flush()
    p.wait()
    if p.returncode not in ok_codes:
        raise SystemExit(f"\nstep failed (exit code {p.returncode}): {line}\nsee {log.name}")
    return p.returncode


def py(script, *args):
    return [sys.executable, str(CODE / script), *[str(a) for a in args]]


def folder(out, name, variant):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    m = d / "variant.txt"
    if m.exists() and m.read_text(encoding="utf-8").strip() != variant:
        raise SystemExit(f"{d} was started under variant {m.read_text(encoding='utf-8').strip()!r}, "
                         f"the plan now says {variant!r}: refusing to mix variants; use a new --out folder")
    m.write_text(variant + "\n", encoding="utf-8")
    return d


def evaluate_common(d, env, log, ckpt, P, extra=True, arms=None):
    base = ["--ckpt", ckpt, "--seeds", P["seeds"], "--episodes", P["episodes"], "--cells", P["cells"]]
    sel = ["--arms", arms] if arms else []
    ext = ["--extra", "local,qr_adaptive"] if extra else []
    run(py("evaluate_arms.py", *base, *ext, *sel, "--out", "main_comparison_common.json"), d, env, log)


def evaluate_xi(d, env, log, ckpt, P):
    base = ["--ckpt", ckpt, "--seeds", P["seeds"], "--episodes", P["episodes"], "--cells", P["cells"]]
    for x in P["xi"]:
        run(py("evaluate_arms.py", *base, "--xi", x, "--arms",
               f"FedPPO-QR,FedPPO-Mean,{RULE},Heuristic-tuned-n", "--out", f"common_xi{x}.json"), d, env, log)


def identity(out, P):
    files = [out / n / "main_comparison_common.json" for n in ("tier0", "v3", "v1")]
    from confirm_r3e import rows_identical
    ok, det = rows_identical(files, [RULE])
    res = dict(main=det)
    for x in P["xi"]:
        okx, detx = rows_identical([out / n / f"common_xi{x}.json" for n in ("tier0", "v3")],
                                   [RULE, "Heuristic-tuned-n"])
        ok &= okx
        res[f"xi{x}"] = detx
    json.dump(dict(identical=ok, **res), open(out / "identity.json", "w"), indent=2)
    print(f"rule rows identical across tier0, v3, v1 and the xi files: {'yes' if ok else 'NO'}", flush=True)
    if not ok:
        print("IDENTITY CHECK FAILED: the confirmation report will be INVALID", flush=True)


def archive(out):
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    code = {p.name: sha(p) for p in sorted(CODE.glob("*.py"))}
    code.update({n: sha(CODE / n) for n in ("R3.md", "lab_plan.json") if (CODE / n).exists()})
    res = {str(p.relative_to(out)).replace("\\", "/"): sha(p) for p in sorted(out.rglob("*"))
           if p.is_file() and p.suffix in (".json", ".txt") and p.name != "archive_manifest.json"}
    combined = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()
    json.dump(dict(code_sha256=code, code_combined_sha256=combined, results_sha256=res,
                   written=dt.datetime.now().isoformat(timespec="seconds")),
              open(out / "archive_manifest.json", "w"), indent=2)
    print(f"code combined sha256 {combined}; {len(res)} result files hashed -> archive_manifest.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3d", required=True, help="existing run folder with ckpt/ (read only)")
    ap.add_argument("--out", default="runs/r3e")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--quick", action="store_true", help="FEDPPO_QUICK=1: 2 rounds, 3 seeds, 2 episodes")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=None)
    ap.add_argument("--redo", nargs="+", choices=STEPS, default=[])
    a = ap.parse_args()
    if os.environ.get("FEDPPO_VARIANT"):
        raise SystemExit("unset FEDPPO_VARIANT: lab_r3e.py reads the variants from lab_plan.json")
    plan = json.load(open(CODE / "lab_plan.json"))
    r3d = Path(a.r3d).resolve()
    if not (r3d / "ckpt").is_dir():
        raise SystemExit(f"{r3d / 'ckpt'} not found")
    out = Path(a.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    state = dict(plan=plan, r3d=str(r3d), quick=a.quick)
    sp = out / "lab_state.json"
    if sp.exists():
        old = json.load(open(sp))
        old.pop("started", None)
        if old != state:
            raise SystemExit(f"{out} was started with\n  {old}\nnow\n  {state}\nrefusing to mix runs; "
                             f"use a new --out folder")
    else:
        json.dump(dict(state, started=dt.datetime.now().isoformat(timespec="seconds")), open(sp, "w"), indent=2)

    P = dict(plan)
    if a.quick:
        P.update(seeds=3, episodes=2, batch_b_seeds=min(3, plan["batch_b_seeds"]))
    W = a.workers
    env0 = {k: v for k, v in os.environ.items() if k not in ("FEDPPO_VARIANT", "FEDPPO_MODEL", "FEDPPO_QUICK")}
    env0.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    env_r3 = dict(env0, FEDPPO_MODEL="r3", FEDPPO_QUICK="1" if a.quick else "0")
    sel, dis = plan["selected_variant"], plan["disclosure_variant"]
    r3d_ck = str(r3d / "ckpt")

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
            elif step == "tier0":
                d = folder(out, "tier0", "")
                evaluate_common(d, env_r3, log, r3d_ck, P)
                evaluate_xi(d, env_r3, log, r3d_ck, P)
                run(py("r3_stats.py", "--common", "main_comparison_common.json"), d, env_r3, log)
            elif step == "batch_b":
                d = folder(out, "sanity_B", "")
                from sanity_check import b_suffix
                for ls in P["batch_b_log_std_n"]:
                    res = d / "results" / f"sanity_check_B{b_suffix(ls)}.json"
                    if res.exists():
                        print(f"[skip] {res.name} exists", flush=True)
                        continue
                    run(py("sanity_check.py", "--point", "B", "--seeds", P["batch_b_seeds"], "--workers",
                           min(W, P["batch_b_seeds"]), "--episodes", P["episodes"], "--log-std-n", ls),
                        d, env_r3, log, ok_codes=(0, 1))
                    if not res.exists():
                        raise SystemExit(f"batch B at log std {ls} did not write {res}")
            elif step == "v3_train":
                d = folder(out, "v3", sel)
                (d / "ckpt").mkdir(exist_ok=True)
                for s in range(P["seeds"]):
                    src = r3d / "ckpt" / f"agent_FedAvg-DDQN_{s}.pt"
                    if not src.exists():
                        raise SystemExit(f"{src} not found")
                    if not (d / "ckpt" / src.name).exists():
                        shutil.copy2(src, d / "ckpt" / src.name)
                env_v = dict(env_r3, FEDPPO_VARIANT=sel)
                for stage in ("qr", "mean", "cen"):
                    run(py("run_chunked.py", stage, "full", "--seeds", P["seeds"], "--workers", W), d, env_v, log)
                run(py("run_ablations.py", "local", "--seeds", P["seeds"], "--workers", W), d, env_v, log)
                run(py("run_adaptive_alpha.py", "--seeds", P["seeds"], "--workers", W), d, env_v, log)
            elif step == "v3_eval":
                d = folder(out, "v3", sel)
                env_v = dict(env_r3, FEDPPO_VARIANT=sel)
                evaluate_common(d, env_v, log, "ckpt", P)
                evaluate_xi(d, env_v, log, "ckpt", P)
                run(py("r3_stats.py", "--common", "main_comparison_common.json"), d, env_v, log)
            elif step == "v1_train":
                d = folder(out, "v1", dis)
                run(py("run_chunked.py", "qr", "full", "--seeds", P["seeds"], "--workers", W), d,
                    dict(env_r3, FEDPPO_VARIANT=dis), log)
            elif step == "v1_eval":
                d = folder(out, "v1", dis)
                evaluate_common(d, dict(env_r3, FEDPPO_VARIANT=dis), log, "ckpt", P, extra=False,
                                arms=f"FedPPO-QR,{RULE}")
            elif step == "identity":
                identity(out, P)
            elif step == "confirm":
                run(py("confirm_r3e.py", "--root", out), CODE, env0, log)
            elif step == "archive":
                archive(out)
        done.write_text(dt.datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
        print(f"----- {step} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nall requested steps finished in {(time.time() - t_all) / 3600:.2f} h; report: {out / 'confirmation.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
