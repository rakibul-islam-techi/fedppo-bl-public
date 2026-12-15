from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from paper_stats import _paired as _paired_t, interval


def _paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    if d.std(ddof=1) == 0:
        m = float(d.mean())
        return dict(delta=m, lo=m, hi=m, p=1.0 if m == 0 else 0.0, mde=0.0)
    return _paired_t(a, b)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def metric(rows, key):
    if key == "late":
        return [r["viol_total"] - r["drop_rate"] for r in rows]
    if key == "mean_deliv":
        return [r["delivered"]["mean"] for r in rows]
    return [r[key] for r in rows]


METRICS = (("viol_total", "total violations, %"), ("late", "late deliveries, % of tasks"),
           ("drop_rate", "drops, %"), ("mean_deliv", "delivered mean latency, ms"))


def table(title, arms, ref_name, ref_rows):
    print(f"\n=== {title}: paired against {ref_name} ===")
    names = [k for k in arms if k != ref_name and len(arms[k]) == len(ref_rows)]
    skipped = [k for k in arms if k != ref_name and len(arms[k]) != len(ref_rows)]
    for key, label in METRICS:
        res = [(k, _paired(metric(arms[k], key), metric(ref_rows, key))) for k in names]
        adj = holm([r["p"] for _, r in res]) if res else []
        print(f"\n  {label}")
        print(f"  {'arm':26s}{'delta':>10s}{'95% CI':>22s}{'p':>9s}{'Holm p':>9s}{'MDE':>8s}")
        for (k, r), pa in zip(res, adj):
            print(f"  {k:26s}{r['delta']:10.3f}   [{r['lo']:8.3f}, {r['hi']:8.3f}]"
                  f"{r['p']:9.4f}{pa:9.4f}{r['mde']:8.3f}")
    if skipped:
        print(f"\n  not paired (different number of seeds): {', '.join(skipped)}")


RULE_REF = "Heuristic-deadline-n"
HYPOTHESES = (("H1", "FedPPO-QR", RULE_REF), ("H2", "FedPPO-QR", "FedPPO-Mean"),
              ("H3", "FedPPO-QR", "Local-QR"))


def common_report(data, delta=1e-3, margin_pp=0.05):
    import stats_common as sc
    mats = {k: sc.count_matrices(rows) for k, rows in data.items() if rows and "per_cell" in rows[0]}
    cells = next(iter(mats.values()))[2]
    for k, (_, _, c) in mats.items():
        if c != cells:
            raise SystemExit(f"{k} was evaluated on cells {c}, others on {cells}")
    rule = lambda k: k.startswith(("Heuristic", "OMA-"))
    L = []
    L.append(f"=== Common-cell evaluation: {len(cells)} held-out cells {10100 + cells[0]}-{10100 + cells[-1]} ===")
    L.append("unit: task-pooled total violation rate (drops included), sum of violations / sum of tasks")
    L.append(f"intervals: percentile bootstrap, {sc.N_BOOT} resamples, rng {sc.RNG_SEED}; learned arms "
             "resample seeds and cells, rules resample cells")
    L.append(f"\n{'arm':26s}{'seeds':>6s}{'rate %':>10s}{'95% CI %':>24s}{'tasks':>10s}")
    for k, (v, n, _) in mats.items():
        m, lo, hi = sc.bootstrap_rate(v, n)
        L.append(f"{k:26s}{'-' if rule(k) else v.shape[0]:>6}{100 * m:10.3f}   [{100 * lo:8.3f}, {100 * hi:8.3f}]"
                 f"{int(n.sum()):10d}")

    L.append(f"\n=== Seeds meeting delta = {100 * delta:g}% (learned arms) ===")
    L.append("point: pooled rate <= delta; CP: one-sided 95% Clopper-Pearson upper bound <= delta "
             "(assumes independent tasks); boot: one-sided 95% cell-bootstrap upper bound <= delta")
    L.append(f"{'arm':26s}{'seeds':>6s}{'point':>7s}{'CP':>5s}{'boot':>6s}")
    for k, (v, n, _) in mats.items():
        if rule(k):
            continue
        r = sc.seeds_meeting(v, n, delta)
        L.append(f"{k:26s}{v.shape[0]:6d}{r['point']:7d}{r['cp']:5d}{r['boot']:6d}")

    def compare(a, b):
        return sc.compare_counts(*mats[a][:2], *mats[b][:2])

    L.append(f"\n=== Pre-declared hypotheses (amended 4 Dec 2026), Holm over H1a, H1b, H2, H3; "
             f"a missing hypothesis counts as p = 1 ===")
    L.append("Evaluation of the greedy policies on the held-out cells only; training rollouts are not used.")
    p_list, lines = [], []
    if "FedPPO-QR" in mats:
        ar = sc.absolute_reliability(*mats["FedPPO-QR"][:2], delta)
        p_list.append(ar["p"])
        lines.append(("H1a", f"FedPPO-QR meets delta = {100 * delta:g}% (absolute): pooled {100 * ar['pooled']:.4f}%, "
                             f"one-sided 95% two-way bootstrap bound {100 * ar['upper']:.4f}% "
                             f"({'<=' if ar['meets'] else '>'} delta), seeds below delta "
                             f"{sum(x <= delta for x in ar['per_seed'])}/{ar['S']}, one-sided sign-flip p {ar['p']:.4f}"))
    else:
        p_list.append(1.0); lines.append(("H1a", "FedPPO-QR not available"))
    if "FedPPO-QR" in mats and RULE_REF in mats:
        ni = sc.noninferiority(*mats["FedPPO-QR"][:2], *mats[RULE_REF][:2], margin_pp)
        p_list.append(ni["p_ni"])
        lines.append(("H1b", f"FedPPO-QR - {RULE_REF} (relative, margin +{margin_pp:g} pp): {ni['d']:+.4f} pp "
                             f"[{ni['lo']:+.4f}, {ni['hi']:+.4f}], worse in {ni['worse']}/{ni['S']}, "
                             f"{'non-inferior' if ni['non_inferior'] else 'non-inferiority not shown'}, "
                             f"one-sided sign-flip p {ni['p_ni']:.4f}"))
    else:
        p_list.append(1.0); lines.append(("H1b", "not available"))
    for h, a, b in HYPOTHESES[1:]:
        r = compare(a, b) if a in mats and b in mats else None
        if r is None:
            p_list.append(1.0); lines.append((h, f"{a} - {b}: not available (arm missing or seeds not paired)"))
            continue
        p_list.append(r["p"] if np.isfinite(r["p"]) else 1.0)
        lines.append((h, f"{a} - {b}: {r['d']:+.4f} pp [{r['lo']:+.4f}, {r['hi']:+.4f}], worse in "
                         f"{r['worse']}/{r['S']}, two-sided sign-flip p {r['p']:.4f}"))
    adj = sc.holm([x if np.isfinite(x) else 1.0 for x in p_list])
    for (h, txt), pa in zip(lines, adj):
        L.append(f"{h:4s}{txt}; Holm p {pa:.4f}")

    if RULE_REF in mats:
        L.append(f"\n=== Descriptive, not adjusted: every other arm minus {RULE_REF} ===")
        L.append(f"{'arm':26s}{'diff pp':>9s}{'95% CI pp':>22s}{'k worse':>9s}{'p':>9s}")
        for k in mats:
            if k in (RULE_REF, "FedPPO-QR"):
                continue
            r = compare(k, RULE_REF)
            if r is None:
                continue
            kw = f"{r['worse']}/{r['S']}" if not rule(k) else "-"
            p = f"{r['p']:9.4f}" if np.isfinite(r["p"]) else f"{'-':>9s}"
            L.append(f"{k:26s}{r['d']:9.3f}   [{r['lo']:8.3f}, {r['hi']:8.3f}]{kw:>9s}{p}")
        L.append(f"\n=== Latency, descriptive (outside Holm): per-seed difference from {RULE_REF}, ms ===")
        L.append("delivered-task mean and p99 of each seed over the common cells minus the rule's; k worse = "
                 "seeds with higher latency; p = exact two-sided sign-flip test")
        L.append(f"{'arm':26s}{'mean diff':>10s}{'k worse':>9s}{'p':>9s}{'p99 diff':>10s}{'k worse':>9s}{'p':>9s}")
        ref = data[RULE_REF][0]["delivered"]
        for k, rows in data.items():
            if rule(k) or k not in mats:
                continue
            cols = []
            for key in ("mean", "p99"):
                r = sc.paired_vs_reference([x["delivered"][key] for x in rows], ref[key])
                p = f"{r['p']:9.4f}" if np.isfinite(r["p"]) else f"{'-':>9s}"
                cols.append(f"{r['mean']:10.4f}{str(r['worse']) + '/' + str(r['S']):>9s}{p}")
            L.append(f"{k:26s}{''.join(cols)}")
    return "\n".join(L) + "\n"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--common", default=None,
                    help="common-cell JSON from evaluate_arms.py --cells K; writes r3_stats_common.txt")
    ap.add_argument("--delta", type=float, default=1e-3)
    a = ap.parse_args()
    if a.common:
        text = common_report(json.load(open(a.common)), a.delta)
        Path("r3_stats_common.txt").write_text(text, encoding="utf-8")
        print(text, end="")
        return 0
    main_ = json.load(open("main_comparison.json"))
    print("=== Seed-level means, 95% t-intervals ===")
    print(f"{'arm':26s}{'total %':>22s}{'late %':>10s}{'drops %':>10s}{'mean ms':>10s}{'median n':>10s}")
    for k, rows in main_.items():
        m, lo, hi = interval(metric(rows, "viol_total"))
        print(f"{k:26s}{m:8.3f} [{lo:6.3f}, {hi:6.3f}]{np.mean(metric(rows, 'late')):10.3f}"
              f"{np.mean(metric(rows, 'drop_rate')):10.3f}{np.mean(metric(rows, 'mean_deliv')):10.3f}"
              f"{np.median([r['median_n'] for r in rows]):10.0f}")

    rules = [k for k in main_ if k.startswith("Heuristic")]
    best = min(rules, key=lambda k: np.mean(metric(main_[k], "viol_total")))
    print(f"\nbest training-free NOMA rule on total violations: {best}")
    oma_rules = [k for k in main_ if k.startswith("OMA-")]
    best_oma = (min(oma_rules, key=lambda k: np.mean(metric(main_[k], "viol_total")))
                if oma_rules else None)
    if best_oma:
        print(f"best training-free OMA rule on total violations: {best_oma}")

    if "FedPPO-QR" in main_:
        table("Principal comparison", main_, "FedPPO-QR", main_["FedPPO-QR"])
    table("Principal comparison", main_, best, main_[best])
    if best_oma:
        table("Principal comparison", main_, best_oma, main_[best_oma])

    abl_path = Path("results/ablations.json")
    if abl_path.exists() and "FedPPO-QR" in main_:
        abl = json.load(open(abl_path))
        table("Ablations", abl, "FedPPO-QR", main_["FedPPO-QR"])
    aa_path = Path("results/adaptive_alpha.json")
    if aa_path.exists():
        aa = json.load(open(aa_path))
        if "qr_fixed" in aa:
            table("Adaptive risk level", aa, "qr_fixed", aa["qr_fixed"])

    sc = Path("results/sanity_check.json")
    if sc.exists():
        d = json.load(open(sc))
        print(f"\n=== Sanity check: {'PASSED' if d['passed'] else 'FAILED'} ===")
        for r in d["rows"]:
            print(f"  seed {r['seed']}: greedy median n {r['median_n']:.0f}, total {r['viol_total']:.3f}%, "
                  f"n_max rule {r['nmax_viol_total']:.3f}%")
    op = Path("operating_point.json")
    if op.exists():
        d = json.load(open(op))
        print("\n=== Operating point (training-free rules) ===")
        for s in d["summary"]:
            nk = "-" if s["n_k"] is None else s["n_k"]
            print(f"  {s['access']:5s} {s['rule']:9s} n_k {str(nk):>5s}: total {s['viol_total']:8.3f}%  "
                  f"late {s['late']:8.3f}%  drops {s['drop_rate']:8.3f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
