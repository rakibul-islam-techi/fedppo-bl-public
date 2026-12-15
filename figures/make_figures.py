import argparse
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
sys.path.insert(0, os.environ.get("FEDPPO_CODE", "A:/fedppo-r3h"))
import stats_common as sc

plt.rcParams.update({
    "figure.figsize": (3.5, 2.5), "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.4, "lines.linewidth": 1.1,
    "lines.markersize": 4, "axes.linewidth": 0.6, "legend.frameon": True, "legend.framealpha": 0.9,
    "legend.edgecolor": "0.8", "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
OK = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
STYLE = {
    "FedPPO-QR": dict(c=OK[0], m="o", label="FedPPO-QR"),
    "FedPPO-Mean": dict(c=OK[1], m="s", label="FedPPO-Mean"),
    "Centralized-QR": dict(c=OK[2], m="^", label="Centralized-QR"),
    "Local-QR": dict(c=OK[3], m="v", label="Local-QR"),
    "FedPPO-QR-adaptive": dict(c=OK[5], m="D", label=r"FedPPO-QR, adaptive $\alpha$"),
    "FedAvg-DDQN": dict(c=OK[4], m="P", label="FedAvg-DDQN"),
    "Heuristic-deadline-n": dict(c=OK[6], m="X", label="Deadline rule"),
    "OMA-deadline-n": dict(c="0.45", m="*", label="OMA, deadline rule"),
    "Heuristic-adaptive-n": dict(c="0.25", m="p", label="Adaptive heuristic"),
    "Heuristic-tuned-n": dict(c="0.55", m="h", label="Tuned rule"),
    "Heuristic": dict(c="0.7", m="<", label="Static heuristic"),
    "Heuristic-nmax": dict(c="0.35", m=">", label=r"$n_{\max}$ rule"),
}
DELTA = 0.1


def counts(rows):
    v, n, _ = sc.count_matrices(rows)
    return v, n


def _floor_points(R3J, point="B"):
    if R3J is None or not Path(R3J).exists():
        return []
    fs = json.load(open(R3J))["floor_sweep"][point]
    pts = []
    for fl in sorted(fs, key=float, reverse=True):
        c = fs[fl]["common"]
        v = np.array([[x["n_viol"] for x in c["per_cell"]]], float)
        n = np.array([[x["n_tasks"] for x in c["per_cell"]]], float)
        rate, lo, hi = (100 * x for x in sc.bootstrap_rate(v, n))
        pts.append((float(fl), c["mean_delivered_ms"], rate, lo, hi))
    return pts


def fig_tradeoff(R, out, R3J=None):
    d = json.load(open(R / "B/main_comparison_common.json"))
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    learned = ("FedPPO-QR", "FedPPO-Mean", "Centralized-QR", "Local-QR", "FedPPO-QR-adaptive", "FedAvg-DDQN")
    ins = ax.inset_axes([0.55, 0.42, 0.43, 0.32])
    h_learned, h_rules = [], []
    pts = {}
    for arm, st in STYLE.items():
        if arm not in d or not d[arm]:
            continue
        v, n = counts(d[arm])
        rate, lo, hi = (100 * x for x in sc.bootstrap_rate(v, n))
        mean = np.mean([r["delivered"]["mean"] for r in d[arm]])
        filled = arm in learned
        kw = dict(fmt=st["m"], color=st["c"], ms=4.5, mfc=st["c"] if filled else "white", mec=st["c"],
                  capsize=2, elinewidth=0.7)
        h = ax.errorbar(mean, rate, yerr=[[rate - lo], [hi - rate]], label=st["label"], **kw)
        ins.errorbar(mean, rate, **dict(kw, capsize=1.5, ms=3.5), yerr=None)
        (h_learned if filled else h_rules).append(h)
        pts[arm] = (mean, rate)
    fp = _floor_points(R3J)
    if fp:
        xs = [p[1] for p in fp]; ys = [p[2] for p in fp]
        for a_ in (ax, ins):
            a_.plot(xs, ys, "-", color="k", lw=0.7, zorder=1)
        hf, = ax.plot(xs[:-1], ys[:-1], "D", ms=3.2, mfc="white", mec="k", mew=0.7,
                      label=r"Deadline rule, floor $10^{-5}$--$10^{-3}$")
        ins.plot(xs[:-1], ys[:-1], "D", ms=2.8, mfc="white", mec="k", mew=0.7)
        for i, (fl, x, y, _, _) in enumerate(fp[:-1]):
            ins.annotate(f"$10^{{{int(round(np.log10(fl)))}}}$", (x, y), xytext=(0, 4 if i % 2 == 0 else -8),
                         textcoords="offset points", fontsize=5, ha="center")
        h_rules.append(hf)
    for a_ in (ax, ins):
        a_.axhline(DELTA, color="0.3", ls="--", lw=0.8)
    ins.set_yscale("log"); ins.set_xlim(0.296, 0.322); ins.set_ylim(4e-3, 0.3)
    ins.tick_params(labelsize=5, length=2, pad=1)
    ins.grid(alpha=0.3, lw=0.3)
    ax.indicate_inset_zoom(ins, edgecolor="0.5", lw=0.5)
    ax.text(0.37, DELTA * 1.3, r"$\delta=0.1\%$", fontsize=7, ha="center", color="0.3")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1e3)
    ax.set_xlim(0.28, 0.62)
    ax.set_xlabel("Mean latency (ms)")
    ax.set_ylabel(r"Violation rate $v_{\mathrm{tot}}$ (%)")
    kw = dict(fontsize=5.5, handletextpad=0.3, borderpad=0.3, labelspacing=0.2, framealpha=0.95, handlelength=1.4)
    l1 = ax.legend(handles=h_learned, loc="upper left", **kw)
    ax.add_artist(l1)
    ax.legend(handles=h_rules, loc="lower right", **kw)
    fig.savefig(out / "fig_tradeoff.pdf")
    plt.close(fig)


def fig_sweep(R, out, R3J=None):
    s = json.load(open(R / "sens/sens_r3.json"))
    if R3J is not None and Path(R3J).exists():
        extra = json.load(open(R3J))["nr_grid_A"].get("T_max 0.7 ms", {})
        s["A: NR timing, T_max 0.7 ms"] = dict(s["A: NR timing, T_max 0.7 ms"], **extra)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3), sharey=True)
    for ax, case, title in ((axes[0], "preset", r"Short processing, $T_{\max}=0.5$ ms"),
                            (axes[1], "A: NR timing, T_max 0.7 ms", r"NR processing, $T_{\max}=0.7$ ms")):
        c = s[case]
        ns = sorted(int(k.split("=")[1]) for k in c if k.startswith("fixed"))
        tot = np.array([c[f"fixed n={k}"]["viol_total"] for k in ns])
        drop = np.array([c[f"fixed n={k}"]["drop_rate"] for k in ns])
        late = np.array([c[f"fixed n={k}"]["late"] for k in ns])
        ax.plot(ns, tot, "-o", color=OK[0], label="Total")
        ax.plot(ns, np.where(drop > 0, drop, np.nan), "--s", color=OK[1], mfc="white", label="Dropped")
        ax.plot(ns, np.where(late > 0, late, np.nan), ":^", color=OK[2], mfc="white", label="Late")
        ax.axhline(c["deadline"]["viol_total"], color="k", lw=0.9, label="Deadline rule")
        ax.axhline(c["oma"]["viol_total"], color="0.5", lw=0.9, ls="-.", label="OMA rule")
        ax.axhline(DELTA, color="0.3", lw=0.7, ls="--", label=r"Target $\delta$")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 200)
        ax.set_xlabel("Constant blocklength $n_k$ (channel uses)")
        ax.set_title(title)
    axes[0].set_ylabel("Violation rate (%)")
    axes[0].legend(fontsize=5.5, loc="center", bbox_to_anchor=(0.69, 0.505), ncol=3, columnspacing=0.6,
                   handlelength=1.8, handletextpad=0.4, borderpad=0.3, labelspacing=0.25, framealpha=0.95)
    fig.savefig(out / "fig_blocklength_sweep.pdf")
    plt.close(fig)


def fig_paired(R, out):
    d = json.load(open(R / "B/main_comparison_common.json"))
    items = [("FedPPO-QR", "Heuristic-deadline-n", "QR $-$ rule\n(H1b)"),
             ("FedPPO-QR", "FedPPO-Mean", "QR $-$ Mean\n(H2)"),
             ("FedPPO-QR", "Local-QR", "QR $-$ Local\n(H3)"),
             ("Centralized-QR", "FedPPO-QR", "Centralized\n$-$ QR")]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    rng = np.random.default_rng(1)
    for i, (a, b, lab) in enumerate(items):
        va, na = counts(d[a]); vb, nb = counts(d[b])
        c = sc.compare_counts(va, na, vb, nb)
        ax.bar(i, c["d"], width=0.55, color=OK[i], alpha=0.35, edgecolor=OK[i], linewidth=0.9, zorder=2)
        ax.errorbar(i, c["d"], yerr=[[c["d"] - c["lo"]], [c["hi"] - c["d"]]], fmt="none", ecolor="0.15",
                    elinewidth=1.0, capsize=3, zorder=4)
        x = np.array(c["per_seed"])
        ax.plot(i + rng.uniform(-0.15, 0.15, x.size), x, "o", ms=2.6, color=OK[i], mfc="white", mew=0.7, zorder=3)
    ax.axhline(0, color="0.2", lw=0.8, zorder=1)
    ax.axhline(0.05, color="0.4", lw=0.7, ls="--", zorder=1)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([t[2] for t in items], fontsize=7)
    ax.set_xlim(-0.55, len(items) - 0.45)
    ax.set_ylabel("Difference (pp)")
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "fig_paired.pdf")
    plt.close(fig)


def fig_training(R, out):
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.0))
    for j, point in enumerate(("B", "A")):
        av, am = axes[2 * j], axes[2 * j + 1]
        for s in range(10):
            c = json.load(open(R / f"{point}/ckpt/curve_FedPPO-QR_{s}.json"))
            v = 100 * np.array(c["viol_trace"], float)
            ma = np.convolve(v, np.ones(10) / 10, mode="valid")
            x = np.arange(10, len(v) + 1)
            av.plot(x, ma, lw=0.7, color=OK[0], alpha=0.55)
            am.plot(np.arange(1, len(c["mu_trace"]) + 1), c["mu_trace"], lw=0.7, color=OK[1], alpha=0.6)
        av.axhline(DELTA, color="0.3", lw=0.8, ls="--")
        av.set_yscale("log")
        av.set_xlabel("Round")
        am.set_xlabel("Round")
        av.set_ylabel("Rollout violation (%)")
        am.set_ylabel(r"Multiplier $\mu$")
        name = "Short processing" if point == "B" else "NR processing"
        av.set_title(f"({'a' if j == 0 else 'c'}) {name}, violation", fontsize=7.5)
        am.set_title(f"({'b' if j == 0 else 'd'}) {name}, multiplier", fontsize=7.5)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out / "fig_training_dual.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--r3j", default=None, help="r3j.json (default: <runs>/../r3j/r3j.json)")
    a = ap.parse_args()
    R, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R3J = Path(a.r3j) if a.r3j else R.parent / "r3j" / "r3j.json"
    fig_tradeoff(R, out, R3J)
    fig_sweep(R, out, R3J)
    fig_paired(R, out)
    fig_training(R, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
