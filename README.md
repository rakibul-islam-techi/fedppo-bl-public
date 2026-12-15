# FedPPO-BL

Code and results for "Blocklength-Aware Federated Control for Reliability-Constrained Aerial
Edge IoT Networks" by M. R. Islam, W. Na, N.-N. Dao and S. Cho (IEEE Internet of Things
Journal, under review).

## Setup

```
pip install -r requirements.txt
```

The package versions used for the paper are listed in `environment.txt`. All runs used five CPU
workers and no GPU.

Unzip `runs.zip` here to get the `runs/` folder with the results of every run. The trained
checkpoints (222 files, 211 MB) are in `fedppo-bl-r3-checkpoints.zip`, archived with this release
(SHA-256 `370c28fad58c26d661445b3b1f56d70648ddf160c67bc4bc039aac68d5b86ad9`); unzip it here as
well, and the files go to their folders under `runs/`.

## Contents

- `config.py`, `sim_core.py`, `rl.py`, `train.py`: simulator and FedPPO-BL
- `evaluate_arms.py`, `run_chunked.py`, `run_ablations.py`, `run_adaptive_alpha.py`, `sanity_check.py`, `sens_r3.py`: training drivers and evaluation
- `stats_common.py`, `r3_stats.py`, `stats_r3g.py`, `mc_report.py`, `r3i_report.py`, `r3k_report.py`: statistics and reports
- `lab_r3h.py`, `lab_r3i.py`, `r3j_extra.py`, `lab_r3k.py`, `r3l_diag.py`: one script per run
- `check_*.py`: checks
- `R3.md`, `*_plan.json`, `r3k_block.md`: record of the revision, with the hypotheses and run plans written before each run
- `runs.zip`: results of every run
- `figures/`: figures of the paper
- `code_as_run.zip`: the code exactly as it was run, with its original comments; the hashes in `R3.md` and in `runs/*/archive_manifest.json` refer to these files

The repository files are the same code with comments removed. `make_figures.py`,
`fig3_dual.py`, `fig_budget.py`, `fig_conditional_nk.py` and `sweep_grid.py` in the root folder
are from the second revision.

The model of the paper is selected with `FEDPPO_MODEL=r3`. Result folders `B` hold the short
processing timeline and `A` the NR timeline.

## Checks

```
python check_model.py
FEDPPO_MODEL=r3 python check_r3.py
FEDPPO_MODEL=r3 python check_r3h.py
FEDPPO_MODEL=r3 python check_r3i.py
python check_r3k.py
python check_r3l.py
```

## Runs

```
python lab_r3h.py --out runs/r3h --workers 5
python lab_r3i.py --r3h runs/r3h --out runs/r3i --workers 5
python r3j_extra.py --workers 5
python r3j_extra.py --workers 5 --xi-grid
python lab_r3k.py --r3h runs/r3h --out runs/r3k --workers 5
python r3l_diag.py --workers 5
```

Add `--quick` for a short test. The r3h run took 25.7 h on our lab PC. Runs are resumable.

Figures and table numbers:

```
FEDPPO_CODE=. python figures/make_figures.py --runs runs/r3h --out figures/out
FEDPPO_CODE=. FEDPPO_RUNS=runs/r3h python figures/analyze.py
```

`analyze.py` recomputes the numbers of Tables II, IV, V, VI and VIII (rates, intervals, seeds
meeting the target, latencies, blocklengths), the paired comparisons, and the training and
channel-estimation numbers of Section V from the r3h files, and writes them to `numbers.json`.

## Source of each result

| Paper | File |
|---|---|
| Table I | `config.py` |
| Table II | `runs/r3h/B/main_comparison_common.json`, `runs/r3h/B_scratch/`, `runs/r3j/r3j.json` |
| Table III | `runs/r3h/B/r3_stats_common.txt` |
| Table IV | `runs/r3h/B_mc/mc_report.txt`, `runs/r3h/A_mc/mc_report.txt` |
| Table V | `runs/r3h/A/main_comparison_common.json`, `runs/r3h/A/r3h_stats_A.txt` |
| Table VI | `runs/r3h/sanity_B/` |
| Table VII | `runs/r3l/r3l_report.txt` |
| Table VIII | `runs/r3h/sens/sens_r3.json`, `runs/r3j/r3j.json` |
| Table IX | `runs/r3i/sens/`, `runs/r3i/r3i_report.txt`, `runs/r3k/r3k_report.txt` |
| Section V-G | `runs/r3k/r3k_report.txt` |
| Section V-I | `runs/r3i/r3i_report.txt` |
| Figs. 2-4 | `runs/r3h/`, `runs/r3j/r3j.json` |

## Notation

`sic_order` is the decoding order $o_i$, `n_block` the blocklength $n_k$, `sic_residual` the
residual $\xi$, `deadline_s` $T_{\max}$, `latency_cap_mult` $\kappa$, `mu` the multiplier $\mu$,
and `sic_dec_s` the stage time $t_{\mathrm{dec}}$.
