
## Post-hoc attribution and model checks (r3k)

<!-- r3k:start -->
Why. An audit of the r3h manuscript (11 Dec 2026) left three questions that text cannot settle.
(1) FedPPO-QR and FedPPO-Mean differ in two components at once, the critic (quantile or scalar) and
the reward-tail weight (zeta = 4 or none), so H2 cannot say which component produces the difference.
(2) Every SIC stage decodes instantly, and r3i evaluated a stage time only with the r3h weights; the
policies were never trained with one. (3) The overlap model treats the segments of a codeword as
parallel Gaussian channels, and the normal approximation omits the log2(n)/2 term. r3k addresses
the three questions without changing any r3h or r3i result. All r3k results are post hoc and
descriptive; H1a, H1b, H2 and H3 of r3h are unchanged and remain the only confirmatory tests.

Factorial (trained). Two new arms complete a 2 x 2 design of critic x weight, with the r3h pipeline
and variant V3:-2: FedPPO-QR-noweight (quantile critic, M = 200, lambda_cvar = 0) and
FedPPO-Mean-weight (scalar critic, M = 1, reward-tail weight with zeta = 4, alpha = 0.95, through
weight_scalar_critic = True). FedPPO-QR and FedPPO-Mean of r3h are the other two cells. Both arms
are trained under short processing (point B) and NR processing (point A), seeds 0-9, and evaluated
on the common cells 10100-10109 with 30 episodes; under short processing also on the 100 further
cells 10200-10299 with 30 episodes. Contrasts: QR - QR-noweight and Mean-weight - Mean (effect of
the weight with each critic), QR - Mean-weight and QR-noweight - Mean (effect of the critic with and
without the weight), and QR - Mean (H2, for reference).

Stage time (trained). FedPPO-QR retrained under short processing with a serial SIC stage time of
2 us and of 5 us (FEDPPO_SIC_DEC_US), with the aware rule of r3i (FEDPPO_RULE_AWARE=1) as the base
of the residual, seeds 0-9, evaluated on the common cells with 30 episodes under the same stage time,
together with the r3h FedPPO-QR weights, the aware deadline rule and the OMA deadline rule.

Model checks (evaluation of the r3h checkpoints and the rules, no retraining), under both
timelines: (a) full overlap (FEDPPO_OVERLAP=0): every undecoded interferer of a round covers the
whole codeword, the single-segment model with the largest interference, which bounds the overlap
model from the pessimistic side; (b) the normal approximation with the third-order term log2(n)/2
added to the bit budget in the simulator (FEDPPO_FBL_LOGN=1), the optimistic side; the rules keep
their predictions without the term. Arms: FedPPO-QR, FedPPO-Mean, the deadline rule and the OMA
deadline rule; common cells, 30 episodes.

Reporting. r3k_report.py: pooled violation rate with the two-way bootstrap interval, seeds meeting
delta under the three criteria, mean and p99 delivered latency, and the paired differences above
with exact two-sided sign-flip p, unadjusted. Every setting, arm and seed is reported whatever its
value; nothing is added or dropped after the run. check_r3k.py confirms, before any run, that the new
switches are off by default and that the deadline rule reproduces the registered r3h counts.
<!-- r3k:end -->
