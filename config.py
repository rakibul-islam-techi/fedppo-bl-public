from dataclasses import dataclass, asdict, replace
from typing import Optional, Tuple
import os
import numpy as np


@dataclass
class Config:
    name: str = "full"

    n_abs: int = 5
    devices_per_abs: Tuple[int, int] = (4, 8)
    max_devices: int = 8

    fc_hz: float = 2e9
    bandwidth_hz: float = 10e6
    abs_height_m: float = 100.0
    horiz_dist_m: Tuple[float, float] = (50.0, 200.0)
    plos_a: float = 9.61
    plos_b: float = 0.16
    eta_los_db: float = 1.0
    eta_nlos_db: float = 20.0
    shadow_sigma_db: float = 4.0
    channel_rho: float = 0.9
    noise_psd_dbm_hz: float = -174.0
    pmax_dbm: float = 23.0

    n_min: int = 150
    n_max: int = 900
    blocklength: int = 300
    packet_bits: Tuple[int, int] = (200, 400)
    n_harq: int = 4
    t_harq_s: float = 0.125e-3
    harq_timing: str = "fixed"
    t_fb_s: float = 0.035e-3
    t_proc1_s: float = 0.0
    t_proc2_s: float = 0.0
    t_pdcch_s: float = 0.0
    nr_airtime: bool = False
    nr_symbol_s: float = 0.0
    nr_re_per_symbol: int = 288
    harq_cap_deadline: bool = False
    sic_model: str = "ideal"
    access: str = "noma"
    oma_min_uses: int = 100
    rate_split: bool = True

    fmax_hz: float = 8e9
    cpu_floor: float = 0.20
    comp_intensity: Tuple[float, float] = (500.0, 1500.0)
    ctrl_interval_s: float = 5e-3
    deadline_s: float = 1e-3
    latency_cap_mult: float = 3.0
    drop_latency: str = "tx"

    freeze_blocklength: float = 0.0
    freeze_rho: float = 0.0
    drop_blocklength_head: bool = False
    adaptive_alpha: bool = False
    alpha_min: float = 0.50
    alpha_max: float = 0.995
    alpha_source: str = "rollout"
    client_val_episodes: int = 6
    bootstrap_timelimit: bool = False
    tail_source: str = "return"
    fixed_eta: bool = False
    clients_per_round: int = 0

    kappa_violation: float = 0.0
    latency_weight: float = 1.0
    dual_lr: float = 0.0
    dual_rule: str = "absolute"
    dual_ema: float = 0.0
    mu_max: float = 0.0
    noise_figure_db: float = 0.0
    sic_residual: float = 0.0
    harq_combining: str = "none"
    heuristic_offset: bool = False
    overlap_interference: bool = False
    fbl_logn: bool = False
    dual_source: str = "rollout"
    viol_target: float = 0.0
    fixed_controls: bool = False
    pooled_step_match: bool = False
    mean_bound: float = 0.0
    ddqn_n_levels: tuple = ()
    bl_residual: str = "none"
    init_log_std_ctrl: float = -1.2
    init_log_std_n: float = -0.8
    variant: str = ""
    agg_rule: str = "fedavg"

    cvar_alpha: float = 0.95
    lambda_cvar: float = 1.0
    cvar_boost: float = 4.0
    weight_scalar_critic: bool = False

    n_quantiles: int = 200
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    csi_nmse: float = 0.0
    kl_target: float = 0.0
    kl_max_rejects: int = 20
    lr_actor_max: float = 3e-4
    reward_norm: str = "abs"
    init_n: float = 0.0
    sic_dec_s: float = 0.0
    rician_k_db: Optional[float] = None
    csi_rx: bool = False
    csi_pilots: int = 0
    rule_aware: bool = False
    rule_timing: str = "own"
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    hidden: int = 256
    local_epochs: int = 4
    minibatch: int = 256
    episodes_per_round: int = 24
    steps_per_episode: int = 24
    fed_rounds: int = 150
    weight_clip: float = 3.0

    warm_start_epochs: int = 0

    seeds: int = 10
    eval_episodes: int = 150
    device: str = "cpu"

    def as_dict(self):
        return asdict(self)


def smoke_config() -> Config:
    return apply_env(Config(
        name="smoke",
        n_abs=3,
        devices_per_abs=(4, 4),
        max_devices=4,
        n_quantiles=50,
        hidden=64,
        local_epochs=3,
        episodes_per_round=6,
        fed_rounds=40,
        seeds=2,
        eval_episodes=60,
    ))


def r3_overrides() -> dict:
    return dict(name="r3", rule_timing="sync", sic_model="consistent", access="noma", rate_split=False,
                harq_timing="scaled", t_fb_s=0.035e-3, n_max=3000, deadline_s=0.5e-3, pmax_dbm=23.0,
                noise_figure_db=5.0, sic_residual=0.0, harq_combining="chase", gamma=0.0,
                kappa_violation=1.0, dual_lr=0.1, dual_rule="relative", dual_ema=0.5, mu_max=50.0,
                viol_target=1e-3, mean_bound=8.0, ddqn_n_levels=(600, 900, 1200, 1500, 2000),
                heuristic_offset=True, overlap_interference=True, harq_cap_deadline=True,
                drop_latency="inf")


def nr_symbol_s(mu: int = 1) -> float:
    t_c = 1.0 / (480e3 * 4096)
    return (2048 + 144) * 64 * 2.0 ** -mu * t_c


NR_CAP2 = {0: (3.0, 5.0), 1: (4.5, 5.5), 2: (9.0, 11.0)}


def nr_point_overrides(deadline_s: float = 0.7e-3, mu: int = 1) -> dict:
    ts = nr_symbol_s(mu)
    n1, n2 = NR_CAP2[mu]
    return dict(r3_overrides(), name="r3_nr", harq_timing="nr", t_proc1_s=n1 * ts,
                t_proc2_s=n2 * ts, t_pdcch_s=ts, deadline_s=deadline_s, nr_airtime=True,
                nr_symbol_s=ts, nr_re_per_symbol=288)


VARIANT_KEYS = ("bl_residual", "fixed_controls", "init_log_std_ctrl", "init_log_std_n", "variant")


def variant_overrides(spec: str) -> dict:
    name, _, val = spec.partition(":")
    if name == "V1" and not val:
        return dict(bl_residual="deadline", variant=spec)
    if name in ("V2", "V3") and val:
        ls = float(val)
        if name == "V2":
            return dict(bl_residual="deadline", init_log_std_ctrl=ls, init_log_std_n=ls, variant=spec)
        return dict(bl_residual="deadline", fixed_controls=True, init_log_std_n=ls, variant=spec)
    raise ValueError(f"variant must be V1, V2:<log std> or V3:<log std>, got {spec!r}")


def strip_variant(cfg: Config) -> Config:
    d = Config()
    return replace(cfg, **{k: getattr(d, k) for k in VARIANT_KEYS})


def r3h_pipeline() -> dict:
    return dict(kl_target=0.02, kl_max_rejects=20, lr_actor_max=3e-4, reward_norm="task")


def full_config() -> Config:
    cfg = Config(name="full")
    model = os.environ.get("FEDPPO_MODEL", "r2")
    if model == "r3":
        cfg = replace(cfg, **r3_overrides())
    elif model == "r3_nr":
        cfg = replace(cfg, **nr_point_overrides())
    if os.environ.get("FEDPPO_VARIANT"):
        cfg = replace(cfg, **variant_overrides(os.environ["FEDPPO_VARIANT"]))
    if os.environ.get("FEDPPO_SIC_DEC_US"):
        cfg = replace(cfg, sic_dec_s=float(os.environ["FEDPPO_SIC_DEC_US"]) * 1e-6)
    if os.environ.get("FEDPPO_RICIAN_K_DB"):
        cfg = replace(cfg, rician_k_db=float(os.environ["FEDPPO_RICIAN_K_DB"]))
    if os.environ.get("FEDPPO_RHO"):
        cfg = replace(cfg, channel_rho=float(os.environ["FEDPPO_RHO"]))
    if os.environ.get("FEDPPO_FMAX_GHZ"):
        cfg = replace(cfg, fmax_hz=float(os.environ["FEDPPO_FMAX_GHZ"]) * 1e9)
    if os.environ.get("FEDPPO_CSI_RX", "") == "1":
        cfg = replace(cfg, csi_rx=True)
    if os.environ.get("FEDPPO_CSI_PILOTS"):
        cfg = replace(cfg, csi_pilots=int(os.environ["FEDPPO_CSI_PILOTS"]), csi_rx=True)
    if os.environ.get("FEDPPO_RULE_AWARE") == "1":
        cfg = replace(cfg, rule_aware=True)
    if os.environ.get("FEDPPO_OVERLAP", "") == "0":
        cfg = replace(cfg, overlap_interference=False)
    if os.environ.get("FEDPPO_FBL_LOGN", "") == "1":
        cfg = replace(cfg, fbl_logn=True)
    pipe = os.environ.get("FEDPPO_PIPELINE", "")
    if pipe == "r3h":
        cfg = replace(cfg, **r3h_pipeline())
    elif pipe:
        raise ValueError(f"FEDPPO_PIPELINE must be unset or 'r3h', got {pipe!r}")
    if os.environ.get("FEDPPO_POOLED_STEPS", "") == "match":
        cfg = replace(cfg, pooled_step_match=True)
    if os.environ.get("FEDPPO_QUICK", "0") == "1":
        cfg = replace(cfg, name="quick", fed_rounds=2, episodes_per_round=2,
                      seeds=3, eval_episodes=2)
    return apply_env(cfg)


def apply_env(cfg: Config) -> Config:
    if os.environ.get("FEDPPO_T_HARQ_MS") and cfg.harq_timing == "fixed":
        cfg = replace(cfg, t_harq_s=float(os.environ["FEDPPO_T_HARQ_MS"]) * 1e-3)
    if os.environ.get("FEDPPO_CSI_NMSE_DB"):
        cfg = replace(cfg, csi_nmse=10 ** (float(os.environ["FEDPPO_CSI_NMSE_DB"]) / 10.0))
    check(cfg)
    return cfg


def feedback_time(cfg: Config) -> float:
    if cfg.harq_timing == "nr":
        return cfg.t_proc1_s + cfg.t_proc2_s + cfg.t_pdcch_s
    return cfg.t_fb_s


def fixed_proc_time(cfg: Config) -> float:
    if cfg.harq_timing == "nr":
        return 0.5 * cfg.t_proc1_s + 0.5 * cfg.t_proc2_s
    return 0.0


NR_DURATIONS = (2, 4, 7, 14)


def airtime_s(cfg: Config, n_block):
    if not cfg.nr_airtime:
        return n_block / cfg.bandwidth_hz
    n = np.asarray(n_block, dtype=float)
    re = cfg.nr_re_per_symbol
    d = np.full(n.shape, float(NR_DURATIONS[-1]))
    for dur in reversed(NR_DURATIONS[:-1]):
        d = np.where(n <= (dur - 1) * re, float(dur), d)
    t = d * cfg.nr_symbol_s
    return float(t) if np.ndim(n_block) == 0 else t


def retx_period(cfg: Config, n_block):
    if cfg.harq_timing in ("scaled", "nr"):
        return airtime_s(cfg, n_block) + feedback_time(cfg)
    return cfg.t_harq_s


def deadline_harq_limit(cfg: Config) -> int:
    a = airtime_s(cfg, cfg.n_min)
    if cfg.harq_timing == "fixed":
        per = cfg.t_harq_s
    else:
        per = a + feedback_time(cfg)
    return max(1, 1 + int((cfg.deadline_s - fixed_proc_time(cfg) - a) // per))


def pilot_time_s(cfg: Config, n_dev) -> float:
    if cfg.nr_airtime:
        return 0.0
    return cfg.csi_pilots * n_dev / cfg.bandwidth_hz


def harq_budget(cfg: Config) -> int:
    if cfg.harq_cap_deadline:
        return min(cfg.n_harq, deadline_harq_limit(cfg))
    return cfg.n_harq


def worst_case_latency(cfg: Config) -> float:
    t_tx = (fixed_proc_time(cfg) + airtime_s(cfg, cfg.n_max)
            + (harq_budget(cfg) - 1) * retx_period(cfg, cfg.n_max)
            + harq_budget(cfg) * cfg.devices_per_abs[1] * cfg.sic_dec_s
            + pilot_time_s(cfg, cfg.devices_per_abs[1]))
    f_min = cfg.cpu_floor * cfg.fmax_hz / cfg.devices_per_abs[1]
    t_comp = cfg.packet_bits[1] * cfg.comp_intensity[1] / f_min
    return t_tx + t_comp


def check(cfg: Config) -> None:
    if cfg.bl_residual not in ("none", "deadline"):
        raise ValueError(f"bl_residual must be 'none' or 'deadline', got {cfg.bl_residual!r}")
    if cfg.bl_residual == "deadline" and (cfg.rate_split or cfg.drop_blocklength_head):
        raise ValueError("bl_residual='deadline' needs rate_split=False and the blocklength head")
    if cfg.dual_rule not in ("absolute", "relative"):
        raise ValueError(f"dual_rule must be 'absolute' or 'relative', got {cfg.dual_rule!r}")
    if cfg.dual_source not in ("rollout", "greedy"):
        raise ValueError(f"dual_source must be 'rollout' or 'greedy', got {cfg.dual_source!r}")
    if cfg.harq_combining not in ("none", "chase"):
        raise ValueError(f"harq_combining must be 'none' or 'chase', got {cfg.harq_combining!r}")
    if cfg.harq_combining == "chase" and cfg.rate_split:
        raise ValueError("harq_combining='chase' is defined for rate_split=False")
    if cfg.alpha_source not in ("rollout", "greedy", "client"):
        raise ValueError(f"alpha_source must be 'rollout', 'greedy' or 'client', got {cfg.alpha_source!r}")
    if cfg.tail_source not in ("return", "violation"):
        raise ValueError(f"tail_source must be 'return' or 'violation', got {cfg.tail_source!r}")
    if cfg.csi_rx and not ((cfg.csi_nmse > 0.0 or cfg.csi_pilots > 0) and cfg.sic_model == "consistent"
                           and cfg.overlap_interference and cfg.rician_k_db is None):
        raise ValueError("csi_rx needs csi_nmse > 0 or csi_pilots > 0, consistent SIC with overlap, "
                         "and Rayleigh fading")
    if cfg.nr_airtime and cfg.csi_pilots * cfg.devices_per_abs[1] > cfg.nr_re_per_symbol:
        raise ValueError("under nr_airtime the pilots of all devices must fit in one DM-RS symbol")
    if cfg.csi_pilots > 0 and cfg.csi_nmse > 0.0:
        raise ValueError("set either csi_nmse or csi_pilots")
    if cfg.sic_dec_s < 0.0:
        raise ValueError("sic_dec_s must be >= 0")
    if (cfg.sic_dec_s > 0.0 or cfg.rician_k_db is not None) and cfg.sic_model != "consistent":
        raise ValueError("sic_dec_s and rician_k_db are defined for the consistent SIC model")
    if not 0 <= cfg.clients_per_round <= cfg.n_abs:
        raise ValueError("clients_per_round must lie in [0, n_abs]")
    if cfg.harq_timing not in ("fixed", "scaled", "nr"):
        raise ValueError(f"harq_timing must be 'fixed', 'scaled' or 'nr', got {cfg.harq_timing!r}")
    if cfg.drop_latency not in ("tx", "inf"):
        raise ValueError(f"drop_latency must be 'tx' or 'inf', got {cfg.drop_latency!r}")
    if cfg.harq_timing == "nr" and min(cfg.t_proc1_s, cfg.t_proc2_s, cfg.t_pdcch_s) <= 0:
        raise ValueError("harq_timing='nr' needs positive t_proc1_s, t_proc2_s and t_pdcch_s")
    if cfg.sic_model not in ("ideal", "consistent"):
        raise ValueError(f"sic_model must be 'ideal' or 'consistent', got {cfg.sic_model!r}")
    if cfg.access not in ("noma", "oma"):
        raise ValueError(f"access must be 'noma' or 'oma', got {cfg.access!r}")
    if (cfg.sic_model == "consistent" or cfg.access == "oma") and cfg.rate_split:
        raise ValueError("the consistent SIC model and OMA are defined for rate_split=False")
    if cfg.nr_airtime and not (cfg.nr_symbol_s > 0.0 and cfg.n_max <= (NR_DURATIONS[-1] - 1) * cfg.nr_re_per_symbol):
        raise ValueError("nr_airtime needs nr_symbol_s > 0 and n_max within one slot of data symbols")
    if cfg.harq_timing == "fixed" and cfg.t_harq_s < cfg.n_max / cfg.bandwidth_hz:
        raise ValueError(
            f"t_HARQ = {cfg.t_harq_s * 1e3:.4f} ms is shorter than the longest "
            f"codeword n_max / W = {cfg.n_max / cfg.bandwidth_hz * 1e3:.4f} ms")
    if worst_case_latency(cfg) >= cfg.ctrl_interval_s:
        raise ValueError(
            f"a task can last {worst_case_latency(cfg) * 1e3:.3f} ms, longer than the "
            f"control interval T_c = {cfg.ctrl_interval_s * 1e3:.1f} ms")


def describe(cfg: Config) -> str:
    if cfg.sic_model == "consistent" or cfg.access == "oma" or cfg.harq_timing != "fixed":
        harq = (f"t_HARQ={cfg.t_harq_s * 1e3:g} ms" if cfg.harq_timing == "fixed"
                else f"retransmission round n/W + {feedback_time(cfg) * 1e3:.4g} ms, "
                     f"t_0={fixed_proc_time(cfg) * 1e3:.4g} ms")
        dual = (f"mu0={cfg.kappa_violation:g} dual_lr={cfg.dual_lr:g} ({cfg.dual_rule}) "
                f"ema={cfg.dual_ema:g} mu_max={cfg.mu_max:g} delta={cfg.viol_target:g}"
                if cfg.dual_lr > 0 else f"kappa={cfg.kappa_violation:g}")
        return (f"R3 model  access={cfg.access}  SIC={cfg.sic_model}  split={cfg.rate_split}  "
                f"{harq}  N_HARQ={harq_budget(cfg)}  n_k in [{cfg.n_min}, {cfg.n_max}]  "
                f"T_max={cfg.deadline_s * 1e3:g} ms  gamma={cfg.gamma:g}  {dual}"
                + ("  pooled minibatch x n_abs" if cfg.pooled_step_match else "")
                + (f"  r3h: KL guard D*={cfg.kl_target:g} per entry, reward / m_bar"
                   if cfg.kl_target > 0 else ""))
    return (f"Section III model  t_HARQ={cfg.t_harq_s * 1e3:g} ms  N_HARQ={cfg.n_harq}  "
            f"P_k={cfg.pmax_dbm:g} dBm  T_max={cfg.deadline_s * 1e3:g} ms  "
            f"T_c={cfg.ctrl_interval_s * 1e3:g} ms  kappa={cfg.kappa_violation:g}")


if __name__ == "__main__":
    import json
    c = full_config()
    print(describe(c))
    print(f"longest possible task latency {worst_case_latency(c) * 1e3:.3f} ms")
    print(json.dumps(c.as_dict(), indent=2, default=str))
