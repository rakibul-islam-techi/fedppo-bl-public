from __future__ import annotations
import numpy as np
from scipy.special import ndtr
from config import Config, retx_period, harq_budget, fixed_proc_time, airtime_s, pilot_time_s


def aerial_path_loss_db(horiz_dist_m: np.ndarray, cfg: Config) -> np.ndarray:
    h = cfg.abs_height_m
    r = np.maximum(horiz_dist_m, 1.0)
    d3d = np.sqrt(r ** 2 + h ** 2)
    theta_deg = np.degrees(np.arctan2(h, r))
    p_los = 1.0 / (1.0 + cfg.plos_a * np.exp(-cfg.plos_b * (theta_deg - cfg.plos_a)))
    c = 3e8
    fspl = 20 * np.log10(d3d) + 20 * np.log10(cfg.fc_hz) + 20 * np.log10(4 * np.pi / c)
    return p_los * (fspl + cfg.eta_los_db) + (1 - p_los) * (fspl + cfg.eta_nlos_db)


def sample_large_scale(rng, n_dev: int, cfg: Config) -> np.ndarray:
    r = rng.uniform(cfg.horiz_dist_m[0], cfg.horiz_dist_m[1], size=n_dev)
    pl_db = aerial_path_loss_db(r, cfg)
    shadow_db = rng.normal(0.0, cfg.shadow_sigma_db, size=n_dev)
    return 10 ** (-(pl_db + shadow_db) / 10.0)


def sample_large_scale_los(rng, rng_los, n_dev: int, cfg: Config):
    r = rng.uniform(cfg.horiz_dist_m[0], cfg.horiz_dist_m[1], size=n_dev)
    h = cfg.abs_height_m
    rr = np.maximum(r, 1.0)
    d3d = np.sqrt(rr ** 2 + h ** 2)
    theta_deg = np.degrees(np.arctan2(h, rr))
    p_los = 1.0 / (1.0 + cfg.plos_a * np.exp(-cfg.plos_b * (theta_deg - cfg.plos_a)))
    fspl = 20 * np.log10(d3d) + 20 * np.log10(cfg.fc_hz) + 20 * np.log10(4 * np.pi / 3e8)
    shadow_db = rng.normal(0.0, cfg.shadow_sigma_db, size=n_dev)
    los = rng_los.random(n_dev) < p_los
    pl_db = fspl + np.where(los, cfg.eta_los_db, cfg.eta_nlos_db)
    return 10 ** (-(pl_db + shadow_db) / 10.0), los


class RicianGaussMarkov:

    def __init__(self, gm, k_lin: np.ndarray, phase: np.ndarray):
        self.gm, self.k = gm, np.asarray(k_lin, dtype=float)
        self.los = np.sqrt(self.k / (self.k + 1.0)) * np.exp(1j * phase)
        self.h = self.los + np.sqrt(1.0 / (self.k + 1.0)) * self.gm.h

    def step(self, rng) -> np.ndarray:
        self.gm.step(rng)
        self.h = self.los + np.sqrt(1.0 / (self.k + 1.0)) * self.gm.h
        return np.abs(self.h) ** 2


class GaussMarkovFading:
    def __init__(self, rng, n_dev: int, rho: float):
        self.rho = float(rho)
        s = 1.0 / np.sqrt(2.0)
        self.h = rng.normal(0, s, n_dev) + 1j * rng.normal(0, s, n_dev)

    def step(self, rng) -> np.ndarray:
        s = 1.0 / np.sqrt(2.0)
        w = rng.normal(0, s, len(self.h)) + 1j * rng.normal(0, s, len(self.h))
        self.h = self.rho * self.h + np.sqrt(1.0 - self.rho ** 2) * w
        return np.abs(self.h) ** 2


def sic_sinr(gain, P, rho, order, noise):
    rx = gain * P
    later = np.array([rx[order > order[k]].sum() for k in range(len(gain))])
    gamma1 = rho * rx / ((1.0 - rho) * rx + later + noise)
    gamma2 = (1.0 - rho) * rx / (later + noise)
    return gamma1, gamma2


def dispersion(gamma):
    return 1.0 - (1.0 + gamma) ** -2


def block_error(gamma, R, n):
    V = np.maximum(dispersion(gamma), 1e-300)
    return ndtr(-np.sqrt(n / V) * (np.log2(1.0 + gamma) - R) / np.log2(np.e))


def parallel_block_error(gammas, lengths, L):
    g = np.asarray(gammas, dtype=float)
    m = np.asarray(lengths, dtype=float)
    c = float(np.sum(m * np.log2(1.0 + g)))
    v = max(float(np.sum(m * dispersion(g))), 1e-300)
    return float(ndtr(-(c - L) / (np.sqrt(v) * np.log2(np.e))))


def stream_bits(L, rho):
    L1 = np.clip(np.round(rho * L), 1.0, L - 1.0)
    return L1, L - L1


def oma_airtime_uses(n_block, n_dev, cfg):
    return np.maximum(n_block, cfg.oma_min_uses * n_dev)


def harq_attempts_chase(rng, eps_seq):
    n, N = eps_seq.shape
    A = np.full(n, N)
    dropped = np.ones(n, dtype=bool)
    prev = np.ones(n)
    for r in range(N):
        cur = np.minimum(eps_seq[:, r], prev)
        p_fail = cur / np.maximum(prev, 1e-300)
        succ = dropped & (rng.random(n) < 1.0 - p_fail)
        A = np.where(succ, r + 1, A)
        dropped = dropped & ~succ
        prev = cur
    return A, dropped


def harq_attempts(rng, eps, n_harq):
    ok = rng.random(eps.shape + (n_harq,)) < (1.0 - eps)[..., None]
    first = np.where(ok.any(axis=-1), ok.argmax(axis=-1) + 1, n_harq + 1)
    return np.minimum(first, n_harq), first > n_harq


class AerialEdgeEnv:
    STATE_DIM = 9
    DEV_FEAT = 4

    def __init__(self, cfg: Config, abs_id: int, seed: int):
        self.cfg = cfg
        self.abs_id = abs_id
        self.rng = np.random.default_rng(seed)
        self.rng_dec = np.random.default_rng(np.random.SeedSequence([seed, 7]))
        self.noise = 10 ** ((cfg.noise_psd_dbm_hz + 10 * np.log10(cfg.bandwidth_hz)
                             + cfg.noise_figure_db) / 10.0)
        self.pmax = 10 ** (cfg.pmax_dbm / 10.0)
        self.mu = float(cfg.kappa_violation)
        self.rng_csi = np.random.default_rng(np.random.SeedSequence([seed, 11]))
        self.nesting_breaks = 0
        self.rng_los = np.random.default_rng(np.random.SeedSequence([seed, 13]))
        self._gain_est = None
        self._reset_devices()
        self.reset()

    def _reset_devices(self):
        cfg = self.cfg
        lo, hi = cfg.devices_per_abs
        self.n_dev = int(self.rng.integers(lo, hi + 1))
        self.Lk = self.rng.integers(cfg.packet_bits[0], cfg.packet_bits[1] + 1,
                                    size=self.n_dev).astype(float)
        self.ck = self.rng.uniform(*cfg.comp_intensity, size=self.n_dev)
        self.workload = self.Lk * self.ck
        self.Pk = np.full(self.n_dev, self.pmax)
        self.rate_req = self.Lk / cfg.blocklength

    def reset(self):
        if self.cfg.rician_k_db is None:
            self.large_scale = sample_large_scale(self.rng, self.n_dev, self.cfg)
            self.fading = GaussMarkovFading(self.rng, self.n_dev, self.cfg.channel_rho)
        else:
            self.large_scale, self.los = sample_large_scale_los(self.rng, self.rng_los, self.n_dev, self.cfg)
            gm = GaussMarkovFading(self.rng, self.n_dev, self.cfg.channel_rho)
            k_lin = np.where(self.los, 10 ** (self.cfg.rician_k_db / 10.0), 0.0)
            self.fading = RicianGaussMarkov(gm, k_lin, self.rng_los.uniform(0, 2 * np.pi, self.n_dev))
        self.gain = self.large_scale * self.fading.step(self.rng)
        self._estimate_gain()
        self._recent_lat = [self.cfg.deadline_s]
        self._recent_drop = 0.0
        self._last_lat = np.full(self.n_dev, self.cfg.deadline_s)
        return self._state()

    def _estimate_gain(self):
        if self.cfg.csi_pilots > 0:
            snr = self.large_scale * self.Pk / self.noise
            v = 1.0 / (1.0 + self.cfg.csi_pilots * snr)
            s = np.sqrt(v / 2.0)
            h = self.fading.h
            e = self.rng_csi.normal(0, s, len(h)) + 1j * self.rng_csi.normal(0, s, len(h))
            self._csi_v = v
            self._h_obs = h + e
            self._gain_est = self.large_scale * np.abs(self._h_obs / (1.0 + v)) ** 2
            return
        v = float(self.cfg.csi_nmse)
        if v <= 0.0:
            self._gain_est = None
            return
        s = np.sqrt(v / 2.0)
        h = self.fading.h
        e = self.rng_csi.normal(0, s, len(h)) + 1j * self.rng_csi.normal(0, s, len(h))
        self._gain_est = self.large_scale * np.abs(h + e) ** 2
        self._h_obs = h + e
        self._csi_v = np.full(len(h), v)

    @property
    def gain_obs(self):
        return self.gain if self._gain_est is None else self._gain_est

    def device_features(self):
        D = self.cfg.max_devices
        feats = np.zeros((D, self.DEV_FEAT), dtype=np.float32)
        mask = np.zeros(D, dtype=np.float32)
        for k in range(self.n_dev):
            feats[k] = [np.log10(self.gain_obs[k] + 1e-30),
                        np.log10(self.workload[k]),
                        self.Lk[k] / self.cfg.packet_bits[1],
                        self._last_lat[k] / self.cfg.deadline_s]
            mask[k] = 1.0
        return np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0), mask

    def _state(self):
        g = self.gain_obs
        recent = np.array(self._recent_lat[-64:])
        feas = np.mean(np.log2(1 + g * self.Pk / self.noise) >= self.rate_req)
        s = np.array([
            np.log10(np.mean(g) + 1e-30),
            np.log10(np.std(g) + 1e-30),
            np.log10(np.mean(self.workload)),
            np.mean(recent) / self.cfg.deadline_s,
            np.quantile(recent, 0.9) / self.cfg.deadline_s,
            np.mean(recent > self.cfg.deadline_s),
            feas,
            self.n_dev / self.cfg.max_devices,
            self._recent_drop,
        ], dtype=np.float32)
        return np.nan_to_num(s, nan=0.0, posinf=5.0, neginf=-5.0)

    def _decode_action(self, action_vec):
        cfg = self.cfg
        D = cfg.max_devices
        n = self.n_dev
        rho = 1.0 / (1.0 + np.exp(-action_vec[:D][:n]))
        if cfg.freeze_rho > 0.0:
            rho = np.full(n, float(cfg.freeze_rho))
        q_scores = action_vec[D:2 * D][:n]
        f_logits = action_vec[2 * D:3 * D][:n]
        if cfg.fixed_controls:
            lg = np.log10(self.gain_obs[:n] + 1e-30)
            q_scores = -(lg - lg.mean())
            ld = np.log(self.workload[:n])
            f_logits = ld - ld.mean()
            rho = np.full(n, 0.5)
        elif cfg.heuristic_offset:
            lg = np.log10(self.gain_obs[:n] + 1e-30)
            q_scores = q_scores - (lg - lg.mean())
            ld = np.log(self.workload[:n])
            f_logits = f_logits + (ld - ld.mean())
        if not cfg.rate_split:
            rho = np.ones(n)
        sic_order = np.argsort(np.argsort(q_scores))
        e = np.exp(f_logits - np.max(f_logits))
        f_alloc = (cfg.cpu_floor / n + (1.0 - cfg.cpu_floor) * e / np.sum(e)) * cfg.fmax_hz
        if len(action_vec) >= 4 * D:
            a_n = action_vec[3 * D:4 * D][:n]
            if cfg.bl_residual == "deadline":
                a_n = a_n + self.rule_logit()
            elif cfg.init_n > 0.0:
                from rl import bl_residual_logit
                a_n = a_n + bl_residual_logit(cfg, np.full(n, float(cfg.init_n)))
            sig = 1.0 / (1.0 + np.exp(-a_n))
            n_block = cfg.n_min + (cfg.n_max - cfg.n_min) * sig
            if cfg.freeze_blocklength > 0.0:
                n_block = np.full(n, float(cfg.freeze_blocklength))
        else:
            if cfg.freeze_blocklength <= 0.0:
                raise ValueError("drop_blocklength_head=True requires freeze_blocklength > 0")
            n_block = np.full(n, float(cfg.freeze_blocklength))
        n_block = np.clip(np.round(n_block), cfg.n_min, cfg.n_max)
        return rho, q_scores, sic_order, f_alloc, n_block

    def static_controls(self):
        cfg, n = self.cfg, self.n_dev
        lg = np.log10(self.gain_obs[:n] + 1e-30)
        ld = np.log(self.workload[:n])
        f_logits = ld - ld.mean()
        e = np.exp(f_logits - np.max(f_logits))
        f_alloc = (cfg.cpu_floor / n + (1.0 - cfg.cpu_floor) * e / np.sum(e)) * cfg.fmax_hz
        return np.argsort(np.argsort(-(lg - lg.mean()))), f_alloc

    def rule_logit(self):
        from rl import deadline_n_rule, bl_residual_logit
        order, f_alloc = self.static_controls()
        return bl_residual_logit(self.cfg, deadline_n_rule(self, self.cfg, order, f_alloc))

    def physical_layer(self, rho, sic_order, n_block):
        gamma1, gamma2 = sic_sinr(self.gain, self.Pk, rho, sic_order, self.noise)
        L1, L2 = stream_bits(self.Lk, rho)
        R1, R2 = L1 / n_block, L2 / n_block
        eps1, eps2 = block_error(gamma1, R1, n_block), block_error(gamma2, R2, n_block)
        return dict(gamma1=gamma1, gamma2=gamma2, L1=L1, L2=L2, R1=R1, R2=R2,
                    eps1=eps1, eps2=eps2)

    def transmit_single(self, sic_order, n_block):
        cfg = self.cfg
        W, N, n = cfg.bandwidth_hz, harq_budget(cfg), self.n_dev
        rx = self.gain * self.Pk
        L = self.Lk
        zeros = np.zeros(n)
        csi_rx = bool(cfg.csi_rx) and (cfg.csi_nmse > 0.0 or cfg.csi_pilots > 0)
        if csi_rx:
            v = self._csi_v
            rx_sig = self.large_scale * np.abs(self._h_obs / (1.0 + v)) ** 2 * self.Pk
            err = self.large_scale * (v / (1.0 + v)) * self.Pk
        else:
            rx_sig, err = rx, zeros
        if cfg.access == "oma":
            n_air = oma_airtime_uses(n_block, n, cfg)
            nu = np.round(n_air / n)
            gamma = rx_sig / (err + self.noise / n) if csi_rx else rx / (self.noise / n)
            R = (L - 0.5 * np.log2(nu)) / nu if cfg.fbl_logn else L / nu
            eps = block_error(gamma, R, nu)
            if cfg.harq_combining == "chase":
                r_idx = np.arange(1, N + 1)
                g_seq = (rx_sig[:, None] / (err[:, None] + (self.noise / n) / r_idx[None, :]) if csi_rx
                         else gamma[:, None] * r_idx[None, :])
                eps_seq = block_error(g_seq, R[:, None], nu[:, None])
                A, dropped = harq_attempts_chase(self.rng_dec, eps_seq)
            else:
                A, dropped = harq_attempts(self.rng_dec, eps, N)
            t_tx = airtime_s(cfg, n_air) + (A - 1) * retx_period(cfg, n_air)
        elif cfg.sic_model == "ideal":
            gamma, _ = sic_sinr(self.gain, self.Pk, np.ones(n), sic_order, self.noise)
            R = L / n_block
            eps = block_error(gamma, R, n_block)
            if cfg.harq_combining == "chase":
                later = np.array([rx[sic_order > sic_order[k]].sum() for k in range(n)])
                r_idx = np.arange(1, N + 1)
                g_c = rx[:, None] / (later[:, None] + self.noise / r_idx[None, :])
                eps_seq = block_error(g_c, R[:, None], n_block[:, None])
                A, dropped = harq_attempts_chase(self.rng_dec, eps_seq)
            else:
                A, dropped = harq_attempts(self.rng_dec, eps, N)
            t_tx = airtime_s(cfg, n_block) + (A - 1) * retx_period(cfg, n_block)
        else:
            R = L / n_block
            seq = np.argsort(sic_order)
            active = np.ones(n, dtype=bool)
            A = np.zeros(n, dtype=int)
            dropped = np.zeros(n, dtype=bool)
            t_tx = np.zeros(n)
            gamma = np.zeros(n)
            eps = np.zeros(n)
            start = 0.0
            xi = cfg.sic_residual
            chase = cfg.harq_combining == "chase"
            eps_prev = np.ones(n)
            done_before = np.zeros(n, dtype=bool)
            for r in range(N):
                idx = [k for k in seq if active[k]]
                if not idx:
                    break
                ok_now = np.zeros(n, dtype=bool)
                recv = 0.0
                dec_t = start
                for k in idx:
                    noise_eff = self.noise / (r + 1) if chase else self.noise
                    others = [u for u in idx if u != k]
                    if cfg.overlap_interference:
                        past = [u for u in range(n) if done_before[u]] if chase else []
                        cuts = sorted({min(n_block[u], n_block[k]) for u in others + past}
                                      | {n_block[k]})
                        segs, lens, lo = [], [], 0.0
                        for hi in cuts:
                            if hi <= lo:
                                continue
                            on = [u for u in others if n_block[u] >= hi]
                            I = sum(rx[u] for u in on if not ok_now[u])
                            I += xi * sum(rx[u] for u in on if ok_now[u])
                            I += xi * sum(rx[u] for u in past if n_block[u] >= hi)
                            if csi_rx:
                                I += sum(err[u] for u in on if ok_now[u])
                                I += sum(err[u] for u in past if n_block[u] >= hi)
                                segs.append(rx_sig[k] / (I + err[k] + noise_eff))
                            else:
                                segs.append(rx[k] / (I + noise_eff))
                            lens.append(hi - lo); lo = hi
                        g = segs[0]
                        e = parallel_block_error(segs, lens, L[k] - (0.5 * np.log2(n_block[k]) if cfg.fbl_logn else 0.0))
                    else:
                        interf = sum(rx[u] for u in idx if u != k and not ok_now[u])
                        resid = xi * sum(rx[u] for u in idx if u != k and ok_now[u])
                        if chase:
                            resid += xi * float(rx[done_before].sum())
                        g = rx[k] / (interf + resid + noise_eff)
                        Rk = R[k] - (0.5 * np.log2(n_block[k]) / n_block[k] if cfg.fbl_logn else 0.0)
                        e = float(block_error(g, Rk, n_block[k]))
                    if chase and e > eps_prev[k] * (1.0 + 1e-9):
                        self.nesting_breaks += 1
                        e = eps_prev[k]
                    p_fail = min(1.0, e / max(eps_prev[k], 1e-300)) if chase else e
                    eps_prev[k] = e
                    recv = max(recv, airtime_s(cfg, n_block[k]))
                    if cfg.sic_dec_s > 0.0:
                        dec_t = max(dec_t, start + recv) + cfg.sic_dec_s
                        t_dec_k = dec_t
                    else:
                        t_dec_k = start + recv
                    A[k] += 1
                    if r == 0:
                        gamma[k], eps[k] = g, e
                    if self.rng_dec.random() < 1.0 - p_fail:
                        ok_now[k] = True
                        active[k] = False
                        t_tx[k] = t_dec_k
                    elif r == N - 1:
                        dropped[k] = True
                        active[k] = False
                        t_tx[k] = t_dec_k
                done_before |= ok_now
                n_max_r = max(n_block[k] for k in idx)
                extra = max(0.0, dec_t - (start + airtime_s(cfg, n_max_r))) if cfg.sic_dec_s > 0.0 else 0.0
                start += retx_period(cfg, n_max_r) + extra
        phy = dict(gamma1=gamma, gamma2=zeros, L1=L.copy(), L2=zeros, R1=R, R2=zeros,
                   eps1=eps, eps2=zeros)
        t_tx = t_tx + fixed_proc_time(cfg) + pilot_time_s(cfg, n)
        return phy, A.reshape(-1, 1), dropped, t_tx

    def step(self, action_vec):
        cfg = self.cfg
        rho, q_scores, sic_order, f_alloc, n_block = self._decode_action(action_vec)
        W = cfg.bandwidth_hz
        if cfg.rate_split:
            phy = self.physical_layer(rho, sic_order, n_block)
            eps = np.stack([phy["eps1"], phy["eps2"]], axis=1)
            A, stream_dropped = harq_attempts(self.rng_dec, eps, cfg.n_harq)
            t_rtx = retx_period(cfg, n_block)
            t_tx = np.maximum(phy["L1"] / (W * phy["R1"]) + (A[:, 0] - 1) * t_rtx,
                              phy["L2"] / (W * phy["R2"]) + (A[:, 1] - 1) * t_rtx)
            dropped = stream_dropped.any(axis=1)
        else:
            phy, A, dropped, t_tx = self.transmit_single(sic_order, n_block)
        t_comp = self.Lk * self.ck / f_alloc
        T = np.where(dropped, np.inf if cfg.drop_latency == "inf" else t_tx, t_tx + t_comp)
        dl = cfg.deadline_s
        latencies = np.minimum(T, cfg.latency_cap_mult * dl)
        violated = dropped | (T > dl)
        viol_rate = float(violated.mean())
        if cfg.reward_norm == "task":
            m_bar = 0.5 * (cfg.devices_per_abs[0] + cfg.devices_per_abs[1])
            reward = -float((cfg.latency_weight * latencies.sum() / dl + self.mu * violated.sum()) / m_bar)
        elif cfg.reward_norm == "abs":
            reward = -float(cfg.latency_weight * latencies.mean() / dl + self.mu * viol_rate)
        else:
            raise ValueError(f"reward_norm must be 'abs' or 'task', got {cfg.reward_norm!r}")

        self._recent_lat.extend(latencies.tolist())
        self._recent_lat = self._recent_lat[-256:]
        self._recent_drop = float(dropped.mean())
        self._last_lat = latencies.copy()
        self.gain = self.large_scale * self.fading.step(self.rng)
        self._estimate_gain()

        eps_msg = 1.0 - (1.0 - phy["eps1"]) * (1.0 - phy["eps2"])
        info = {
            "latencies": latencies,
            "dropped": dropped,
            "violated": violated,
            "violation_rate": viol_rate,
            "drop_rate": float(dropped.mean()),
            "viol_delivered": float(np.mean(T[~dropped] > dl)) if (~dropped).any() else 0.0,
            "mean_eps": float(np.mean(eps_msg)),
            "n_block": n_block,
            "attempts": A,
            "t_tx": t_tx,
            "t_comp": t_comp,
            "f_alloc": f_alloc,
            "rho": rho,
            "sic_order": sic_order,
            **phy,
        }
        return self._state(), reward, False, info


if __name__ == "__main__":
    from config import full_config, describe
    from rl import heuristic_action
    cfg = full_config()
    env = AerialEdgeEnv(cfg, abs_id=0, seed=0)
    env.reset()
    print(describe(cfg))
    print("devices:", env.n_dev, " packet bits:", env.Lk.astype(int).tolist())
    for _ in range(5):
        s2, r, d, info = env.step(heuristic_action(env, cfg))
        print(f"reward {r:+.3f}  latency ms {np.round(info['latencies'] * 1e3, 3).tolist()}  "
              f"dropped {int(info['dropped'].sum())}  mean eps {info['mean_eps']:.2e}")
