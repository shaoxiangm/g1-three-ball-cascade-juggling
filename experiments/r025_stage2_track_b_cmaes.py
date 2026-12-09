"""R025 Stage 2 Track B: Pure-NumPy 8-core CMA-ES optimizing event-level residuals + compliant impedance + RLS."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.r025_stage1_parallel import BASE_DWELL24, FULL_DEV_SEEDS, LEVELS, run_batch
from src.envs.juggling_env import EPISODE_STEPS, JugglingEnv


CENTER_CFG = {
    **BASE_DWELL24,
    "refresh_feeder_arrival": True,
    "recover_blend_s": 0.095,
    "catch_orientation_relaxation": 0.80,
    "wrist_filter_wn": 42.0,
    "wrist_filter_zeta": 1.0,
    "wrist_acc_limit": 60.0,
    "wrist_filter_catch_only": True,
    "ref_filter_wn": 42.0,
    "ref_filter_zeta": 1.0,
    "ref_acc_limit": 24.0,
    "ref_xy_only": True,
    "ref_recover_only": True,
    "adapt_rls": True,
    "adapt_lr_xy": 0.45,
    "adapt_lr_z": 0.25,
    "adapt_lr_dt": 0.15,
    "adapt_gamma": 0.75,
    "adapt_reg": 0.55,
    "adapt_shrink": 0.06,
    "adapt_rls_deadzone_m": 0.016,
    "adapt_t_low": 0.04,
    "adapt_t_high": 0.14,
    "adapt_load_refresh": True,
}

# (name, center, low, high, sigma)
PARAM_SPECS = [
    ("recover_blend_s", 0.095, 0.045, 0.120, 0.015),
    ("wrist_filter_wn", 42.0, 30.0, 58.0, 5.0),
    ("ref_filter_wn", 42.0, 30.0, 58.0, 5.0),
    ("catch_orientation_relaxation", 0.80, 0.50, 0.95, 0.10),
    ("vm_gain_z", 0.0, 0.0, 0.24, 0.07),
    ("compliant_rot_kv_scale", 1.0, 0.85, 1.35, 0.12),
    ("adapt_lr_xy", 0.45, 0.20, 0.95, 0.15),
    ("adapt_lr_z", 0.25, 0.02, 0.55, 0.10),
    ("adapt_lr_dt", 0.15, 0.0, 0.18, 0.04),
    ("adapt_rls_deadzone_m", 0.016, 0.010, 0.026, 0.004),
    ("adapt_shrink", 0.06, 0.01, 0.12, 0.025),
    # Symmetric event-level residual weights W[row, col] (scale: [0.08, 0.08, 0.08, 0.020])
    ("ew_0_3_palmx_dvx", 0.0, -1.0, 1.0, 0.25),
    ("ew_1_4_palmy_dvy", 0.0, -1.0, 1.0, 0.25),
    ("ew_1_6_feeder_dvy", 0.0, -1.0, 1.0, 0.25),
    ("ew_2_5_dwell_dvz", 0.0, -1.0, 1.0, 0.25),
    ("ew_1_5_dwell_dvy", 0.0, -1.0, 1.0, 0.25),
    ("ew_3_2_et_dtr", 0.0, -1.0, 1.0, 0.25),
    ("ew_1_1_erry_dvy", 0.0, -1.0, 1.0, 0.25),
    ("ew_0_0_errx_dvx", 0.0, -1.0, 1.0, 0.25),
]


def theta_to_config(theta_norm: np.ndarray) -> dict:
    cfg = dict(CENTER_CFG)
    ew = np.zeros((4, 8), dtype=float)
    ew_map = {
        "ew_0_3_palmx_dvx": (0, 3),
        "ew_1_4_palmy_dvy": (1, 4),
        "ew_1_6_feeder_dvy": (1, 6),
        "ew_2_5_dwell_dvz": (2, 5),
        "ew_1_5_dwell_dvy": (1, 5),
        "ew_3_2_et_dtr": (3, 2),
        "ew_1_1_erry_dvy": (1, 1),
        "ew_0_0_errx_dvx": (0, 0),
    }
    for i, (name, center, lo, hi, sig) in enumerate(PARAM_SPECS):
        val = float(np.clip(center + sig * theta_norm[i], lo, hi))
        if name in ew_map:
            r, c = ew_map[name]
            ew[r, c] = val
        else:
            cfg[name] = val
    if cfg["vm_gain_z"] > 0.02:
        cfg["vm_window"] = 0.045
        cfg["vm_max_vz"] = 0.72
        cfg["vm_sink_extra"] = 0.0
    else:
        cfg["vm_window"] = 0.0
        cfg["vm_gain_z"] = 0.0
    cfg["event_weights"] = ew.tolist()
    return cfg


def eval_candidate_score(args: tuple[int, np.ndarray, list[int]]) -> tuple[int, float, dict]:
    idx, theta_norm, seeds = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cfg = theta_to_config(theta_norm)

    # 1. Strict 10-seed L1 safety guard (20..29) so CMA-ES never leaves L1=100% manifold
    zero = np.zeros(6, dtype=np.float32)
    with closing(JugglingEnv(phase=3, realism_level="l1_showcase", controller_mode="hardened", recovery_config=cfg)) as env:
        l1_steps_sum = 0.0
        for s in range(20, 30):
            env.reset(seed=s)
            min_margin = np.inf
            while True:
                _, _, done, truncated, info = env.step(zero)
                for palm in env.kin.palms:
                    q = env.data.qpos[palm.qpos]
                    min_margin = min(min_margin, float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()))
                if done or truncated:
                    break
            st = int(info["steps"])
            l1_steps_sum += st
            if st < EPISODE_STEPS or bool(info["dropped"]) or int(info["air_collision_steps"]) > 0 or min_margin < -1e-6:
                return idx, -1e5 + l1_steps_sum, {"l1_fail": True, "l1_seed": s, "l1_steps": st}

    # 2. Disturbed evaluation across l2_mild, l3_vision_mild, l3_vision_moderate
    level_weights = [("l2_mild", 1.0), ("l3_vision_mild", 1.0), ("l3_vision_moderate", 0.75)]
    total_score = 0.0
    stats = {}
    for level, wt in level_weights:
        ep_scores = []
        full_cnt = coll_cnt = viol_cnt = 0
        cleans = []
        wf_list = []
        with closing(JugglingEnv(phase=3, realism_level=level, controller_mode="hardened", recovery_config=cfg)) as env:
            wrist_ids = np.concatenate([p.motors[-3:] for p in env.kin.palms])
            rating = env.model.actuator_forcerange[wrist_ids, 1]
            for s in seeds:
                env.reset(seed=s)
                wrist_peak = 0.0
                min_margin = np.inf
                orig_write = env.kin.write_arm_torques

                def audited_write():
                    nonlocal wrist_peak, min_margin
                    orig_write()
                    for palm in env.kin.palms:
                        q = env.data.qpos[palm.qpos]
                        min_margin = min(min_margin, float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()))
                    wrist_peak = max(wrist_peak, float((np.abs(env.data.actuator_force[wrist_ids]) / rating).max()))

                env.kin.write_arm_torques = audited_write
                try:
                    while True:
                        _, _, done, truncated, info = env.step(zero)
                        wrist_peak = max(wrist_peak, float((np.abs(env.data.actuator_force[wrist_ids]) / rating).max()))
                        if done or truncated:
                            break
                finally:
                    env.kin.write_arm_torques = orig_write

                steps = int(info["steps"])
                dropped = bool(info["dropped"])
                coll = int(info["air_collision_steps"]) > 0
                is_full = (steps >= EPISODE_STEPS) and (not dropped) and (not coll)
                clean = int(info["cascade_steps"]) if not coll else 0
                viol = min_margin < -1e-6
                catches = int(info["catches"])
                sc = (
                    420.0 * float(is_full)
                    + 1.0 * clean
                    + 0.30 * steps
                    + 6.0 * catches
                    - 85.0 * float(coll)
                    - 110.0 * float(viol)
                    - 150.0 * max(0.0, wrist_peak - 0.85)
                )
                ep_scores.append(sc)
                full_cnt += int(is_full)
                coll_cnt += int(coll)
                viol_cnt += int(viol)
                cleans.append(clean)
                wf_list.append(wrist_peak)
        mean_sc = float(np.mean(ep_scores))
        total_score += wt * mean_sc
        stats[level] = {
            "full": full_cnt,
            "mean_clean": float(np.mean(cleans)),
            "mean_wf": float(np.mean(wf_list)),
            "coll": coll_cnt,
            "viol": viol_cnt,
        }
    return idx, total_score, stats


class PureCMAES:
    """Clean pure-NumPy (mu, lambda)-CMA-ES optimizer."""

    def __init__(self, dim: int, sigma: float = 0.85, popsize: int = 16):
        self.n = dim
        self.lam = popsize
        self.mu = max(2, popsize // 3)
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / np.sum(w)
        self.mueff = 1.0 / np.sum(self.weights ** 2)
        self.cc = (4.0 + self.mueff / self.n) / (self.n + 4.0 + 2.0 * self.mueff / self.n)
        self.cs = (self.mueff + 2.0) / (self.n + self.mueff + 5.0)
        self.c1 = 2.0 / ((self.n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((self.n + 2.0) ** 2 + self.mueff))
        self.damps = 1.0 + 2.0 * max(0.0, np.sqrt((self.mueff - 1.0) / (self.n + 1.0)) - 1.0) + self.cs
        self.chiN = np.sqrt(self.n) * (1.0 - 1.0 / (4.0 * self.n) + 1.0 / (21.0 * self.n ** 2))

        self.mean = np.zeros(self.n)
        self.sigma = sigma
        self.pc = np.zeros(self.n)
        self.ps = np.zeros(self.n)
        self.B = np.eye(self.n)
        self.D = np.ones(self.n)
        self.C = np.eye(self.n)
        self.invsqrtC = np.eye(self.n)
        self.counteval = 0
        self.eigeneval = 0

    def ask(self, rng: np.random.Generator) -> list[np.ndarray]:
        pop = []
        for _ in range(self.lam):
            z = rng.standard_normal(self.n)
            x = self.mean + self.sigma * (self.B @ (self.D * z))
            pop.append(np.clip(x, -3.2, 3.2))
        return pop

    def tell(self, pop: list[np.ndarray], scores: list[float]) -> None:
        order = np.argsort(scores)[::-1]
        old_mean = self.mean.copy()
        selected = np.array([pop[i] for i in order[: self.mu]])
        self.mean = self.weights @ selected
        y_w = (self.mean - old_mean) / self.sigma

        self.ps = (1.0 - self.cs) * self.ps + np.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (self.invsqrtC @ y_w)
        hsig = float(
            np.linalg.norm(self.ps) / np.sqrt(1.0 - (1.0 - self.cs) ** (2.0 * (self.counteval / self.lam + 1.0))) / self.chiN
            < (1.4 + 2.0 / (self.n + 1.0))
        )
        self.pc = (1.0 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y_w

        artmp = (selected - old_mean) / self.sigma
        c_mu_mat = (artmp.T * self.weights) @ artmp
        self.C = (
            (1.0 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C)
            + self.cmu * c_mu_mat
        )
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1.0))
        self.sigma = float(np.clip(self.sigma, 0.10, 2.0))
        self.counteval += self.lam
        if self.counteval - self.eigeneval > self.lam / (self.c1 + self.cmu) / self.n / 10.0:
            self.eigeneval = self.counteval
            self.C = np.triu(self.C) + np.triu(self.C, 1).T
            D2, B = np.linalg.eigh(self.C)
            D2 = np.maximum(D2, 1e-12)
            self.D = np.sqrt(D2)
            self.B = B
            self.invsqrtC = B @ np.diag(1.0 / self.D) @ B.T


def score_30(lvl_map: dict) -> tuple:
    d_lvls = ("l2_mild", "l3_vision_mild", "l3_vision_moderate")
    full = sum(lvl_map[l]["summary"]["full"] for l in d_lvls)
    mean_clean = sum(lvl_map[l]["summary"]["mean_clean"] for l in d_lvls)
    med = sum(lvl_map[l]["summary"]["median_steps"] for l in d_lvls)
    coll = sum(lvl_map[l]["summary"]["collisions"] for l in d_lvls)
    viol = sum(lvl_map[l]["summary"]["limit_violations"] for l in d_lvls)
    wf_mean = sum(lvl_map[l]["summary"]["mean_wrist_peak"] for l in ("l2_mild", "l3_vision_mild"))
    return (full, round(mean_clean, 2), -coll, -viol, round(med, 2), -round(wf_mean, 3))


def main():
    out_dir = Path("results/g1_r025_compliant_event_learning")
    out_dir.mkdir(parents=True, exist_ok=True)
    dim = len(PARAM_SPECS)
    es = PureCMAES(dim=dim, sigma=0.75, popsize=16)
    rng = np.random.default_rng(2025)

    # First benchmark theta=0 baseline on all 30 seeds (already known: rls_gentle)
    print("=== Evaluating Track B center (theta=0) on 30 dev seeds (20-49) ===", flush=True)
    center_res = run_batch({"track_b_init": theta_to_config(np.zeros(dim))}, LEVELS, FULL_DEV_SEEDS, max_workers=8)
    best_30_name = "track_b_init"
    best_30_cfg = theta_to_config(np.zeros(dim))
    best_30_res = center_res["track_b_init"]
    best_30_score = score_30(best_30_res)
    print(f"Center 30-seed score: {best_30_score}", flush=True)

    history = []
    n_gens = 12
    t0 = time.perf_counter()
    for gen in range(1, n_gens + 1):
        # Rotating stratified 9-seed slice from 20..49 so every 10 gens covers all 30 dev seeds ~3x
        offset = ((gen - 1) * 7) % 30
        batch_seeds = [20 + (offset + k * 3) % 30 for k in range(9)]
        pop = es.ask(rng)
        pop[0] = np.zeros(dim) if gen == 1 else pop[0]

        tasks = [(i, pop[i], batch_seeds) for i in range(len(pop))]
        scores = [-1e9] * len(pop)
        stats_list = [None] * len(pop)
        with ProcessPoolExecutor(max_workers=8) as pool:
            for idx, sc, st in pool.map(eval_candidate_score, tasks):
                scores[idx] = sc
                stats_list[idx] = st

        best_idx = int(np.argmax(scores))
        es.tell(pop, scores)
        valid_cnt = sum(1 for st in stats_list if not st.get("l1_fail", False))
        print(
            f"[Gen {gen:2d}/{n_gens} {time.perf_counter()-t0:5.0f}s] L1_pass={valid_cnt:2d}/16 "
            f"best_sc={scores[best_idx]:6.1f} sigma={es.sigma:.3f} best_st={stats_list[best_idx]}",
            flush=True,
        )
        history.append({"gen": gen, "seeds": batch_seeds, "best_score": float(scores[best_idx]), "best_stats": stats_list[best_idx], "sigma": float(es.sigma)})

        # Every 3 generations, validate CMA-ES mean AND current gen elite on FULL 30 dev seeds (20-49)
        if gen % 3 == 0 or gen == n_gens:
            cands_check = {
                f"gen{gen}_mean": theta_to_config(es.mean),
                f"gen{gen}_elite": theta_to_config(pop[best_idx]),
            }
            chk = run_batch(cands_check, LEVELS, FULL_DEV_SEEDS, max_workers=8)
            for cname, cres in chk.items():
                l1_ok = (
                    cres["l1_showcase"]["summary"]["full"] == len(FULL_DEV_SEEDS)
                    and cres["l1_showcase"]["summary"]["limit_violations"] == 0
                )
                sc30 = score_30(cres)
                print(f"  [30-seed check] {cname}: L1_ok={l1_ok} score={sc30}", flush=True)
                if l1_ok and sc30 > best_30_score:
                    best_30_score = sc30
                    best_30_name = cname
                    best_30_cfg = cands_check[cname]
                    best_30_res = cres
                    print(f"  >>> NEW 30-SEED BEST: {best_30_name} {best_30_score}", flush=True)

            (out_dir / "track_b_cmaes_progress.json").write_text(
                json.dumps(
                    {
                        "history": history,
                        "best_name": best_30_name,
                        "best_score": list(best_30_score),
                        "best_config": best_30_cfg,
                        "best_dev30_summary": {k: v["summary"] for k, v in best_30_res.items()},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    (out_dir / "selected_track_b.json").write_text(
        json.dumps(
            {
                "name": best_30_name,
                "config": best_30_cfg,
                "dev30_summary": {k: v["summary"] for k, v in best_30_res.items()},
                "dev30_full": best_30_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nDONE Track B CMA-ES. Best on 30 dev seeds: {best_30_name} -> {best_30_score}", flush=True)


if __name__ == "__main__":
    main()
