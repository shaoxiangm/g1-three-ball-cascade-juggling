"""R024 Step 4: Frozen formal 10-seed (100-109) acceptance & regression suite."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from experiments.stress_realism import episode as episode_zero, summarize
from src.envs.juggling_env import ENV_ID, EPISODE_STEPS, JugglingEnv
from src.eval import BEST_STATS, EVAL_SEEDS

LEVELS = ("l2_mild", "l3_vision_mild", "l3_vision_moderate", "l2_moderate")


def eval_policy_audited(
    level: str,
    *,
    recovery_config: dict | None,
    model_path: Path | None = None,
    stats_path: Path | None = None,
) -> dict:
    model = PPO.load(model_path, device="cpu") if model_path is not None else None
    normalizer = None
    vec = None
    if model is not None:
        vec = DummyVecEnv([lambda: JugglingEnv(phase=3, realism_level=level, controller_mode="hardened", recovery_config=recovery_config)])
        normalizer = VecNormalize.load(stats_path, vec)
        normalizer.training = False
        normalizer.norm_reward = False

    rows = []
    # Run control steps (frame_skip=10) while auditing every 2ms physics substep via hook on mj_step
    import mujoco
    with closing(
        JugglingEnv(
            phase=3,
            realism_level=level,
            controller_mode="hardened",
            recovery_config=recovery_config,
        )
    ) as env:
        wrist_ids = np.concatenate([p.motors[-3:] for p in env.kin.palms])
        rating = env.model.actuator_forcerange[wrist_ids, 1]
        zero = np.zeros(env.action_space.shape, dtype=np.float32)

        for seed in EVAL_SEEDS:
            obs, info = env.reset(seed=seed)
            wrist_peak = 0.0
            min_margin = np.inf
            # Audit every 20ms control step AND also hook env.kin.write_arm_torques for 2ms peak audit
            orig_write = env.kin.write_arm_torques

            def audited_write():
                nonlocal wrist_peak, min_margin
                orig_write()
                # Also record qpos margin before step and ctrl/actuator ratio
                for palm in env.kin.palms:
                    q = env.data.qpos[palm.qpos]
                    min_margin = min(min_margin, float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()))
                ratio = np.abs(env.data.actuator_force[wrist_ids]) / rating
                wrist_peak = max(wrist_peak, float(ratio.max()))

            env.kin.write_arm_torques = audited_write
            try:
                while True:
                    if model is not None:
                        action, _ = model.predict(normalizer.normalize_obs(obs[None, :])[0], deterministic=True)
                    else:
                        action = zero
                    obs, reward, done, truncated, info = env.step(action)
                    ratio = np.abs(env.data.actuator_force[wrist_ids]) / rating
                    wrist_peak = max(wrist_peak, float(ratio.max()))
                    for palm in env.kin.palms:
                        q = env.data.qpos[palm.qpos]
                        min_margin = min(min_margin, float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min()))
                    if done or truncated:
                        break
            finally:
                env.kin.write_arm_torques = orig_write

            steps = int(info["steps"])
            dropped = bool(info["dropped"])
            collisions = int(info["air_collision_steps"])
            cascade = int(info["cascade_steps"])
            outcome = "completed"
            if collisions > 0:
                outcome = "air_collision"
            elif dropped:
                outcome = "dropped"
            rows.append({
                "seed": seed,
                "steps": steps,
                "cascade": cascade,
                "dropped": dropped,
                "collisions": collisions,
                "outcome": outcome,
                "catches": int(info["catches"]),
                "cross_catches": int(info["cross_catches"]),
                "throws": int(info["throws"]),
                "wrist_peak": float(wrist_peak),
                "min_margin_rad": float(min_margin),
                "limit_violation": bool(min_margin < -1e-6),
            })

    if vec is not None:
        vec.close()

    summary = summarize(rows)
    summary["wrist_peak"] = float(max(r["wrist_peak"] for r in rows))
    summary["min_margin_rad"] = float(min(r["min_margin_rad"] for r in rows))
    summary["limit_violations"] = int(sum(r["limit_violation"] for r in rows))
    summary["mean_catches"] = float(np.mean([r["catches"] for r in rows]))
    return {"summary": summary, "episodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True, help="level=model_dir pairs, e.g. l3_vision_mild=results/...")
    parser.add_argument("--output", type=Path, default=Path("results/g1_r024_parallel_rl_recovery"))
    args = parser.parse_args()

    raw_base = json.loads(args.base_config.read_text(encoding="utf-8"))
    base_name = raw_base.get("name", "custom")
    recovery_cfg = raw_base.get("config", raw_base) or None

    model_map: dict[str, Path] = {}
    for item in args.models:
        lvl, path_str = item.split("=", 1)
        model_map[lvl] = Path(path_str)

    # 1. Regression Guard: L1 legacy SHA-256 & L1 hardened 10/10
    ref_path = Path("results/g1_r019_sim2real_l2/r018_reference.json")
    reference = json.loads(ref_path.read_text(encoding="utf-8"))
    with closing(JugglingEnv(phase=3, realism_level="l1_showcase", controller_mode="legacy")) as env:
        legacy_rows = [episode_zero(env, s) for s in EVAL_SEEDS]
    legacy_match = all(r["hash"] == reference[str(r["seed"])]["hash"] for r in legacy_rows)
    print(f"L1 legacy bit-exact R018 match: {legacy_match}", flush=True)

    l1_hardened_res = eval_policy_audited("l1_showcase", recovery_config=recovery_cfg)
    print(f"L1 hardened ({base_name}) 10-seed check: {l1_hardened_res['summary']}", flush=True)

    # 2. Load historical R019/R020 & R023 baselines for comparison
    r022_cmp = json.loads(Path("results/g1_r022_sim2real_recovery/comparison.json").read_text(encoding="utf-8"))
    r023_cmp = json.loads(Path("results/g1_r023_arch_recovery/comparison.json").read_text(encoding="utf-8"))

    table_rows = [
        "# R024 Formal 10-Seed (100-109) Acceptance Report",
        "",
        f"- Base controller: `{base_name}`",
        f"- L1 legacy R018 SHA-256 match: `{legacy_match}`",
        f"- L1 hardened ({base_name}): `{l1_hardened_res['summary']['completed']}/10` full, "
        f"drops `{l1_hardened_res['summary']['drops']}/10`, collisions `{l1_hardened_res['summary']['collisions']}/10`, "
        f"clean `{l1_hardened_res['summary']['longest']}/{l1_hardened_res['summary']['mean']:.1f}`, "
        f"wrist peak `{l1_hardened_res['summary']['wrist_peak']:.1%}`",
        "",
        "| Level | Variant | Full 500 | Drop rate | Collision rate | Longest / Mean clean | Median steps | Violating eps | Wrist peak |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    all_results = {
        "l1_legacy_match": legacy_match,
        "l1_hardened": l1_hardened_res,
        "base_name": base_name,
        "base_config": recovery_cfg,
        "levels": {},
    }

    for level in LEVELS:
        base_res = eval_policy_audited(level, recovery_config=recovery_cfg)
        print(f"[{level} | {base_name} zero-res] {base_res['summary']}", flush=True)
        ppo_res = None
        if level in model_map:
            mdir = model_map[level]
            mpath = mdir / "best_model.zip"
            spath = mdir / BEST_STATS
            ppo_res = eval_policy_audited(level, recovery_config=recovery_cfg, model_path=mpath, stats_path=spath)
            print(f"[{level} | Residual PPO] {ppo_res['summary']}", flush=True)

        all_results["levels"][level] = {"r024_base": base_res, "r024_ppo": ppo_res}

        # Historical R019/R020 legacy
        leg_sum = r022_cmp["r021"][level]["legacy"]["summary"]
        leg_saf = r022_cmp["historical_safety"]["legacy"][level]["summary"]
        leg_tag = "R020 legacy" if level.startswith("l3") else "R019 legacy"
        table_rows.append(
            f"| {level} | {leg_tag} | {leg_sum['completed']}/10 | {10*leg_sum['drops']}% | {10*leg_sum['collisions']}% | "
            f"{leg_sum['longest']} / {leg_sum['mean']:.1f} | {leg_sum['median_steps']:g} | "
            f"{leg_saf['limit_violations']}/10 | {leg_saf['wrist_peak']:.1%} |"
        )
        # Historical R023 hardened
        r23_sum = r023_cmp[level]["summary"]
        r23_saf = r023_cmp[level]["safety"]
        table_rows.append(
            f"| {level} | R023 hardened | {r23_sum['completed']}/10 | {10*r23_sum['drops']}% | {10*r23_sum['collisions']}% | "
            f"{r23_sum['longest']} / {r23_sum['mean']:.1f} | {r23_sum['median_steps']:g} | "
            f"{r23_saf['limit_violations']}/10 | {r23_saf['wrist_peak']:.1%} |"
        )
        # R024 base
        bs = base_res["summary"]
        table_rows.append(
            f"| {level} | R024 `{base_name}` (zero-res) | {bs['completed']}/10 | {10*bs['drops']}% | {10*bs['collisions']}% | "
            f"{bs['longest']} / {bs['mean']:.1f} | {bs['median_steps']:g} | "
            f"{bs['limit_violations']}/10 | {bs['wrist_peak']:.1%} |"
        )
        if ppo_res is not None:
            ps = ppo_res["summary"]
            table_rows.append(
                f"| {level} | **R024 Zero-Init Residual PPO** | **{ps['completed']}/10** | **{10*ps['drops']}%** | **{10*ps['collisions']}%** | "
                f"**{ps['longest']} / {ps['mean']:.1f}** | **{ps['median_steps']:g}** | "
                f"{ps['limit_violations']}/10 | {ps['wrist_peak']:.1%} |"
            )

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "formal_acceptance.json").write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    (args.output / "formal_acceptance.md").write_text("\n".join(table_rows) + "\n", encoding="utf-8")
    print("\n" + "\n".join(table_rows), flush=True)


if __name__ == "__main__":
    main()
