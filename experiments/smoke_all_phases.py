"""Exercise the curriculum environments without starting policy training."""

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env

from experiments.smoke_phase1 import check_restitution, check_scripted_catch
from src.envs.juggling_env import (
    ACTION_MAX_OFFSET, ACTION_MIN_OFFSET, ENV_ID, EPISODE_STEPS, PHASES, PHASE1_EVAL_APEX_Z,
)
from src.eval import EVAL_SEEDS, _passed, _summary


def check_phase(phase: int) -> None:
    with gym.make(ENV_ID, phase=phase) as wrapped:
        env = wrapped.unwrapped
        check_env(env, skip_render_check=True)
        obs, info = wrapped.reset(seed=100)
        same_obs, same_info = wrapped.reset(seed=100)
        np.testing.assert_array_equal(obs, same_obs)
        assert info == same_info
        action_dim = 3 if phase == 1 else 6
        assert obs.shape == (48,) and wrapped.action_space.shape == (action_dim,)
        assert wrapped.observation_space.contains(obs)
        assert np.isclose(env.dt * env.frame_skip * EPISODE_STEPS, 10.0)
        assert env.model.nu == 28 and len(env.ball_geom_ids) == 3
        assert env.model.neq == 0 and len(env.arm_actuators) == 14
        mesh_ids = env.model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
        assert np.any(mesh_ids)
        assert not np.any(env.model.geom_contype[mesh_ids] | env.model.geom_conaffinity[mesh_ids])
        expected_mask = phase != 3
        assert np.all(env.model.geom_contype[env.ball_geom_ids[1:]] == int(not expected_mask))
        if expected_mask:
            np.testing.assert_array_equal(obs[34:46], np.zeros(12))
            np.testing.assert_array_equal(obs[-2:], np.zeros(2))
            parked = np.array(env.ball_positions[1:])
            left_bottom = env.home_cups[0]
            assert np.max(np.abs(obs[28:30] - left_bottom[:2])) <= 0.009001
        else:
            assert obs[36] < obs[42]  # staggered initial height
            assert obs[39] < obs[45]  # staggered vertical velocity
            assert np.any(obs[-2:] != 0.0)

        rng = np.random.default_rng(100)
        for _ in range(40):
            action = rng.uniform(wrapped.action_space.low, wrapped.action_space.high).astype(np.float32)
            obs, reward, terminated, truncated, info = wrapped.step(action)
            assert wrapped.observation_space.contains(obs) and np.all(np.isfinite(obs))
            assert np.isfinite(reward) and np.all(env.data.warning.number == 0)
            if phase == 1:
                np.testing.assert_array_equal(info["target_xyz_m"][1], env.home_cups[1])
            if expected_mask:
                np.testing.assert_array_equal(obs[34:46], np.zeros(12))
                np.testing.assert_allclose(env.ball_positions[1:], parked, atol=1e-6)
            if terminated or truncated:
                break
        print(f"Phase {phase}: observation={obs.shape}, action={wrapped.action_space.shape}, "
              "reset, rewards, and parking/activation passed.")


def check_handoffs() -> None:
    neutral = 2 * (-ACTION_MIN_OFFSET) / (ACTION_MAX_OFFSET - ACTION_MIN_OFFSET) - 1
    action = np.tile(neutral, 2).astype(np.float32)
    totals = []
    with gym.make(ENV_ID, phase=2) as wrapped:
        env = wrapped.unwrapped
        for receiver in (0, 1):
            wrapped.reset(seed=100)
            # Exercise the receiver with a reproducible incoming ball. The roll
            # forward and catch are simulated; the initial flight is a fixture.
            env.ball_positions[0][:] = env.home_cups[receiver] + [0.0, 0.0, 0.10]
            env.ball_velocities[0][:] = (0.0, 0.0, -0.30)
            env.flights[0].source = 0
            env.throws = 1
            mujoco.mj_forward(env.model, env.data)
            episode_reward = 0.0
            for _ in range(60):
                _, reward, terminated, truncated, info = wrapped.step(action)
                episode_reward += reward
                assert not terminated and not truncated
                if info["catches"]:
                    break
            assert info["throws"] == 1 and info["catches"] == 1
            assert info["cross_catches"] == receiver
            totals.append(episode_reward)
    assert totals[1] > totals[0] + 1.0
    print("Phase 2: real contacts confirm same-hand and opposite-hand catch classification/reward.")


def check_ball_collision() -> None:
    with gym.make(ENV_ID, phase=3) as wrapped:
        env = wrapped.unwrapped
        wrapped.reset(seed=100)
        before = env._air_reward([None, None, None])
        env.ball_positions[0][:] = [0.70, -0.032, 1.05]
        env.ball_positions[1][:] = [0.70, 0.032, 1.05]
        env.ball_velocities[0][:] = [0.0, 1.0, 0.0]
        env.ball_velocities[1][:] = [0.0, -1.0, 0.0]
        assert env._air_reward([None, None, None]) < before
        mujoco.mj_forward(env.model, env.data)
        _, reward, _, _, info = wrapped.step(np.zeros(6, dtype=np.float32))
        assert np.isfinite(reward)
        assert info["air_collision_steps"] == 1 and info["cascade_steps"] == 0
    print("Phase 3: proximity shaping and actual airborne collision detection passed.")


def check_acceptance_thresholds() -> None:
    row = dict(
        dropped=False, peak_sum_m=PHASE1_EVAL_APEX_Z, peak_count=1,
        landing_error_sum_m=0.05, landing_count=1,
        throws=10, cross_catches=9, longest_catch_streak=5,
        catch_hold_steps=3, cascade_steps=400, air_collision_steps=0,
    )
    rows = [dict(row, dropped=(seed == 100)) for seed in EVAL_SEEDS]
    assert all(_passed(phase, _summary(rows)) for phase in PHASES)
    rows[1]["dropped"] = True
    assert not _passed(1, _summary(rows)) and not _passed(2, _summary(rows))
    assert _passed(3, _summary(rows))
    for episode in rows:
        episode["air_collision_steps"] = 1
    assert not _passed(3, _summary(rows))
    print("Fixed seed panel: formal pass/fail thresholds passed their boundary checks.")


if __name__ == "__main__":
    for selected_phase in PHASES:
        check_phase(selected_phase)
    check_scripted_catch()
    check_restitution()
    check_handoffs()
    check_ball_collision()
    check_acceptance_thresholds()
