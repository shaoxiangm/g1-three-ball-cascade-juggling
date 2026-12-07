"""Exercise the curriculum environments without starting policy training."""

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env

from experiments.smoke_phase1 import check_restitution, check_scripted_catch
from src.controllers.cascade_controller import (
    PHASE3_FLIGHT_TIME, PHASE3_LANE_OFFSET_M, PHASE3_PATTERN, predict_landing,
)
from src.controllers.g1_kinematics import WORKSPACE
from src.envs.juggling_env import (
    ENV_ID, EPISODE_STEPS, PHASES, PHASE1_EVAL_APEX_Z, RESIDUAL_LIMIT_M,
    PHASE2_RESET_POSITION_NOISE_M, PHASE2_RESET_VELOCITY_NOISE_MPS,
    PHASE3_INITIAL_XY_NOISE_M,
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
        assert obs.shape == (48,) and wrapped.action_space.shape == (6,)
        np.testing.assert_allclose(wrapped.action_space.low, -RESIDUAL_LIMIT_M)
        np.testing.assert_allclose(wrapped.action_space.high, RESIDUAL_LIMIT_M)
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
            if phase == 1:
                np.testing.assert_array_equal(obs[-2:], np.zeros(2))
            parked = np.array(env.ball_positions[1:])
            left_bottom = env.home_cups[0]
            if phase == 2:
                offset = obs[28:31] - (left_bottom + [0.0, 0.0, 0.002])
                assert np.all(np.abs(offset) <= PHASE2_RESET_POSITION_NOISE_M + 1e-6)
                assert np.all(np.abs(obs[31:34]) <= PHASE2_RESET_VELOCITY_NOISE_MPS)
                assert np.all(offset != 0.0) and np.all(obs[31:34] != 0.0)
            else:
                assert np.max(np.abs(obs[28:30] - left_bottom[:2])) <= 0.009001
                np.testing.assert_array_equal(obs[31:34], np.zeros(3))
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
    action = np.zeros(6, dtype=np.float32)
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


def check_phase3_opening() -> None:
    with gym.make(ENV_ID, phase=3) as wrapped:
        env = wrapped.unwrapped
        wrapped.reset(seed=100)
        np.testing.assert_array_equal(env.ball_velocities[0], np.zeros(3))
        lane_offset = PHASE3_LANE_OFFSET_M * np.array([1.0, -1.0])
        np.testing.assert_allclose(PHASE3_PATTERN.catch[:, 1], WORKSPACE[:, 1] + lane_offset)
        nominal_release_y = WORKSPACE[:, 1] + 0.16 * (WORKSPACE[::-1, 1] - WORKSPACE[:, 1])
        np.testing.assert_allclose(PHASE3_PATTERN.release[:, 1], nominal_release_y - lane_offset)
        np.testing.assert_allclose(PHASE3_PATTERN.initial_ages, PHASE3_FLIGHT_TIME * np.array([2, 1]) / 3)
        arrivals = []
        for ball, receiver in ((1, 1), (2, 0)):
            catch = PHASE3_PATTERN.catch[receiver]
            landing, remaining = predict_landing(
                env.ball_positions[ball], env.ball_velocities[ball], catch[2], env.gravity,
            )
            np.testing.assert_allclose(landing[:2], catch[:2], atol=PHASE3_INITIAL_XY_NOISE_M)
            arrivals.append(remaining)
        np.testing.assert_allclose(arrivals, PHASE3_FLIGHT_TIME * np.array([1, 2]) / 3)
        for first, second in env.ball_pairs:
            assert np.linalg.norm(env.ball_positions[first] - env.ball_positions[second]) > 2 * env.ball_radius

        residuals = np.array([0.01, -0.01, 0.0, -0.01, 0.01, 0.0], dtype=np.float32)
        _, _, terminated, truncated, info = wrapped.step(residuals)
        assert not terminated and not truncated
        np.testing.assert_allclose(
            info["target_xyz_m"] - info["prior_target_xyz_m"], residuals.reshape(2, 3),
        )
    print("Phase 3: outside catches, inside releases, evenly staggered flight ages, and both residuals passed.")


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
        _, reward, terminated, truncated, info = wrapped.step(np.zeros(6, dtype=np.float32))
        assert reward == -5.0 and terminated and not truncated
        assert not info["dropped"] and info["air_collision_steps"] == 1 and info["cascade_steps"] == 0
        assert np.isclose(env.data.time, env.dt)
    print("Phase 3: actual airborne contact ended the episode on the first physics substep with -5.0.")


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
    check_phase3_opening()
    check_ball_collision()
    check_acceptance_thresholds()
