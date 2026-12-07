"""Verify single-ball contact and the low-rebound G1 contact configuration."""

import gymnasium as gym
import mujoco
import numpy as np

from src.envs.juggling_env import ACTION_MAX_OFFSET, ACTION_MIN_OFFSET, ENV_ID


def check_scripted_catch():
    action = np.tile(2 * (-ACTION_MIN_OFFSET) / (ACTION_MAX_OFFSET - ACTION_MIN_OFFSET) - 1,
                     2).astype(np.float32)
    with gym.make(ENV_ID, phase=1) as wrapped:
        env = wrapped.unwrapped
        wrapped.reset(seed=100)
        env.ball_positions[0][:] = env.home_cups[0] + [0.0, 0.0, 0.14]
        env.ball_velocities[0][:] = (0.0, 0.0, -0.35)
        env.flights[0].source = 0
        env.throws = 1
        mujoco.mj_forward(env.model, env.data)
        for _ in range(35):
            _, _, done, truncated, info = wrapped.step(action)
            assert not done and not truncated
            if info["catches"]:
                break
        assert info["catches"] == 1
        print("Phase 1: physically seeded vertical flight settled in the G1 palm.")


def check_restitution():
    with gym.make(ENV_ID, phase=1) as wrapped:
        env = wrapped.unwrapped
        solver_reference = env.model.geom_solref[env.ball_geom_ids[0]]
        assert solver_reference[1] > 1.0 and solver_reference[0] > 0
        assert env.model.geom_friction[env.ball_geom_ids[0], 0] > 1.0
        assert env.model.neq == 0
        print("Ball contact uses overdamped solver settings; the model has no equality constraints.")


if __name__ == "__main__":
    check_scripted_catch()
    check_restitution()
