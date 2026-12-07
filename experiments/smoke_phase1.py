"""Verify Phase 1 control, contact, and the Gymnasium interface."""

import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env

from src.envs.juggling_env import (
    ACTION_MAX_OFFSET,
    ACTION_MIN_OFFSET,
    APEX_TARGET_M,
    ENV_ID,
    MODEL_PATH,
)


def check_scripted_catch():
    with gym.make(ENV_ID, max_episode_steps=300) as registered:
        env = registered.unwrapped
        check_env(env, skip_render_check=True)
        observation, _ = registered.reset(seed=0)
        assert observation.shape == (46,)
        assert registered.action_space.shape == (6,)
        assert env.model.nu == 14
        right_home = observation[7:14].copy()

        for z_offset, steps in ((-0.10, 25), (0.18, 8), (-0.03, 70)):
            offset = np.array([0.0, 0.0, z_offset])
            action = 2.0 * (offset - ACTION_MIN_OFFSET) / (
                ACTION_MAX_OFFSET - ACTION_MIN_OFFSET
            ) - 1.0
            for _ in range(steps):
                observation, reward, terminated, truncated, info = registered.step(
                    np.concatenate((action, np.zeros(3))).astype(np.float32)
                )
                assert np.isfinite(reward) and not terminated and not truncated
                assert np.all(env.data.warning.number == 0)

        assert np.max(np.abs(observation[7:14] - right_home)) < 0.01
        assert np.linalg.norm(
            env.data.site_xpos[env.cup_sites[0]] - info["target_xyz_m"][0]
        ) < 0.02
        assert info["catches_above_target"] == 1
        assert info["peak_height_m"] > APEX_TARGET_M
        assert info["landing_error_m"] < 0.05
        print(
            f"Scripted catch: apex={info['peak_height_m']:.4f} m, "
            f"landing error={info['landing_error_m']:.4f} m"
        )
        env.ball_positions[0][:] = [1.5, 0.0, env.ball_radius + 0.004]
        env.ball_velocities[0][:] = [0.0, 0.0, -1.0]
        mujoco.mj_forward(env.model, env.data)
        _, _, terminated, truncated, _ = registered.step(
            np.zeros(6, dtype=np.float32)
        )
        assert terminated and not truncated
    with gym.make(ENV_ID, max_episode_steps=1) as env:
        env.reset(seed=0)
        _, _, terminated, truncated, _ = env.step(np.zeros(6, dtype=np.float32))
        assert truncated and not terminated
    print("Gymnasium/SB3 interface, floor termination, and time limit passed.")


def check_restitution():
    root = ET.parse(MODEL_PATH).getroot()
    # Produce a fixed-cup fixture from the MJCF without changing the contact geoms.
    for body in root.findall(".//worldbody//body"):
        for hinge in body.findall("joint"):
            body.remove(hinge)
    for tag in ("actuator", "keyframe"):
        root.remove(root.find(tag))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    bottom = model.geom("left_cup_bottom").id
    ball = model.geom("ball_0_geom").id
    contact_height = model.geom_size[bottom, 1] + model.geom_size[ball, 0]

    for drop_height in (0.05, 0.20, 0.45):
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        ball_qpos = data.joint("ball_0_free").qpos
        velocity = data.joint("ball_0_free").qvel
        ball_qpos[:3] = data.geom_xpos[bottom] + [0.0, 0.0, contact_height + drop_height]
        mujoco.mj_forward(model, data)
        incident_speed = None
        separation_speed = 0.0
        separated = False
        for _ in range(750):
            contact = next(
                (
                    point for point in data.contact
                    if point.efc_address >= 0 and set(point.geom) == {bottom, ball}
                ),
                None,
            )
            if contact is not None and incident_speed is None:
                assert contact.dim == 6
                np.testing.assert_allclose(contact.friction, [1.2, 1.2, 0.025, 0.004, 0.004])
                incident_speed = -float(velocity[2])
            elif contact is None and incident_speed is not None:
                separated = True
                separation_speed = max(0.0, float(velocity[2]))
                break
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
        assert incident_speed is not None and incident_speed > 0.0
        if not separated:
            assert abs(velocity[2]) < 1e-4
        restitution = separation_speed / incident_speed
        assert restitution <= 0.01
        print(
            f"Drop {drop_height:.2f} m: incident speed={incident_speed:.3f} m/s, "
            f"separated={separated}, effective restitution={restitution:.3f}"
        )


if __name__ == "__main__":
    check_scripted_catch()
    check_restitution()
