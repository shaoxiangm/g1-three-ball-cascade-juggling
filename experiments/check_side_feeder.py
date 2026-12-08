"""Measure contact-only launch to the left palm plane with stationary arms."""

from contextlib import closing

import mujoco
import numpy as np

from src.controllers.cascade_controller import PHASE3_PATTERN
from src.controllers.g1_kinematics import G1Kinematics, MODEL_PATH
from src.controllers.side_feeder import SideFeeder
from src.envs.juggling_env import JugglingEnv


def check_isolated_launch() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    kin = G1Kinematics(model, data)
    kin.enable_balls(3)
    feeder = SideFeeder(model, data)
    catch = PHASE3_PATTERN.catch[0]

    # Servo both arms at static targets, clear of the unimpeded measurement plane.
    for side, palm in enumerate(kin.palms):
        kin.place(palm, [0.14, (-1)**side * 0.13, 0.92])
    sites = [palm.site for palm in kin.palms]
    targets = data.site_xpos[sites].copy()
    for i in range(2):
        data.joint(f"ball_{i}_free").qpos[:3] = [1.5, (-1)**i * 0.12, 0.035]
    ball = data.joint("ball_2_free")
    ball.qpos[:3] = data.site_xpos[feeder.site]
    mujoco.mj_forward(model, data)
    assert model.neq == 0 and np.all(ball.qvel == 0.0)
    feeder.start_time = 0.31
    release = None
    maximum_drift = 0.0
    for _ in range(600):
        before = ball.qpos[:3].copy()
        for palm, target in zip(kin.palms, targets):
            kin.qacc[palm.dofs] = kin.cartesian_acceleration(
                palm, target, np.eye(3), *[np.zeros(3)] * 4,
            )
        kin.write_arm_torques()
        feeder.command()
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        maximum_drift = max(maximum_drift, float(np.max(np.linalg.norm(data.site_xpos[sites] - targets, axis=1))))
        if feeder.observe_release(ball.qvel[2]):
            release = data.time
        if release is not None and before[2] >= catch[2] > ball.qpos[2]:
            fraction = (before[2] - catch[2]) / (before[2] - ball.qpos[2])
            landing = before + fraction * (ball.qpos[:3] - before)
            error = float(np.linalg.norm(landing[:2] - catch[:2]))
            spin = float(np.linalg.norm(ball.qvel[3:]))
            flight = data.time - (1 - fraction) * model.opt.timestep - release
            print(f"Feeder | XY error={error:.6f} m | spin={spin:.6f} rad/s | flight={flight:.4f} s "
                  f"| max arm drift={maximum_drift:.5f} m")
            assert error <= 0.010 and spin <= 1.5 and 0.40 <= flight <= 0.45
            assert maximum_drift < 0.003
            return
    raise AssertionError("The physically released ball never crossed the target plane")


def check_opening() -> None:
    with closing(JugglingEnv(phase=3, startup_mode="feeder", motor_profile="realistic")) as env:
        env.reset(seed=100)
        controller = env.cascade_prior
        assert not controller.flights and np.all(np.array(env.ball_velocities) == 0.0)
        for ball in (0, 1):
            np.testing.assert_allclose(env.ball_positions[ball][:2], env.home_cups[ball][:2], atol=0.00003)
        np.testing.assert_allclose(env.ball_positions[2], env.data.site_xpos[controller.feeder.site])
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        handoffs = 0
        for _ in range(75):
            _, _, terminated, truncated, info = env.step(action)
            assert not terminated and not truncated
            if not controller.feeder.released:
                assert 2 not in controller.flights
            handoffs = info["cross_catches"]
        assert controller.feeder.released and controller.catches_per_ball[2] >= 1 and handoffs >= 2
        left, right = controller.opening_releases
        assert 0.28 - env.dt <= right - left <= 0.30 + env.dt
        assert controller.feeder.start_time > left
        print(f"Opening | first left throw={left:.3f} s | first right throw={right:.3f} s")


def main() -> None:
    check_isolated_launch()
    check_opening()


if __name__ == "__main__":
    main()
