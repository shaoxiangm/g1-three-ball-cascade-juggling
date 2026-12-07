"""Single-arm, single-ball curriculum stage for MuJoCo juggling."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


ENV_ID = "ThreeBallJuggling-Phase1-v0"
MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / "juggler.xml"
JOINT_NAMES = (
    "shoulder_yaw",
    "shoulder_pitch",
    "upper_roll",
    "elbow_pitch",
    "forearm_roll",
    "wrist_pitch",
    "wrist_yaw",
)
APEX_TARGET_M = 0.60
ACTION_MIN_OFFSET = np.array([-0.12, -0.14, -0.10])
ACTION_MAX_OFFSET = np.array([0.10, 0.14, 0.18])
JOINT_KP = np.array([210, 250, 170, 220, 90, 90, 65])
JOINT_KD = np.array([9, 10, 6, 8, 3, 3, 2])
ORIENTATION_WEIGHT = 0.30
IK_REGULARIZATION = 0.05**2 * np.eye(6)
JOINT_IDENTITY = np.eye(7)
CATCH_HOLD_SECONDS = 0.05


class JugglingEnv(gym.Env):
    """Control the left cup via XYZ targets while the right arm holds its pose."""

    metadata = {"render_modes": []}

    def __init__(self, frame_skip: int = 10, max_episode_steps: int = 300):
        super().__init__()
        if frame_skip < 1 or max_episode_steps < 1:
            raise ValueError("frame_skip and max_episode_steps must be positive")
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)

        joint_names = [
            f"{side}_{joint}" for side in ("left", "right") for joint in JOINT_NAMES
        ]
        joint_ids = [self.model.joint(name).id for name in joint_names]
        self.arm_qpos = self.model.jnt_qposadr[joint_ids]
        self.arm_dofs = self.model.jnt_dofadr[joint_ids]
        self.arm_actuators = np.array(
            [self.model.actuator(f"{name}_motor").id for name in joint_names]
        )
        self.left_dofs = self.arm_dofs[:7]
        self.joint_kp = np.tile(JOINT_KP, 2)
        self.joint_kd = np.tile(JOINT_KD, 2)

        self.home_key = self.model.key("home").id
        self.home_angles = self.model.key_qpos[self.home_key, self.arm_qpos]
        self.joint_limits = self.model.jnt_range[joint_ids]
        self.torque_limits = self.model.actuator_ctrlrange[self.arm_actuators, 1]
        self.cup_site = self.model.site("left_cup").id
        self.cup_bottom = self.model.geom("left_cup_bottom").id
        self.left_cup_geoms = set(
            np.flatnonzero(self.model.geom_bodyid == self.model.body("left_funnel").id)
        )
        self.ball_geom = self.model.geom("ball_geom").id
        self.floor_geom = self.model.geom("floor").id
        self.ball_radius = float(self.model.geom_size[self.ball_geom, 0])
        self.ball_qpos = self.model.joint("ball_free").qposadr.item()
        self.ball_dof = self.model.joint("ball_free").dofadr.item()
        self.gravity = -float(self.model.opt.gravity[2])

        self.jacobian_position = np.zeros((3, self.model.nv))
        self.jacobian_rotation = np.zeros_like(self.jacobian_position)
        self.contact_force = np.zeros(6)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(2 * len(joint_names) + 6,), dtype=np.float32
        )

    @property
    def ball_position(self) -> np.ndarray:
        return self.data.qpos[self.ball_qpos : self.ball_qpos + 3]

    @property
    def ball_velocity(self) -> np.ndarray:
        # MuJoCo free-joint translational velocity is expressed in world coordinates.
        return self.data.qvel[self.ball_dof : self.ball_dof + 3]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key)
        mujoco.mj_forward(self.model, self.data)
        self.home_cup = self.data.site_xpos[self.cup_site].copy()
        bottom = self.data.geom_xpos[self.cup_bottom]
        position = bottom.copy()
        position[:2] += self.np_random.uniform(-0.009, 0.009, size=2)
        position[2] += self.model.geom_size[self.cup_bottom, 1] + self.ball_radius
        self.ball_position[:] = position
        mujoco.mj_forward(self.model, self.data)

        self.elapsed_steps = 0
        self.in_flight = False
        self.last_cup_contact_z = float(self.ball_position[2])
        self.previous_relative_z = float(self.ball_position[2] - self.home_cup[2])
        self.flight_peak_z = 0.0
        self.episode_peak_z = 0.0
        self.landing_error = None
        self.catch_hold_time = 0.0
        self.catches = 0
        self.catches_above_target = 0
        return self._observation(), self._info()

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError("action must contain three finite Cartesian coordinates")
        fraction = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0
        target = self.home_cup + ACTION_MIN_OFFSET + fraction * (
            ACTION_MAX_OFFSET - ACTION_MIN_OFFSET
        )

        height_reward = 0.0
        alignment_reward = 0.0
        collision_cost = 0.0
        effort_cost = 0.0
        terminated = False
        for _ in range(self.frame_skip):
            torque = self._control(target)
            self.data.ctrl[self.arm_actuators] = torque
            mujoco.mj_step(self.model, self.data)
            # Refresh poses and contacts for the integrated state before scoring it.
            mujoco.mj_forward(self.model, self.data)

            on_cup, terminated, forbidden_force = self._contacts()
            height, alignment = self._score_flight(on_cup)
            height_reward += height
            alignment_reward += alignment
            collision_cost += forbidden_force / 100.0
            effort_cost += np.mean(np.square(torque / self.torque_limits))
            if terminated:
                break

        self.elapsed_steps += 1
        truncated = self.elapsed_steps >= self.max_episode_steps
        reward = height_reward + (
            0.04 * alignment_reward - 0.10 * collision_cost - 0.025 * effort_cost
        ) / self.frame_skip
        info = self._info()
        info["target_xyz_m"] = target.copy()
        info["unwanted_contact_cost"] = float(collision_cost / self.frame_skip)
        info["torque_cost"] = float(effort_cost / self.frame_skip)
        return self._observation(), float(reward), terminated, truncated, info

    def _control(self, target: np.ndarray) -> np.ndarray:
        mujoco.mj_jacSite(
            self.model, self.data, self.jacobian_position, self.jacobian_rotation,
            self.cup_site,
        )
        rotation = self.data.site_xmat[self.cup_site].reshape(3, 3)
        # Rotation-vector error near the upright world-frame orientation.
        angular_error = 0.5 * np.cross(rotation.T, np.eye(3)).sum(axis=0)
        error = np.concatenate(
            (target - self.data.site_xpos[self.cup_site], ORIENTATION_WEIGHT * angular_error)
        )
        jacobian = np.vstack(
            (
                self.jacobian_position[:, self.left_dofs],
                ORIENTATION_WEIGHT * self.jacobian_rotation[:, self.left_dofs],
            )
        )
        inverse = np.linalg.solve(
            jacobian @ jacobian.T + IK_REGULARIZATION, jacobian
        ).T
        angles = self.data.qpos[self.arm_qpos]
        home_delta = self.home_angles - angles
        posture_delta = (JOINT_IDENTITY - inverse @ jacobian) @ home_delta[:7]
        left_delta = inverse @ error + 0.12 * posture_delta
        joint_delta = np.concatenate((np.clip(left_delta, -0.24, 0.24), home_delta[7:]))
        joint_target = np.clip(
            angles + joint_delta, self.joint_limits[:, 0], self.joint_limits[:, 1]
        )
        torque = (
            self.joint_kp * (joint_target - angles)
            - self.joint_kd * self.data.qvel[self.arm_dofs]
            + self.data.qfrc_bias[self.arm_dofs]
        )
        return np.clip(torque, -self.torque_limits, self.torque_limits)

    def _contacts(self) -> tuple[bool, bool, float]:
        on_cup = False
        dropped = False
        forbidden_force = 0.0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.efc_address < 0:
                continue
            first, second = contact.geom
            if first == self.ball_geom or second == self.ball_geom:
                other = second if first == self.ball_geom else first
                if other in self.left_cup_geoms:
                    on_cup = True
                    continue
                dropped |= other == self.floor_geom
            mujoco.mj_contactForce(self.model, self.data, i, self.contact_force)
            forbidden_force += max(0.0, float(self.contact_force[0]))
        return bool(on_cup), bool(dropped), forbidden_force

    def _score_flight(self, on_cup: bool) -> tuple[float, float]:
        cup_position = self.data.site_xpos[self.cup_site]
        position = self.ball_position
        velocity = self.ball_velocity
        ball_z = float(position[2])
        relative_z = ball_z - cup_position[2]

        if not self.in_flight and not on_cup and relative_z > self.ball_radius and velocity[2] > 0.25:
            self.in_flight = True
            self.flight_peak_z = self.last_cup_contact_z
            self.landing_error = None
        if on_cup:
            self.last_cup_contact_z = ball_z

        height_reward = 0.0
        alignment_reward = 0.0
        if self.in_flight:
            if ball_z > self.flight_peak_z:
                old_peak = self.flight_peak_z
                self.flight_peak_z = ball_z
                height_reward = 0.2 * (ball_z - old_peak) + 5.0 * (
                    max(0.0, ball_z - APEX_TARGET_M) - max(0.0, old_peak - APEX_TARGET_M)
                )
            self.episode_peak_z = max(self.episode_peak_z, self.flight_peak_z)

            if not on_cup and velocity[2] < 0.0 and relative_z > 0.0:
                # Ballistic fall to the current rim height, assuming constant gravity.
                impact_time = (
                    velocity[2] + np.sqrt(velocity[2] ** 2 + 2.0 * self.gravity * relative_z)
                ) / self.gravity
                predicted_xy = position[:2] + impact_time * velocity[:2]
                error = np.linalg.norm(predicted_xy - cup_position[:2])
                alignment_reward = np.exp(-0.5 * (error / 0.07) ** 2)
            if (
                self.landing_error is None
                and velocity[2] < 0.0
                and self.previous_relative_z > 0.0 >= relative_z
            ):
                self.landing_error = float(np.linalg.norm(position[:2] - cup_position[:2]))

            relative_speed = np.inf
            if on_cup and relative_z < 0.0:
                spatial_velocity = np.zeros(6)
                mujoco.mj_objectVelocity(
                    self.model, self.data, mujoco.mjtObj.mjOBJ_SITE,
                    self.cup_site, spatial_velocity, 0,
                )
                # Compare to the velocity of a rigid point on the cup at the ball center.
                cup_velocity = spatial_velocity[3:] + np.cross(
                    spatial_velocity[:3], position - cup_position
                )
                relative_speed = np.linalg.norm(velocity - cup_velocity)
            self.catch_hold_time = (
                self.catch_hold_time + self.model.opt.timestep if relative_speed < 0.18 else 0.0
            )
            if self.catch_hold_time >= CATCH_HOLD_SECONDS:
                self.catches += 1
                self.catches_above_target += int(self.flight_peak_z > APEX_TARGET_M)
                self.in_flight = False
                self.catch_hold_time = 0.0

        self.previous_relative_z = relative_z
        return height_reward, alignment_reward

    def _observation(self) -> np.ndarray:
        return np.concatenate(
            (
                self.data.qpos[self.arm_qpos],
                self.data.qvel[self.arm_dofs],
                self.ball_position,
                self.ball_velocity,
            )
        ).astype(np.float32)

    def _info(self) -> dict:
        return {
            "in_flight": self.in_flight,
            "peak_height_m": self.episode_peak_z,
            "landing_error_m": self.landing_error,
            "catches": self.catches,
            "catches_above_target": self.catches_above_target,
        }


gym.register(id=ENV_ID, entry_point=JugglingEnv)
