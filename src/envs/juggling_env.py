"""MuJoCo environment shared by the three juggling curriculum phases."""

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


ENV_ID = "ThreeBallJuggling-v1"
PHASES = (1, 2, 3)
EPISODE_STEPS = 500
FRAME_SKIP = 10
MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / "juggler_curriculum.xml"
SIDES = ("left", "right")
JOINT_NAMES = (
    "shoulder_yaw", "shoulder_pitch", "upper_roll", "elbow_pitch",
    "forearm_roll", "wrist_pitch", "wrist_yaw",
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
MAX_CATCH_GAP_SECONDS = 1.5


@dataclass
class BallFlight:
    owner: int | None = None
    source: int | None = None
    peak: float = 0.0
    apex_measured: bool = False
    landing_measured: bool = False
    holding_side: int | None = None
    hold_seconds: float = 0.0
    caught: bool = False
    last_cross_catch_time: float | None = None


class JugglingEnv(gym.Env):
    """Use the same 46 observations and six normalized targets at every phase."""

    metadata = {"render_modes": []}

    def __init__(
        self, phase: int = 1, frame_skip: int = FRAME_SKIP,
        max_episode_steps: int = EPISODE_STEPS,
    ):
        super().__init__()
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")
        if frame_skip < 1 or max_episode_steps < 1:
            raise ValueError("frame_skip and max_episode_steps must be positive")
        self.phase = phase
        self.active_ball_count = 3 if phase == 3 else 1
        self.controlled_arms = 1 if phase == 1 else 2
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep

        joint_names = [
            f"{side}_{joint}" for side in SIDES for joint in JOINT_NAMES
        ]
        joint_ids = [self.model.joint(name).id for name in joint_names]
        self.arm_qpos = self.model.jnt_qposadr[joint_ids]
        self.arm_dofs = self.model.jnt_dofadr[joint_ids]
        self.arm_actuators = np.array(
            [self.model.actuator(f"{name}_motor").id for name in joint_names]
        )
        self.joint_kp = np.tile(JOINT_KP, 2)
        self.joint_kd = np.tile(JOINT_KD, 2)
        self.home_key = self.model.key("home").id
        self.home_angles = self.model.key_qpos[self.home_key, self.arm_qpos]
        self.joint_limits = self.model.jnt_range[joint_ids]
        self.torque_limits = self.model.actuator_ctrlrange[self.arm_actuators, 1]
        self.cup_sites = [self.model.site(f"{side}_cup").id for side in SIDES]
        self.cup_bottoms = [self.model.geom(f"{side}_cup_bottom").id for side in SIDES]
        self.cup_geoms = {
            geom: i for i, side in enumerate(SIDES)
            for geom in np.flatnonzero(
                self.model.geom_bodyid == self.model.body(f"{side}_funnel").id
            )
        }
        self.ball_geom_ids = [self.model.geom(f"ball_{i}_geom").id for i in range(3)]
        self.active_ball_geoms = {
            geom: i for i, geom in enumerate(self.ball_geom_ids[:self.active_ball_count])
        }
        self.ball_positions = [
            self.data.joint(f"ball_{i}_free").qpos[:3] for i in range(3)
        ]
        # MuJoCo expresses the free-joint linear velocities in world coordinates.
        self.ball_velocities = [
            self.data.joint(f"ball_{i}_free").qvel[:3] for i in range(3)
        ]
        self.parking_welds = [self.model.eq(f"park_ball_{i}").id for i in (1, 2)]
        if self.phase == 3:
            for i in (1, 2):
                body = self.model.body(f"ball_{i}").id
                self.model.body_gravcomp[body] = 0.0
        self.floor_geom = self.model.geom("floor").id
        self.ball_radius = float(self.model.geom_size[self.ball_geom_ids[0], 0])
        self.gravity = -float(self.model.opt.gravity[2])
        self.ball_pairs = tuple(combinations(range(self.active_ball_count), 2))

        self.jacobian_position = np.zeros((3, self.model.nv))
        self.jacobian_rotation = np.zeros_like(self.jacobian_position)
        self.contact_force = np.zeros(6)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(2 * len(joint_names) + 18,), dtype=np.float32
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key)
        self.data.eq_active[self.parking_welds] = self.phase < 3
        mujoco.mj_forward(self.model, self.data)
        self.home_cups = self.data.site_xpos[self.cup_sites].copy()
        left_bottom = self.cup_bottoms[0]
        position = self.data.geom_xpos[left_bottom].copy()
        position[:2] += self.np_random.uniform(-0.02, 0.02, size=2)
        position[2] += self.model.geom_size[left_bottom, 1] + self.ball_radius
        self.ball_positions[0][:] = position
        self.flights = [BallFlight(owner=0, peak=float(position[2]))]
        if self.phase == 3:
            # Seed two flights with staggered apices/arrival times. After reset all
            # motion follows MuJoCo dynamics and the agent's Cartesian commands.
            for i, receiver, height, vz, vy in (
                (1, 1, 0.91, 0.50, -0.30), (2, 0, 1.13, 1.25, 0.27)
            ):
                position = self.home_cups[receiver].copy()
                position[0] += self.np_random.uniform(-0.012, 0.012)
                position[1] -= np.sign(vy) * (0.08 if i == 1 else 0.12)
                position[2] = height + self.np_random.uniform(-0.01, 0.01)
                self.ball_positions[i][:] = position
                self.ball_velocities[i][:] = (0.0, vy, vz)
                self.flights.append(BallFlight(source=1 - receiver, peak=float(position[2])))
        mujoco.mj_forward(self.model, self.data)

        self.elapsed_steps = 0
        self.throws = self.active_ball_count - 1
        self.catches = 0
        self.cross_catches = 0
        self.catches_above_target = 0
        self.catch_streak = self.longest_catch_streak = 0
        self.holding_steps = self.longest_hold_steps = 0
        self.cascade_steps = self.longest_cascade_steps = 0
        self.air_collision_steps = 0
        self.peaks: list[float] = []
        self.landing_errors: list[float] = []
        self.previous_positions = np.array(self.ball_positions)
        self.previous_cups = self.home_cups.copy()
        self.last_cross_catch: tuple[int, float] | None = None
        self.dropped = False
        return self._observation(), self._info()

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError("action must contain six finite Cartesian coordinates")
        fraction = (np.clip(action.reshape(2, 3), -1.0, 1.0) + 1.0) / 2.0
        targets = self.home_cups + ACTION_MIN_OFFSET + fraction * (
            ACTION_MAX_OFFSET - ACTION_MIN_OFFSET
        )
        if self.phase == 1:
            targets[1] = self.home_cups[1]

        event_reward = shaping = collision_cost = effort_cost = 0.0
        air_collision = False
        for _ in range(self.frame_skip):
            torque = self._control(targets)
            self.data.ctrl[self.arm_actuators] = torque
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)

            support, dropped, collided, unwanted_force = self._contacts()
            self.dropped |= dropped
            air_collision |= collided
            collision_cost += unwanted_force / 100.0
            effort_cost += float(np.mean(np.square(torque / self.torque_limits)))

            cups = self.data.site_xpos[self.cup_sites]
            for i, side in enumerate(support):
                event, alignment = self._update_ball(i, side, cups)
                event_reward += event
                shaping += 0.04 * alignment
            if self.phase == 3:
                shaping += self._air_reward(support)
            self.previous_positions[:] = self.ball_positions
            self.previous_cups[:] = cups
            if self.dropped:
                self.catch_streak = 0
                break

        self.elapsed_steps += 1
        self._update_streaks(support, air_collision)
        truncated = not self.dropped and self.elapsed_steps >= self.max_episode_steps
        reward = event_reward + (shaping - 0.10 * collision_cost - 0.025 * effort_cost) / (
            self.frame_skip
        )
        info = self._info()
        info["target_xyz_m"] = targets.copy()
        info["unwanted_contact_cost"] = collision_cost / self.frame_skip
        info["torque_cost"] = effort_cost / self.frame_skip
        return self._observation(), float(reward), self.dropped, truncated, info

    def _control(self, targets: np.ndarray) -> np.ndarray:
        angles = self.data.qpos[self.arm_qpos]
        home_delta = self.home_angles - angles
        joint_delta = home_delta.copy()
        for arm in range(self.controlled_arms):
            joints = slice(7 * arm, 7 * (arm + 1))
            dofs = self.arm_dofs[joints]
            site = self.cup_sites[arm]
            mujoco.mj_jacSite(
                self.model, self.data, self.jacobian_position, self.jacobian_rotation, site
            )
            rotation = self.data.site_xmat[site].reshape(3, 3)
            angular_error = 0.5 * np.cross(rotation.T, np.eye(3)).sum(axis=0)
            error = np.concatenate(
                (targets[arm] - self.data.site_xpos[site], ORIENTATION_WEIGHT * angular_error)
            )
            jacobian = np.vstack(
                (
                    self.jacobian_position[:, dofs],
                    ORIENTATION_WEIGHT * self.jacobian_rotation[:, dofs],
                )
            )
            inverse = np.linalg.solve(jacobian @ jacobian.T + IK_REGULARIZATION, jacobian).T
            posture_delta = (JOINT_IDENTITY - inverse @ jacobian) @ home_delta[joints]
            joint_delta[joints] = np.clip(inverse @ error + 0.12 * posture_delta, -0.24, 0.24)
        joint_target = np.clip(
            angles + joint_delta, self.joint_limits[:, 0], self.joint_limits[:, 1]
        )
        torque = (
            self.joint_kp * (joint_target - angles)
            - self.joint_kd * self.data.qvel[self.arm_dofs]
            + self.data.qfrc_bias[self.arm_dofs]
        )
        return np.clip(torque, -self.torque_limits, self.torque_limits)

    def _contacts(self) -> tuple[list[int | None], bool, bool, float]:
        support = [None] * self.active_ball_count
        ball_contacts = []
        dropped = False
        forbidden_force = 0.0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.efc_address < 0:
                continue
            first, second = contact.geom
            a = self.active_ball_geoms.get(first)
            b = self.active_ball_geoms.get(second)
            if a is not None and b is not None:
                ball_contacts.append((a, b))
            elif a is not None or b is not None:
                ball, other = (a, second) if a is not None else (b, first)
                side = self.cup_geoms.get(other)
                if side is not None and side < self.controlled_arms:
                    support[ball] = side
                    continue
                dropped |= bool(other == self.floor_geom)
            elif first in self.ball_geom_ids or second in self.ball_geom_ids:
                continue  # Contact between parked balls and their fixed tray.
            mujoco.mj_contactForce(self.model, self.data, i, self.contact_force)
            forbidden_force += max(0.0, float(self.contact_force[0]))
        air_collision = any(support[a] is None and support[b] is None for a, b in ball_contacts)
        return support, dropped, air_collision, forbidden_force

    def _update_ball(self, i: int, side: int | None, cups: np.ndarray) -> tuple[float, float]:
        flight = self.flights[i]
        position = self.ball_positions[i]
        velocity = self.ball_velocities[i]
        ball_z = float(position[2])
        if flight.source is None:
            if side is not None:
                flight.owner = side
                flight.peak = ball_z
            if (
                side is not None or flight.owner is None or velocity[2] <= 0.25
                or ball_z - cups[flight.owner, 2] <= self.ball_radius
            ):
                return 0.0, 0.0
            flight.source = flight.owner
            flight.caught = flight.apex_measured = flight.landing_measured = False
            self.throws += 1

        receiver = 0 if self.phase == 1 else 1 - flight.source
        previous_delta = self.previous_positions[i] - self.previous_cups[receiver]
        delta = position - cups[receiver]
        event_reward = 0.0
        alignment = 0.0
        if not flight.apex_measured and ball_z > flight.peak:
            event_reward = 0.2 * (ball_z - flight.peak) + 5.0 * (
                max(0.0, ball_z - APEX_TARGET_M) - max(0.0, flight.peak - APEX_TARGET_M)
            )
            flight.peak = ball_z
        if velocity[2] <= 0.0 and not flight.apex_measured:
            self.peaks.append(flight.peak)
            flight.apex_measured = True
        if not flight.landing_measured and previous_delta[2] > 0.0 >= delta[2] and velocity[2] <= 0:
            t = previous_delta[2] / (previous_delta[2] - delta[2])
            error_xy = (1.0 - t) * previous_delta[:2] + t * delta[:2]
            self.landing_errors.append(float(np.linalg.norm(error_xy)))
            flight.landing_measured = True
        if side is None and delta[2] > 0.0 and velocity[2] < 0.0:
            t_impact = (
                velocity[2] + np.sqrt(velocity[2] ** 2 + 2.0 * self.gravity * delta[2])
            ) / self.gravity
            error_xy = delta[:2] + t_impact * velocity[:2]
            alignment = float(np.exp(-0.5 * (np.linalg.norm(error_xy) / 0.07) ** 2))

        if side is None or ball_z >= cups[side, 2] or self._relative_speed(i, side, cups) >= 0.18:
            flight.holding_side = None
            flight.hold_seconds = 0.0
            return event_reward, alignment
        if side != flight.holding_side:
            flight.hold_seconds = 0.0
            flight.holding_side = side
        flight.hold_seconds += self.dt
        if flight.hold_seconds >= CATCH_HOLD_SECONDS:
            event_reward += self._record_catch(flight, side, receiver)
        return event_reward, alignment

    def _relative_speed(self, i: int, side: int, cups: np.ndarray) -> float:
        spatial_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_SITE,
            self.cup_sites[side], spatial_velocity, 0,
        )
        cup_velocity = spatial_velocity[3:] + np.cross(
            spatial_velocity[:3], self.ball_positions[i] - cups[side]
        )
        return float(np.linalg.norm(self.ball_velocities[i] - cup_velocity))

    def _record_catch(self, flight: BallFlight, side: int, receiver: int) -> float:
        if not flight.apex_measured:
            self.peaks.append(flight.peak)
        self.catches += 1
        qualifying_height = flight.peak > APEX_TARGET_M
        self.catches_above_target += int(qualifying_height)
        flight.owner, flight.source = side, None
        flight.caught = True
        flight.hold_seconds = 0.0
        flight.holding_side = None
        if self.phase == 1:
            self.catch_streak = self.catch_streak + 1 if qualifying_height else 0
            self.longest_catch_streak = max(self.longest_catch_streak, self.catch_streak)
            return 0.0
        if side != receiver:
            flight.last_cross_catch_time = None
            return -0.35

        self.cross_catches += 1
        flight.last_cross_catch_time = self.data.time
        rhythm = 0.0
        if self.phase == 3 and self.last_cross_catch is not None:
            previous_side, previous_time = self.last_cross_catch
            if previous_side != side:
                interval = self.data.time - previous_time
                rhythm = 0.20 * float(np.exp(-0.5 * ((interval - 0.25) / 0.10) ** 2))
        self.last_cross_catch = (side, self.data.time)
        return 1.0 + rhythm

    def _air_reward(self, support: list[int | None]) -> float:
        # Give credit for staggered airborne participation, with clearance measured
        # continuously even before two spheres make physical contact.
        airborne = sum(
            flight.source is not None and side is None
            for flight, side in zip(self.flights, support)
        )
        desired_distance = 2.0 * self.ball_radius + 0.035
        proximity = sum(
            max(0.0, 1.0 - np.linalg.norm(self.ball_positions[a] - self.ball_positions[b])
                / desired_distance) ** 2
            for a, b in self.ball_pairs
        )
        return 0.025 * max(0, airborne - 1) - 0.30 * proximity

    def _update_streaks(self, support: list[int | None], air_collision: bool) -> None:
        held = any(
            flight.caught and flight.source is None and side == flight.owner and side is not None
            for flight, side in zip(self.flights, support)
        )
        self.holding_steps = self.holding_steps + 1 if held else 0
        self.longest_hold_steps = max(self.longest_hold_steps, self.holding_steps)
        self.air_collision_steps += int(air_collision)
        if self.phase == 3:
            active_cascade = not self.dropped and not air_collision and all(
                flight.last_cross_catch_time is not None
                and self.data.time - flight.last_cross_catch_time <= MAX_CATCH_GAP_SECONDS
                for flight in self.flights
            )
            self.cascade_steps = self.cascade_steps + 1 if active_cascade else 0
            self.longest_cascade_steps = max(self.longest_cascade_steps, self.cascade_steps)

    def _observation(self) -> np.ndarray:
        ball_state = np.zeros((3, 6), dtype=np.float32)
        for i in range(self.active_ball_count):
            ball_state[i, :3] = self.ball_positions[i]
            ball_state[i, 3:] = self.ball_velocities[i]
        return np.concatenate(
            (self.data.qpos[self.arm_qpos], self.data.qvel[self.arm_dofs], ball_state.ravel())
        ).astype(np.float32)

    def _info(self) -> dict:
        return {
            "seed": self.np_random_seed,
            "steps": self.elapsed_steps,
            "dropped": self.dropped,
            "peak_height_m": max(self.peaks, default=None),
            "landing_error_m": self.landing_errors[-1] if self.landing_errors else None,
            "peak_sum_m": sum(self.peaks),
            "peak_count": len(self.peaks),
            "landing_error_sum_m": sum(self.landing_errors),
            "landing_count": len(self.landing_errors),
            "throws": self.throws,
            "catches": self.catches,
            "catches_above_target": self.catches_above_target,
            "cross_catches": self.cross_catches,
            "longest_catch_streak": self.longest_catch_streak,
            "catch_hold_steps": self.longest_hold_steps,
            "cascade_steps": self.longest_cascade_steps,
            "air_collision_steps": self.air_collision_steps,
        }


gym.register(id=ENV_ID, entry_point=JugglingEnv)
