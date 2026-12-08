"""MuJoCo environment shared by the three juggling curriculum phases."""

from dataclasses import dataclass
from itertools import combinations
import os
from pathlib import Path
import time

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

if __package__ == "src.envs":
    from ..controllers.single_ball_prior import SingleBallPrior
    from ..controllers.realism import VISION_LEVELS, realism_options
    from ..controllers.cascade_controller import CascadeController, FEEDER_PATTERN, PHASE3_PATTERN, STARTUP_MODES, predict_landing
    from ..controllers.g1_kinematics import CAMERAS, G1Kinematics, MODEL_PATH, WORKSPACE, front_camera
else:
    from controllers.single_ball_prior import SingleBallPrior
    from controllers.realism import VISION_LEVELS, realism_options
    from controllers.cascade_controller import CascadeController, FEEDER_PATTERN, PHASE3_PATTERN, STARTUP_MODES, predict_landing
    from controllers.g1_kinematics import CAMERAS, G1Kinematics, MODEL_PATH, WORKSPACE, front_camera


ENV_ID = "ThreeBallJuggling-v1"
PHASES = (1, 2, 3)
EPISODE_STEPS = 500
FRAME_SKIP = 10
APEX_TARGET_M = 0.60
Z_BASE = 0.922
PHASE1_EVAL_APEX_Z = Z_BASE + 0.28
PHASE1_DROP_Z = 0.72
PHASE2_RESET_POSITION_NOISE_M = 0.02
PHASE2_RESET_VELOCITY_NOISE_MPS = 0.05
PHASE3_INITIAL_XY_NOISE_M = 0.0003
FEEDER_PALM_REPEATABILITY_M = 0.00003
PHASE3_AIR_COLLISION_REWARD = -5.0
RESIDUAL_LIMIT_M = 0.05
RESIDUAL_L2_WEIGHT = 0.1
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
    touch_rewarded: bool = False
    last_cross_catch_time: float | None = None


class JugglingEnv(gym.Env):
    """Use the same two-palm residual action space throughout the curriculum."""

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self, phase: int = 1, frame_skip: int = FRAME_SKIP,
        max_episode_steps: int = EPISODE_STEPS, render_mode: str | None = None,
        startup_mode: str = "steady", motor_profile: str = "ideal", camera: str = "obs_front",
        realism_level: str | None = None, realism_effects: tuple[str, ...] | None = None,
        use_estimator: bool | None = None, controller_mode: str = "legacy",
        vision_hardening: tuple[str, ...] | None = None,
    ):
        super().__init__()
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")
        if frame_skip < 1 or max_episode_steps < 1:
            raise ValueError("frame_skip and max_episode_steps must be positive")
        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render mode {render_mode}")
        startup, motor, settings, effects = realism_options(realism_level, realism_effects)
        vision_settings = VISION_LEVELS.get(realism_level)
        if use_estimator is not None and vision_settings is None:
            raise ValueError("The estimator switch requires an L3 vision preset")
        if realism_level is not None:
            if phase != 3:
                raise ValueError("Realism presets require Phase 3")
            startup_mode, motor_profile = startup, motor
        if startup_mode not in STARTUP_MODES or (phase != 3 and startup_mode != "steady"):
            raise ValueError("Feeder startup is available only in Phase 3")
        if controller_mode != "legacy" and phase != 3:
            raise ValueError("Controller modes require Phase 3")
        self.startup_mode = startup_mode
        if camera not in CAMERAS:
            raise ValueError(f"Unknown camera: {camera}")
        self.camera = camera
        self.render_mode = render_mode
        self.viewer = None
        self.hud_font = None
        self.phase = phase
        self.active_ball_count = 3 if phase == 3 else 1
        self.controlled_arms = 1 if phase == 1 else 2
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep

        self.kin = G1Kinematics(self.model, self.data, motor_profile)
        pattern = FEEDER_PATTERN if startup_mode == "feeder" else PHASE3_PATTERN
        self.cascade_prior = (
            CascadeController(self.kin, pattern=pattern, startup_mode=startup_mode,
                              l2_settings=settings, effects=effects,
                              vision_settings=vision_settings, use_estimator=use_estimator is not False,
                              controller_mode=controller_mode, vision_hardening=vision_hardening)
            if self.phase == 3 else None
        )
        self.arm_qpos = np.concatenate([p.qpos for p in self.kin.palms])
        self.arm_dofs = np.concatenate([p.dofs for p in self.kin.palms])
        self.arm_actuators = np.concatenate([p.motors for p in self.kin.palms])
        self.torque_limits = self.model.actuator_forcerange[self.arm_actuators, 1]
        self.cup_sites = [p.site for p in self.kin.palms]
        self.cup_geoms = self.kin.contacts
        self.control_zero = np.zeros(3)
        self.control_rotation = np.eye(3)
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
        self.floor_geom = self.model.geom("floor").id
        self.ball_radius = float(self.model.geom_size[self.ball_geom_ids[0], 0])
        self.gravity = -float(self.model.opt.gravity[2])
        self.ball_pairs = tuple(combinations(range(self.active_ball_count), 2))

        self.contact_force = np.zeros(6)
        self.action_space = spaces.Box(-RESIDUAL_LIMIT_M, RESIDUAL_LIMIT_M, (6,), np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(2 * len(self.arm_qpos) + 18 + 2,), dtype=np.float32
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.cascade_prior is not None:
            # Horizontal scatter preserves the prescribed ballistic ages and arrival spacing.
            scatter = (
                FEEDER_PALM_REPEATABILITY_M if self.startup_mode == "feeder" else PHASE3_INITIAL_XY_NOISE_M
            )
            if self.cascade_prior.disturbance is not None:
                scatter = self.cascade_prior.disturbance.scatter(scatter)
            xy_offsets = self.np_random.uniform(-scatter, scatter, size=(3, 2))
            self.cascade_prior.reset(xy_offsets, rng=self.np_random)
            self.flights = [
                BallFlight(peak=float(position[2])) for position in self.ball_positions
            ]
            self.flights[0].owner = 0
            if self.startup_mode == "feeder":
                self.flights[1].owner = 1
            for ball, flight in self.cascade_prior.flights.items():
                position, velocity = self.ball_positions[ball], self.ball_velocities[ball]
                self.flights[ball].source = 1 - flight.receiver
                self.flights[ball].peak = float(position[2] + velocity[2]**2 / (2.0 * self.gravity))
        else:
            self._reset_single_ball()
        self.home_cups = self.data.site_xpos[self.cup_sites].copy()
        self.home_angles = self.data.qpos[self.arm_qpos].copy()
        if self.cascade_prior is None:
            self.priors = [
                SingleBallPrior(
                    self.home_cups[side], self.gravity, Z_BASE,
                    destination=self.home_cups[1 - side] if self.phase == 2 else None,
                )
                for side in range(self.controlled_arms)
            ]

        self.elapsed_steps = 0
        self.throws = self.active_ball_count - 1 if self.startup_mode == "steady" else 0
        self.catches = 0
        self.cross_catches = 0
        self.catches_above_target = 0
        self.catch_streak = self.longest_catch_streak = 0
        self.holding_steps = self.longest_hold_steps = 0
        self.qualified_touches = 0
        self.cascade_steps = self.longest_cascade_steps = 0
        self.air_collision_steps = 0
        self.peaks: list[float] = []
        self.landing_errors: list[float] = []
        self.previous_positions = np.array(self.ball_positions)
        self.previous_cups = self.home_cups.copy()
        self.last_cross_catch: tuple[int, float] | None = None
        self.dropped = False
        self.dropped_balls = set()
        self.continuous_time = 0.0
        self.episode_done = False
        self.support_times = [None, None]
        self.ball_support: list[int | None] = [None] * self.active_ball_count
        self.last_render_time = -np.inf
        self.render_deadline = None
        if self.render_mode == "human":
            self.render()
        return self._observation(), self._info()

    def _reset_single_ball(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.kin.enable_balls(self.active_ball_count)
        for palm, target in zip(self.kin.palms, WORKSPACE):
            self.kin.place(palm, target)
        position = self.data.site_xpos[self.cup_sites[0]].copy()
        position[2] += 0.002
        if self.phase == 2:
            position += self.np_random.uniform(
                -PHASE2_RESET_POSITION_NOISE_M, PHASE2_RESET_POSITION_NOISE_M, size=3,
            )
            self.ball_velocities[0][:] = self.np_random.uniform(
                -PHASE2_RESET_VELOCITY_NOISE_MPS, PHASE2_RESET_VELOCITY_NOISE_MPS, size=3,
            )
        else:
            position[:2] += self.np_random.uniform(-0.009, 0.009, size=2)
        self.ball_positions[0][:] = position
        self.flights = [BallFlight(owner=0, peak=float(position[2]))]
        mujoco.mj_forward(self.model, self.data)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError(f"action must contain {self.action_space.shape[0]} finite values")
        residuals = np.clip(action, -RESIDUAL_LIMIT_M, RESIDUAL_LIMIT_M).reshape(2, 3)
        if self.phase == 1:
            return self._step_residual(residuals[0])

        event_reward = 0.0
        shaping = collision_cost = effort_cost = 0.0
        for _ in range(self.frame_skip):
            if self.cascade_prior is None:
                references, targets = self._control_both_palms(residuals)
            else:
                descending = self.cascade_prior.descending()
                references, targets = self.cascade_prior.command(residuals)
            torque = self.data.ctrl[self.arm_actuators]
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)

            if self.cascade_prior is not None:
                self.cascade_prior.update_vision()
            support, dropped, air_collision, unwanted_force = self._contacts()
            self.ball_support = support
            self.dropped |= dropped
            if air_collision:
                break
            if self.cascade_prior is not None:
                self.cascade_prior.observe_contacts(descending)
            if not self.dropped:
                self.continuous_time = self.data.time
            for arm in range(2):
                if arm in support:
                    if self.support_times[arm] is None:
                        self.support_times[arm] = self.data.time
                else:
                    self.support_times[arm] = None
            collision_cost += unwanted_force / 100.0
            effort_cost += float(np.mean(np.square(torque / self.torque_limits)))

            cups = self.data.site_xpos[self.cup_sites]
            for i, side in enumerate(support):
                event, flight_shaping = self._update_ball(i, side, cups)
                event_reward += event
                shaping += flight_shaping
            if self.phase == 3:
                shaping += self._air_reward(support)
            self.previous_positions[:] = self.ball_positions
            self.previous_cups[:] = cups
            if self.cascade_prior is not None and self.cascade_prior.limit_risk():
                self.cascade_prior.limit_stopped = True
                break
            if self.dropped:
                self.catch_streak = 0
                break

        self.elapsed_steps += 1
        self._update_streaks(support, air_collision)
        shaping -= 0.10 * collision_cost + 0.025 * effort_cost
        limit_stopped = self.cascade_prior is not None and self.cascade_prior.limit_stopped
        terminated = self.dropped or air_collision or limit_stopped
        truncated = not terminated and self.elapsed_steps >= self.max_episode_steps
        reward = PHASE3_AIR_COLLISION_REWARD if air_collision else event_reward + shaping / self.frame_skip
        info = self._info()
        if limit_stopped:
            info["safety_stop"] = True
        info["prior_target_xyz_m"] = references
        info["target_xyz_m"] = targets
        info["unwanted_contact_cost"] = collision_cost / self.frame_skip
        info["torque_cost"] = effort_cost / self.frame_skip
        self.episode_done = terminated or truncated
        if self.render_mode == "human":
            self.render()
        return self._observation(), float(reward), terminated, truncated, info

    def get_prior_action(self, obs: np.ndarray) -> np.ndarray:
        """Return the left-palm reference for a raw Phase 1 observation."""
        if self.phase != 1:
            raise ValueError("The single-ball prior is available in Phase 1")
        start = 2 * len(self.arm_qpos)
        position, velocity = obs[start:start + 6].reshape(2, 3)
        return self.priors[0].reference(self.data.time, position, velocity, self.support_times[0])[0]

    def _step_residual(self, residual: np.ndarray):
        reward = -RESIDUAL_L2_WEIGHT * float(residual @ residual)
        for _ in range(self.frame_skip):
            descending = self.ball_velocities[0][2] < 0.0
            reference, target = self._control_residual(residual)
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)

            support, self.dropped, _, _ = self._contacts()
            self.ball_support = support
            if self.dropped:
                reward -= 5.0
                self.catch_streak = 0
                break
            self.continuous_time = self.data.time
            if support[0] is None:
                self.support_times[0] = None
            elif self.support_times[0] is None:
                self.support_times[0] = self.data.time

            cups = self.data.site_xpos[self.cup_sites]
            event, _ = self._update_ball(0, support[0], cups, descending=descending)
            reward += event
            self.previous_positions[0] = self.ball_positions[0]
            self.previous_cups[:] = cups

        self.elapsed_steps += 1
        self._update_streaks(support, False)
        truncated = not self.dropped and self.elapsed_steps >= self.max_episode_steps
        self.episode_done = self.dropped or truncated
        info = self._info()
        info["prior_target_xyz_m"] = np.vstack((reference, self.home_cups[1]))
        info["target_xyz_m"] = np.vstack((target, self.home_cups[1]))
        if self.render_mode == "human":
            self.render()
        return self._observation(), reward, self.dropped, truncated, info

    def _command_prior(self, arm: int, ball: int | None, residual: np.ndarray):
        palm = self.kin.palms[arm]
        prior = self.priors[arm]
        now, held_since = self.data.time, self.support_times[arm]
        prior.update(now, self.data.site_xpos[palm.site], self.kin.palm_velocity(palm), held_since)
        position = self.ball_positions[ball] if ball is not None else self.home_cups[arm]
        velocity = self.ball_velocities[ball] if ball is not None else self.control_zero
        reference, speed, acceleration, finger_phase, progress = prior.reference(
            now, position, velocity, held_since, track=True,
        )
        target = reference + residual
        self.kin.fingers(palm, finger_phase, progress)
        self.kin.qacc[palm.dofs] = self.kin.cartesian_acceleration(
            palm, target, self.control_rotation, speed, self.control_zero,
            acceleration, self.control_zero,
            compliant=held_since is not None and now - held_since < 0.025,
        )
        return reference, target

    def _control_residual(self, residual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        right = self.kin.palms[1]
        self.kin.qacc[:] = 0.0
        reference, target = self._command_prior(0, 0, residual)
        self.kin.qacc[right.dofs] = 175.0 * (
            self.home_angles[7:] - self.data.qpos[right.qpos]
        ) - 25.0 * self.data.qvel[right.dofs]
        self.kin.fingers(right, "rest")
        self.kin.write_arm_torques()
        return reference, target

    def _incoming_ball(self, arm: int) -> int | None:
        if arm in self.ball_support:
            return self.ball_support.index(arm)

        earliest = (np.inf, None)
        for ball, flight in enumerate(self.flights):
            velocity = self.ball_velocities[ball]
            if (
                ball in self.dropped_balls or self.ball_support[ball] is not None
                or flight.source != 1 - arm or velocity[2] >= 0.0
            ):
                continue
            position = self.ball_positions[ball]
            forecast = predict_landing(position, velocity, self.home_cups[arm, 2], self.gravity)
            if forecast is not None and forecast[1] < earliest[0]:
                earliest = (forecast[1], ball)
            elif forecast is None and np.linalg.norm(position - self.home_cups[arm]) < 0.10:
                earliest = (0.0, ball)
        return earliest[1]

    def _control_both_palms(self, residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.kin.qacc[:] = 0.0
        references, targets = zip(*(
            self._command_prior(arm, self._incoming_ball(arm), residual)
            for arm, residual in enumerate(residuals)
        ))
        self.kin.write_arm_torques()
        return np.array(references), np.array(targets)

    def render(self):
        if self.render_mode != "human":
            return
        if self.viewer is None:
            from mujoco import viewer

            self.viewer = viewer.launch_passive(
                self.model, self.data, show_right_ui=False,
            )
            front_camera(self.viewer, self.model, self.camera)
            try:
                from PIL import ImageFont

                font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
                self.hud_font = ImageFont.truetype(str(font_path), 17)
            except (ImportError, OSError):
                self.hud_font = None
        if not self.viewer.is_running():
            return
        if self.render_deadline is None:
            self.render_deadline = time.perf_counter() - self.data.time
        if self.data.time - self.last_render_time >= 1.0 / self.metadata["render_fps"] or self.episode_done:
            self._render_hud()
            self.viewer.sync(state_only=True)
            self.last_render_time = self.data.time
        time.sleep(max(0.0, self.render_deadline + self.data.time - time.perf_counter()))

    def _render_hud(self):
        balls = self.active_ball_count - len(self.dropped_balls)
        view = self.viewer.viewport
        if self.hud_font is None or view is None or view.width < 435 or view.height < 56:
            self.viewer.clear_images()
            self.viewer.set_texts((
                None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                f"Phase {self.phase} | BALLS | CATCHES | CONTINUOUS",
                f"{balls} | {self.catches} | {self.continuous_time:.2f} s",
            ))
            return
        from PIL import Image, ImageDraw

        self.viewer.clear_texts()
        width, height = 420, 32
        image = Image.new("RGB", (width, height), (21, 29, 42))
        label = (f"Phase {self.phase}  |  场上球数 {balls}  |  有效接回 {self.catches}  |  "
                 f"连续保持时间 {self.continuous_time:.1f} s")
        ImageDraw.Draw(image).text((9, 4), label, fill=(240, 244, 250), font=self.hud_font)
        rect = mujoco.MjrRect(view.left + 8, view.bottom + view.height - height - 8, width, height)
        self.viewer.set_images((rect, np.asarray(image)))

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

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
                if other == self.floor_geom:
                    self.dropped_balls.add(ball)
                    dropped = True
            elif first in self.ball_geom_ids or second in self.ball_geom_ids:
                continue  # Contact between parked balls and their fixed tray.
            mujoco.mj_contactForce(self.model, self.data, i, self.contact_force)
            forbidden_force += max(0.0, float(self.contact_force[0]))
        if self.phase == 1 and self.ball_positions[0][2] < PHASE1_DROP_Z:
            self.dropped_balls.add(0)
            dropped = True
        feeder_support = (
            self.cascade_prior is not None and self.cascade_prior.feeder is not None
            and self.cascade_prior.feeder.supports_ball()
        )
        air_collision = any(
            not (feeder_support and 2 in (a, b))
            and support[a] is None and support[b] is None
            and a not in self.dropped_balls and b not in self.dropped_balls
            for a, b in ball_contacts
        )
        return support, dropped, air_collision, forbidden_force

    def _update_ball(
        self, i: int, side: int | None, cups: np.ndarray, *, descending: bool = False,
    ) -> tuple[float, float]:
        flight = self.flights[i]
        position = self.ball_positions[i]
        velocity = self.ball_velocities[i]
        ball_z = float(position[2])
        event_reward = 0.0
        if flight.source is None:
            if side is not None:
                flight.owner = side
                flight.peak = ball_z
            if side is not None or flight.owner is None:
                return 0.0, 0.0
            if self.phase == 1:
                launch = self.priors[0].throw
                if (
                    launch is None or self.data.time < launch.start
                    or self.data.time >= self.priors[0].recover.end
                    or velocity[2] <= 0.85 or ball_z < cups[flight.owner, 2] - 0.025
                ):
                    return 0.0, 0.0
                flight.peak = ball_z
            elif velocity[2] <= 0.25 or ball_z - cups[flight.owner, 2] <= self.ball_radius:
                return 0.0, 0.0
            flight.source = flight.owner
            flight.caught = flight.apex_measured = flight.landing_measured = False
            flight.touch_rewarded = False
            self.throws += 1

        receiver = 0 if self.phase == 1 else 1 - flight.source
        previous_delta = self.previous_positions[i] - self.previous_cups[receiver]
        delta = position - cups[receiver]
        if not flight.apex_measured and ball_z > flight.peak:
            if self.phase != 1:
                old_peak = flight.peak
                event_reward += 0.2 * (ball_z - old_peak) + 5.0 * (
                    max(0.0, ball_z - APEX_TARGET_M) - max(0.0, old_peak - APEX_TARGET_M)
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
        shaping = 0.0
        if self.phase == 1:
            if (
                side == 0 and descending and flight.peak > PHASE1_EVAL_APEX_Z
                and not flight.touch_rewarded
            ):
                flight.touch_rewarded = True
                self.qualified_touches += 1
                event_reward += 10.0
        elif side is None and velocity[2] < 0.0 and delta[2] > 0.0:
            t_impact = (
                velocity[2] + np.sqrt(velocity[2] ** 2 + 2.0 * self.gravity * delta[2])
            ) / self.gravity
            error = np.linalg.norm(delta[:2] + t_impact * velocity[:2])
            shaping = 0.04 * np.exp(-0.5 * (error / 0.07) ** 2)

        if side is None or ball_z >= cups[side, 2] + 0.014 or self._relative_speed(i, side, cups) >= 0.18:
            flight.holding_side = None
            flight.hold_seconds = 0.0
            return event_reward, shaping
        if side != flight.holding_side:
            flight.hold_seconds = 0.0
            flight.holding_side = side
        flight.hold_seconds += self.dt
        if flight.hold_seconds >= CATCH_HOLD_SECONDS:
            event_reward += self._record_catch(flight, side, receiver)
        return event_reward, shaping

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
        if self.phase in (1, 2):
            qualifies = flight.peak >= PHASE1_EVAL_APEX_Z and side == receiver
            self.catch_streak = self.catch_streak + 1 if qualifies else 0
            self.longest_catch_streak = max(self.longest_catch_streak, self.catch_streak)
        else:
            qualifies = flight.peak > APEX_TARGET_M and side == receiver
        self.catches_above_target += int(qualifies)
        flight.owner, flight.source = side, None
        flight.caught = True
        flight.hold_seconds = 0.0
        flight.holding_side = None
        if self.phase == 1:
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

    def _landing_preview(self) -> np.ndarray | None:
        if self.cascade_prior is not None and self.cascade_prior.vision is not None:
            candidates = (
                predict_landing(self.cascade_prior.sensed_position(ball), self.cascade_prior.sensed_velocity(ball),
                                Z_BASE, self.gravity)
                for ball in self.cascade_prior.flights
            )
            earliest = min((value for value in candidates if value is not None),
                           key=lambda value: value[1], default=None)
            return None if earliest is None else earliest[0][:2]
        best = None
        earliest = np.inf
        for i, flight in enumerate(self.flights):
            if self.ball_support[i] is not None or i in self.dropped_balls:
                continue
            if (
                i == 2 and self.startup_mode == "feeder" and not self.cascade_prior.feeder.released
            ):
                continue
            velocity = self.ball_velocities[i]
            if flight.source is None and velocity[2] >= 0.0:
                continue
            prediction = predict_landing(self.ball_positions[i], velocity, Z_BASE, self.gravity)
            if prediction is not None:
                landing, remaining = prediction
                if remaining < earliest:
                    best = landing[:2]
                    earliest = remaining
        return best

    def _observation(self) -> np.ndarray:
        if self.cascade_prior is not None and self.cascade_prior.vision is not None:
            vision = self.cascade_prior.vision
            q = self.data.qpos[self.arm_qpos] + self.kin.sensor_angle_error[self.arm_dofs]
            dq = self.data.qvel[self.arm_dofs] + self.kin.sensor_velocity_error[self.arm_dofs]
            goal = self._landing_preview()
            preview = np.zeros(2) if goal is None else goal
            return np.concatenate((q, dq, np.column_stack((vision.positions, vision.velocities)).ravel(),
                                   preview)).astype(np.float32)
        ball_state = np.zeros((3, 6), dtype=np.float32)
        for i in range(self.active_ball_count):
            ball_state[i, :3] = self.ball_positions[i]
            ball_state[i, 3:] = self.ball_velocities[i]
        preview = self._landing_preview()
        landing_xy = np.zeros(2) if preview is None else preview
        return np.concatenate((
            self.data.qpos[self.arm_qpos], self.data.qvel[self.arm_dofs], ball_state.ravel(), landing_xy
        )).astype(np.float32)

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
            "qualified_touches": self.qualified_touches,
            "cross_catches": self.cross_catches,
            "longest_catch_streak": self.longest_catch_streak,
            "catch_hold_steps": self.longest_hold_steps,
            "cascade_steps": self.longest_cascade_steps,
            "air_collision_steps": self.air_collision_steps,
        }


gym.register(id=ENV_ID, entry_point=JugglingEnv)
