"""Phase 3 & 4: Complete B2-W + G1 Centaur environment supporting Mode A/B and v2.0 5-level realism."""

from __future__ import annotations

from collections import deque
from itertools import combinations
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from centaur_b2w.build_centaur_xml import OUT_XML, set_standing_qpos
from centaur_b2w.centaur_kinematics import B2W_LEGS, CentaurKinematics
from centaur_b2w.lower_body_controller import B2WLowerBodyController, LowerBodyConfig
from centaur_b2w.upper_body_adapter import CentaurCascadeAdapter, V2_NOM_TORSO_POS, load_v2_unified_config
from src.controllers.cascade_controller import R023_PATTERN
from src.controllers.realism import VISION_LEVELS, realism_options
from src.envs.juggling_env import (
    BallFlight,
    CATCH_HOLD_SECONDS,
    EPISODE_STEPS,
    FEEDER_PALM_REPEATABILITY_M,
    FRAME_SKIP,
    MAX_CATCH_GAP_SECONDS,
)


CENTAUR_MODEL_PATH = OUT_XML


class CentaurJugglingEnv(gym.Env):
    """Centaur B2-W + G1 3-ball cascade environment with 0.8 s settle and 5-level realism."""

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        *,
        realism_level: str = "l1_showcase",
        realism_effects: tuple[str, ...] | None = None,
        lower_mode: str = "A",
        max_episode_steps: int = EPISODE_STEPS,
        settle_seconds: float = 0.8,
        frame_skip: int = FRAME_SKIP,
        recovery_config: dict | None = None,
        lower_config: LowerBodyConfig | None = None,
        chase_deadband_m: float = 0.032,
        chase_gain: float = 0.90,
        render_mode: str | None = None,
        camera: str = "obs_lab_34",
        world_x_drift_accel: float = 0.0,
        world_x_target_shift: float = 0.0,
        target_shift_ramp_s: float = 5.0,
        drift_start_s: float = 2.5,
        push_time_s: float | None = None,
        push_dur_s: float = 0.20,
        push_force_x: float = 0.0,
    ) -> None:
        super().__init__()
        if lower_mode not in ("A", "B"):
            raise ValueError(f"Unknown lower_mode: {lower_mode}")
        _, motor, l2_settings, effects = realism_options(realism_level, realism_effects)
        vision_settings = VISION_LEVELS.get(realism_level)
        self.realism_level = realism_level
        self.lower_mode = lower_mode
        self.max_episode_steps = max_episode_steps
        self.settle_seconds = settle_seconds
        self.frame_skip = frame_skip
        self.chase_deadband_m = chase_deadband_m
        self.chase_gain = chase_gain
        self.render_mode = render_mode
        self.camera = camera
        self.world_x_drift_accel = float(world_x_drift_accel)
        self.world_x_target_shift = float(world_x_target_shift)
        self.target_shift_ramp_s = float(target_shift_ramp_s)
        self.drift_start_s = float(drift_start_s)
        self.push_time_s = push_time_s
        self.push_dur_s = float(push_dur_s)
        self.push_force_x = float(push_force_x)

        self.model = mujoco.MjModel.from_xml_path(str(CENTAUR_MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)

        self.kin = CentaurKinematics(self.model, self.data, motor_profile="realistic")
        self.lower = B2WLowerBodyController(self.kin, config=lower_config)
        cfg = load_v2_unified_config() if recovery_config is None else recovery_config
        self.adapter = CentaurCascadeAdapter(
            self.kin,
            l2_settings=l2_settings,
            effects=effects,
            vision_settings=vision_settings,
            use_estimator=True,
            recovery_config=cfg,
        )

        # Actuator / sensor indices via name
        self.arm_qpos = np.concatenate([p.qpos for p in self.kin.palms])
        self.arm_dofs = np.concatenate([p.dofs for p in self.kin.palms])
        self.arm_acts = np.concatenate([p.motors for p in self.kin.palms])
        self.arm_ratings = self.model.actuator_forcerange[self.arm_acts, 1].copy()
        self.wrist_acts = np.concatenate([p.motors[-3:] for p in self.kin.palms])
        self.wrist_ratings = self.model.actuator_forcerange[self.wrist_acts, 1].copy()
        self.b2w_all_acts = np.concatenate([self.lower.all_leg_acts, self.lower.all_wheel_acts])
        self.b2w_ratings = self.model.actuator_forcerange[self.b2w_all_acts, 1].copy()

        self.ball_geom_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"ball_{i}_geom") for i in range(3)]
        self.ball_body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"ball_{i}") for i in range(3)]
        self.ball_positions = [self.data.joint(f"ball_{i}_free").qpos[:3] for i in range(3)]
        self.ball_velocities = [self.data.joint(f"ball_{i}_free").qvel[:3] for i in range(3)]
        self.cup_sites = [p.site for p in self.kin.palms]
        self.floor_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.ball_radius = float(self.model.geom_size[self.ball_geom_ids[0], 0])
        self.gravity = float(-self.model.opt.gravity[2])
        self.ball_pairs = tuple(combinations(range(3), 2))
        self.hand_geoms = self.kin.contacts

        # Optional L2 comm delay queue for B2-W lower-body actuators (strict fairness with G1)
        self.l2_settings = l2_settings
        self.effects = effects
        self._b2w_delay_queue: deque = deque()
        self._b2w_delay_received = np.zeros(len(self.b2w_all_acts))
        self._b2w_tick = 0
        self._b2w_delay_rng = None

        self.action_space = spaces.Box(-0.05, 0.05, (6,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (48,), np.float32)
        self.viewer = None

    def _run_settle_phase(self) -> None:
        set_standing_qpos(self.model, self.data)
        d = self.data
        # Place palms in initial ready pose and balls parked safely outside
        p_torso = d.xpos[self.kin.torso_body_id].copy()
        delta = p_torso - V2_NOM_TORSO_POS
        for i, palm in enumerate(self.kin.palms):
            self.kin.place(palm, R023_PATTERN.catch[i] + delta)
        for bi in range(3):
            badr = self.model.joint(f"ball_{bi}_free").qposadr[0]
            d.qpos[badr : badr + 3] = [4.0 + 0.3 * bi, 0.0, 0.5]
            d.qvel[self.model.joint(f"ball_{bi}_free").dofadr[0] : self.model.joint(f"ball_{bi}_free").dofadr[0] + 6] = 0.0
            self.model.body_gravcomp[self.ball_body_ids[bi]] = 1.0
            self.model.geom_contype[self.ball_geom_ids[bi]] = 0
            self.model.geom_conaffinity[self.ball_geom_ids[bi]] = 0
        mujoco.mj_forward(self.model, d)
        self.adapter.anchor_feeder_to_torso()
        self.lower.reset()
        self.adapter.a_torso_lp[:] = 0.0
        self.adapter.alpha_torso_lp[:] = 0.0
        self.adapter.base_qacc_lp[:] = 0.0
        self.adapter.v_torso_lp[:] = 0.0

        arm_qref = d.qpos[self.arm_qpos].copy()
        arm_limits = self.model.actuator_forcerange[self.arm_acts]
        n_settle = int(round(self.settle_seconds / self.dt))
        for _ in range(n_settle):
            tau_arm = d.qfrc_bias[self.arm_dofs] + 320.0 * (arm_qref - d.qpos[self.arm_qpos]) - 24.0 * d.qvel[self.arm_dofs]
            d.ctrl[self.arm_acts] = np.clip(tau_arm, arm_limits[:, 0], arm_limits[:, 1])
            self.lower.step_control(mode="A")
            mujoco.mj_step(self.model, d)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.adapter.disturbance is not None:
            self.adapter.disturbance.restore_plant()
        self._run_settle_phase()

        # Re-anchor park X and initialize chase goal to settled trunk
        st = self.lower.get_trunk_state()
        self.lower.reset(x_anchor=st["x"], yaw_anchor=st["yaw"])
        self.x_origin = st["x"]
        self.z_origin = st["z"]
        self.chase_goal_x = st["x"]

        scatter = FEEDER_PALM_REPEATABILITY_M
        if self.adapter.disturbance is not None:
            scatter = self.adapter.disturbance.scatter(scatter)
        xy_offsets = self.np_random.uniform(-scatter, scatter, size=(3, 2))
        self.adapter.reset(xy_offsets, rng=self.np_random)

        if self.l2_settings is not None and "delay" in self.effects:
            self._b2w_delay_rng = np.random.default_rng(int(self.np_random.integers(0, 2**63)) ^ 0xA5A55A5A)
        else:
            self._b2w_delay_rng = None
        self._b2w_delay_queue.clear()
        self._b2w_delay_received = self.data.ctrl[self.b2w_all_acts].copy()
        self._b2w_tick = 0

        self.elapsed_steps = 0
        self.dropped = False
        self.air_collision = False
        self.air_collision_steps = 0
        self.cascade_steps = 0
        self.longest_cascade_steps = 0
        self.ball_support: list[int | None] = [None, None, None]
        self.ball_flights = [BallFlight(peak=float(p[2])) for p in self.ball_positions]
        self.ball_flights[0].owner = 0
        self.ball_flights[1].owner = 1
        self.previous_cups = self.data.site_xpos[self.cup_sites].copy()
        self.env_catches = 0
        self.env_cross_catches = 0
        self.env_throws = 0

        # Telemetry extrema
        self.wrist_peak = 0.0
        self.arm_min_margin = float("inf")
        self.max_roll_deg = 0.0
        self.max_pitch_deg = 0.0
        self.max_z_drift_cm = 0.0
        self.max_x_disp_cm = 0.0
        self.max_leg_torque_ratio = 0.0
        self.max_wheel_torque_ratio = 0.0
        self.last_ball_dx_bias = 0.0
        return self._observation(), self._info()

    def _apply_b2w_delay(self) -> None:
        if self._b2w_delay_rng is None or self.l2_settings is None:
            return
        cmd = self.data.ctrl[self.b2w_all_acts].copy()
        low, high = self.l2_settings.delay_steps
        if self.l2_settings.delay_prob >= 1.0 - 1e-12:
            due = self._b2w_tick + int(self._b2w_delay_rng.integers(low, high + 1))
        elif self.l2_settings.delay_prob <= 0.0 or self._b2w_delay_rng.random() >= self.l2_settings.delay_prob:
            due = self._b2w_tick
        else:
            due = self._b2w_tick + int(self._b2w_delay_rng.integers(low, high + 1))
        if self._b2w_delay_queue:
            due = max(due, self._b2w_delay_queue[-1][0])
        self._b2w_delay_queue.append((due, cmd))
        while self._b2w_delay_queue and self._b2w_delay_queue[0][0] <= self._b2w_tick:
            _, self._b2w_delay_received = self._b2w_delay_queue.popleft()
        self.data.ctrl[self.b2w_all_acts] = self._b2w_delay_received
        self._b2w_tick += 1

    def _relative_speed(self, i: int, side: int, cups: np.ndarray) -> float:
        spatial_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.cup_sites[side], spatial_velocity, 0)
        cup_velocity = spatial_velocity[3:] + np.cross(spatial_velocity[:3], self.ball_positions[i] - cups[side])
        return float(np.linalg.norm(self.ball_velocities[i] - cup_velocity))

    def _update_ball_flight(self, i: int, side: int | None, cups: np.ndarray) -> None:
        flight = self.ball_flights[i]
        position = self.ball_positions[i]
        velocity = self.ball_velocities[i]
        ball_z = float(position[2])
        if flight.source is None:
            if side is not None:
                flight.owner = side
                flight.peak = ball_z
            if side is not None or flight.owner is None:
                return
            if velocity[2] <= 0.25 or ball_z - cups[flight.owner, 2] <= self.ball_radius:
                return
            flight.source = flight.owner
            flight.caught = False
            self.env_throws += 1
        receiver = 1 - flight.source
        flight.peak = max(flight.peak, ball_z)
        if side is None or ball_z >= cups[side, 2] + 0.014 or self._relative_speed(i, side, cups) >= 0.18:
            flight.holding_side = None
            flight.hold_seconds = 0.0
            return
        if side != flight.holding_side:
            flight.hold_seconds = 0.0
            flight.holding_side = side
        flight.hold_seconds += self.dt
        if flight.hold_seconds >= CATCH_HOLD_SECONDS:
            self.env_catches += 1
            flight.owner, flight.source = side, None
            flight.caught = True
            flight.hold_seconds = 0.0
            flight.holding_side = None
            if side == receiver:
                self.env_cross_catches += 1
                flight.last_cross_catch_time = float(self.data.time)
            else:
                flight.last_cross_catch_time = None

    def _check_contacts(self) -> tuple[list[int | None], bool, bool]:
        support: list[int | None] = [None, None, None]
        dropped = False
        feeder_support = False
        for c in self.data.contact:
            if c.efc_address < 0:
                continue
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            for bi, bgeom in enumerate(self.ball_geom_ids):
                if g1 == bgeom or g2 == bgeom:
                    other = g2 if g1 == bgeom else g1
                    if other == self.floor_geom:
                        dropped = True
                    elif other in self.hand_geoms:
                        support[bi] = self.hand_geoms[other]
                    elif bi == 2 and other in self.adapter.feeder.support_geoms:
                        feeder_support = True
        air_collision = any(
            not (feeder_support and 2 in (a, b))
            and support[a] is None and support[b] is None
            and np.linalg.norm(self.ball_positions[a] - self.ball_positions[b]) < 2.0 * self.ball_radius - 0.001
            for a, b in self.ball_pairs
        )
        for bi in range(3):
            if float(self.ball_positions[bi][2]) < 0.25:
                dropped = True
        return support, dropped, air_collision

    def step(self, action):
        residuals = np.clip(np.asarray(action, dtype=np.float64), -0.05, 0.05).reshape(2, 3)
        support = list(self.ball_support)
        air_collision = False
        for _ in range(self.frame_skip):
            if abs(self.world_x_target_shift) > 0.0 and self.data.time >= self.drift_start_s:
                u = float(np.clip((self.data.time - self.drift_start_s) / max(1e-3, self.target_shift_ramp_s), 0.0, 1.0))
                self.adapter.world_x_aim_shift = self.world_x_target_shift * u
            else:
                self.adapter.world_x_aim_shift = 0.0
            descending = self.adapter.descending()
            self.adapter.command(residuals)

            if self.lower_mode == "B":
                goal_cand, dx_b = self.adapter.compute_chase_x_goal(
                    deadband_m=self.chase_deadband_m,
                    chase_gain=self.chase_gain,
                    x_origin=self.x_origin,
                )
                self.last_ball_dx_bias = dx_b
                if goal_cand is not None:
                    self.chase_goal_x = goal_cand
                l_info = self.lower.step_control(mode="B", x_goal=self.chase_goal_x)
                self.adapter.set_mode_b_reference(
                    self.lower.x_cmd - self.lower.x_park, self.lower.v_cmd, self.lower.a_cmd
                )
            else:
                self.last_ball_dx_bias = 0.0
                l_info = self.lower.step_control(mode="A")

            self._apply_b2w_delay()

            # Optional external push (Scenario 2b) or X drift wind on airborne balls (Scenario 2a)
            self.data.xfrc_applied[self.kin.b2w_trunk_id, :] = 0.0
            if self.push_time_s is not None and abs(self.push_force_x) > 0.0:
                if self.push_time_s <= self.data.time < self.push_time_s + self.push_dur_s:
                    self.data.xfrc_applied[self.kin.b2w_trunk_id, 0] = self.push_force_x
            if abs(self.world_x_drift_accel) > 0.0 and self.data.time >= self.drift_start_s:
                for bi in range(3):
                    self.data.xfrc_applied[self.ball_body_ids[bi], 0] = (
                        float(self.model.body_mass[self.ball_body_ids[bi]]) * self.world_x_drift_accel
                        if self.ball_support[bi] is None and not self.adapter.feeder.supports_ball()
                        else 0.0
                    )
            else:
                for bi in range(3):
                    self.data.xfrc_applied[self.ball_body_ids[bi], 0] = 0.0

            mujoco.mj_step(self.model, self.data)
            self.adapter.update_base_accel(self.data.qacc)
            mujoco.mj_forward(self.model, self.data)

            # Audit arm wrist torque ratio & joint margins
            w_ratio = float(np.max(np.abs(self.data.actuator_force[self.wrist_acts]) / self.wrist_ratings))
            self.wrist_peak = max(self.wrist_peak, w_ratio)
            for palm in self.kin.palms:
                q = self.data.qpos[palm.qpos]
                mrg = float(np.minimum(q - palm.limits[:, 0], palm.limits[:, 1] - q).min())
                self.arm_min_margin = min(self.arm_min_margin, mrg)
            self.max_roll_deg = max(self.max_roll_deg, abs(l_info["roll_deg"]))
            self.max_pitch_deg = max(self.max_pitch_deg, abs(l_info["pitch_deg"]))
            self.max_z_drift_cm = max(self.max_z_drift_cm, abs(l_info["z"] - self.z_origin) * 100.0)
            self.max_x_disp_cm = max(self.max_x_disp_cm, abs(l_info["x"] - self.x_origin) * 100.0)
            self.max_leg_torque_ratio = max(self.max_leg_torque_ratio, l_info["leg_torque_ratio_max"])
            self.max_wheel_torque_ratio = max(self.max_wheel_torque_ratio, l_info["wheel_torque_ratio_max"])

            self.adapter.update_vision()
            support, dropped, air_collision = self._check_contacts()
            self.ball_support = support
            self.dropped |= dropped
            self.air_collision |= air_collision
            if air_collision:
                self.air_collision_steps += 1
                break
            self.adapter.observe_contacts(descending)
            cups = self.data.site_xpos[self.cup_sites]
            for bi, s_idx in enumerate(support):
                self._update_ball_flight(bi, s_idx, cups)
            self.previous_cups[:] = cups
            if self.dropped:
                break

        self.elapsed_steps += 1
        active_cascade = (
            not self.dropped
            and not air_collision
            and all(
                f.last_cross_catch_time is not None
                and self.data.time - f.last_cross_catch_time <= MAX_CATCH_GAP_SECONDS
                for f in self.ball_flights
            )
        )
        self.cascade_steps = self.cascade_steps + 1 if active_cascade else 0
        self.longest_cascade_steps = max(self.longest_cascade_steps, self.cascade_steps)

        terminated = self.dropped or self.air_collision
        truncated = not terminated and self.elapsed_steps >= self.max_episode_steps
        return self._observation(), 0.0, terminated, truncated, self._info()

    def _observation(self) -> np.ndarray:
        arm_q = self.data.qpos[self.arm_qpos]
        arm_dq = self.data.qvel[self.arm_dofs]
        balls_rel = np.concatenate([self.ball_positions[i] - self.adapter.p_torso for i in range(3)])
        balls_v = np.concatenate([self.ball_velocities[i] for i in range(3)])
        return np.concatenate([arm_q, arm_dq, balls_rel, balls_v, np.zeros(2)]).astype(np.float32)

    def _info(self) -> dict:
        st = self.lower.get_trunk_state()
        return {
            "steps": self.elapsed_steps,
            "dropped": bool(self.dropped),
            "air_collision_steps": int(self.air_collision_steps),
            "cascade_steps": int(self.longest_cascade_steps),
            "catches": int(self.adapter.catches),
            "throws": int(self.adapter.releases),
            "wrist_peak": float(self.wrist_peak),
            "min_margin_rad": float(self.arm_min_margin),
            "limit_violation": bool(self.arm_min_margin < -1e-6),
            "max_roll_deg": float(self.max_roll_deg),
            "max_pitch_deg": float(self.max_pitch_deg),
            "max_z_drift_cm": float(self.max_z_drift_cm),
            "max_x_disp_cm": float(self.max_x_disp_cm),
            "max_leg_torque_ratio": float(self.max_leg_torque_ratio),
            "max_wheel_torque_ratio": float(self.max_wheel_torque_ratio),
            "trunk_x": st["x"],
            "trunk_z": st["z"],
            "roll_deg": np.degrees(st["roll"]),
            "pitch_deg": np.degrees(st["pitch"]),
            "chase_goal_x": float(getattr(self, "chase_goal_x", 0.0)),
            "ball_dx_bias": float(getattr(self, "last_ball_dx_bias", 0.0)),
        }
