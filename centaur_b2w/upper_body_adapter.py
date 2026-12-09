"""Phase 3: Zero-shot floating-base adapter wrapping v2.0 CascadeController + unified config."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import mujoco
import numpy as np

from centaur_b2w.centaur_kinematics import B2W_LEGS, CentaurKinematics
from src.control.ball_estimator import AirborneTracker, VisionChain, VisionSettings
from src.controllers.cascade_controller import (
    CascadeController,
    DOWN,
    Flight,
    Hand,
    R023_PATTERN,
    predict_landing,
)
from src.controllers.realism import L2Disturbance, L2Settings
from src.controllers.side_feeder import SideFeeder


V2_NOM_TORSO_POS = np.array([-0.0039635, 0.0, 0.894], dtype=float)
# T_torso_to_feeder position offset from Phase 0 audit of juggler.xml
T_TORSO_TO_FEEDER_POS = np.array([0.2389635, 0.5275, -0.894], dtype=float)
DEFAULT_V2_CONFIG_PATH = Path("results/g1_r030_v2_release/selected_v2_unified.json")


def load_v2_unified_config(path: Path = DEFAULT_V2_CONFIG_PATH) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return dict(raw.get("config", raw))


class _NomSiteView:
    """View exposing site_xpos mapped from Centaur world into v2.0 nominal torso frame."""

    def __init__(self, adapter: "CentaurCascadeAdapter") -> None:
        self._adapter = adapter

    def __getitem__(self, key):
        raw = self._adapter.real_data.site_xpos[key]
        if isinstance(key, tuple):
            idx, coord = key
            p = self._adapter.world_to_nom_pos(self._adapter.real_data.site_xpos[idx])
            return p[coord]
        if np.ndim(raw) == 1:
            return self._adapter.world_to_nom_pos(raw)
        return np.array([self._adapter.world_to_nom_pos(r) for r in raw])


class _NomGeomView:
    def __init__(self, adapter: "CentaurCascadeAdapter") -> None:
        self._adapter = adapter

    def __getitem__(self, key):
        raw = self._adapter.real_data.geom_xpos[key]
        if np.ndim(raw) == 1:
            return self._adapter.world_to_nom_pos(raw)
        return np.array([self._adapter.world_to_nom_pos(r) for r in raw])


class _DataProxy:
    """Forwards MuJoCo MjData attributes while translating site_xpos & geom_xpos into nominal torso frame."""

    def __init__(self, adapter: "CentaurCascadeAdapter") -> None:
        self._adapter = adapter
        self.site_xpos = _NomSiteView(adapter)
        self.geom_xpos = _NomGeomView(adapter)

    def __getattr__(self, name: str):
        return getattr(self._adapter.real_data, name)


class _KinematicsProxy:
    """Bridges CascadeController kinematic calls between nominal v2.0 frame and Centaur world frame."""

    def __init__(self, adapter: "CentaurCascadeAdapter", kin: CentaurKinematics) -> None:
        self._adapter = adapter
        self._kin = kin

    def __getattr__(self, name: str):
        return getattr(self._kin, name)

    def __setattr__(self, name: str, value):
        if name in ("_adapter", "_kin"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._kin, name, value)

    def palm_velocity(self, palm) -> np.ndarray:
        # G1Kinematics.palm_velocity returns J_arm @ dq_arm (torso-relative velocity in world axes).
        # Express in nominal v2.0 torso axes via R_torso.T.
        v_world_rel = self._kin.palm_velocity(palm)
        return self._adapter.R_torso.T @ v_world_rel

    def cartesian_acceleration(
        self,
        palm,
        target: np.ndarray,
        rotation: np.ndarray,
        velocity: np.ndarray,
        angular_velocity: np.ndarray,
        acceleration: np.ndarray,
        angular_acceleration: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        # Smooth reference world pose (rejects 3-20 Hz suspension recoil while tracking Mode B travel)
        p_w = self._adapter.nom_to_world_pos(target)
        R_w = self._adapter.R_torso_ref @ rotation
        # Desired world palm velocity is (v_torso_ref + R_torso_ref @ velocity);
        # subtract actual base velocity at palm so jac @ qvel_arm == v_world_des - v_base_actual.
        v_world_des = self._adapter.v_torso_ref + self._adapter.R_torso_ref @ velocity
        v_base_actual = self._adapter.v_torso + np.cross(self._adapter.omega_torso, p_w - self._adapter.p_torso)
        v_rel_w = v_world_des - v_base_actual
        w_rel_w = self._adapter.R_torso_ref @ angular_velocity - self._adapter.omega_torso
        a_world_des = self._adapter.a_torso_ref + self._adapter.R_torso_ref @ acceleration
        a_base_actual = self._adapter.a_torso_lp + np.cross(
            self._adapter.alpha_torso_lp, p_w - self._adapter.p_torso
        )
        a_rel_w = a_world_des - a_base_actual
        alpha_rel_w = self._adapter.R_torso_ref @ angular_acceleration - self._adapter.alpha_torso_lp
        return self._kin.cartesian_acceleration(
            palm,
            p_w,
            R_w,
            v_rel_w,
            w_rel_w,
            a_rel_w,
            alpha_rel_w,
            **kwargs,
        )

    def write_arm_torques(self) -> None:
        # Preserve arm qacc while injecting smoothed floating-base/leg qacc so mj_mulM includes M_ab @ a_base
        arm_dofs = np.concatenate([p.dofs for p in self._kin.palms])
        arm_qacc = self._kin.qacc[arm_dofs].copy()
        self._kin.qacc[:] = self._adapter.base_qacc_lp
        self._kin.qacc[arm_dofs] = arm_qacc
        self._kin.write_arm_torques()


class CentaurCascadeAdapter(CascadeController):
    """Wraps unmodified v2.0 CascadeController logic for a floating-base Centaur B2-W + G1 torso."""

    def __init__(
        self,
        kin: CentaurKinematics,
        *,
        l2_settings: L2Settings | None = None,
        effects: frozenset[str] = frozenset(),
        vision_settings: VisionSettings | None = None,
        use_estimator: bool = True,
        recovery_config: dict | None = None,
    ) -> None:
        self.real_data = kin.data
        self.real_kin = kin
        self.torso_id = kin.torso_body_id
        self.p_torso = V2_NOM_TORSO_POS.copy()
        self.R_torso = np.eye(3)
        self.v_torso = np.zeros(3)
        self.v_torso_lp = np.zeros(3)
        self.omega_torso = np.zeros(3)
        self.a_torso_lp = np.zeros(3)
        self.alpha_torso_lp = np.zeros(3)
        self.base_qacc_lp = np.zeros(kin.model.nv)
        # Smooth virtual/reference torso frame rejecting 3-20 Hz suspension recoil
        self.p_torso_ref = V2_NOM_TORSO_POS.copy()
        self.p_torso_0 = V2_NOM_TORSO_POS.copy()
        self.R_torso_ref = np.eye(3)
        self.v_torso_ref = np.zeros(3)
        self.a_torso_ref = np.zeros(3)
        self._ref_initialized = False
        self.world_x_aim_shift = 0.0
        self.feeder_mocap_id = int(kin.model.body_mocapid[mujoco.mj_name2id(kin.model, mujoco.mjtObj.mjOBJ_BODY, "lab_feeder")])

        cfg = load_v2_unified_config() if recovery_config is None else recovery_config
        super().__init__(
            kin,
            pattern=R023_PATTERN,
            startup_mode="feeder",
            l2_settings=l2_settings,
            effects=effects,
            vision_settings=vision_settings,
            use_estimator=use_estimator,
            controller_mode="hardened",
            recovery_config=cfg,
        )

        # Swap internal references so base-class CascadeController logic reads/writes nominal torso frame cleanly
        self.data = _DataProxy(self)  # type: ignore[assignment]
        self.kin = _KinematicsProxy(self, kin)  # type: ignore[assignment]
        if self.tactile_fk is not None:
            self._init_nominal_tactile_fk()

    def _init_nominal_tactile_fk(self) -> None:
        """Align tactile_fk floating base once so FK from arm encoders produces exact nominal v2.0 torso-frame coords."""
        fk = self.tactile_fk
        mujoco.mj_resetData(self.model, fk)
        fq = self.real_kin.b2w_free_qpos
        fk.qpos[fq : fq + 7] = [0.0, 0.0, 0.608, 1.0, 0.0, 0.0, 0.0]
        for leg in B2W_LEGS:
            lq = self.real_kin.b2w_leg_qpos[leg]
            fk.qpos[lq] = [0.0, 0.7853981633974483, -1.5707963267948966]
        mujoco.mj_kinematics(self.model, fk)
        # Shift floating base so fk.xpos[torso_id] == V2_NOM_TORSO_POS exactly
        dp = V2_NOM_TORSO_POS - fk.xpos[self.torso_id]
        fk.qpos[fq : fq + 3] += dp
        mujoco.mj_kinematics(self.model, fk)

    def sync_torso_pose(self) -> None:
        d = self.real_data
        self.p_torso = d.xpos[self.torso_id].copy()
        self.R_torso = d.xmat[self.torso_id].reshape(3, 3).copy()
        vel6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, self.torso_id, vel6, 0)
        self.omega_torso = vel6[:3].copy()
        self.v_torso = vel6[3:].copy()
        if not self._ref_initialized:
            self.p_torso_0 = self.p_torso.copy()
            self.p_torso_ref = self.p_torso.copy()
            yaw = float(np.arctan2(self.R_torso[1, 0], self.R_torso[0, 0]))
            cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
            self.R_torso_ref = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
            self.v_torso_ref[:] = 0.0
            self.a_torso_ref[:] = 0.0
            self.v_torso_lp[:] = 0.0
            self._ref_initialized = True

    def set_mode_b_reference(self, dx_cmd: float, vx_cmd: float, ax_cmd: float) -> None:
        """Advance smooth reference frame strictly along Mode B wheel trajectory (zero suspension jitter)."""
        if not self._ref_initialized:
            self.sync_torso_pose()
        self.p_torso_ref[0] = self.p_torso_0[0] + dx_cmd
        self.v_torso_ref[0] = vx_cmd
        self.a_torso_ref[0] = ax_cmd
        self.v_torso_lp[0] = vx_cmd

    def update_base_accel(self, qacc_step: np.ndarray) -> None:
        """Low-pass base/leg acceleration for coupled M_ab*a_base torque compensation without Cartesian step spikes."""
        alpha_a = -np.expm1(-2.0 * np.pi * 18.0 * self.dt)
        self.base_qacc_lp += alpha_a * (qacc_step - self.base_qacc_lp)
        self.a_torso_lp[:] = 0.0
        self.alpha_torso_lp[:] = 0.0

    def world_to_nom_pos(self, p_w: np.ndarray) -> np.ndarray:
        return V2_NOM_TORSO_POS + self.R_torso_ref.T @ (p_w - self.p_torso_ref)

    def nom_to_world_pos(self, p_n: np.ndarray) -> np.ndarray:
        return self.p_torso_ref + self.R_torso_ref @ (p_n - V2_NOM_TORSO_POS)

    def world_to_nom_vel(self, v_w: np.ndarray, p_w: np.ndarray | None = None) -> np.ndarray:
        return self.R_torso_ref.T @ (v_w - self.v_torso_ref)

    def sensed_position(self, ball: int) -> np.ndarray:
        if self.vision is not None:
            return self.vision.positions[ball]
        if self.airborne is not None:
            return self.airborne.positions[ball]
        return self.world_to_nom_pos(self.ball_qpos[ball][:3])

    def sensed_velocity(self, ball: int) -> np.ndarray:
        if self.vision is not None:
            return self.vision.velocities[ball]
        if self.airborne is not None:
            return self.airborne.velocities[ball]
        return self.world_to_nom_vel(self.ball_qvel[ball][:3], self.ball_qpos[ball][:3])

    def update_vision(self) -> None:
        self.sync_torso_pose()
        if self.vision is None and self.airborne is None:
            return
        d = self.real_data
        supported = [False, False, self.feeder.supports_ball()]
        for contact in d.contact:
            if contact.efc_address < 0:
                continue
            first, second = int(contact.geom[0]), int(contact.geom[1])
            if first in self.ball_geoms and second in self.hand_geoms:
                supported[self.ball_geoms[first]] = True
            elif second in self.ball_geoms and first in self.hand_geoms:
                supported[self.ball_geoms[second]] = True
        if self.airborne is not None:
            for geom, ball in self.ball_geoms.items():
                if supported[ball]:
                    self.airborne.occlude(ball)
                else:
                    self.airborne.observe(ball, self.world_to_nom_pos(d.geom_xpos[geom]))
            return
        nom_ball_positions = [self.world_to_nom_pos(qpos[:3]) for qpos in self.ball_qpos]
        self.vision.update(nom_ball_positions, supported)
        true_q = d.qpos[self.sensor_qpos]
        true_dq = d.qvel[self.sensor_dofs]
        q, dq = self.vision.read_encoders(true_q, true_dq)
        self.real_kin.sensor_angle_error[self.sensor_dofs] = q - true_q
        self.real_kin.sensor_velocity_error[self.sensor_dofs] = dq - true_dq
        if self.hardened_vision:
            self.encoder_position, self.encoder_velocity = q, dq

    def anchor_feeder_to_torso(self) -> None:
        """Anchor the world-standing SideFeeder mocap body to settled torso pose T_w_torso0 @ T_torso_to_feeder."""
        self.sync_torso_pose()
        d = self.real_data
        feeder_pos = self.p_torso + self.R_torso @ T_TORSO_TO_FEEDER_POS
        feeder_quat = np.empty(4)
        mujoco.mju_mat2Quat(feeder_quat, self.R_torso.ravel())
        d.mocap_pos[self.feeder_mocap_id] = feeder_pos
        d.mocap_quat[self.feeder_mocap_id] = feeder_quat
        mujoco.mj_forward(self.model, d)

    def reset(self, xy_offsets: np.ndarray | None = None, *, rng: np.random.Generator | None = None) -> None:
        """Reset upper-body juggling controller WITHOUT wiping settled B2-W lower-body pose."""
        if self.disturbance is not None:
            if rng is None:
                raise ValueError("L2 reset requires an episode generator")
            self.disturbance.restore_plant()
        d = self.real_data
        d.time = 0.0
        self.real_kin.enable_balls(3)
        # Ensure all 3 balls have active collision/gravity after settle parking
        for i in range(3):
            body = self.model.body(f"ball_{i}").id
            geom = self.model.geom(f"ball_{i}_geom").id
            self.model.body_gravcomp[body] = 0.0
            self.model.geom_contype[geom] = 1
            self.model.geom_conaffinity[geom] = 15

        # Reset feeder slide joint and upper-body controller filters
        fj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "feeder_slide")
        d.qpos[self.model.jnt_qposadr[fj]] = 0.0
        d.qvel[self.model.jnt_dofadr[fj]] = 0.0
        fa = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "feeder_drive")
        d.ctrl[fa] = 0.0

        self.real_kin.filtered_velocity.fill(0)
        self.real_kin.catch_filtered_velocity.fill(0)
        self.real_kin.filtered_speed_error.fill(0)
        self.real_kin.integral_torque.fill(0)
        self.real_kin.throwing.fill(False)
        self.hands = [Hand(palm) for palm in self.real_kin.palms]
        self._ref_initialized = False
        self.sync_torso_pose()
        for i, hand in enumerate(self.hands):
            # Place palms at exact nominal catch positions transformed into settled torso frame
            p_w = self.nom_to_world_pos(self.pattern.catch[i])
            self.real_kin.place(hand.palm, p_w)
            # Note: place() handles kinematics; ensure target rotation aligns with current torso orientation
            q_before = d.qpos[hand.palm.qpos].copy()
            for _ in range(25):
                mujoco.mj_forward(self.model, d)
                jac = self.real_kin.jacobian(hand.palm)
                inv_j = self.real_kin.inverse(jac)
                null = np.eye(7) - np.linalg.pinv(jac, rcond=1e-4) @ jac
                dq = inv_j @ self.real_kin.pose_error(hand.palm, p_w, self.R_torso)
                dq += 0.10 * (null @ (hand.palm.posture - d.qpos[hand.palm.qpos]))
                d.qpos[hand.palm.qpos] = np.clip(
                    d.qpos[hand.palm.qpos] + np.clip(dq, -0.14, 0.14),
                    hand.palm.limits[:, 0],
                    hand.palm.limits[:, 1],
                )
            d.qvel[hand.palm.dofs] = 0.0
            d.act[self.model.actuator_actadr[hand.palm.motors]] = 0.0
        mujoco.mj_forward(self.model, d)
        self.anchor_feeder_to_torso()

        self.flights = {}
        self.dropped = set()
        self.failure_time = None
        self.catches = 0
        self.catches_per_ball = np.zeros(3, dtype=int)
        self.releases = 0
        self.air_collisions = 0
        self.max_release_error = 0.0
        self.flight_count = 0
        self.flight_min = float("inf")
        self.flight_max = 0.0
        self.apex_rises = []
        self.last_throw = None
        self.rhythm_misses = 0
        self.opening_releases = []
        self.release_trim = np.zeros((2, 2))
        self.rls_u = np.zeros((2, 4))
        self.rls_h = np.zeros((2, 2))
        self.last_throw_err = np.zeros((2, 3))
        self.adaptation_updates = []
        self.anticoll_triggers = 0
        self.impact_balls = set()
        self.airborne = AirborneTracker(self.dt, 3) if self.use_airborne_tracker else None

        # Place the three sand balls at zero velocity in settled palms & anchored feeder
        for i in range(3):
            self.ball_qvel[i][:] = 0.0
        self.ball_qpos[0][3:7] = [1.0, 0.0, 0.0, 0.0]
        self.ball_qpos[1][3:7] = [1.0, 0.0, 0.0, 0.0]
        self.ball_qpos[2][3:7] = [1.0, 0.0, 0.0, 0.0]
        self.ball_qpos[0][:3] = d.site_xpos[self.hands[0].palm.site] + self.R_torso @ np.array([0.0, 0.0, 0.001])
        self.feeder = SideFeeder(self.model, d)
        self.ball_qpos[1][:3] = d.site_xpos[self.hands[1].palm.site] + self.R_torso @ np.array([0.0, 0.0, 0.001])
        self.ball_qpos[2][:3] = d.site_xpos[self.feeder.site]
        if xy_offsets is not None:
            for ball, offset in enumerate(xy_offsets):
                if ball != 2:
                    self.ball_qpos[ball][:3] += self.R_torso @ np.array([offset[0], offset[1], 0.0])
        mujoco.mj_forward(self.model, d)
        if self.disturbance is not None:
            self.disturbance.reset(rng, self.feeder)
        if self.vision_settings is not None:
            if rng is None:
                raise ValueError("Vision reset requires an episode generator")
            fixtures = np.vstack((self.pattern.catch + [0.0, 0.0, 0.001], self.world_to_nom_pos(d.site_xpos[self.feeder.site])))
            self.vision = VisionChain(self.vision_settings, self.dt, rng, fixtures, self.use_estimator)
            self.update_vision()
        self.first_release_pending = self.pattern.initial_settle > 0.0 or self.feeder is not None
        self.right_release_pending = self.feeder is not None
        if not self.first_release_pending:
            self._begin_scoop(0, 0, self.pattern.first_release, None)

    def command(self, residuals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        self.sync_torso_pose()
        res = super().command(residuals)
        return res

    def _begin_scoop(self, side: int, ball: int, release: float, flight) -> None:
        if abs(self.world_x_aim_shift) > 1e-9:
            saved_x = float(self.pattern.catch[1 - side, 0])
            dx_nom = self.world_x_aim_shift - float(self.p_torso_ref[0] - self.p_torso_0[0])
            dx_nom = float(np.clip(dx_nom, -0.22, 0.22))
            self.pattern.catch[1 - side, 0] = saved_x + dx_nom
            try:
                super()._begin_scoop(side, ball, release, flight)
            finally:
                self.pattern.catch[1 - side, 0] = saved_x
        else:
            super()._begin_scoop(side, ball, release, flight)

    def compute_chase_x_goal(
        self,
        *,
        deadband_m: float = 0.032,
        chase_gain: float = 0.90,
        max_disp_m: float = 0.45,
        x_origin: float = 0.0,
    ) -> tuple[float | None, float]:
        """Legally estimate incoming ball landing X bias relative to nominal torso catch plane."""
        best_eta = float("inf")
        best_dx = 0.0
        for ball, flight in self.flights.items():
            p = self.sensed_position(ball)
            v = self.sensed_velocity(ball)
            if v[2] >= -0.05:
                continue
            catch_z = float(self.pattern.catch[flight.receiver, 2])
            pr = predict_landing(p, v, catch_z)
            if pr is None:
                continue
            landing_n, eta = pr
            if 0.02 < eta < 0.55 and eta < best_eta:
                best_eta = eta
                best_dx = float(landing_n[0] - self.pattern.catch[flight.receiver, 0])
        if best_eta == float("inf"):
            return None, 0.0
        if abs(best_dx) <= deadband_m:
            return None, best_dx
        excess = best_dx - 0.5 * np.sign(best_dx) * deadband_m
        trunk_x_est = float(self.p_torso[0] - (self.p_torso_0[0] - x_origin))
        raw_goal = trunk_x_est + chase_gain * excess
        clamped_goal = float(np.clip(raw_goal, x_origin - max_disp_m, x_origin + max_disp_m))
        return clamped_goal, best_dx
