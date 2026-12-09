"""Phase 2: Pure classical active suspension VMC + 4-wheel closed-loop controller for Unitree B2-W."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from centaur_b2w.centaur_kinematics import B2W_LEGS, B2W_LEG_JOINTS, CentaurKinematics


@dataclass
class LowerBodyConfig:
    z_ref: float = 0.6080
    q_stand_hip: float = 0.0
    q_stand_thigh: float = 0.7853981633974483
    q_stand_calf: float = -1.5707963267948966
    wheel_radius: float = 0.113
    # VMC suspension gains (stable under 8.1 ms lag; stiffened 1.4x for crisp upper-body recoil rejection)
    vmc_kp_z: float = 9000.0
    vmc_kd_z: float = 900.0
    vmc_kp_roll: float = 7000.0
    vmc_kd_roll: float = 420.0
    vmc_kp_pitch: float = 5000.0
    vmc_kd_pitch: float = 340.0
    vmc_kp_y: float = 5500.0
    vmc_kd_y: float = 360.0
    # Leg joint stabilizing PD (modest kp to avoid 8.1 ms chatter; static load is carried by VMC + qfrc_bias)
    leg_kp_hip: float = 3000.0
    leg_kd_hip: float = 140.0
    leg_kp_tc: float = 340.0
    leg_kd_tc: float = 26.0
    # Gyro low-pass cutoff (Hz)
    rate_lpf_hz: float = 22.0
    # Wheel control (Mode A park / Mode B smooth X tracking)
    wheel_kp_x: float = 2600.0
    wheel_kd_x: float = 520.0
    wheel_kp_yaw: float = 120.0
    wheel_kd_yaw: float = 20.0
    wheel_axle_kd: float = 1.5
    wheel_x_hold_kp_park: float = 2800.0
    # Smooth Mode B trajectory limits (gentle accel avoids perturbing airborne ball flights)
    mode_b_wn: float = 2.8
    mode_b_zeta: float = 1.10
    mode_b_max_accel: float = 0.38
    mode_b_max_jerk: float = 3.5
    mode_b_max_vel: float = 0.45
    # Anti-dive pitch feedforward for horizontal acceleration a_x
    pitch_ff_gain: float = 1.0
    pitch_ff_height_m: float = 0.65


def _quat_to_euler_zyx(quat: np.ndarray) -> tuple[float, float, float]:
    """Return (roll, pitch, yaw) from MuJoCo wxyz quaternion."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class B2WLowerBodyController:
    """Classical gravity-compensated VMC suspension and 4-wheel controller for B2-W."""

    def __init__(self, kin: CentaurKinematics, config: LowerBodyConfig | None = None) -> None:
        self.kin = kin
        self.model = kin.model
        self.data = kin.data
        self.cfg = config or LowerBodyConfig()
        self.dt = float(self.model.opt.timestep)

        # Total robot mass (excluding balls and feeder bodies)
        excluded = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("ball_0", "ball_1", "ball_2", "lab_feeder", "feeder_carriage")
        }
        self.robot_mass = float(
            sum(self.model.body_mass[b] for b in range(1, self.model.nbody) if b not in excluded)
        )
        self.gravity = float(-self.model.opt.gravity[2])

        # Precompute name-resolved index arrays
        self.trunk_id = kin.b2w_trunk_id
        self.fb_qpos = kin.b2w_free_qpos
        self.fb_dof = kin.b2w_free_dof

        self.leg_q_nom = np.array([self.cfg.q_stand_hip, self.cfg.q_stand_thigh, self.cfg.q_stand_calf])
        self.leg_kp = np.array([self.cfg.leg_kp_hip, self.cfg.leg_kp_tc, self.cfg.leg_kp_tc])
        self.leg_kd = np.array([self.cfg.leg_kd_hip, self.cfg.leg_kd_tc, self.cfg.leg_kd_tc])

        self.all_leg_acts = np.concatenate([kin.b2w_leg_actuators[l] for l in B2W_LEGS])
        self.all_leg_limits = self.model.actuator_forcerange[self.all_leg_acts].copy()
        self.all_wheel_acts = np.array([kin.b2w_wheel_actuators[l] for l in B2W_LEGS], dtype=int)
        self.all_wheel_limits = self.model.actuator_forcerange[self.all_wheel_acts].copy()

        # Scratch Jacobian buffers
        self._jacp = np.zeros((3, self.model.nv))
        self._vel6 = np.zeros(6)

        # Runtime state
        self.x_park = 0.0
        self.y_park = 0.0
        self.yaw_ref = 0.0
        self.x_cmd = 0.0
        self.v_cmd = 0.0
        self.a_cmd = 0.0
        self.vz_filt = 0.0
        self.omega_filt = np.zeros(3)
        self.vx_filt = 0.0
        self.vy_filt = 0.0
        self.last_leg_torques = np.zeros(12)
        self.last_wheel_torques = np.zeros(4)

    def reset(self, x_anchor: float | None = None, yaw_anchor: float | None = None) -> None:
        pos = self.data.xpos[self.trunk_id]
        quat = self.data.xquat[self.trunk_id]
        _, _, yaw = _quat_to_euler_zyx(quat)
        self.x_park = float(pos[0]) if x_anchor is None else float(x_anchor)
        self.y_park = float(pos[1])
        self.yaw_ref = yaw if yaw_anchor is None else float(yaw_anchor)
        self.x_cmd = self.x_park
        self.v_cmd = 0.0
        self.a_cmd = 0.0
        self.vz_filt = 0.0
        self.vx_filt = 0.0
        self.vy_filt = 0.0
        self.omega_filt[:] = 0.0
        self.last_leg_torques[:] = 0.0
        self.last_wheel_torques[:] = 0.0

    def get_trunk_state(self) -> dict[str, float]:
        pos = self.data.xpos[self.trunk_id]
        quat = self.data.xquat[self.trunk_id]
        roll, pitch, yaw = _quat_to_euler_zyx(quat)
        v_world = self.data.qvel[self.fb_dof : self.fb_dof + 3]
        R = self.data.xmat[self.trunk_id].reshape(3, 3)
        omega_world = R @ self.data.qvel[self.fb_dof + 3 : self.fb_dof + 6]
        return {
            "x": float(pos[0]),
            "y": float(pos[1]),
            "z": float(pos[2]),
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "vx": float(v_world[0]),
            "vy": float(v_world[1]),
            "vz": float(v_world[2]),
            "wx": float(omega_world[0]),
            "wy": float(omega_world[1]),
            "wz": float(omega_world[2]),
        }

    def step_control(
        self,
        *,
        mode: str = "A",
        x_goal: float | None = None,
        ext_tau_pitch_ff: float = 0.0,
    ) -> dict[str, float]:
        if mode not in ("A", "B"):
            raise ValueError(f"Unsupported lower-body mode: {mode}")
        st = self.get_trunk_state()
        alpha = -math.expm1(-2.0 * math.pi * self.cfg.rate_lpf_hz * self.dt)
        self.vx_filt += alpha * (st["vx"] - self.vx_filt)
        self.vy_filt += alpha * (st["vy"] - self.vy_filt)
        self.vz_filt += alpha * (st["vz"] - self.vz_filt)
        self.omega_filt += alpha * (np.array([st["wx"], st["wy"], st["wz"]]) - self.omega_filt)

        # 1. Trajectory generation (Mode A park vs Mode B smooth jerk/accel-limited chase)
        if mode == "A":
            self.x_cmd = self.x_park
            self.v_cmd = 0.0
            self.a_cmd = 0.0
            kp_x = self.cfg.wheel_x_hold_kp_park
        else:
            target_x = self.x_cmd if x_goal is None else float(x_goal)
            wn = self.cfg.mode_b_wn
            a_des = wn * wn * (target_x - self.x_cmd) - 2.0 * self.cfg.mode_b_zeta * wn * self.v_cmd
            a_des = float(np.clip(a_des, -self.cfg.mode_b_max_accel, self.cfg.mode_b_max_accel))
            da = float(np.clip(a_des - self.a_cmd, -self.cfg.mode_b_max_jerk * self.dt, self.cfg.mode_b_max_jerk * self.dt))
            self.a_cmd += da
            v_next = float(np.clip(self.v_cmd + self.a_cmd * self.dt, -self.cfg.mode_b_max_vel, self.cfg.mode_b_max_vel))
            if abs(v_next) >= self.cfg.mode_b_max_vel - 1e-6 and v_next * self.a_cmd > 0:
                self.a_cmd = 0.0
            self.v_cmd = v_next
            self.x_cmd += self.v_cmd * self.dt
            kp_x = self.cfg.wheel_kd_x * 2.5 if self.cfg.wheel_kp_x <= 0 else self.cfg.wheel_kp_x

        # 2. Wheel torques (4-DOF) + differential yaw hold
        ex = self.x_cmd - st["x"]
        evx = self.v_cmd - self.vx_filt
        # Note: positive wheel torque accelerates top of wheel toward +X, pushing robot +X
        fx_cmd = kp_x * ex + self.cfg.wheel_kd_x * evx + self.robot_mass * self.a_cmd
        tau_w_common = 0.25 * self.cfg.wheel_radius * fx_cmd

        # Wrap yaw error around yaw_ref
        eyaw = math.atan2(math.sin(self.yaw_ref - st["yaw"]), math.cos(self.yaw_ref - st["yaw"]))
        tau_yaw_diff = self.cfg.wheel_kp_yaw * eyaw - self.cfg.wheel_kd_yaw * self.omega_filt[2]

        # 3. Leg VMC virtual forces & anti-dive pitch feedforward
        fz_total = (
            self.robot_mass * self.gravity
            + self.cfg.vmc_kp_z * (self.cfg.z_ref - st["z"])
            - self.cfg.vmc_kd_z * self.vz_filt
        )
        # Positive roll: Left UP -> need less Fz on Left (+y), more on Right (-y) -> dF_roll = +tau_x / (4 * y_half) * sign(y)
        tau_roll_des = -self.cfg.vmc_kp_roll * st["roll"] - self.cfg.vmc_kd_roll * self.omega_filt[0]
        # Positive pitch: Nose (+x) DOWN -> need more Fz on Front (+x), less on Rear (-x).
        # Forward ground force M*a_cmd at ground creates squat torque -M*h*a_cmd (pitch < 0, nose UP),
        # countered by increasing rear load & reducing front load -> +pitch_ff increases tau_pitch_des.
        tau_pitch_ff = self.cfg.pitch_ff_gain * self.robot_mass * self.cfg.pitch_ff_height_m * self.a_cmd + ext_tau_pitch_ff
        tau_pitch_des = -self.cfg.vmc_kp_pitch * st["pitch"] - self.cfg.vmc_kd_pitch * self.omega_filt[1] + tau_pitch_ff

        trunk_p = self.data.xpos[self.trunk_id]
        wheel_p = {leg: self.data.xpos[self.kin.b2w_wheel_bodies[leg]] for leg in B2W_LEGS}
        dx_half = max(0.20, float(np.mean([abs(wheel_p[l][0] - trunk_p[0]) for l in B2W_LEGS])))
        dy_half = max(0.12, float(np.mean([abs(wheel_p[l][1] - trunk_p[1]) for l in B2W_LEGS])))

        fy_total = self.cfg.vmc_kp_y * (self.y_park - st["y"]) - self.cfg.vmc_kd_y * self.vy_filt
        fy_leg = float(np.clip(0.25 * fy_total, -220.0, 220.0))

        leg_torques = []
        wheel_torques = []
        for leg in B2W_LEGS:
            sx = 1.0 if leg.startswith("F") else -1.0
            sy = 1.0 if leg.endswith("L") else -1.0
            fz_leg = (
                0.25 * fz_total
                + sy * (0.25 * tau_roll_des / dy_half)
                - sx * (0.25 * tau_pitch_des / dx_half)
            )
            fz_leg = float(np.clip(fz_leg, 20.0, 650.0))

            wb_id = self.kin.b2w_wheel_bodies[leg]
            mujoco.mj_jacBody(self.model, self.data, self._jacp, None, wb_id)
            l_dofs = self.kin.b2w_leg_dofs[leg]
            l_qpos = self.kin.b2w_leg_qpos[leg]

            # Ground exerts upward force [0, fy_leg, fz_leg] on wheel -> joint torque opposes (-J^T F_ground)
            tau_vmc = (
                self.data.qfrc_bias[l_dofs]
                - self._jacp[2, l_dofs] * fz_leg
                - self._jacp[1, l_dofs] * fy_leg
            )
            tau_pd = self.leg_kp * (self.leg_q_nom - self.data.qpos[l_qpos]) - self.leg_kd * self.data.qvel[l_dofs]
            tau_l = tau_vmc + tau_pd
            leg_acts = self.kin.b2w_leg_actuators[leg]
            lims = self.model.actuator_forcerange[leg_acts]
            tau_l_clip = np.clip(tau_l, lims[:, 0], lims[:, 1])
            self.data.ctrl[leg_acts] = tau_l_clip
            leg_torques.append(tau_l_clip)

            # Wheel torque with differential yaw lock & axle damping wrt commanded roll speed
            w_act = self.kin.b2w_wheel_actuators[leg]
            w_dof = self.kin.b2w_wheel_dofs[leg]
            w_vel_ref = self.v_cmd / self.cfg.wheel_radius
            tau_w = tau_w_common - sy * tau_yaw_diff - self.cfg.wheel_axle_kd * (self.data.qvel[w_dof] - w_vel_ref)
            w_lim = self.model.actuator_forcerange[w_act]
            tau_w_clip = float(np.clip(tau_w, w_lim[0], w_lim[1]))
            self.data.ctrl[w_act] = tau_w_clip
            wheel_torques.append(tau_w_clip)

        self.last_leg_torques = np.concatenate(leg_torques)
        self.last_wheel_torques = np.array(wheel_torques)
        return {
            "z": st["z"],
            "roll_deg": math.degrees(st["roll"]),
            "pitch_deg": math.degrees(st["pitch"]),
            "yaw_deg": math.degrees(st["yaw"]),
            "x": st["x"],
            "x_cmd": self.x_cmd,
            "v_cmd": self.v_cmd,
            "a_cmd": self.a_cmd,
            "leg_torque_ratio_max": float(np.max(np.abs(self.last_leg_torques) / self.all_leg_limits[:, 1])),
            "wheel_torque_ratio_max": float(np.max(np.abs(self.last_wheel_torques) / self.all_wheel_limits[:, 1])),
        }
