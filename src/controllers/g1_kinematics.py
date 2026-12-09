"""Shared G1 upper-body model, Cartesian IK, and compliant hand actuation."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / "juggler.xml"
SIDES = ("left", "right")
WORKSPACE = np.array([[0.25, 0.16, 0.92], [0.25, -0.16, 0.92]])
ROTATION_WEIGHT = 0.30
REGULARIZATION = np.eye(6) * 0.027**2
MOTOR_PROFILES = ("ideal", "realistic")
CAMERAS = ("obs_front", "obs_lab_34")
MOTOR_TAU = 0.0081
MOTOR_ARMATURE = np.array([0.0257] * 4 + [0.010] * 3)
MOTOR_NO_LOAD_SPEED = np.array([35.0] * 4 + [45.0] * 3)


@dataclass
class Palm:
    site: int
    body: int
    qpos: np.ndarray
    dofs: np.ndarray
    motors: np.ndarray
    fingers: np.ndarray
    limits: np.ndarray
    posture: np.ndarray
    finger_signs: np.ndarray
    finger_target: np.ndarray
    finger_bias: np.ndarray


def smoothstep(value: float) -> float:
    u = float(np.clip(value, 0.0, 1.0))
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


class G1Kinematics:
    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, motor_profile: str = "ideal",
    ):
        if motor_profile not in MOTOR_PROFILES:
            raise ValueError(f"Unknown motor profile: {motor_profile}")
        self.motor_profile = motor_profile
        self.disturbance = None
        self.sensor_angle_error = None
        self.sensor_velocity_error = None
        self.feedback_damping_scale = 1.0
        self.joint_limit_horizon = 0.0
        self.joint_limit_margin = .003
        self.soft_limit_band = 0.
        self.limit_damping = 0.
        self.throw_integral_gain = 0.
        self.throwing = np.zeros(model.nv, dtype=bool)
        self.speed_error = np.zeros(model.nv)
        self.integral_torque = np.zeros(model.nv)
        self.velocity_filter_tau = 0.0
        self.filtered_velocity = np.zeros(model.nv)
        self.catch_vel_filter_tau = 0.0
        self.catch_filtered_velocity = np.zeros(model.nv)
        self.throw_speed_filter_tau = 0.0
        self.filtered_speed_error = np.zeros(model.nv)
        self.lead_scale = 1.0
        self.wrist_lead_scale = None
        self.wrist_lead_mask = np.ones((2, 3), dtype=bool)  # per-arm active mask for wrist_lead_scale
        self.arm_lead_scale = None
        self.arm_lead_mask = np.zeros(2, dtype=bool)
        self.compliant_kp = 1050.0
        self.compliant_kv = 58.0
        self.compliant_kp_z = None
        self.compliant_kv_z = None
        self.compliant_rot_kp_scale = 1.0
        self.compliant_rot_kv_scale = 1.0
        self.wrist_kv_extra = 0.0
        self.wrist_margin_relax_band = 0.0
        self.wrist_margin_relax_max = 0.92
        self.model, self.data = model, data
        by_joint = {
            int(joint): i for i, (joint, _) in enumerate(model.actuator_trnid)
            if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        }
        self.palms = []
        for side, sign in zip(SIDES, (1, -1)):
            site = model.site(f"{side}_palm_center").id
            body = int(model.site_bodyid[site])
            chain = []
            parent = body
            while parent:
                first = model.body_jntadr[parent]
                chain[0:0] = range(first, first + model.body_jntnum[parent])
                parent = model.body_parentid[parent]
            fingers = [
                idx for j, idx in by_joint.items()
                if model.joint(j).name.startswith(f"{side}_hand_")
            ]
            if len(chain) != 7 or len(fingers) != 7:
                raise ValueError(f"{side} G1 chain expected seven arm and seven finger joints")
            finger_joints = model.actuator_trnid[fingers, 0]
            finger_ranges = model.jnt_range[finger_joints]
            signs = np.where(np.abs(finger_ranges[:, 0]) > finger_ranges[:, 1], -1.0, 1.0)
            bias = np.zeros(len(fingers))
            for i, j in enumerate(finger_joints):
                if model.joint(j).name.endswith("thumb_0_joint"):
                    signs[i] = 0.0
                elif model.joint(j).name.endswith("thumb_1_joint"):
                    bias[i] = -0.57 * sign
                elif model.joint(j).name.endswith("thumb_2_joint"):
                    signs[i] *= 0.25
            home = np.array([-0.20, sign * 0.36, sign * 0.10, 0.30,
                             -sign * 1.40, -0.10, -sign * 0.07])
            self.palms.append(Palm(
                site, body, model.jnt_qposadr[chain], model.jnt_dofadr[chain],
                np.array([by_joint[j] for j in chain]), np.array(fingers),
                model.jnt_range[chain], home, signs, np.zeros(len(fingers)), bias,
            ))
        if motor_profile == "realistic":
            dt = model.opt.timestep
            self.release_lead = np.expm1(-dt / 0.003) / np.expm1(-dt / MOTOR_TAU) - 1.0
            for palm in self.palms:
                model.dof_armature[palm.dofs] = MOTOR_ARMATURE
                model.dof_damping[palm.dofs] = [0.19] * 4 + [0.18] * 3
                model.dof_frictionloss[palm.dofs] = [0.005] * 4 + [0.002] * 3
                model.actuator_dynprm[palm.motors, 0] = MOTOR_TAU
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros_like(self.jacp)
        self.dot_p = np.zeros_like(self.jacp)
        self.dot_r = np.zeros_like(self.jacp)
        self.qacc = np.zeros(model.nv)
        self.torques = np.zeros(model.nv)
        self.contacts = {}
        for g in range(model.ngeom):
            name = model.geom(g).name
            if name.startswith("left_") and model.geom_contype[g] == 2:
                self.contacts[g] = 0
            if name.startswith("right_") and model.geom_contype[g] == 2:
                self.contacts[g] = 1

    def enable_balls(self, count: int) -> None:
        for i in (1, 2):
            body = self.model.body(f"ball_{i}").id
            geom = self.model.geom(f"ball_{i}_geom").id
            enabled = i < count
            self.model.body_gravcomp[body] = 0.0 if enabled else 1.0
            self.model.geom_contype[geom] = 1 if enabled else 0
            self.model.geom_conaffinity[geom] = 15 if enabled else 0
            self.model.geom_group[geom] = 0 if enabled else 5
            self.model.geom_group[self.model.geom(f"ball_{i}_band").id] = 2 if enabled else 5

    def place(self, palm: Palm, target: np.ndarray) -> None:
        self.data.qpos[palm.qpos] = palm.posture
        palm.finger_target[:] = self.finger_pose(palm, "open")[0]
        joints = self.model.actuator_trnid[palm.fingers, 0]
        self.data.qpos[self.model.jnt_qposadr[joints]] = palm.finger_target
        for _ in range(80):
            mujoco.mj_forward(self.model, self.data)
            jac = self.jacobian(palm)
            inverse = self.inverse(jac)
            null = np.eye(7) - np.linalg.pinv(jac, rcond=1e-4) @ jac
            dq = inverse @ self.pose_error(palm, target, np.eye(3))
            dq += 0.10 * (null @ (palm.posture - self.data.qpos[palm.qpos]))
            self.data.qpos[palm.qpos] = np.clip(
                self.data.qpos[palm.qpos] + np.clip(dq, -0.14, 0.14),
                palm.limits[:, 0], palm.limits[:, 1],
            )
        self.data.ctrl[palm.fingers] = palm.finger_target
        mujoco.mj_forward(self.model, self.data)

    def jacobian(self, palm: Palm) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, palm.site)
        return np.vstack((self.jacp[:, palm.dofs], ROTATION_WEIGHT * self.jacr[:, palm.dofs]))

    @staticmethod
    def inverse(jac: np.ndarray) -> np.ndarray:
        return np.linalg.solve(jac @ jac.T + REGULARIZATION, jac).T

    def pose_error(self, palm: Palm, target: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        current = self.data.site_xmat[palm.site].reshape(3, 3)
        # Compute the shortest world-frame rotation, including near 180 degrees.
        qc, qt, error = np.empty(4), np.empty(4), np.empty(3)
        mujoco.mju_mat2Quat(qc, current.ravel())
        mujoco.mju_mat2Quat(qt, rotation.ravel())
        mujoco.mju_subQuat(error, qt, qc)
        return np.r_[target - self.data.site_xpos[palm.site], ROTATION_WEIGHT * (current @ error)]

    def palm_velocity(self, palm: Palm) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, palm.site)
        velocity = self.data.qvel[palm.dofs]
        if self.sensor_velocity_error is not None:
            velocity = velocity + self.sensor_velocity_error[palm.dofs]
        return self.jacp[:, palm.dofs] @ velocity

    def cartesian_acceleration(
        self, palm: Palm, target: np.ndarray, rotation: np.ndarray,
        velocity: np.ndarray, angular_velocity: np.ndarray,
        acceleration: np.ndarray, angular_acceleration: np.ndarray,
        *, compliant: bool = False, soft_alpha: float = 0.0,
        orientation_relaxation: float = 0., filter_catch_vel: bool = False,
        rot_kp_scale: float = 1.0, rot_kv_scale: float = 1.0,
    ) -> np.ndarray:
        jac = self.jacobian(palm)
        mujoco.mj_jacDot(self.model, self.data, self.dot_p, self.dot_r,
                         self.data.site_xpos[palm.site], palm.body)
        jdot = np.vstack((self.dot_p[:, palm.dofs], ROTATION_WEIGHT * self.dot_r[:, palm.dofs]))
        qvel = self.data.qvel[palm.dofs]
        alpha_s = 1.0 if (compliant and soft_alpha <= 0.0) else float(np.clip(soft_alpha, 0.0, 1.0))
        kp_xy = 1550.0 + alpha_s * (self.compliant_kp - 1550.0)
        kv_xy = 70.0 + alpha_s * (self.compliant_kv - 70.0)
        kp_z_tgt = self.compliant_kp if self.compliant_kp_z is None else self.compliant_kp_z
        kv_z_tgt = self.compliant_kv if self.compliant_kv_z is None else self.compliant_kv_z
        kp_z = 1550.0 + alpha_s * (kp_z_tgt - 1550.0)
        kv_z = 70.0 + alpha_s * (kv_z_tgt - 70.0)
        pose_error = self.pose_error(palm, target, rotation)
        joint_position = self.data.qpos[palm.qpos]
        if self.sensor_angle_error is not None:
            angle_error = self.sensor_angle_error[palm.dofs]
            pose_error -= jac @ angle_error
            joint_position = joint_position + angle_error
            qvel = qvel + self.sensor_velocity_error[palm.dofs]
        if self.disturbance is not None and "encoder" in self.disturbance.effects:
            angle_error = self.disturbance.position_error[palm.dofs]
            pose_error -= jac @ angle_error
            joint_position = joint_position + angle_error
            qvel = qvel + self.disturbance.velocity_error[palm.dofs]
        if self.catch_vel_filter_tau > 0.0:
            dt = self.model.opt.timestep
            w_c = -np.expm1(-dt / self.catch_vel_filter_tau)
            self.catch_filtered_velocity[palm.dofs] += w_c * (qvel - self.catch_filtered_velocity[palm.dofs])
            if filter_catch_vel:
                qvel = self.catch_filtered_velocity[palm.dofs]
        if self.velocity_filter_tau > 0.0:
            dt = self.model.opt.timestep
            weight = -np.expm1(-dt / self.velocity_filter_tau)
            self.filtered_velocity[palm.dofs] += weight * (qvel - self.filtered_velocity[palm.dofs])
            qvel = self.filtered_velocity[palm.dofs]
        kv_xy *= self.feedback_damping_scale
        kv_z *= self.feedback_damping_scale
        r_kp = rot_kp_scale * (1.0 + alpha_s * (self.compliant_rot_kp_scale - 1.0))
        r_kv = rot_kv_scale * (1.0 + alpha_s * (self.compliant_rot_kv_scale - 1.0))
        kp_vec = np.array([kp_xy, kp_xy, kp_z, kp_xy * r_kp, kp_xy * r_kp, kp_xy * r_kp])
        kv_vec = np.array([kv_xy, kv_xy, kv_z, kv_xy * r_kv, kv_xy * r_kv, kv_xy * r_kv])
        desired = (
            np.r_[acceleration, ROTATION_WEIGHT * angular_acceleration]
            + kp_vec * pose_error
            + kv_vec * (np.r_[velocity, ROTATION_WEIGHT * angular_velocity] - jac @ qvel)
            - jdot @ qvel
        )
        if self.wrist_margin_relax_band > 0.0:
            w_mrg = float(
                np.minimum(
                    joint_position[4:] - palm.limits[4:, 0],
                    palm.limits[4:, 1] - joint_position[4:],
                ).min()
            )
            if w_mrg < self.wrist_margin_relax_band:
                u_m = 1.0 - float(np.clip(w_mrg / self.wrist_margin_relax_band, 0.0, 1.0))
                u_m = u_m * u_m * (3.0 - 2.0 * u_m)
                orientation_relaxation = max(orientation_relaxation, self.wrist_margin_relax_max * u_m)
        if orientation_relaxation:
            weights = np.array([1., 1., 1., 1. - orientation_relaxation,
                                1. - .2 * orientation_relaxation, 1. - orientation_relaxation])
            inverse = self.inverse(weights[:, None] * jac) * weights
        else:
            inverse = self.inverse(jac)
        null = np.eye(7) - inverse @ jac
        if self.soft_limit_band > 0.:
            # Map the hand goal into a local joint target and smoothly attenuate
            # the component that would drive an axis towards its limit.
            error = inverse @ pose_error
            margin = np.where(error >= 0., palm.limits[:, 1] - joint_position,
                              joint_position - palm.limits[:, 0])
            weight = np.clip(margin / self.soft_limit_band, 0., 1.)
            weight = weight**2 * (3. - 2. * weight)
            desired += kp_vec * (jac @ ((weight - 1.) * error))
        if self.throw_integral_gain:
            reference = inverse @ np.r_[velocity, ROTATION_WEIGHT * angular_velocity]
            raw_err = reference - qvel
            if self.throw_speed_filter_tau > 0.0:
                w_spd = -np.expm1(-self.model.opt.timestep / self.throw_speed_filter_tau)
                self.filtered_speed_error[palm.dofs] += w_spd * (raw_err - self.filtered_speed_error[palm.dofs])
                self.speed_error[palm.dofs] = self.filtered_speed_error[palm.dofs]
            else:
                self.speed_error[palm.dofs] = raw_err
        posture = 27.0 * (palm.posture - joint_position) - 7.0 * qvel
        acceleration = inverse @ desired + null @ posture
        if self.wrist_kv_extra > 0.0:
            acceleration[4:] -= self.wrist_kv_extra * qvel[4:]
        if self.joint_limit_horizon > 0.0:
            horizon = self.joint_limit_horizon
            predicted = joint_position + horizon * qvel
            lower = 2 * (palm.limits[:, 0] + self.joint_limit_margin - predicted) / horizon**2
            upper = 2 * (palm.limits[:, 1] - self.joint_limit_margin - predicted) / horizon**2
            if self.soft_limit_band > 0.:
                margin = np.where(qvel >= 0., palm.limits[:, 1] - joint_position,
                                  joint_position - palm.limits[:, 0])
                outward = np.clip(1. - margin / self.soft_limit_band, 0., 1.)
                acceleration -= self.limit_damping * outward**2 * qvel
            acceleration = np.clip(acceleration, lower, upper)
        return np.clip(acceleration, -1000, 1000)

    def write_arm_torques(self) -> None:
        mujoco.mj_mulM(self.model, self.data, self.torques, self.qacc)
        self.torques += self.data.qfrc_bias
        for palm in self.palms:
            limits = self.model.actuator_forcerange[palm.motors]
            command = self.torques[palm.dofs]
            if self.motor_profile == "realistic":
                speed = self.data.qvel[palm.dofs]
                if self.sensor_velocity_error is not None:
                    speed = speed + self.sensor_velocity_error[palm.dofs]
                damping = self.model.dof_damping if self.disturbance is None else self.disturbance.damping_feedback
                command = command + damping[palm.dofs] * speed
                command += self.model.dof_frictionloss[palm.dofs] * np.tanh(speed / 0.05)
                # Predict the original short-lag motor response one substep ahead.
                # The voltage envelope bounds this compensation during fast motion.
                drive = self.data.act[self.model.actuator_actadr[palm.motors]]
                arm_idx = 0 if palm is self.palms[0] else 1
                base_scale = (
                    self.arm_lead_scale
                    if (self.arm_lead_scale is not None and self.arm_lead_mask[arm_idx])
                    else self.lead_scale
                )
                if self.wrist_lead_scale is None:
                    lead_gains = self.release_lead * base_scale
                else:
                    w_scale = self.wrist_lead_scale if np.all(self.wrist_lead_mask[arm_idx]) else base_scale
                    lead_gains = self.release_lead * np.array(
                        [base_scale] * 4 + [w_scale] * 3
                    )
                command += lead_gains * (command - drive)
                capacity = np.clip(1.0 - np.abs(speed) / MOTOR_NO_LOAD_SPEED, 0.0, 1.0)
                limits = limits * capacity[:, None]
            if self.throw_integral_gain:
                axes = palm.dofs
                previous = self.integral_torque[axes]
                error = self.speed_error[axes]
                increment = self.model.opt.timestep * self.throw_integral_gain * error
                cap = .08 * self.model.actuator_forcerange[palm.motors, 1]
                trial = np.clip(previous + increment, -cap, cap)
                candidate = command + trial
                blocked = ((candidate > limits[:, 1]) & (increment > 0.)) | (
                    (candidate < limits[:, 0]) & (increment < 0.)
                )
                self.integral_torque[axes] = np.where(self.throwing[axes],
                                                     np.where(blocked, previous, trial), 0.)
                command = command + self.integral_torque[axes]
            self.data.ctrl[palm.motors] = np.clip(command, limits[:, 0], limits[:, 1])
            if self.disturbance is not None:
                self.disturbance.voltage_limit[palm.motors] = limits[:, 1]
        if self.disturbance is not None:
            self.disturbance.deliver()

    @staticmethod
    def finger_pose(palm: Palm, phase: str, progress: float = 0.0):
        if phase == "cradle":
            u = smoothstep(progress)
            amount, kp, kv = 0.11 + 0.22 * u, 0.43 + 1.85 * u, 0.050 + 0.030 * u
        elif phase == "release":
            amount, kp, kv = 0.33 * (1.0 - smoothstep(progress)), 2.25, 0.077
        else:
            amount, kp, kv = (0.10, 1.55, 0.064) if phase == "open" else (0.14, 1.66, 0.070)
        return palm.finger_bias + amount * palm.finger_signs, kp, kv

    def fingers(self, palm: Palm, phase: str, progress: float = 0.0) -> None:
        pose, kp, kv = self.finger_pose(palm, phase, progress)
        palm.finger_target += 0.23 * (pose - palm.finger_target)
        self.data.ctrl[palm.fingers] = palm.finger_target
        kp_vec = np.full(len(palm.fingers), kp, dtype=float)
        if self.disturbance is not None and self.disturbance.include_fingers:
            arm_idx = 0 if palm is self.palms[0] else 1
            kp_vec = kp_vec * self.disturbance.finger_gain_scale[arm_idx * 7 : (arm_idx + 1) * 7]
        self.model.actuator_gainprm[palm.fingers, 0] = kp_vec
        self.model.actuator_biasprm[palm.fingers, 1] = -kp_vec
        self.model.actuator_biasprm[palm.fingers, 2] = -kv

    def fingers_custom(
        self,
        palm: Palm,
        amounts: np.ndarray,
        kp: float,
        kv: float,
        smoothing: float = 0.23,
        thumb2_scale: float | None = None,
    ) -> None:
        """Command 7-DOF Dex3-1 finger position servos with joint limits and L2 gain drift."""
        signs = palm.finger_signs.copy()
        if thumb2_scale is not None:
            signs[2] = np.sign(signs[2]) * abs(thumb2_scale) if abs(signs[2]) > 0 else 0.0
        joints = self.model.actuator_trnid[palm.fingers, 0]
        pose = np.clip(
            palm.finger_bias + amounts * signs,
            self.model.jnt_range[joints, 0],
            self.model.jnt_range[joints, 1],
        )
        palm.finger_target += smoothing * (pose - palm.finger_target)
        self.data.ctrl[palm.fingers] = palm.finger_target
        kp_vec = np.full(len(palm.fingers), kp, dtype=float)
        if self.disturbance is not None and self.disturbance.include_fingers:
            arm_idx = 0 if palm is self.palms[0] else 1
            kp_vec = kp_vec * self.disturbance.finger_gain_scale[arm_idx * 7 : (arm_idx + 1) * 7]
        self.model.actuator_gainprm[palm.fingers, 0] = kp_vec
        self.model.actuator_biasprm[palm.fingers, 1] = -kp_vec
        self.model.actuator_biasprm[palm.fingers, 2] = -kv


def front_camera(viewer, model: mujoco.MjModel, camera: str = "obs_front") -> None:
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = model.camera(camera).id
        viewer.opt.geomgroup[5] = False
        for flag in (mujoco.mjtVisFlag.mjVIS_CONTACTPOINT, mujoco.mjtVisFlag.mjVIS_ISLAND,
                     mujoco.mjtVisFlag.mjVIS_ACTIVATION):
            viewer.opt.flags[flag] = False
