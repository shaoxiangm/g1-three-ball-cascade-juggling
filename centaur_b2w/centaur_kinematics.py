"""Name-indexed MuJoCo kinematics wrapper for B2-W + G1 Centaur (no hard-coded slices)."""

from __future__ import annotations

import mujoco
import numpy as np

from src.controllers.g1_kinematics import G1Kinematics, MOTOR_ARMATURE, MOTOR_TAU, Palm, SIDES


B2W_LEGS = ("FL", "FR", "RL", "RR")
B2W_LEG_JOINTS = ("hip", "thigh", "calf")


class CentaurKinematics(G1Kinematics):
    """Subclass of G1Kinematics that walks up only to G1 torso_link and indexes all B2-W DOFs by name."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, motor_profile: str = "ideal") -> None:
        if motor_profile not in ("ideal", "realistic"):
            raise ValueError(f"Unknown motor profile: {motor_profile}")
        self.motor_profile = motor_profile
        self.disturbance = None
        self.sensor_angle_error = None
        self.sensor_velocity_error = None
        self.feedback_damping_scale = 1.0
        self.joint_limit_horizon = 0.0
        self.joint_limit_margin = 0.003
        self.soft_limit_band = 0.0
        self.limit_damping = 0.0
        self.throw_integral_gain = 0.0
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
        self.wrist_lead_mask = np.ones((2, 3), dtype=bool)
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
            int(joint): i
            for i, (joint, _) in enumerate(model.actuator_trnid)
            if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        }

        torso_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if torso_body < 0:
            raise ValueError("Missing torso_link body in Centaur model")
        self.torso_body_id = torso_body

        self.palms: list[Palm] = []
        for side, sign in zip(SIDES, (1, -1)):
            site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm_center")
            if site < 0:
                raise ValueError(f"Missing site {side}_palm_center")
            body = int(model.site_bodyid[site])
            chain: list[int] = []
            parent = body
            # Stop right at torso_link so B2-W floating_base_joint is never included in G1 arm DOFs.
            while parent > 0 and parent != torso_body:
                first = int(model.body_jntadr[parent])
                num = int(model.body_jntnum[parent])
                chain[0:0] = range(first, first + num)
                parent = int(model.body_parentid[parent])
            fingers = [
                idx for j, idx in by_joint.items()
                if model.joint(j).name.startswith(f"{side}_hand_")
            ]
            if len(chain) != 7 or len(fingers) != 7:
                raise ValueError(
                    f"{side} G1 chain expected 7 arm & 7 finger joints, got {len(chain)} arm & {len(fingers)} finger"
                )
            finger_joints = model.actuator_trnid[fingers, 0]
            finger_ranges = model.jnt_range[finger_joints]
            signs = np.where(np.abs(finger_ranges[:, 0]) > finger_ranges[:, 1], -1.0, 1.0)
            bias = np.zeros(len(fingers))
            for i, j in enumerate(finger_joints):
                jname = model.joint(j).name
                if jname.endswith("thumb_0_joint"):
                    signs[i] = 0.0
                elif jname.endswith("thumb_1_joint"):
                    bias[i] = -0.57 * sign
                elif jname.endswith("thumb_2_joint"):
                    signs[i] *= 0.25
            home = np.array([
                -0.20, sign * 0.36, sign * 0.10, 0.30,
                -sign * 1.40, -0.10, -sign * 0.07,
            ])
            self.palms.append(
                Palm(
                    site,
                    body,
                    model.jnt_qposadr[chain].copy(),
                    model.jnt_dofadr[chain].copy(),
                    np.array([by_joint[j] for j in chain]),
                    np.array(fingers),
                    model.jnt_range[chain].copy(),
                    home,
                    signs,
                    np.zeros(len(fingers)),
                    bias,
                )
            )

        if motor_profile == "realistic":
            dt = float(model.opt.timestep)
            self.release_lead = float(np.expm1(-dt / 0.003) / np.expm1(-dt / MOTOR_TAU) - 1.0)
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

        # Contact geoms for G1 hands & fingers only (contype == 2)
        self.contacts: dict[int, int] = {}
        for g in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name.startswith("left_") and model.geom_contype[g] == 2:
                self.contacts[g] = 0
            elif name.startswith("right_") and model.geom_contype[g] == 2:
                self.contacts[g] = 1

        # Name-indexed B2-W map
        self.b2w_trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "b2w_trunk")
        fb_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "b2w_floating_base_joint")
        self.b2w_free_qpos = int(model.jnt_qposadr[fb_jnt])
        self.b2w_free_dof = int(model.jnt_dofadr[fb_jnt])

        self.b2w_leg_qpos: dict[str, np.ndarray] = {}
        self.b2w_leg_dofs: dict[str, np.ndarray] = {}
        self.b2w_leg_actuators: dict[str, np.ndarray] = {}
        self.b2w_wheel_qpos: dict[str, int] = {}
        self.b2w_wheel_dofs: dict[str, int] = {}
        self.b2w_wheel_actuators: dict[str, int] = {}
        self.b2w_wheel_bodies: dict[str, int] = {}
        self.b2w_wheel_col_geoms: dict[str, int] = {}

        for leg in B2W_LEGS:
            j_ids = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"b2w_{leg}_{jn}_joint")
                for jn in B2W_LEG_JOINTS
            ]
            a_ids = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"b2w_{leg}_{jn}_drive")
                for jn in B2W_LEG_JOINTS
            ]
            self.b2w_leg_qpos[leg] = model.jnt_qposadr[j_ids].copy()
            self.b2w_leg_dofs[leg] = model.jnt_dofadr[j_ids].copy()
            self.b2w_leg_actuators[leg] = np.array(a_ids, dtype=int)

            wj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"b2w_{leg}_wheel_joint")
            wa = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"b2w_{leg}_wheel_drive")
            wb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"b2w_{leg}_wheel_link")
            wg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"b2w_{leg}_wheel_col")
            self.b2w_wheel_qpos[leg] = int(model.jnt_qposadr[wj])
            self.b2w_wheel_dofs[leg] = int(model.jnt_dofadr[wj])
            self.b2w_wheel_actuators[leg] = int(wa)
            self.b2w_wheel_bodies[leg] = int(wb)
            self.b2w_wheel_col_geoms[leg] = int(wg)
