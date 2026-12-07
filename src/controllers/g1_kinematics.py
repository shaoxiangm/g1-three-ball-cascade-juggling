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
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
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
        return self.jacp[:, palm.dofs] @ self.data.qvel[palm.dofs]

    def cartesian_acceleration(
        self, palm: Palm, target: np.ndarray, rotation: np.ndarray,
        velocity: np.ndarray, angular_velocity: np.ndarray,
        acceleration: np.ndarray, angular_acceleration: np.ndarray,
        *, compliant: bool = False,
    ) -> np.ndarray:
        jac = self.jacobian(palm)
        mujoco.mj_jacDot(self.model, self.data, self.dot_p, self.dot_r,
                         self.data.site_xpos[palm.site], palm.body)
        jdot = np.vstack((self.dot_p[:, palm.dofs], ROTATION_WEIGHT * self.dot_r[:, palm.dofs]))
        qvel = self.data.qvel[palm.dofs]
        kp, kv = (1050.0, 58.0) if compliant else (1550.0, 70.0)
        desired = (
            np.r_[acceleration, ROTATION_WEIGHT * angular_acceleration]
            + kp * self.pose_error(palm, target, rotation)
            + kv * (np.r_[velocity, ROTATION_WEIGHT * angular_velocity] - jac @ qvel)
            - jdot @ qvel
        )
        inverse = self.inverse(jac)
        null = np.eye(7) - inverse @ jac
        posture = 27.0 * (palm.posture - self.data.qpos[palm.qpos]) - 7.0 * qvel
        return np.clip(inverse @ desired + null @ posture, -1000, 1000)

    def write_arm_torques(self) -> None:
        mujoco.mj_mulM(self.model, self.data, self.torques, self.qacc)
        self.torques += self.data.qfrc_bias
        for palm in self.palms:
            limits = self.model.actuator_forcerange[palm.motors]
            self.data.ctrl[palm.motors] = np.clip(
                self.torques[palm.dofs], limits[:, 0], limits[:, 1]
            )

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
        self.model.actuator_gainprm[palm.fingers, 0] = kp
        self.model.actuator_biasprm[palm.fingers, 1] = -kp
        self.model.actuator_biasprm[palm.fingers, 2] = -kv


def front_camera(viewer, model: mujoco.MjModel) -> None:
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = model.camera("obs_front").id
        viewer.opt.geomgroup[5] = False
        for flag in (mujoco.mjtVisFlag.mjVIS_CONTACTPOINT, mujoco.mjtVisFlag.mjVIS_ISLAND,
                     mujoco.mjtVisFlag.mjVIS_ACTIVATION):
            viewer.opt.flags[flag] = False
