"""Model-based three-ball cascade with ballistic preview and physical contact."""

from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

import mujoco
import numpy as np


MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / "juggler.xml"
GRAVITY = 9.81
BEAT = 0.312
FLIGHT_TIME = 2.0 * BEAT
FIRST_RELEASE = BEAT - 0.05
THROW_STROKE = 0.115
CATCH_SINK = 0.035
RELEASE_AIM_DEPTH = 0.07715805483903311
SCOOP_FORE_AFT = 0.80
LOW_Y = 0.082
LOW_Z = 0.055
FLICK_WRIST = np.array([0.058, -0.070, 0.075])
RELEASE_VELOCITY_CORRECTION = np.array([-0.076, -0.005, -0.133349535289232])
VELOCITY_GUIDANCE = 1.45
SIDES = ("left", "right")
JOINTS = (
    "shoulder_yaw", "shoulder_pitch", "upper_roll", "elbow_pitch",
    "forearm_roll", "wrist_pitch", "wrist_yaw",
)
POSTURE_BLEND = 0.21766392808747376
HOME = np.array([
    0.18 * POSTURE_BLEND, 0.44, -0.38 * POSTURE_BLEND, 0.80 + 0.24 * POSTURE_BLEND,
    1.36 * POSTURE_BLEND, -1.24, 1.02 * POSTURE_BLEND,
])
POSTURE_YAW = 0.55 * (1.0 - POSTURE_BLEND) + 0.18 * POSTURE_BLEND
POSTURE_ROLL = -1.1 * (1.0 - POSTURE_BLEND) - 0.38 * POSTURE_BLEND
NULL_KP = 38.0
RESET_NULL = 0.12
CATCH = np.array([[0.454, 0.258, 0.810], [0.454, -0.258, 0.810]])
RELEASE = np.array([[0.431, 0.118, 0.890], [0.431, -0.118, 0.890]])
DOWN = np.array([0.0, 0.0, -GRAVITY])
ZERO = np.zeros(3)
ORIENTATION_SCALE = 0.27
STOP_ACCELERATION = np.array([0.0, 0.0, -36.0])
DAMPING = 0.022**2 * np.eye(6)
FINGERS = (("thumb", 2), ("index", 3), ("middle", 3), ("ring", 3), ("little", 3))
READY = np.array([0.08, 0.04] + [0.04, -0.06, -0.10] * 4)
OPEN = np.array([0.10, 0.02] + [0.07, -0.11, -0.15] * 4)
CRADLE = np.array([-0.01, -0.11] + [-0.03, -0.16, -0.18] * 4)
EXTEND = np.array([0.15, 0.16] + [0.14, 0.20, 0.18] * 4)


def predict_landing(
    position: np.ndarray, velocity: np.ndarray, catch_z: float, gravity: float = GRAVITY
) -> tuple[np.ndarray, float] | None:
    """Return the later (descending) intersection with a horizontal catch plane."""
    discriminant = velocity[2] ** 2 + 2.0 * gravity * (position[2] - catch_z)
    if discriminant < 0.0:
        return None
    remaining = (velocity[2] + np.sqrt(discriminant)) / gravity
    if remaining <= 0.0:
        return None
    landing = position + remaining * velocity
    landing[2] = catch_z
    return landing, float(remaining)


def launch_velocity(start: np.ndarray, target: np.ndarray, duration: float) -> np.ndarray:
    return (target - start) / duration - 0.5 * DOWN * duration


@dataclass
class Quintic:
    """Minimum-jerk segment with endpoint position, velocity, and acceleration."""

    start: float
    end: float
    coefficients: np.ndarray

    @classmethod
    def between(
        cls, start: float, end: float, p0: np.ndarray, v0: np.ndarray, a0: np.ndarray,
        p1: np.ndarray, v1: np.ndarray, a1: np.ndarray,
    ) -> "Quintic":
        duration = end - start
        if duration <= 0.0:
            raise ValueError("quintic duration must be positive")
        c0 = p0.copy()
        c1 = duration * v0
        c2 = 0.5 * duration**2 * a0
        dp = p1 - (c0 + c1 + c2)
        dv = duration * v1 - (c1 + 2.0 * c2)
        da = duration**2 * a1 - 2.0 * c2
        return cls(start, end, np.stack((
            c0, c1, c2, 10 * dp - 4 * dv + 0.5 * da,
            -15 * dp + 7 * dv - da, 6 * dp - 3 * dv + 0.5 * da,
        )))

    def at(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        duration = self.end - self.start
        u = float(np.clip((time - self.start) / duration, 0.0, 1.0))
        p0, p1, p2, p3, p4, p5 = self.coefficients
        position = p0 + u * (p1 + u * (p2 + u * (p3 + u * (p4 + u * p5))))
        velocity = (p1 + u * (2 * p2 + u * (3 * p3 + u * (4 * p4 + 5 * u * p5)))) / duration
        acceleration = (2 * p2 + u * (6 * p3 + u * (12 * p4 + 20 * u * p5))) / duration**2
        return position, velocity, acceleration


def smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


@dataclass
class ScoopArc:
    """An elliptical loading arc with zero velocity at its low point."""

    start: float
    end: float
    origin: np.ndarray
    tangent: np.ndarray
    low: np.ndarray

    def at(self, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        duration = self.end - self.start
        u = float(np.clip((time - self.start) / duration, 0.0, 1.0))
        theta = 0.5 * np.pi * smoothstep(u)
        theta_d = 0.5 * np.pi * 30.0 * u**2 * (1.0 - u)**2 / duration
        theta_dd = 0.5 * np.pi * 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u) / duration**2
        sine, cosine = np.sin(theta), np.cos(theta)
        delta = self.low - self.origin
        plane = np.r_[delta[:2], 0.0]
        dip = np.array([0.0, 0.0, delta[2]])
        position = (
            self.origin + plane * (1.0 - cosine) + dip * sine
            + self.tangent * duration * u * (1.0 - u)**3
        )
        velocity = (
            theta_d * (plane * sine + dip * cosine)
            + self.tangent * (1.0 - u)**2 * (1.0 - 4.0 * u)
        )
        acceleration = (
            theta_dd * (plane * sine + dip * cosine)
            + theta_d**2 * (plane * cosine - dip * sine)
            + self.tangent * (-6.0 + 18.0 * u - 12.0 * u**2) / duration
        )
        return position, velocity, acceleration


class HandPhase(Enum):
    CATCH = auto()
    LOAD = auto()
    THROW = auto()
    RECOVER = auto()


@dataclass
class Flight:
    receiver: int
    arrival: float
    released_at: float | None = None
    palm_z_at_release: float = 0.0
    max_ball_z: float = 0.0


@dataclass
class Hand:
    site: int
    body: int
    qpos: np.ndarray
    dofs: np.ndarray
    motors: np.ndarray
    fingers: np.ndarray
    phase: HandPhase = HandPhase.CATCH
    ball: int | None = None
    release_time: float = 0.0
    desired_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    load: ScoopArc | None = None
    throw: Quintic | None = None
    recover: Quintic | None = None
    catch_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    catch_tilt: np.ndarray = field(default_factory=lambda: np.zeros(2))
    posture: np.ndarray = field(default_factory=lambda: HOME.copy())
    wrist: np.ndarray = field(default_factory=lambda: np.zeros(3))
    wrist_speed: np.ndarray = field(default_factory=lambda: np.zeros(3))
    finger_position: np.ndarray = field(default_factory=lambda: np.zeros(14))
    catch_since: float = 0.0
    catch_counted: bool = False
    incoming_flight: Flight | None = None
    support_steps: int = 0
    separated_at: float | None = None
    separated_palm_z: float = 0.0
    separated_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    release_correction: np.ndarray = field(default_factory=lambda: np.zeros(2))


class CascadeController:
    """Target the hands only, and observe catches and releases from contact."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.ball_qpos = [self.data.joint(f"ball_{i}_free").qpos for i in range(3)]
        self.ball_qvel = [self.data.joint(f"ball_{i}_free").qvel for i in range(3)]
        self.ball_geoms = {self.model.geom(f"ball_{i}_geom").id: i for i in range(3)}
        self.hand_geoms = {}
        for geom in range(self.model.ngeom):
            if self.model.geom_contype[geom] != 2:
                continue
            body_name = self.model.body(self.model.geom_bodyid[geom]).name
            for side, name in enumerate(SIDES):
                if body_name.startswith(name + "_"):
                    self.hand_geoms[geom] = side
        self.floor = self.model.geom("floor").id
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros_like(self.jacp)
        self.jacp_dot = np.zeros_like(self.jacp)
        self.jacr_dot = np.zeros_like(self.jacp)
        self.qacc_command = np.zeros(self.model.nv)
        self.torques = np.zeros(self.model.nv)
        self.reset()

    def _load_hand(self, side: str) -> Hand:
        joints = [self.model.joint(f"{side}_{name}").id for name in JOINTS]
        fingers = [
            self.model.actuator(f"{side}_{name}_{j}_servo").id
            for name, count in FINGERS for j in range(1, count + 1)
        ]
        return Hand(
            self.model.site(f"{side}_palm_center").id, self.model.body(f"{side}_hand").id,
            self.model.jnt_qposadr[joints], self.model.jnt_dofadr[joints],
            np.array([self.model.actuator(f"{side}_{name}_motor").id for name in JOINTS]),
            np.array(fingers),
        )

    @property
    def active_balls(self) -> int:
        return 3 - len(self.dropped)

    @property
    def continuous_time(self) -> float:
        return self.data.time if self.failure_time is None else self.failure_time

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.hands = [self._load_hand(side) for side in SIDES]
        for i, hand in enumerate(self.hands):
            hand.posture[[0, 2]] = [POSTURE_YAW, POSTURE_ROLL]
            hand.posture[[0, 2, 4, 6]] *= 1.0 if i == 0 else -1.0
            self.data.qpos[hand.qpos] = hand.posture
            self._place_hand(hand, CATCH[i])
        self.flights: dict[int, Flight] = {}
        self.dropped: set[int] = set()
        self.failure_time: float | None = None
        self.catches = 0
        self.catches_per_ball = np.zeros(3, dtype=int)
        self.releases = 0
        self.air_collisions = 0
        self.max_release_error = 0.0
        self.flight_count = 0
        self.flight_min = float("inf")
        self.flight_max = 0.0
        self.apex_rises: list[float] = []
        self.last_throw: tuple[float, int] | None = None
        self.rhythm_misses = 0

        # These are the only writes to ball position and velocity.
        self.ball_qpos[0][:3] = self.data.site_xpos[self.hands[0].site]
        self.ball_qpos[0][2] += 0.001
        for ball, launcher, arrival in ((1, 0, FIRST_RELEASE), (2, 1, FIRST_RELEASE + BEAT)):
            receiver = 1 - launcher
            age = FLIGHT_TIME - arrival
            velocity = launch_velocity(RELEASE[launcher], CATCH[receiver], FLIGHT_TIME)
            self.ball_qpos[ball][:3] = RELEASE[launcher] + age * velocity + 0.5 * age**2 * DOWN
            self.ball_qvel[ball][:3] = velocity + age * DOWN
            self.flights[ball] = Flight(receiver, arrival)
        mujoco.mj_forward(self.model, self.data)
        self._begin_scoop(0, 0, FIRST_RELEASE, None)

    def _place_hand(self, hand: Hand, target: np.ndarray) -> None:
        limits = self.model.jnt_range[self.model.dof_jntid[hand.dofs]]
        for _ in range(55):
            mujoco.mj_forward(self.model, self.data)
            error = target - self.data.site_xpos[hand.site]
            angular = self._orientation_error(hand, np.eye(3))
            jac = self._jacobian(hand)
            inverse = np.linalg.solve(jac @ jac.T + DAMPING, jac).T
            null = np.eye(7) - np.linalg.pinv(jac, rcond=1e-4) @ jac
            dq = inverse @ np.r_[error, ORIENTATION_SCALE * angular]
            dq += RESET_NULL * (null @ (hand.posture - self.data.qpos[hand.qpos]))
            self.data.qpos[hand.qpos] = np.clip(
                self.data.qpos[hand.qpos] + np.clip(dq, -0.14, 0.14), limits[:, 0], limits[:, 1]
            )

    def _orientation_error(self, hand: Hand, reference: np.ndarray) -> np.ndarray:
        rotation = self.data.site_xmat[hand.site].reshape(3, 3)
        return 0.5 * np.cross(rotation.T, reference.T).sum(axis=0)

    def _jacobian(self, hand: Hand) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, hand.site)
        return np.vstack((self.jacp[:, hand.dofs], ORIENTATION_SCALE * self.jacr[:, hand.dofs]))

    def _palm_velocity(self, hand: Hand) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, hand.site)
        return self.jacp[:, hand.dofs] @ self.data.qvel[hand.dofs]

    def _begin_scoop(self, side: int, ball: int, release: float, flight: Flight | None) -> None:
        hand = self.hands[side]
        hand.ball = ball
        hand.release_time = release
        hand.phase = HandPhase.LOAD
        hand.catch_since = self.data.time
        hand.incoming_flight = flight
        hand.catch_counted = flight is None
        hand.support_steps = 0
        hand.separated_at = None
        hand.release_correction[:] = 0.0

        position = self.data.site_xpos[hand.site].copy()
        velocity = self._palm_velocity(hand)
        planned_release = RELEASE[side].copy()
        # Aim for the physical cradle below the preview plane.
        aim = CATCH[1 - side] - np.array([0.0, 0.0, RELEASE_AIM_DEPTH])
        hand.desired_velocity = launch_velocity(planned_release, aim, FLIGHT_TIME)
        throw_start = release - THROW_STROKE
        inward = -1.0 if side == 0 else 1.0
        command_velocity = hand.desired_velocity + RELEASE_VELOCITY_CORRECTION * [1.0, inward, 1.0]
        x_shift = SCOOP_FORE_AFT * (planned_release[0] - CATCH[side, 0])
        low = CATCH[side] + [x_shift, inward * LOW_Y, -LOW_Z]
        hand.load = ScoopArc(self.data.time, throw_start, position, velocity, low)
        hand.throw = Quintic.between(
            throw_start, release, low, ZERO, ZERO, planned_release,
            command_velocity, STOP_ACCELERATION,
        )
        hand.recover = Quintic.between(
            release, release + BEAT - 0.055, planned_release, command_velocity,
            STOP_ACCELERATION, CATCH[side], ZERO, ZERO,
        )
        hand.catch_offset[:] = 0.0

    def _capture(self, side: int) -> None:
        hand = self.hands[side]
        hand.catch_counted = True
        self.catches += 1
        self.catches_per_ball[hand.ball] += 1
        flight = hand.incoming_flight
        if flight.released_at is not None:
            duration = hand.catch_since - flight.released_at
            self.flight_count += 1
            self.flight_min = min(self.flight_min, duration)
            self.flight_max = max(self.flight_max, duration)
            self.apex_rises.append(flight.max_ball_z - flight.palm_z_at_release)

    def _release(self, side: int) -> None:
        hand = self.hands[side]
        speed_error = float(np.linalg.norm(hand.separated_velocity - hand.desired_velocity))
        self.max_release_error = max(self.max_release_error, speed_error)
        t = hand.separated_at
        if self.last_throw is not None:
            previous_time, previous_side = self.last_throw
            if side == previous_side or abs(t - previous_time - BEAT) > 0.055:
                self.rhythm_misses += 1
        self.last_throw = (t, side)
        self.releases += 1
        self.flights[hand.ball] = Flight(
            1 - side, hand.release_time + FLIGHT_TIME, t,
            hand.separated_palm_z, float(self.ball_qpos[hand.ball][2]),
        )
        hand.ball = None

    def _target(
        self, side: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        hand = self.hands[side]
        now = self.data.time
        inward = -1.0 if side == 0 else 1.0
        if hand.load is not None and now < hand.throw.start:
            hand.phase = HandPhase.LOAD
            position, velocity, acceleration = hand.load.at(now)
            tilt = np.array([inward * -0.020, -0.035, inward * 0.026])
            return position, velocity, acceleration, tilt, float("inf")
        if hand.throw is not None and now < hand.release_time:
            hand.phase = HandPhase.THROW
            position, velocity, acceleration = hand.throw.at(now)
            u = (now - hand.throw.start) / THROW_STROKE
            flick = smoothstep((u - 0.45) / 0.55)
            tilt = flick * FLICK_WRIST * [-inward, 1.0, inward]
            if hand.ball is not None:
                # Shape the palm velocity using the ball's measured travel
                # during the last part of the contact stroke.
                guidance = smoothstep((u - 0.54) / 0.46)
                slip = hand.desired_velocity[:2] - self.ball_qvel[hand.ball][:2]
                correction = np.clip(VELOCITY_GUIDANCE * guidance * slip, -0.42, 0.42)
                hand.release_correction += self.dt * correction
                velocity[:2] += correction
            position[:2] += hand.release_correction
            return position, velocity, acceleration, tilt, float("inf")
        if hand.recover is not None and now < hand.recover.end:
            hand.phase = HandPhase.RECOVER
            position, velocity, acceleration = hand.recover.at(now)
            position[:2] += hand.release_correction * (1.0 - smoothstep((now - hand.release_time) / 0.13))
            recovery = smoothstep((now - hand.release_time) / 0.085)
            tilt = (1.0 - recovery) * FLICK_WRIST * [-inward, 1.0, inward]
        else:
            hand.phase = HandPhase.CATCH
            position, velocity, acceleration = CATCH[side].copy(), ZERO.copy(), ZERO.copy()
            tilt = ZERO.copy()

        incoming = min(
            ((flight.arrival, ball) for ball, flight in self.flights.items() if flight.receiver == side),
            default=None,
        )
        goal = np.zeros(3)
        tilt_goal = np.zeros(2)
        distance = float("inf")
        if incoming is not None:
            planned_arrival, ball = incoming
            p = self.ball_qpos[ball][:3]
            v = self.ball_qvel[ball][:3]
            if v[2] < 0.0:
                distance = float(np.linalg.norm(p - self.data.site_xpos[hand.site]))
                preview = predict_landing(p, v, CATCH[side, 2])
                if preview is not None and preview[1] < 0.28:
                    landing, eta = preview
                    tangential_capture = -0.65 * v[:2] * eta * smoothstep(1.0 - eta / 0.063)
                    goal[:2] = np.clip(
                        landing[:2] - CATCH[side, :2] + tangential_capture, -0.105, 0.105
                    )
                    goal[2] = -CATCH_SINK * smoothstep(1.0 - eta / 0.057)
                    # Tilt the normal slightly upstream along the incoming tangent.
                    upstream = -v[:2] / max(1.0, -v[2])
                    tilt_goal = smoothstep(1.0 - eta / 0.13) * np.clip(
                        [-upstream[1] * 0.46, upstream[0] * 0.46], -0.15, 0.15
                    )
                elif planned_arrival - 0.11 < now < planned_arrival + 0.14:
                    goal = hand.catch_offset.copy()
                    tilt_goal = hand.catch_tilt.copy()
        old_offset = hand.catch_offset.copy()
        hand.catch_offset += 0.13 * (goal - hand.catch_offset)
        hand.catch_tilt += 0.10 * (tilt_goal - hand.catch_tilt)
        position += hand.catch_offset
        velocity += np.clip((hand.catch_offset - old_offset) / self.dt, -0.85, 0.85)
        tilt[:2] += hand.catch_tilt
        return position, velocity, acceleration, tilt, distance

    def _command(self) -> None:
        self.qacc_command[:] = 0.0
        for side, hand in enumerate(self.hands):
            target, velocity, acceleration, tilt, distance = self._target(side)
            self._finger_impedance(hand, distance)
            jac = self._jacobian(hand)
            mujoco.mj_jacDot(
                self.model, self.data, self.jacp_dot, self.jacr_dot,
                self.data.site_xpos[hand.site], hand.body,
            )
            qvel = self.data.qvel[hand.dofs]
            jac_dot = np.vstack((
                self.jacp_dot[:, hand.dofs], ORIENTATION_SCALE * self.jacr_dot[:, hand.dofs]
            ))
            previous_wrist = hand.wrist.copy()
            hand.wrist += 0.15 * (tilt - hand.wrist)
            previous_speed = hand.wrist_speed.copy()
            hand.wrist_speed = np.clip((hand.wrist - previous_wrist) / self.dt, -4.5, 4.5)
            wrist_acceleration = np.clip((hand.wrist_speed - previous_speed) / self.dt, -90, 90)
            angle = np.linalg.norm(hand.wrist)
            rotation = np.eye(3)
            if angle > 1e-8:
                quaternion = np.empty(4)
                mujoco.mju_axisAngle2Quat(quaternion, hand.wrist / angle, angle)
                mujoco.mju_quat2Mat(rotation.reshape(-1), quaternion)
            error = np.r_[
                target - self.data.site_xpos[hand.site],
                ORIENTATION_SCALE * self._orientation_error(hand, rotation),
            ]
            impact = hand.ball is not None and self.data.time - hand.catch_since < 0.035
            kp, kv = (1100.0, 60.0) if impact else (1770.0, 73.0)
            desired = (
                np.r_[acceleration, ORIENTATION_SCALE * wrist_acceleration] + kp * error
                + kv * (np.r_[velocity, ORIENTATION_SCALE * hand.wrist_speed] - jac @ qvel)
                - jac_dot @ qvel
            )
            inverse = np.linalg.solve(jac @ jac.T + DAMPING, jac).T
            null = np.eye(7) - inverse @ jac
            qacc = inverse @ desired + null @ (NULL_KP * (hand.posture - self.data.qpos[hand.qpos]) - 8.0 * qvel)
            self.qacc_command[hand.dofs] = np.clip(qacc, -1200.0, 1200.0)
        mujoco.mj_mulM(self.model, self.data, self.torques, self.qacc_command)
        self.torques += self.data.qfrc_bias
        for hand in self.hands:
            limits = self.model.actuator_forcerange[hand.motors]
            self.data.ctrl[hand.motors] = np.clip(
                self.torques[hand.dofs], limits[:, 0], limits[:, 1]
            )

    def _finger_impedance(self, hand: Hand, distance: float) -> None:
        t = self.data.time
        impact = t - hand.catch_since
        if hand.phase == HandPhase.LOAD:
            closure = smoothstep((impact - 0.023) / 0.067)
            pose = OPEN + closure * (CRADLE - OPEN)
            kp, kv = 0.42 + 2.10 * closure, 0.048 + 0.041 * closure
        elif hand.phase == HandPhase.THROW:
            flick = smoothstep(1.0 - (hand.release_time - t) / 0.047)
            pose, kp, kv = CRADLE + flick * (EXTEND - CRADLE), 2.60, 0.079
        elif distance < 0.25:
            pose, kp, kv = OPEN, 1.52, 0.069
        else:
            pose, kp, kv = READY, 1.75, 0.075
        hand.finger_position += 0.22 * (pose - hand.finger_position)
        self.data.ctrl[hand.fingers] = hand.finger_position
        self.model.actuator_gainprm[hand.fingers, 0] = kp
        self.model.actuator_biasprm[hand.fingers, 1] = -kp
        self.model.actuator_biasprm[hand.fingers, 2] = -kv

    def _contacts(self, descending: list[bool]) -> None:
        supported: set[tuple[int, int]] = set()
        ball_contacts: set[tuple[int, int]] = set()
        for contact in self.data.contact:
            if contact.efc_address < 0:
                continue
            first, second = map(int, contact.geom)
            a, b = self.ball_geoms.get(first), self.ball_geoms.get(second)
            if a is not None and b is not None:
                ball_contacts.add((a, b))
            elif a is not None or b is not None:
                ball, other = (a, second) if a is not None else (b, first)
                if other == self.floor and ball not in self.dropped:
                    self.dropped.add(ball)
                    self.flights.pop(ball, None)
                elif other in self.hand_geoms:
                    supported.add((self.hand_geoms[other], ball))
        held = {ball for _, ball in supported}
        airborne_collision = any(
            a not in held and b not in held and a not in self.dropped and b not in self.dropped
            for a, b in ball_contacts
        )
        self.air_collisions += int(airborne_collision)
        if (self.dropped or airborne_collision) and self.failure_time is None:
            self.failure_time = self.data.time

        now = self.data.time
        for side, hand in enumerate(self.hands):
            if hand.ball is None:
                continue
            ball = hand.ball
            if ball in self.dropped:
                hand.ball = None
                continue
            if (side, ball) in supported:
                hand.support_steps += 1
                hand.separated_at = None
                if not hand.catch_counted and hand.support_steps * self.dt >= 0.018:
                    self._capture(side)
            else:
                if hand.separated_at is None:
                    hand.separated_at = now
                    hand.separated_palm_z = float(self.data.site_xpos[hand.site, 2])
                    hand.separated_velocity[:] = self.ball_qvel[ball][:3]
                if (
                    now - hand.separated_at >= 0.004 - 1e-9
                    and hand.separated_at >= hand.release_time - 0.065
                    and hand.separated_velocity[2] > 0.85
                    and self.ball_qpos[ball][2] > self.data.site_xpos[hand.site, 2] + 0.003
                ):
                    self._release(side)

        for side, ball in sorted(supported):
            flight = self.flights.get(ball)
            hand = self.hands[side]
            if flight is None or flight.receiver != side or hand.ball is not None:
                continue
            if (
                flight.arrival - 0.16 <= now <= flight.arrival + 0.13 and descending[ball]
                and np.linalg.norm(self.ball_qpos[ball][:3] - self.data.site_xpos[hand.site]) < 0.090
            ):
                self._begin_scoop(side, ball, flight.arrival + BEAT, flight)
                del self.flights[ball]

    def step(self) -> None:
        descending = [qvel[2] < -0.15 for qvel in self.ball_qvel]
        self._command()
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        for ball, flight in self.flights.items():
            flight.max_ball_z = max(flight.max_ball_z, float(self.ball_qpos[ball][2]))
        self._contacts(descending)
