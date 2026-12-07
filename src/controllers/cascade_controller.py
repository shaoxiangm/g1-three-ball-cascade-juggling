"""Model-based three-ball cascade with ballistic preview and contact-gated grasping."""

from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

import mujoco
import numpy as np


MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / "juggler.xml"
GRAVITY = 9.81
BEAT = 0.34
FLIGHT_TIME = 2.0 * BEAT
FIRST_RELEASE = 0.24
THROW_STROKE = 0.115
CATCH_SINK = 0.030
RELEASE_AIM_DEPTH = 0.055
SIDES = ("left", "right")
JOINTS = (
    "shoulder_yaw", "shoulder_pitch", "upper_roll", "elbow_pitch",
    "forearm_roll", "wrist_pitch", "wrist_yaw",
)
HOME = np.array([0.0, 0.44, 0.0, 0.80, 0.0, -1.24, 0.0])
CATCH = np.array([[0.44, 0.295, 0.810], [0.44, -0.295, 0.810]])
RELEASE = np.array([[0.44, 0.12, 0.890], [0.44, -0.12, 0.890]])
DOWN = np.array([0.0, 0.0, -GRAVITY])
ZERO = np.zeros(3)
ORIENTATION_SCALE = 0.27
STOP_ACCELERATION = np.array([0.0, 0.0, -42.0])
DAMPING = 0.022**2 * np.eye(6)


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


class HandPhase(Enum):
    CATCH = auto()
    LOAD = auto()
    THROW = auto()
    RECOVER = auto()


@dataclass
class Flight:
    receiver: int
    arrival: float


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
    load: Quintic | None = None
    throw: Quintic | None = None
    recover: Quintic | None = None
    catch_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))


class CascadeController:
    """Simulate a warm-started cascade with dynamically released sand balls."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.ball_qpos = [self.data.joint(f"ball_{i}_free").qpos for i in range(3)]
        self.ball_qvel = [self.data.joint(f"ball_{i}_free").qvel for i in range(3)]
        self.ball_geoms = {self.model.geom(f"ball_{i}_geom").id: i for i in range(3)}
        self.hand_geoms = {
            g: h for g in range(self.model.ngeom)
            for h, side in enumerate(SIDES)
            if self.model.geom_contype[g] == 2
            and (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                  int(self.model.geom_bodyid[g])) or "").startswith(side + "_")
        }
        self.grasps = [
            [self.model.eq(f"{side}_grasp_{ball}").id for ball in range(3)] for side in SIDES
        ]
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
            i for i in range(self.model.nu)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").startswith(side + "_")
            and (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").endswith("_servo")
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
            self.data.qpos[hand.qpos] = HOME
            self._place_hand(hand, CATCH[i])
        self.flights: dict[int, Flight] = {}
        self.dropped: set[int] = set()
        self.failure_time: float | None = None
        self.catches = 0
        self.catches_per_ball = np.zeros(3, dtype=int)
        self.releases = 0
        self.air_collisions = 0
        self.max_release_error = 0.0
        self.last_release = np.full(3, np.nan)
        self.flight_count = 0
        self.flight_min = float("inf")
        self.flight_max = 0.0
        self.last_throw: tuple[float, int] | None = None
        self.rhythm_misses = 0

        self.ball_qpos[0][:3] = self.data.site_xpos[self.hands[0].site]
        # Only the initial state is seeded: one ball in the hand and the two
        # preceding throws already at different points on their free trajectories.
        for ball, launcher, arrival in ((1, 0, FIRST_RELEASE), (2, 1, FIRST_RELEASE + BEAT)):
            receiver = 1 - launcher
            age = FLIGHT_TIME - arrival
            velocity = launch_velocity(RELEASE[launcher], CATCH[receiver], FLIGHT_TIME)
            self.ball_qpos[ball][:3] = RELEASE[launcher] + age * velocity + 0.5 * age**2 * DOWN
            self.ball_qvel[ball][:3] = velocity + age * DOWN
            self.flights[ball] = Flight(receiver, arrival)
        mujoco.mj_forward(self.model, self.data)
        self._grasp(0, 0, FIRST_RELEASE, initial=True)
        mujoco.mj_forward(self.model, self.data)

    def _place_hand(self, hand: Hand, target: np.ndarray) -> None:
        limits = self.model.jnt_range[self.model.dof_jntid[hand.dofs]]
        for _ in range(55):
            mujoco.mj_forward(self.model, self.data)
            error = target - self.data.site_xpos[hand.site]
            angular = self._orientation_error(hand)
            if np.linalg.norm(error) < 1e-5 and np.linalg.norm(angular) < 1e-5:
                return
            jac = self._jacobian(hand)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + DAMPING,
                                          np.r_[error, ORIENTATION_SCALE * angular])
            self.data.qpos[hand.qpos] = np.clip(
                self.data.qpos[hand.qpos] + np.clip(dq, -0.14, 0.14), limits[:, 0], limits[:, 1]
            )

    def _orientation_error(self, hand: Hand) -> np.ndarray:
        rotation = self.data.site_xmat[hand.site].reshape(3, 3)
        return 0.5 * np.cross(rotation.T, np.eye(3)).sum(axis=0)

    def _jacobian(self, hand: Hand) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, hand.site)
        return np.vstack((self.jacp[:, hand.dofs], ORIENTATION_SCALE * self.jacr[:, hand.dofs]))

    def _palm_velocity(self, hand: Hand) -> np.ndarray:
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, hand.site)
        return self.jacp[:, hand.dofs] @ self.data.qvel[hand.dofs]

    def _grasp(self, side: int, ball: int, release_time: float, *, initial: bool = False) -> None:
        hand = self.hands[side]
        eq = self.grasps[side][ball]
        rotation = self.data.xmat[hand.body].reshape(3, 3)
        self.model.eq_data[eq, :3] = rotation.T @ (
            self.ball_qpos[ball][:3] - self.data.xpos[hand.body]
        )
        self.model.eq_data[eq, 3:6] = 0.0
        self.data.eq_active[eq] = True
        hand.ball, hand.release_time = ball, release_time
        hand.phase = HandPhase.LOAD

        position = self.data.site_xpos[hand.site].copy()
        velocity = self._palm_velocity(hand)
        offset = self.ball_qpos[ball][:3] - position
        # Calibrate the aim below the nominal catch plane to account for the
        # descending palm and the measured velocity lag at separation.
        aim = CATCH[1 - side] - np.array([0.0, 0.0, RELEASE_AIM_DEPTH])
        hand.desired_velocity = launch_velocity(RELEASE[side] + offset, aim, FLIGHT_TIME)
        start_throw = release_time - THROW_STROKE
        # The hand sinks after contact, then accelerates from the outside toward the center.
        low = CATCH[side] + [0.0, (-1.0 if side == 0 else 1.0) * 0.045, -0.064]
        hand.load = Quintic.between(
            self.data.time, start_throw, position, velocity, ZERO, low, ZERO, ZERO
        )
        hand.throw = Quintic.between(
            start_throw, release_time, low, ZERO, ZERO, RELEASE[side], hand.desired_velocity,
            STOP_ACCELERATION,
        )
        hand.catch_offset[:] = 0.0
        if not initial:
            self.catches += 1
            self.catches_per_ball[ball] += 1
            if np.isfinite(self.last_release[ball]):
                duration = self.data.time - self.last_release[ball]
                self.flight_count += 1
                self.flight_min = min(self.flight_min, duration)
                self.flight_max = max(self.flight_max, duration)

    def _release(self, side: int) -> None:
        hand = self.hands[side]
        ball = hand.ball
        t = self.data.time
        self.data.eq_active[self.grasps[side][ball]] = False
        speed_error = float(np.linalg.norm(self.ball_qvel[ball][:3] - hand.desired_velocity))
        self.max_release_error = max(self.max_release_error, speed_error)
        self.releases += 1
        self.last_release[ball] = t
        if self.last_throw is not None:
            previous_time, previous_side = self.last_throw
            if side == previous_side or abs(t - previous_time - BEAT) > self.dt + 1e-9:
                self.rhythm_misses += 1
        self.last_throw = (t, side)
        self.flights[ball] = Flight(1 - side, t + FLIGHT_TIME)
        position = self.data.site_xpos[hand.site].copy()
        velocity = self._palm_velocity(hand)
        hand.recover = Quintic.between(
            t, t + BEAT - 0.052, position, velocity, STOP_ACCELERATION,
            CATCH[side], ZERO, ZERO,
        )
        hand.phase = HandPhase.RECOVER
        hand.ball = None

    def _target(self, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hand = self.hands[side]
        t = self.data.time
        if hand.ball is not None:
            if t < hand.throw.start:
                hand.phase = HandPhase.LOAD
                return hand.load.at(t)
            hand.phase = HandPhase.THROW
            return hand.throw.at(t)
        if hand.recover is not None and t < hand.recover.end:
            hand.phase = HandPhase.RECOVER
            position, velocity, acceleration = hand.recover.at(t)
        else:
            hand.phase = HandPhase.CATCH
            position, velocity, acceleration = CATCH[side].copy(), ZERO.copy(), ZERO.copy()

        incoming = [
            (flight.arrival, ball) for ball, flight in self.flights.items()
            if flight.receiver == side
        ]
        offset_goal = np.zeros(3)
        if incoming:
            arrival, ball = min(incoming)
            if self.ball_qvel[ball][2] < 0.0 and arrival - t < 0.23:
                preview = predict_landing(
                    self.ball_qpos[ball][:3], self.ball_qvel[ball][:3], CATCH[side, 2]
                )
                if preview is not None:
                    landing, remaining = preview
                    offset_goal[:2] = np.clip(landing[:2] - CATCH[side, :2], -0.095, 0.095)
                    # Before first contact, give the palm downward velocity.
                    u = float(np.clip(1.0 - remaining / 0.055, 0.0, 1.0))
                    offset_goal[2] = -CATCH_SINK * (u * u * (3.0 - 2.0 * u))
                elif t < arrival + 0.12:
                    offset_goal = hand.catch_offset.copy()
        old_offset = hand.catch_offset.copy()
        hand.catch_offset += 0.20 * (offset_goal - hand.catch_offset)
        position += hand.catch_offset
        velocity += (hand.catch_offset - old_offset) / self.dt
        return position, velocity, acceleration

    def _command(self) -> None:
        self.qacc_command[:] = 0.0
        for side, hand in enumerate(self.hands):
            target, velocity, acceleration = self._target(side)
            jac = self._jacobian(hand)
            mujoco.mj_jacDot(
                self.model, self.data, self.jacp_dot, self.jacr_dot,
                self.data.site_xpos[hand.site], hand.body,
            )
            qvel = self.data.qvel[hand.dofs]
            jac_dot = np.vstack((
                self.jacp_dot[:, hand.dofs], ORIENTATION_SCALE * self.jacr_dot[:, hand.dofs]
            ))
            error = np.r_[
                target - self.data.site_xpos[hand.site],
                ORIENTATION_SCALE * self._orientation_error(hand),
            ]
            desired = np.r_[acceleration, ZERO] + 2200.0 * error + 82.0 * (
                np.r_[velocity, ZERO] - jac @ qvel
            ) - jac_dot @ qvel
            inverse = np.linalg.solve(jac @ jac.T + DAMPING, jac).T
            null = np.eye(7) - inverse @ jac
            qacc = inverse @ desired + null @ (22.0 * (HOME - self.data.qpos[hand.qpos]) - 8.0 * qvel)
            self.qacc_command[hand.dofs] = np.clip(qacc, -1400.0, 1400.0)
            finger_target = -0.16 if hand.phase == HandPhase.LOAD else 0.12
            if hand.phase == HandPhase.THROW and hand.release_time - self.data.time > 0.025:
                finger_target = -0.09
            self.data.ctrl[hand.fingers] = finger_target
        mujoco.mj_mulM(self.model, self.data, self.torques, self.qacc_command)
        self.torques += self.data.qfrc_bias - self.data.qfrc_passive
        for hand in self.hands:
            limits = self.model.actuator_ctrlrange[hand.motors]
            self.data.ctrl[hand.motors] = np.clip(
                self.torques[hand.dofs], limits[:, 0], limits[:, 1]
            )

    def _contacts(self) -> None:
        landed = set()
        air_collision = False
        for c in self.data.contact:
            if c.efc_address < 0:
                continue
            first, second = map(int, c.geom)
            one = self.ball_geoms.get(first)
            two = self.ball_geoms.get(second)
            if one is not None and two is not None:
                if one in self.flights and two in self.flights:
                    air_collision = True
            elif one is not None or two is not None:
                ball, other = (one, second) if one is not None else (two, first)
                if other == self.floor:
                    landed.add(ball)
                    continue
                side = self.hand_geoms.get(other)
                flight = self.flights.get(ball)
                if flight is None or side != flight.receiver:
                    continue
                hand = self.hands[side]
                t = self.data.time
                if (
                    hand.ball is None and flight.arrival - 0.105 <= t <= flight.arrival + 0.145
                    and np.linalg.norm(self.ball_qpos[ball][:3] - self.data.site_xpos[hand.site]) < 0.085
                ):
                    self._grasp(side, ball, flight.arrival + BEAT)
                    del self.flights[ball]
        if air_collision:
            self.air_collisions += 1
        for ball in sorted(landed - self.dropped):
            self.dropped.add(ball)
            self.flights.pop(ball, None)
        if (self.dropped or air_collision) and self.failure_time is None:
            self.failure_time = self.data.time

    def step(self) -> None:
        for side, hand in enumerate(self.hands):
            if hand.ball is not None and self.data.time + 1e-9 >= hand.release_time:
                self._release(side)
        self._command()
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._contacts()
