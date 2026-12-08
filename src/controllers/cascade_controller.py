"""Model-based three-ball cascade with ballistic preview and physical contact."""

from dataclasses import dataclass, field, replace
from enum import Enum, auto

import mujoco
import numpy as np


from .g1_kinematics import G1Kinematics, MODEL_PATH, WORKSPACE, Palm, smoothstep
from .side_feeder import SideFeeder
from .realism import L2Disturbance, L2Settings

try:
    from ..control.ball_estimator import VisionChain, VisionSettings
except ImportError:
    from control.ball_estimator import VisionChain, VisionSettings

STARTUP_MODES = ("steady", "feeder")
OPENING_BEAT = 0.2989
FEEDER_TRIGGER_DELAY = 0.0042
FEEDER_CATCH_TO_RELEASE = 0.2498
GRAVITY = 9.81
BEAT = 0.29414819091454625
FLIGHT_TIME = 2.0 * BEAT
FIRST_RELEASE = BEAT - 0.05
THROW_STROKE = 0.09755159314028089
CATCH_SINK = 0.030
RELEASE_AIM_DEPTH = 0.02361582320738364
SCOOP_FORE_AFT = 0.80
LOW_Y = 0.08331364122824891
LOW_Z = 0.042
FLICK_WRIST = np.array([0.048, -0.055, 0.053])
RELEASE_VELOCITY_CORRECTION = np.array([-0.06248155627227875, -0.048662141542893014, -0.17619518087533467])
VELOCITY_GUIDANCE = 1.45
CATCH = np.array([[0.25412272636083266, 0.16338800486013008, 0.92],
                  [0.25412272636083266, -0.16338800486013008, 0.92]])
RELEASE = np.array([[0.25053020177507296, 0.05314749575447827, 0.9789103147973413],
                    [0.25053020177507296, -0.05314749575447827, 0.9789103147973413]])
DOWN = np.array([0.0, 0.0, -GRAVITY])
ZERO = np.zeros(3)
STOP_ACCELERATION = np.array([0.0, 0.0, -32.0])


@dataclass(frozen=True)
class CascadePattern:
    catch: np.ndarray
    release: np.ndarray
    flight_time: float
    catch_to_release: float
    recovery_time: float
    first_release: float
    initial_settle: float
    low_y: float
    initial_ages: tuple[float, float]
    catch_sink: float = CATCH_SINK
    load_depth: float = LOW_Z


DEMO_PATTERN = CascadePattern(
    CATCH, RELEASE, FLIGHT_TIME, BEAT, BEAT - 0.055, FIRST_RELEASE, 0.0, LOW_Y,
    (FLIGHT_TIME - FIRST_RELEASE, FLIGHT_TIME - (FIRST_RELEASE + BEAT)),
)

PHASE3_LANE_OFFSET_M = 0.035
PHASE3_FLIGHT_TIME = float(np.sqrt(8.0 * 0.55 / GRAVITY))
# Catch outside the home palms and release inside the single-ball release lane.
# The forward release waypoint also separates the rising and falling trajectories.
_phase3_outward = PHASE3_LANE_OFFSET_M * np.array([1.0, -1.0])
_phase3_catch = WORKSPACE.copy()
_phase3_catch[:, 0] = 0.235
_phase3_catch[:, 1] += _phase3_outward
_phase3_release = WORKSPACE + 0.16 * (WORKSPACE[::-1] - WORKSPACE) + [0.0, 0.0, 0.065]
_phase3_release[:, 0] = 0.270
_phase3_release[:, 1] -= _phase3_outward
PHASE3_PATTERN = CascadePattern(
    catch=_phase3_catch,
    release=_phase3_release,
    flight_time=PHASE3_FLIGHT_TIME,
    catch_to_release=0.341,
    recovery_time=0.181,
    first_release=0.299,
    initial_settle=0.017,
    low_y=0.107,
    initial_ages=(2 * PHASE3_FLIGHT_TIME / 3, PHASE3_FLIGHT_TIME / 3),
)


# Keep the R016 lane geometry and flight time, with retimed handovers after feeding.
FEEDER_PATTERN = replace(
    PHASE3_PATTERN, first_release=0.3037, initial_settle=0.0294,
    catch_to_release=0.3481, recovery_time=0.1517, low_y=0.1119,
    catch_sink=0.03015, load_depth=0.04215,
)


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
    from_feeder: bool = False


@dataclass
class Hand:
    palm: Palm
    phase: HandPhase = HandPhase.CATCH
    ball: int | None = None
    release_time: float = 0.0
    desired_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    load: ScoopArc | None = None
    throw: Quintic | None = None
    recover: Quintic | None = None
    catch_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    catch_tilt: np.ndarray = field(default_factory=lambda: np.zeros(2))
    wrist: np.ndarray = field(default_factory=lambda: np.zeros(3))
    wrist_speed: np.ndarray = field(default_factory=lambda: np.zeros(3))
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

    def __init__(
        self, kinematics: G1Kinematics | None = None, *, pattern: CascadePattern = DEMO_PATTERN,
        startup_mode: str = "steady", l2_settings: L2Settings | None = None,
        effects: frozenset[str] = frozenset(),
        vision_settings: VisionSettings | None = None, use_estimator: bool = True,
    ) -> None:
        if kinematics is None:
            model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
            self.kin = G1Kinematics(model, mujoco.MjData(model))
        else:
            self.kin = kinematics
        self.model, self.data = self.kin.model, self.kin.data
        self.vision_settings, self.use_estimator = vision_settings, use_estimator
        self.vision = None
        if vision_settings is not None:
            if startup_mode != "feeder":
                raise ValueError("Vision presets require feeder startup")
            self.sensor_qpos = np.concatenate([p.qpos for p in self.kin.palms])
            self.sensor_dofs = np.concatenate([p.dofs for p in self.kin.palms])
            self.kin.sensor_angle_error = np.zeros(self.model.nv)
            self.kin.sensor_velocity_error = np.zeros(self.model.nv)
        self.pattern = pattern
        if startup_mode not in STARTUP_MODES:
            raise ValueError(f"Unknown startup mode: {startup_mode}")
        self.startup_mode = startup_mode
        self.dt = float(self.model.opt.timestep)
        self.ball_qpos = [self.data.joint(f"ball_{i}_free").qpos for i in range(3)]
        self.ball_qvel = [self.data.joint(f"ball_{i}_free").qvel for i in range(3)]
        self.ball_geoms = {self.model.geom(f"ball_{i}_geom").id: i for i in range(3)}
        self.hand_geoms = self.kin.contacts
        self.floor = self.model.geom("floor").id
        self.disturbance = L2Disturbance(self.kin, l2_settings, effects) if l2_settings is not None else None
        if self.disturbance is not None:
            if startup_mode != "feeder" or self.kin.motor_profile != "realistic":
                raise ValueError("L2 requires feeder startup and realistic drives")
            self.kin.disturbance = self.disturbance
        if kinematics is None:
            self.reset()

    @property
    def active_balls(self) -> int:
        return 3 - len(self.dropped)

    @property
    def continuous_time(self) -> float:
        return self.data.time if self.failure_time is None else self.failure_time

    def reset(
        self, xy_offsets: np.ndarray | None = None, *, rng: np.random.Generator | None = None,
    ) -> None:
        if self.disturbance is not None:
            if rng is None:
                raise ValueError("L2 reset requires an episode generator")
            self.disturbance.restore_plant()
        mujoco.mj_resetData(self.model, self.data)
        self.kin.enable_balls(3)
        self.hands = [Hand(palm) for palm in self.kin.palms]
        for i, hand in enumerate(self.hands):
            self.kin.place(hand.palm, self.pattern.catch[i])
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
        self.opening_releases: list[float] = []

        # These are the only writes to ball position and velocity.
        self.ball_qpos[0][:3] = self.data.site_xpos[self.hands[0].palm.site]
        self.ball_qpos[0][2] += 0.001
        self.feeder = SideFeeder(self.model, self.data) if self.startup_mode == "feeder" else None
        if self.feeder is not None:
            self.ball_qpos[1][:3] = self.data.site_xpos[self.hands[1].palm.site]
            self.ball_qpos[1][2] += 0.001
            self.ball_qpos[2][:3] = self.data.site_xpos[self.feeder.site]
        else:
            self._seed_steady_flights()
        if xy_offsets is not None:
            for ball, offset in enumerate(xy_offsets):
                if ball != 2 or self.feeder is None:
                    self.ball_qpos[ball][:2] += offset
        mujoco.mj_forward(self.model, self.data)
        if self.disturbance is not None:
            self.disturbance.reset(rng, self.feeder)
        if self.vision_settings is not None:
            if rng is None:
                raise ValueError("Vision reset requires an episode generator")
            fixtures = np.vstack((self.pattern.catch + [0., 0., .001], self.data.site_xpos[self.feeder.site]))
            self.vision = VisionChain(self.vision_settings, self.dt, rng, fixtures, self.use_estimator)
            self.update_vision()
        self.first_release_pending = self.pattern.initial_settle > 0.0 or self.feeder is not None
        self.right_release_pending = self.feeder is not None
        if not self.first_release_pending:
            self._begin_scoop(0, 0, self.pattern.first_release, None)

    def sensed_position(self, ball: int) -> np.ndarray:
        return self.ball_qpos[ball][:3] if self.vision is None else self.vision.positions[ball]

    def sensed_velocity(self, ball: int) -> np.ndarray:
        return self.ball_qvel[ball][:3] if self.vision is None else self.vision.velocities[ball]

    def descending(self) -> list[bool]:
        return [self.sensed_velocity(ball)[2] < -0.15 for ball in range(3)]

    def update_vision(self) -> None:
        if self.vision is None:
            return
        supported = [False, False, self.feeder.supports_ball()]
        for contact in self.data.contact:
            if contact.efc_address < 0:
                continue
            first, second = contact.geom
            if first in self.ball_geoms and second in self.hand_geoms:
                supported[self.ball_geoms[first]] = True
            elif second in self.ball_geoms and first in self.hand_geoms:
                supported[self.ball_geoms[second]] = True
        self.vision.update([qpos[:3] for qpos in self.ball_qpos], supported)
        true_q = self.data.qpos[self.sensor_qpos]
        true_dq = self.data.qvel[self.sensor_dofs]
        q, dq = self.vision.read_encoders(true_q, true_dq)
        self.kin.sensor_angle_error[self.sensor_dofs] = q - true_q
        self.kin.sensor_velocity_error[self.sensor_dofs] = dq - true_dq

    def _seed_steady_flights(self) -> None:
        for launcher, age in enumerate(self.pattern.initial_ages):
            ball, receiver = launcher + 1, 1 - launcher
            origin = self.pattern.release[launcher]
            velocity = launch_velocity(origin, self.pattern.catch[receiver], self.pattern.flight_time)
            self.ball_qpos[ball][:3] = origin + age * velocity + 0.5 * age**2 * DOWN
            self.ball_qvel[ball][:3] = velocity + age * DOWN
            self.flights[ball] = Flight(receiver, self.pattern.flight_time - age)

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

        position = self.data.site_xpos[hand.palm.site].copy()
        velocity = self.kin.palm_velocity(hand.palm)
        planned_release = self.pattern.release[side].copy()
        # Aim for the physical cradle below the preview plane.
        aim = self.pattern.catch[1 - side] - np.array([0.0, 0.0, RELEASE_AIM_DEPTH])
        hand.desired_velocity = launch_velocity(planned_release, aim, self.pattern.flight_time)
        throw_start = release - THROW_STROKE
        inward = -1.0 if side == 0 else 1.0
        command_velocity = hand.desired_velocity + RELEASE_VELOCITY_CORRECTION * [1.0, inward, 1.0]
        x_shift = SCOOP_FORE_AFT * (planned_release[0] - self.pattern.catch[side, 0])
        low = self.pattern.catch[side] + [x_shift, inward * self.pattern.low_y, -self.pattern.load_depth]
        hand.load = ScoopArc(self.data.time, throw_start, position, velocity, low)
        hand.throw = Quintic.between(
            throw_start, release, low, ZERO, ZERO, planned_release,
            command_velocity, STOP_ACCELERATION,
        )
        hand.recover = Quintic.between(
            release, release + self.pattern.recovery_time, planned_release, command_velocity,
            STOP_ACCELERATION, self.pattern.catch[side], ZERO, ZERO,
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
            if side == previous_side or abs(t - previous_time - self.pattern.catch_to_release) > 0.055:
                self.rhythm_misses += 1
        self.last_throw = (t, side)
        self.releases += 1
        if self.feeder is not None and len(self.opening_releases) < 2:
            self.opening_releases.append(t)
        if self.feeder is not None and side == 0 and hand.ball == 0 and self.feeder.start_time is None:
            self.feeder.start_time = self.data.time + FEEDER_TRIGGER_DELAY
        self.flights[hand.ball] = Flight(
            1 - side, hand.release_time + self.pattern.flight_time, t,
            hand.separated_palm_z, float(self.sensed_position(hand.ball)[2]),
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
                slip = hand.desired_velocity[:2] - self.sensed_velocity(hand.ball)[:2]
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
            position, velocity, acceleration = self.pattern.catch[side].copy(), ZERO.copy(), ZERO.copy()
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
            p = self.sensed_position(ball)
            v = self.sensed_velocity(ball)
            if v[2] < 0.0:
                distance = float(np.linalg.norm(p - self.data.site_xpos[hand.palm.site]))
                preview = predict_landing(p, v, self.pattern.catch[side, 2])
                if preview is not None and preview[1] < 0.28:
                    landing, eta = preview
                    tangential_capture = -0.65 * v[:2] * eta * smoothstep(1.0 - eta / 0.063)
                    goal[:2] = np.clip(
                        landing[:2] - self.pattern.catch[side, :2] + tangential_capture, -0.105, 0.105
                    )
                    goal[2] = -self.pattern.catch_sink * smoothstep(1.0 - eta / 0.057)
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

    def command(self, residuals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.disturbance is not None:
            self.disturbance.read_encoders()
        if self.first_release_pending and self.data.time >= self.pattern.initial_settle:
            self.first_release_pending = False
            self._begin_scoop(0, 0, self.pattern.first_release, None)
        if self.right_release_pending and self.data.time >= self.pattern.initial_settle + OPENING_BEAT:
            self.right_release_pending = False
            self._begin_scoop(1, 1, self.pattern.first_release + OPENING_BEAT, None)
        if self.feeder is not None:
            self.feeder.command()
        self.kin.qacc[:] = 0.0
        references, targets = np.empty((2, 3)), np.empty((2, 3))
        for side, hand in enumerate(self.hands):
            target, velocity, acceleration, tilt, distance = self._target(side)
            references[side] = target
            if residuals is not None:
                target = target + residuals[side]
            targets[side] = target
            impact_time = self.data.time - hand.catch_since
            if hand.phase == HandPhase.LOAD:
                self.kin.fingers(hand.palm, "cradle", (impact_time - 0.023) / 0.067)
            elif hand.phase == HandPhase.THROW:
                self.kin.fingers(hand.palm, "release",
                                 1.0 - (hand.release_time - self.data.time) / 0.047)
            else:
                self.kin.fingers(hand.palm, "open" if distance < 0.25 else "rest")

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
            self.kin.qacc[hand.palm.dofs] = self.kin.cartesian_acceleration(
                hand.palm, target, rotation, velocity, hand.wrist_speed,
                acceleration, wrist_acceleration, compliant=hand.ball is not None
                and impact_time < 0.035,
            )
        self.kin.write_arm_torques()
        return references, targets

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
        if self.feeder is not None and self.feeder.supports_ball():
            held.add(2)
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
                    hand.separated_palm_z = float(self.data.site_xpos[hand.palm.site, 2])
                    hand.separated_velocity[:] = self.sensed_velocity(ball)
                if self.vision is not None:
                    # Delayed vision may need another frame after tactile separation.
                    hand.separated_velocity[:] = self.sensed_velocity(ball)
                if (
                    now - hand.separated_at >= 0.004 - 1e-9
                    and hand.separated_at >= hand.release_time - 0.065
                    and hand.separated_velocity[2] > 0.85
                    and self.sensed_position(ball)[2] > self.data.site_xpos[hand.palm.site, 2] - 0.025
                ):
                    self._release(side)

        for side, ball in sorted(supported):
            flight = self.flights.get(ball)
            hand = self.hands[side]
            if flight is None or flight.receiver != side or hand.ball is not None:
                continue
            if (
                flight.arrival - 0.16 <= now <= flight.arrival + 0.13 and descending[ball]
                and np.linalg.norm(self.sensed_position(ball) - self.data.site_xpos[hand.palm.site]) < 0.090
            ):
                release = flight.arrival + self.pattern.catch_to_release
                if flight.from_feeder:
                    release = max(now + THROW_STROKE + 0.02, flight.arrival + FEEDER_CATCH_TO_RELEASE)
                self._begin_scoop(side, ball, release, flight)
                del self.flights[ball]

    def observe_contacts(self, descending: list[bool]) -> None:
        if self.feeder is not None and self.feeder.observe_release(self.sensed_velocity(2)[2]):
            prediction = predict_landing(self.sensed_position(2), self.sensed_velocity(2), self.pattern.catch[0, 2])
            if prediction is not None:
                self.flights[2] = Flight(0, self.data.time + prediction[1], from_feeder=True)
            elif self.vision is not None:
                self.flights[2] = Flight(0, self.data.time + .40, from_feeder=True)
        for ball, flight in self.flights.items():
            flight.max_ball_z = max(flight.max_ball_z, float(self.sensed_position(ball)[2]))
        self._contacts(descending)

    def step(self) -> None:
        descending = self.descending()
        self.command()
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.update_vision()
        self.observe_contacts(descending)
