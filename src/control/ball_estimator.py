"""Delayed position-only vision and contact-aware ballistic state estimation."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VisionSettings:
    fps: float
    latency_s: float
    position_sigma: tuple[float, float, float]
    drop_probability: float
    angle_sigma: float
    velocity_sigma: float
    quantum: float = 0.00025


def scale_vision_settings(cfg: VisionSettings | None, alpha: float, dt: float = 0.002) -> VisionSettings | None:
    if cfg is None or alpha >= 1.0 - 1e-12:
        return cfg
    a = float(np.clip(alpha, 0.0, 1.0))
    dt_cam = dt + a * (1.0 / cfg.fps - dt)
    return VisionSettings(
        fps=1.0 / dt_cam,
        latency_s=cfg.latency_s * a,
        position_sigma=tuple(s * a for s in cfg.position_sigma),
        drop_probability=cfg.drop_probability * a,
        angle_sigma=cfg.angle_sigma * a,
        velocity_sigma=cfg.velocity_sigma * a,
        quantum=cfg.quantum * a,
    )


VISION_LEVELS = {
    "l3_vision_mild": VisionSettings(100, .016, (.0015, .0015, .0025), .02, .0005, .015),
    "l3_vision_moderate": VisionSettings(60, .024, (.003, .003, .005), .05, .001, .030),
}
GRAVITY = np.array([0., 0., -9.81])


class AirborneTracker:
    """Ideal-position sensor with a two-frame velocity estimate during free flight."""

    def __init__(self, dt, balls):
        self.dt = dt
        self.positions = np.zeros((balls, 3))
        self.velocities = np.zeros((balls, 3))
        self.valid = np.zeros(balls, dtype=bool)
        self.visible = np.zeros(balls, dtype=bool)

    def occlude(self, ball):
        # Keep the previous measured state available for contact classification.
        self.visible[ball] = self.valid[ball] = False

    def observe(self, ball, measured):
        if self.visible[ball]:
            self.velocities[ball] = (measured - self.positions[ball]) / self.dt + .5 * self.dt * GRAVITY
            self.valid[ball] = True
        else:
            self.velocities[ball] = 0.
        self.positions[ball] = measured
        self.visible[ball] = True


class BallEstimator:
    """Posterior at the last capture time, projected forward through tactile history."""

    def __init__(self, start, dt, sigma):
        self.dt = dt
        self.r = np.square(sigma)
        self.state = np.column_stack((start, np.zeros(3)))
        self.cov = np.tile(np.diag([.004**2, .15**2]), (3, 1, 1))
        self.tick = 0
        self.supported = True

    def predict(self, tick, supports):
        state, cov = self.state.copy(), self.cov.copy()
        # Merge contiguous samples of the same contact mode into one prediction.
        start, supported = self.tick, self.supported
        for end in range(self.tick + 1, tick + 2):
            if end <= tick and supports[end] == supported:
                continue
            elapsed = (end - 1 - start) * self.dt
            if elapsed > 0:
                transition = np.array([[1., elapsed], [0., 1.]])
                power = 28.0 if supported else .10
                process = power * np.array([[elapsed**3/3, elapsed**2/2],
                                             [elapsed**2/2, elapsed]])
                state = state @ transition.T
                if not supported:
                    state[:, 0] += .5 * GRAVITY * elapsed**2
                    state[:, 1] += GRAVITY * elapsed
                cov = transition @ cov @ transition.T + process
            if end <= tick:
                # Contact state changes imply an unknown impulse and a fresh velocity estimate.
                cov[:, 1, 1] += .16 if supports[end] else .04
                step = np.array([[1., self.dt], [0., 1.]])
                state = state @ step.T
                if not supports[end]:
                    state[:, 0] += .5 * GRAVITY * self.dt**2
                    state[:, 1] += GRAVITY * self.dt
                cov = step @ cov @ step.T
                start, supported = end, supports[end]
        return state, cov

    def release_prior(self, tick, position, velocity, velocity_sigma):
        self.state = np.column_stack((position, velocity))
        self.cov = np.tile(np.diag([.012**2, velocity_sigma**2]), (3, 1, 1))
        self.tick, self.supported = tick, False

    def correct(self, tick, position, supports):
        state, cov = self.predict(tick, supports)
        column = cov[:, :, 0]
        gain = column / (cov[:, 0, 0] + self.r)[:, None]
        self.state = state + gain * (position - state[:, 0])[:, None]
        self.cov = cov - gain[:, :, None] * cov[:, None, 0, :]
        self.tick, self.supported = tick, supports[tick]


class VisionChain:
    """Sample positions at camera times and deliver observations after processing latency."""

    def __init__(self, cfg, dt, rng, initial_positions, use_estimator):
        self.cfg, self.dt, self.use_estimator = cfg, dt, use_estimator
        children = np.random.SeedSequence(int(rng.integers(0, 2**63))).spawn(2)
        self.camera_rng, self.encoder_rng = (np.random.default_rng(s) for s in children)
        self.latency_steps = round(cfg.latency_s / dt)
        self.next_frame = 0
        self.tick = -1
        self.queue = deque()
        self.positions = np.array(initial_positions, dtype=float)
        self.velocities = np.zeros_like(self.positions)
        self.capture_ticks = np.full(len(initial_positions), -1, dtype=int)
        self.supports = [[True] for _ in initial_positions]
        self.filters = [BallEstimator(p, dt, cfg.position_sigma) for p in initial_positions] if use_estimator else []
        self.received = 0
        self.dropped = 0

    def update(self, true_positions, supported):
        self.tick += 1
        if self.tick:
            for history, current in zip(self.supports, supported, strict=True):
                history.append(bool(current))
        if self.tick * self.dt + 1e-10 >= self.next_frame / self.cfg.fps:
            self.next_frame += 1
            visible = self.camera_rng.random(len(self.positions)) >= self.cfg.drop_probability
            measured = np.array(true_positions) + self.camera_rng.normal(0, self.cfg.position_sigma, self.positions.shape)
            self.queue.append((self.tick, visible, measured))
            self.dropped += int((~visible).sum())
        while self.queue and self.queue[0][0] + self.latency_steps <= self.tick:
            captured, visible, measured = self.queue.popleft()
            for i in np.flatnonzero(visible):
                if self.use_estimator:
                    if captured <= self.filters[i].tick and self.capture_ticks[i] >= 0:
                        continue  # An image taken before the tactile release cannot update its new prior.
                    self.filters[i].correct(captured, measured[i], self.supports[i])
                else:
                    prev = self.capture_ticks[i]
                    if prev >= 0:
                        self.velocities[i] = (measured[i] - self.positions[i]) / ((captured - prev) * self.dt)
                    self.positions[i] = measured[i]
                self.capture_ticks[i] = captured
                self.received += 1
        for i, filter_ in enumerate(self.filters):
            state, _ = filter_.predict(self.tick, self.supports[i])
            self.positions[i], self.velocities[i] = state.T

    def notify_release(self, ball, position, velocity, *, velocity_sigma=.35):
        if self.use_estimator:
            self.filters[ball].release_prior(self.tick, position, velocity, velocity_sigma)
            self.positions[ball] = position
            self.velocities[ball] = velocity

    def landing_uncertainty(self, ball, flight_time):
        if not self.use_estimator or self.capture_ticks[ball] < 0 or self.supports[ball][-1]:
            return None
        _, covariance = self.filters[ball].predict(self.tick, self.supports[ball])
        transition = np.array([1., flight_time])
        return float(np.sqrt(np.max(transition @ covariance[:2] @ transition)))

    def read_encoders(self, angles, velocities):
        q = angles + self.encoder_rng.normal(0, self.cfg.angle_sigma, angles.shape)
        if self.cfg.quantum > 0.0:
            q = np.round(q / self.cfg.quantum) * self.cfg.quantum
        dq = velocities + self.encoder_rng.normal(0, self.cfg.velocity_sigma, velocities.shape)
        return q, dq
