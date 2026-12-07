"""Per-palm ballistic catch preview and elliptical throw reference."""

import numpy as np

from .cascade_controller import Quintic, ScoopArc, predict_landing
from .g1_kinematics import smoothstep


PLANNED_APEX_RISE_M = 0.43
CONTACT_DWELL_S = 0.055
CATCH_SINK_M = 0.022
ZERO = np.zeros(3)


class SingleBallPrior:
    def __init__(self, home, gravity, height_base, destination=None):
        self.home = home.copy()
        self.gravity = gravity
        self.height_base = height_base
        self.destination = destination
        self.load: ScoopArc | None = None
        self.throw: Quintic | None = None
        self.recover: Quintic | None = None
        self.catch_xy = self.home[:2].copy()

    def update(self, now, palm_position, palm_velocity, held_since):
        if self.recover is not None and now < self.recover.end:
            return
        if held_since is None or now - held_since < CONTACT_DWELL_S:
            return

        low = self.home + [0.0, 0.025, -0.050]
        release = self.home + [0.0, 0.0, 0.074]
        apex = self.height_base + PLANNED_APEX_RISE_M
        if self.destination is not None:
            lateral_travel = self.destination[1] - self.home[1]
            low[1] = self.home[1] + 0.25 * lateral_travel
            release[1] = self.home[1] + 0.33 * lateral_travel
        launch = np.array([0.0, 0.0, np.sqrt(2.0 * self.gravity * (apex - release[2]))])
        if self.destination is not None:
            aim = self.destination[2] - CATCH_SINK_M
            flight_time = (launch[2] + np.sqrt(2.0 * self.gravity * (apex - aim))) / self.gravity
            launch[:2] = (self.destination[:2] - release[:2]) / flight_time
        brake = np.array([0.0, 0.0, -32.0])
        self.load = ScoopArc(now, now + 0.110, palm_position.copy(), palm_velocity, low)
        self.throw = Quintic.between(
            self.load.end, self.load.end + 0.095, low, ZERO, ZERO, release, launch, brake
        )
        self.recover = Quintic.between(
            self.throw.end, self.throw.end + 0.220, release, launch, brake,
            self.home, ZERO, ZERO,
        )

    def reference(self, now, position, velocity, held_since, *, track=False):
        if self.load is not None and now < self.load.end:
            progress = (now - self.load.start + 0.025) / 0.10
            return (*self.load.at(now), "cradle", progress)
        if self.throw is not None and now < self.throw.end:
            progress = 1.0 - (self.throw.end - now) / 0.047
            return (*self.throw.at(now), "release", progress)
        if self.recover is not None and now < self.recover.end:
            return (*self.recover.at(now), "open", 0.0)

        target, target_velocity = self.home.copy(), ZERO.copy()
        if velocity[2] < 0.0:
            plane = self.home[2] - CATCH_SINK_M
            preview = predict_landing(position, velocity, plane, self.gravity)
            if preview is not None:
                landing, remaining = preview
                target[:2] = np.clip(landing[:2], self.home[:2] - 0.10, self.home[:2] + 0.10)
                if track:
                    self.catch_xy[:] = target[:2]
                u = float(np.clip(1.0 - remaining / 0.075, 0.0, 1.0))
                target[2] -= CATCH_SINK_M * smoothstep(u)
                target_velocity[2] = -CATCH_SINK_M * 30.0 * u**2 * (1.0 - u)**2 / 0.075
            else:
                target[:2] = self.catch_xy
                if position[2] < plane:
                    target[2] = plane
        fingers = "open" if held_since is None else "cradle"
        return target, target_velocity, ZERO, fingers, 0.1
