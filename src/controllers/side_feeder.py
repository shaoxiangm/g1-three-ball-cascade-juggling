"""One-axis contact launcher for the third sand ball."""

import numpy as np


class SideFeeder:
    """Push and brake the tray through its slide actuator."""

    acceleration = 37.5
    push_time = 0.062
    braking = 96.0

    def __init__(self, model, data):
        self.data = data
        joint = model.joint("feeder_slide")
        self.qpos, self.dof = joint.qposadr[0], joint.dofadr[0]
        self.motor = model.actuator("feeder_drive").id
        self.site = model.site("feeder_ball_center").id
        self.ball_geom = model.geom("ball_2_geom").id
        self.support_geoms = {
            model.geom(name).id for name in ("feeder_cup", "feeder_guide_a", "feeder_guide_b")
        }
        self.mass = float(model.body_mass[model.body("feeder_carriage").id] + model.dof_armature[self.dof])
        self.start_time = None
        self.had_support = False
        self.released = False
        self.separated_at = None

    def supports_ball(self):
        for contact in self.data.contact:
            first, second = map(int, contact.geom)
            if contact.efc_address >= 0 and (
                (first == self.ball_geom and second in self.support_geoms)
                or (second == self.ball_geom and first in self.support_geoms)
            ):
                return True
        return False

    def command(self):
        elapsed = 0.0 if self.start_time is None else self.data.time - self.start_time
        if elapsed < self.push_time:
            accel = self.acceleration if elapsed > 0.0 else 0.0
            speed = accel * elapsed
            position = 0.5 * speed * elapsed
        else:
            peak = self.acceleration * self.push_time
            braking_time = min(elapsed - self.push_time, peak / self.braking)
            speed = peak - self.braking * braking_time
            position = 0.5 * peak * self.push_time + 0.5 * (peak + speed) * braking_time
            accel = -self.braking if speed > 0.0 else 0.0

        payload = 0.070 if self.supports_ball() else 0.0
        force = (
            self.data.qfrc_bias[self.dof] + payload * 9.81 * 0.963418
            + (self.mass + payload) * accel + 0.13 * speed
            + 1550.0 * (position - self.data.qpos[self.qpos])
            + 31.0 * (speed - self.data.qvel[self.dof])
        )
        self.data.ctrl[self.motor] = np.clip(force, -85.0, 85.0)

    def observe_tactile_release(self):
        if self.supports_ball():
            self.had_support = True
            self.separated_at = None
        elif not self.released and self.had_support and self.start_time is not None:
            if self.data.time >= self.start_time + self.push_time - .004:
                if self.separated_at is None:
                    self.separated_at = self.data.time
                elif self.data.time - self.separated_at >= .006 - 1e-9:
                    self.released = True
                    return True
        return False

    def observe_release(self, velocity_z):
        if self.supports_ball():
            self.had_support = True
        elif self.had_support and self.start_time is not None and not self.released and velocity_z > 0.4:
            self.released = True
            return True
        return False
