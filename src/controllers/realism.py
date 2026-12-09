"""Phase 3 realism presets and independently seeded L2 disturbances."""

from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

try:
    from ..control.ball_estimator import VISION_LEVELS
except ImportError:
    from control.ball_estimator import VISION_LEVELS


@dataclass(frozen=True)
class L2Settings:
    torque_sigma: float
    cogging: float
    delay_steps: tuple[int, int]
    tau_drift: float
    encoder_bias: float
    backlash_width: float
    mass: float
    friction: float
    damping: float
    gain: float
    fixture_m: float
    feeder_speed: float
    delay_prob: float = 1.0


def scale_l2_settings(settings: L2Settings | None, alpha: float, nominal_fixture_m: float = 0.00003) -> L2Settings | None:
    if settings is None or alpha >= 1.0 - 1e-12:
        return settings
    a = float(np.clip(alpha, 0.0, 1.0))
    return L2Settings(
        torque_sigma=settings.torque_sigma * a,
        cogging=settings.cogging * a,
        delay_steps=(0, 0) if a == 0.0 else settings.delay_steps,
        tau_drift=settings.tau_drift * a,
        encoder_bias=settings.encoder_bias * a,
        backlash_width=settings.backlash_width * a,
        mass=settings.mass * a,
        friction=settings.friction * a,
        damping=settings.damping * a,
        gain=settings.gain * a,
        fixture_m=nominal_fixture_m + a * (settings.fixture_m - nominal_fixture_m),
        feeder_speed=settings.feeder_speed * a,
        delay_prob=settings.delay_prob * a,
    )


EFFECTS = ("torque", "delay", "encoder", "physics")
L2_SETTINGS = {
    "l2_mild": L2Settings(.0075, .002, (0, 1), .10, .0015, .0008, .03, .10, .05, .05, .0003, .003),
    "l2_moderate": L2Settings(.020, .006, (1, 3), .15, .0030, .0016, .05, .15, .075, .075, .0010, .006),
    "l2_stress": L2Settings(.040, .012, (2, 5), .20, .0060, .0032, .08, .20, .10, .10, .0025, .010),
}
REALISM_LEVELS = ("l0_ideal", "l1_showcase", *L2_SETTINGS, *VISION_LEVELS)


def realism_options(level, effects=None):
    if level is not None and level not in REALISM_LEVELS:
        raise ValueError(f"Unknown realism level: {level}")
    selected = frozenset(EFFECTS if effects is None else effects)
    if selected.difference(EFFECTS) or (effects is not None and level not in L2_SETTINGS and level != "l3_vision_moderate"):
        raise ValueError("Effects must be named L2 disturbance groups and require an L2 level")
    if level is None:
        return None, None, None, selected
    startup, motor = ("steady", "ideal") if level == "l0_ideal" else ("feeder", "realistic")
    l2_level = "l2_mild" if level == "l3_vision_moderate" else level
    return startup, motor, L2_SETTINGS.get(l2_level), selected


class L2Disturbance:
    """Disturb measured encoders, delivered commands, and plant parameters."""

    def __init__(self, kin, settings, effects, include_fingers: bool = False):
        self.base_settings = settings
        self.settings, self.effects = settings, effects
        self.include_fingers = bool(include_fingers)
        self.model, self.data = kin.model, kin.data
        self.dofs = np.concatenate([p.dofs for p in kin.palms])
        self.qpos = np.concatenate([p.qpos for p in kin.palms])
        self.drives = np.concatenate([p.motors for p in kin.palms])
        self.ratings = self.model.actuator_forcerange[self.drives, 1].copy()
        self.balls = [self.model.body(f"ball_{i}").id for i in range(3)]
        self.contact_geoms = list(kin.contacts) + [self.model.geom(f"ball_{i}_geom").id for i in range(3)]
        self.nominal_mass = self.model.body_mass[self.balls].copy()
        self.nominal_inertia = self.model.body_inertia[self.balls].copy()
        self.nominal_friction = self.model.geom_friction[self.contact_geoms, 0].copy()
        self.nominal_damping = self.model.dof_damping[self.dofs].copy()
        self.nominal_gain = self.model.actuator_gainprm[self.drives, 0].copy()
        self.nominal_tau = self.model.actuator_dynprm[self.drives, 0].copy()
        self.damping_feedback = self.model.dof_damping.copy()
        self.voltage_limit = np.zeros(self.model.nu)
        self.position_error = np.zeros(self.model.nv)
        self.velocity_error = np.zeros(self.model.nv)
        self._model_scratch = mujoco.MjData(self.model) if "physics" in effects else None
        if self.include_fingers:
            self.finger_drives = np.concatenate([p.fingers for p in kin.palms])
            f_joints = self.model.actuator_trnid[self.finger_drives, 0]
            self.finger_qpos = self.model.jnt_qposadr[f_joints]
            self.finger_dofs = self.model.jnt_dofadr[f_joints]
            self.finger_ratings = self.model.actuator_forcerange[self.finger_drives, 1].copy()
            self.finger_ctrl_range = self.model.actuator_ctrlrange[self.finger_drives].copy()
            self.nominal_finger_damping = self.model.dof_damping[self.finger_dofs].copy()
            self.nominal_finger_tau = self.model.actuator_dynprm[self.finger_drives, 0].copy()
            self.finger_gain_scale = np.ones(len(self.finger_drives))
        else:
            self.finger_drives = np.empty(0, dtype=int)
            self.finger_gain_scale = np.empty(0)

    def scatter(self, nominal):
        return self.settings.fixture_m if "physics" in self.effects else nominal

    def restore_plant(self):
        if "physics" not in self.effects:
            return
        self.model.body_mass[self.balls] = self.nominal_mass
        self.model.body_inertia[self.balls] = self.nominal_inertia
        self.model.geom_friction[self.contact_geoms, 0] = self.nominal_friction
        self.model.dof_damping[self.dofs] = self.nominal_damping
        self.model.actuator_gainprm[self.drives, 0] = self.nominal_gain
        if self.include_fingers:
            self.model.dof_damping[self.finger_dofs] = self.nominal_finger_damping
            self.finger_gain_scale.fill(1.0)
        mujoco.mj_setConst(self.model, self._model_scratch)

    def reset(self, rng, feeder):
        # Fixed stream ordering keeps an enabled factor identical in an ablation.
        seeds = np.random.SeedSequence(int(rng.integers(0, 2**63))).spawn(len(EFFECTS))
        self.torque_rng, self.delay_rng, encoder_rng, physics_rng = (
            np.random.default_rng(seed) for seed in seeds
        )
        cfg = self.settings
        axes = len(self.drives)
        self.queue = deque()
        self.tick = 0
        self.received = np.zeros(axes)
        self.position_error.fill(0)
        self.velocity_error.fill(0)
        self.play = self.data.qpos[self.qpos].copy()
        self.previous_true = self.play.copy()
        if "encoder" in self.effects:
            self.bias = encoder_rng.uniform(-cfg.encoder_bias, cfg.encoder_bias, axes)
        if "delay" in self.effects:
            self.model.actuator_dynprm[self.drives, 0] = (
                self.nominal_tau * self.delay_rng.uniform(1-cfg.tau_drift, 1+cfg.tau_drift, axes)
            )
        if "physics" in self.effects:
            mass_scale = physics_rng.uniform(1-cfg.mass, 1+cfg.mass, len(self.balls))
            self.model.body_mass[self.balls] = self.nominal_mass * mass_scale
            self.model.body_inertia[self.balls] = self.nominal_inertia * mass_scale[:, None]
            # Both equal-priority surfaces receive the same multiplier.
            self.model.geom_friction[self.contact_geoms, 0] = (
                self.nominal_friction * physics_rng.uniform(1-cfg.friction, 1+cfg.friction)
            )
            self.model.dof_damping[self.dofs] = (
                self.nominal_damping * physics_rng.uniform(1-cfg.damping, 1+cfg.damping, axes)
            )
            self.model.actuator_gainprm[self.drives, 0] = (
                self.nominal_gain * physics_rng.uniform(1-cfg.gain, 1+cfg.gain, axes)
            )
            # Peak slide speed is acceleration times a fixed push duration.
            feeder.acceleration *= physics_rng.uniform(1-cfg.feeder_speed, 1+cfg.feeder_speed)
            mujoco.mj_setConst(self.model, self._model_scratch)
            mujoco.mj_forward(self.model, self.data)
        if self.include_fingers:
            f_seeds = np.random.SeedSequence(int(rng.integers(0, 2**63)) ^ 0x9E3779B97F4A7C15).spawn(len(EFFECTS))
            self.f_torque_rng, self.f_delay_rng, f_enc_rng, f_phys_rng = (
                np.random.default_rng(s) for s in f_seeds
            )
            f_axes = len(self.finger_drives)
            self.f_queue = deque()
            self.f_received = self.data.qpos[self.finger_qpos].copy()
            self.f_play = self.f_received.copy()
            self.f_previous_true = self.f_received.copy()
            self.f_bias = (
                f_enc_rng.uniform(-cfg.encoder_bias, cfg.encoder_bias, f_axes)
                if "encoder" in self.effects else np.zeros(f_axes)
            )
            if "delay" in self.effects:
                self.model.actuator_dynprm[self.finger_drives, 0] = (
                    self.nominal_finger_tau * self.f_delay_rng.uniform(1-cfg.tau_drift, 1+cfg.tau_drift, f_axes)
                )
            if "physics" in self.effects:
                self.model.dof_damping[self.finger_dofs] = (
                    self.nominal_finger_damping * f_phys_rng.uniform(1-cfg.damping, 1+cfg.damping, f_axes)
                )
                self.finger_gain_scale[:] = f_phys_rng.uniform(1-cfg.gain, 1+cfg.gain, f_axes)
                mujoco.mj_setConst(self.model, self._model_scratch)
                mujoco.mj_forward(self.model, self.data)
            else:
                self.finger_gain_scale.fill(1.0)

    def read_encoders(self):
        if "encoder" not in self.effects:
            return
        true = self.data.qpos[self.qpos]
        half_gap = self.settings.backlash_width / 2
        sensed = np.clip(self.play, true - half_gap, true + half_gap)
        self.position_error[self.dofs] = sensed + self.bias - true
        self.velocity_error[self.dofs] = (
            (sensed - self.play) - (true - self.previous_true)
        ) / self.model.opt.timestep
        self.play[:] = sensed
        self.previous_true[:] = true
        if self.include_fingers:
            f_true = self.data.qpos[self.finger_qpos]
            f_sensed = np.clip(self.f_play, f_true - half_gap, f_true + half_gap)
            self.position_error[self.finger_dofs] = f_sensed + self.f_bias - f_true
            self.velocity_error[self.finger_dofs] = (
                (f_sensed - self.f_play) - (f_true - self.f_previous_true)
            ) / self.model.opt.timestep
            self.f_play[:] = f_sensed
            self.f_previous_true[:] = f_true

    def deliver(self):
        if not self.effects.intersection(("delay", "torque")):
            return
        command = self.data.ctrl[self.drives]
        if "delay" in self.effects:
            low, high = self.settings.delay_steps
            if self.settings.delay_prob >= 1.0 - 1e-12:
                due = self.tick + int(self.delay_rng.integers(low, high + 1))
            elif self.settings.delay_prob <= 0.0 or self.delay_rng.random() >= self.settings.delay_prob:
                due = self.tick
            else:
                due = self.tick + int(self.delay_rng.integers(low, high + 1))
            if self.queue:
                due = max(due, self.queue[-1][0])
            self.queue.append((due, command))
            while self.queue and self.queue[0][0] <= self.tick:
                _, self.received = self.queue.popleft()
            command = self.received.copy()
        if "torque" in self.effects:
            ripple = self.settings.cogging * np.sin(14 * self.data.qpos[self.qpos])
            command += self.ratings * (self.torque_rng.normal(0, self.settings.torque_sigma, len(command)) + ripple)
        limit = self.voltage_limit[self.drives]
        self.data.ctrl[self.drives] = np.clip(command, -limit, limit)
        if self.include_fingers:
            f_cmd = self.data.ctrl[self.finger_drives].copy()
            if "delay" in self.effects:
                low, high = self.settings.delay_steps
                if self.settings.delay_prob >= 1.0 - 1e-12:
                    f_due = self.tick + int(self.f_delay_rng.integers(low, high + 1))
                elif self.settings.delay_prob <= 0.0 or self.f_delay_rng.random() >= self.settings.delay_prob:
                    f_due = self.tick
                else:
                    f_due = self.tick + int(self.f_delay_rng.integers(low, high + 1))
                if self.f_queue:
                    f_due = max(f_due, self.f_queue[-1][0])
                self.f_queue.append((f_due, f_cmd))
                while self.f_queue and self.f_queue[0][0] <= self.tick:
                    _, self.f_received = self.f_queue.popleft()
                f_cmd = self.f_received.copy()
            if "torque" in self.effects:
                f_ripple = self.settings.cogging * np.sin(14 * self.data.qpos[self.finger_qpos])
                f_dtau = self.finger_ratings * (
                    self.f_torque_rng.normal(0, self.settings.torque_sigma, len(f_cmd)) + f_ripple
                )
                f_kp = np.maximum(self.model.actuator_gainprm[self.finger_drives, 0], 0.5)
                f_cmd = f_cmd + f_dtau / f_kp
            self.data.ctrl[self.finger_drives] = np.clip(
                f_cmd, self.finger_ctrl_range[:, 0], self.finger_ctrl_range[:, 1]
            )
        self.tick += 1
