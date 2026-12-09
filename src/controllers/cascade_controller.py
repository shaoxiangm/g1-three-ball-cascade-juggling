"""Model-based three-ball cascade with ballistic preview and physical contact."""

from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum, auto

import mujoco
import numpy as np


from .g1_kinematics import G1Kinematics, MODEL_PATH, WORKSPACE, Palm, smoothstep
from .side_feeder import SideFeeder
from .realism import L2Disturbance, L2Settings, scale_l2_settings

try:
    from ..control.ball_estimator import AirborneTracker, VisionChain, VisionSettings, scale_vision_settings
except ImportError:
    from control.ball_estimator import AirborneTracker, VisionChain, VisionSettings, scale_vision_settings

STARTUP_MODES = ("steady", "feeder")
CONTROLLER_MODES = ("legacy", "hardened")
VISION_HARDENING = ("tactile", "slip_isolation", "aim_lock")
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
class ThrowFeedforward:
    """Open-loop calibration indexed by hand and opening versus return throw."""

    opening_velocity_trim: tuple[tuple[float, float, float], tuple[float, float, float]]
    return_velocity_trim: tuple[float, float, float]
    opening_depth_offset: float = 0.0
    opening_right_scoop_offset: float = 0.0
    opening_right_tilt: tuple[float, float] = (0.0, 0.0)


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
    opening_beat: float = OPENING_BEAT
    feeder_delay: float = FEEDER_TRIGGER_DELAY
    feeder_dwell: float = FEEDER_CATCH_TO_RELEASE
    catch_limit: float = .105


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


_safe_catch = FEEDER_PATTERN.catch.copy()
_safe_catch[1, 0] = .23527
_safe_release = FEEDER_PATTERN.release.copy()
_safe_release[:, 0] = [.26572, .26973]
HARDENED_PATTERN = replace(
    FEEDER_PATTERN, catch=_safe_catch, release=_safe_release,
    opening_beat=.29622, feeder_delay=.00496, feeder_dwell=.26948,
    catch_to_release=.35367, recovery_time=.14514, low_y=.11091, catch_limit=.10928,
)


R023_FEEDFORWARD = ThrowFeedforward(
    opening_velocity_trim=((-0.0067873316690774625, -0.1704050767757867, -0.011595214363531128), (-0.0336487446967456, -0.2513689503039134, -0.12238454437434931)),
    return_velocity_trim=(-0.07, -0.105, -0.025),
    opening_depth_offset=0.0048770674894020385,
    opening_right_scoop_offset=-0.0026424577246653546,
    opening_right_tilt=(-0.01006920756003786, -0.028554759007234393),
)
_r023_catch = HARDENED_PATTERN.catch.copy()
_r023_catch[1, :2] += (-0.022772397096330423, -0.015636704440500554)
R023_PATTERN = replace(
    HARDENED_PATTERN, catch=_r023_catch,
    opening_beat=HARDENED_PATTERN.opening_beat + 0.02497385850207294,
    feeder_delay=HARDENED_PATTERN.feeder_delay + 0.02696151612480211,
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
    adaptation_done: bool = False
    contacted: bool = False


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
    catch_offset_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    catch_tilt: np.ndarray = field(default_factory=lambda: np.zeros(2))
    wrist: np.ndarray = field(default_factory=lambda: np.zeros(3))
    wrist_speed: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tactile_impact_time: float | None = None
    catch_since: float = 0.0
    catch_counted: bool = False
    incoming_flight: Flight | None = None
    support_steps: int = 0
    separated_at: float | None = None
    separated_palm_z: float = 0.0
    separated_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    release_correction: np.ndarray = field(default_factory=lambda: np.zeros(2))
    tactile_supported: bool = False
    tactile_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    supported_palm_history: deque = field(default_factory=lambda: deque(maxlen=7))
    tactile_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    aim_ball: int | None = None
    aim_locked: bool = False
    aim_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    incoming_eta: float = float("inf")
    incoming_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_command_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_release_time: float = 0.0
    planned_release: np.ndarray = field(default_factory=lambda: np.zeros(3))
    planned_aim: np.ndarray = field(default_factory=lambda: np.zeros(3))
    planned_flight_time: float = FLIGHT_TIME
    anticoll_checked: bool = False
    scoop_low: np.ndarray = field(default_factory=lambda: np.zeros(3))
    event_features: np.ndarray = field(default_factory=lambda: np.zeros(8))


class CascadeController:
    """Target the hands only, and observe catches and releases from contact."""

    def __init__(
        self, kinematics: G1Kinematics | None = None, *, pattern: CascadePattern = DEMO_PATTERN,
        startup_mode: str = "steady", l2_settings: L2Settings | None = None,
        effects: frozenset[str] = frozenset(),
        vision_settings: VisionSettings | None = None, use_estimator: bool = True,
        controller_mode: str = "legacy", vision_hardening: tuple[str, ...] | None = None,
        curriculum_alpha: float = 1.0, recovery_config: dict | None = None,
    ) -> None:
        if kinematics is None:
            model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
            self.kin = G1Kinematics(model, mujoco.MjData(model))
        else:
            self.kin = kinematics
        self.model, self.data = self.kin.model, self.kin.data
        self.base_l2_settings = l2_settings
        self.base_vision_settings = vision_settings
        self.curriculum_alpha = float(np.clip(curriculum_alpha, 0.0, 1.0))
        l2_settings = scale_l2_settings(l2_settings, self.curriculum_alpha)
        vision_settings = scale_vision_settings(vision_settings, self.curriculum_alpha, float(self.model.opt.timestep))
        self.vision_settings, self.use_estimator = vision_settings, use_estimator
        self.vision = None
        if vision_settings is not None:
            if startup_mode != "feeder":
                raise ValueError("Vision presets require feeder startup")
            self.sensor_qpos = np.concatenate([p.qpos for p in self.kin.palms])
            self.sensor_dofs = np.concatenate([p.dofs for p in self.kin.palms])
            self.kin.sensor_angle_error = np.zeros(self.model.nv)
            self.kin.sensor_velocity_error = np.zeros(self.model.nv)
        if controller_mode not in CONTROLLER_MODES or (controller_mode == "hardened" and startup_mode != "feeder"):
            raise ValueError("Hardened control requires feeder startup")
        self.hardened = controller_mode == "hardened"
        self.adaptive_timing = self.hardened and (l2_settings is not None or vision_settings is not None)
        self.hardened_vision = controller_mode == "hardened" and vision_settings is not None
        self.pattern = HARDENED_PATTERN if controller_mode == "hardened" else pattern
        if vision_hardening is not None and not self.hardened_vision:
            raise ValueError("Vision hardening factors require hardened L3")
        factors = frozenset(VISION_HARDENING if vision_hardening is None else vision_hardening)
        if factors.difference(VISION_HARDENING):
            raise ValueError("Unknown L3 hardening factor")
        self.tactile_release = self.hardened_vision and "tactile" in factors
        self.slip_isolation = self.hardened
        self.terminal_lock = self.hardened_vision and "aim_lock" in factors
        self.tactile_fk = mujoco.MjData(self.model) if self.tactile_release else None
        self.throw_feedforward = R023_FEEDFORWARD if self.hardened else None
        self.noisy_control = self.hardened and (l2_settings is not None or vision_settings is not None)
        self.use_airborne_tracker = self.hardened and vision_settings is None
        self.adaptation_gain = .4 if self.noisy_control else 0.
        self.adaptation_limit = .12
        self.catch_orientation_relaxation = .85 if self.noisy_control else 0.
        if self.hardened:
            self.pattern = R023_PATTERN
            self.kin.joint_limit_horizon = .016
            self.kin.joint_limit_margin = .185
            self.kin.soft_limit_band = .23
            self.kin.limit_damping = 10.
            self.terminal_window = .070
        if self.noisy_control:
            self.kin.joint_limit_margin = .075
            self.kin.soft_limit_band = .095
            self.kin.velocity_filter_tau = .004
            self.terminal_window = .052
            self._configure_noisy_control(vision_settings is not None)
        self.ref_filter_wn = 0.0
        self.ref_filter_zeta = 1.0
        self.ref_acc_limit = 25.0
        self.ref_xy_only = False
        self.ref_recover_only = False
        self.catch_ref_filter_wn = 0.0
        self.catch_ref_filter_zeta = 1.0
        self.catch_ref_acc_limit = 18.0
        self.wrist_filter_wn = 0.0
        self.wrist_filter_zeta = 1.0
        self.wrist_acc_limit = 70.0
        self.wrist_filter_catch_only = False
        self.wrist_load_filter_s = 0.0
        self.catch_wrist_filter_wn = 0.0
        self.catch_wrist_acc_limit = 0.0
        self.mod_fps_filter = False
        self.mod_fps_thresh = 70.0
        self.mod_catch_limit = 0.096
        self.mod_catch_ref_wn = 28.0
        self.mod_catch_wrist_wn = 28.0
        self.mod_catch_wrist_acc = 34.0
        self.mod_wrist_wn = 30.0
        self.mod_wrist_acc = 40.0
        self.mod_ref_wn = 28.0
        self.mod_wrist_lead_scale = 0.65
        self.recover_blend_s = 0.0
        self.tactile_compliant_catch = False
        self.compliant_window = 0.035
        self.soft_pre_window = 0.0
        self.late_adapt_tgo = None
        self.adapt_deadzone_m = 0.0
        self.feeder_min_dwell = 0.0
        self.adaptive_opening = False
        self.catch_only_wrist_lead = False
        self.catch_only_arm_lead = False
        self.catch_rot_kp_scale = 1.0
        self.catch_rot_kv_scale = 1.0
        self.vm_window = 0.0
        self.vm_gain_z = 0.0
        self.vm_gain_xy = 0.0
        self.vm_max_vz = 0.90
        self.vm_sink_extra = 0.0
        self.refresh_feeder_arrival = False
        self.adapt_rls = False
        self.adapt_lr_xy = 0.55
        self.adapt_lr_z = 0.35
        self.adapt_lr_dt = 0.25
        self.adapt_gamma = 0.70
        self.adapt_reg = 0.40
        self.adapt_shrink = 0.04
        self.adapt_rls_deadzone_m = 0.012
        self.adapt_t_low = 0.04
        self.adapt_t_high = 0.14
        self.adapt_min_air_time = 0.22
        self.adapt_max_uncertainty = 0.032
        self.adapt_max_dv_xy = 0.16
        self.adapt_max_dv_z = 0.14
        self.adapt_max_dt = 0.030
        self.adapt_step_cap_xy = 0.070
        self.adapt_step_cap_z = 0.060
        self.adapt_step_cap_dt = 0.015
        self.adapt_load_refresh = True
        self.event_weights = None
        self.event_scale = np.array([0.08, 0.08, 0.08, 0.020])
        # R026 Anti-Collision & RelayCatch options (all off by default for zero regression)
        self.anticoll_enable = False
        self.anticoll_time_only = False
        self.anticoll_include_opening = True
        self.anticoll_safe_trigger_m = 0.110
        self.anticoll_target_clear_m = 0.105
        self.anticoll_lead_s = 0.020
        self.anticoll_return_min_s = 0.195
        self.anticoll_horizon_s = 0.42
        self.anticoll_samples = 43
        self.anticoll_dx_m = 0.028
        self.anticoll_dy_inward_m = 0.026
        self.anticoll_dt_flight_min_s = -0.065
        self.anticoll_dt_flight_max_s = 0.035
        self.anticoll_dt_rel_min_s = -0.015
        self.anticoll_dt_rel_max_s = 0.055
        self.anticoll_reg_weight = 0.15
        self.anticoll_replan_load = True
        self.anticoll_use_eff_model = False
        self.anticoll_dx_weight = 1.0
        self.anticoll_dx_step_m = 0.015
        self.anticoll_eff_dt = 0.022
        self.anticoll_eff_dv = np.array([0.0, -0.18, -0.34])
        self.anticoll_eff_dv_inward = False
        self.anticoll_dx_min_age_s = 0.0
        self.anticoll_dx_max_unc = 1.0
        self.anticoll_aim_dx_scale = 1.0
        self.scoop_anticoll_enable = False
        self.scoop_dx_only = False
        self.finger_cradle = False
        self.finger_catch_thumb = 0.10
        self.finger_catch_im = 0.10
        self.finger_open_thumb = 0.00
        self.finger_open_im = 0.00
        self.finger_cradle_thumb = 0.36
        self.finger_cradle_thumb2_scale = 0.35
        self.finger_cradle_im = 0.85
        self.finger_cradle_kp = 2.28
        self.finger_cradle_kp_start = 0.43
        self.finger_cradle_kv = 0.080
        self.finger_cradle_kv_start = 0.050
        self.finger_open_kp = 2.25
        self.finger_open_kv = 0.077
        self.finger_close_delay_s = 0.023
        self.finger_close_dur_s = 0.067
        self.finger_open_lead_s = 0.047
        self.finger_smooth_cradle = 0.23
        self.finger_smooth_open = 0.23
        self.finger_tactile_gate = True
        self.finger_return_dv = None
        self.finger_feeder_dv = None
        self.finger_opening_dv = None
        self.finger_opening_cradle_thumb = None
        self.finger_opening_cradle_im = None
        self.finger_opening_thumb2_scale = None
        self.finger_opening_close_delay_s = None
        self.finger_opening_open_lead_s = None
        self.relay_catch = False
        self.relay_pre_window = 0.088
        self.relay_sweep_s = 0.052
        self.relay_pre_lift = 0.016
        self.relay_extra_sink = 0.010
        self.relay_vm_gain_z = 0.28
        self.relay_vm_gain_xy = 0.15
        self.relay_max_vz = 1.15
        self.relay_cond_xy_m = 0.0
        self.relay_cond_eta_s = 0.0
        self.relay_post_soft_alpha = 0.0
        self.relay_post_window = 0.045
        # R029 Sensor-Decoupled Filter, Limit Buffer, and EdgeRecenter (all off by default)
        self.decoupled_vision_filter = False
        self.l2_catch_limit = 0.10928
        self.load_orient_relax_s = 0.0
        self.edge_recenter = False
        self.edge_recenter_deadband_m = 0.018
        self.edge_recenter_keep_x = 0.40
        self.edge_recenter_keep_y = 0.40
        self.edge_recenter_max_shift_x = 0.035
        self.edge_recenter_max_outer_y = 0.035
        self.edge_recenter_max_inward_y = 0.0
        self.edge_recenter_low_ratio = 0.65
        self.noisy_only = False
        self.recovery_config = dict(recovery_config) if recovery_config else None
        if self.recovery_config:
            self._apply_recovery_config(self.recovery_config)
        if startup_mode not in STARTUP_MODES:
            raise ValueError(f"Unknown startup mode: {startup_mode}")
        self.startup_mode = startup_mode
        self.dt = float(self.model.opt.timestep)
        self.ball_qpos = [self.data.joint(f"ball_{i}_free").qpos for i in range(3)]
        self.ball_qvel = [self.data.joint(f"ball_{i}_free").qvel for i in range(3)]
        self.ball_geoms = {self.model.geom(f"ball_{i}_geom").id: i for i in range(3)}
        self.hand_geoms = self.kin.contacts
        self.floor = self.model.geom("floor").id
        self.disturbance = (
            L2Disturbance(self.kin, l2_settings, effects, include_fingers=self.finger_cradle)
            if l2_settings is not None else None
        )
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

    def _configure_noisy_control(self, delayed_vision: bool) -> None:
        # Independent development seeds selected a fixed calibration for each
        # sensor chain. The physical and measurement distributions are unchanged.
        if not delayed_vision:
            opening_trim = ((0.07465033319091632, 0.06500636336360682, 0.1185925801609439),
                            (0.10212922141361558, -0.08922636059949421, 0.016139334003347633))
            self.pattern = replace(R023_PATTERN, catch_limit=.09,
                                   opening_beat=R023_PATTERN.opening_beat + 0.04706578188218757,
                                   feeder_delay=R023_PATTERN.feeder_delay + -0.01719238903778907,
                                   feeder_dwell=R023_PATTERN.feeder_dwell + 0.04893541697096991,
                                   catch_to_release=R023_PATTERN.catch_to_release + 0.025379843070771624)
            self.kin.throw_integral_gain = 12.289285418214176
            self.kin.lead_scale = 0.9502658957433108
            self.catch_orientation_relaxation = 0.6835861237510332
            self.adaptation_gain = 0.4562813082839159
            self.adaptive_timing = False
        else:
            opening_trim = ((-0.11304957440832844, 0.09058346286831617, -0.10995165370145457),
                            (-0.1057936411040493, -0.10033148550395474, -0.0891679779817231))
            self.pattern = replace(R023_PATTERN, catch_limit=.09,
                                   opening_beat=R023_PATTERN.opening_beat + 0.006147119656647236,
                                   feeder_delay=R023_PATTERN.feeder_delay + -0.0017687705557665294,
                                   feeder_dwell=R023_PATTERN.feeder_dwell + 0.0026525759811176428,
                                   catch_to_release=R023_PATTERN.catch_to_release + 0.02933861402263495)
            self.kin.throw_integral_gain = 12.290952201140287
            self.kin.lead_scale = 1.140202204406955
            self.catch_orientation_relaxation = 0.5812103426947963
            self.adaptation_gain = 0.47226537228820814
            self.adaptive_timing = True
        opening_velocity_trim = tuple(
            tuple(base + trim for base, trim in zip(current, offset, strict=True))
            for current, offset in zip(R023_FEEDFORWARD.opening_velocity_trim, opening_trim, strict=True)
        )
        self.throw_feedforward = replace(R023_FEEDFORWARD, opening_velocity_trim=opening_velocity_trim)

    def _apply_recovery_config(self, cfg: dict) -> None:
        # Sensor-mode unification (v2.0): switch strictly on hardware sensor presence
        # (`self.vision_settings is not None`), never reading hidden noise magnitudes or truth.
        if self.vision_settings is not None and isinstance(cfg.get("vision_mode_overrides"), dict):
            merged = dict(cfg)
            merged.update(cfg["vision_mode_overrides"])
            cfg = merged
        if cfg.get("use_l1_base", False):
            self.pattern = R023_PATTERN
            self.throw_feedforward = R023_FEEDFORWARD
            self.kin.joint_limit_horizon = 0.016
            self.kin.joint_limit_margin = 0.185
            self.kin.soft_limit_band = 0.23
            self.kin.limit_damping = 10.0
            self.kin.velocity_filter_tau = 0.0
            self.kin.throw_integral_gain = 0.0
            self.kin.lead_scale = 1.0
            self.catch_orientation_relaxation = 0.0
            self.adaptation_gain = 0.0
            self.adaptive_timing = False
            self.terminal_window = 0.070
        if "catch_limit" in cfg:
            self.pattern = replace(self.pattern, catch_limit=float(cfg["catch_limit"]))
        if "ref_filter_wn" in cfg:
            self.ref_filter_wn = float(cfg["ref_filter_wn"])
        if "ref_filter_zeta" in cfg:
            self.ref_filter_zeta = float(cfg["ref_filter_zeta"])
        if "ref_acc_limit" in cfg:
            self.ref_acc_limit = float(cfg["ref_acc_limit"])
        if "ref_xy_only" in cfg:
            self.ref_xy_only = bool(cfg["ref_xy_only"])
        if "ref_recover_only" in cfg:
            self.ref_recover_only = bool(cfg["ref_recover_only"])
        if "wrist_filter_wn" in cfg:
            self.wrist_filter_wn = float(cfg["wrist_filter_wn"])
        if "wrist_filter_zeta" in cfg:
            self.wrist_filter_zeta = float(cfg["wrist_filter_zeta"])
        if "wrist_acc_limit" in cfg:
            self.wrist_acc_limit = float(cfg["wrist_acc_limit"])
        if "wrist_filter_catch_only" in cfg:
            self.wrist_filter_catch_only = bool(cfg["wrist_filter_catch_only"])
        if "recover_blend_s" in cfg:
            self.recover_blend_s = float(cfg["recover_blend_s"])
        if "lead_scale" in cfg:
            self.kin.lead_scale = float(cfg["lead_scale"])
        if "wrist_lead_scale" in cfg:
            self.kin.wrist_lead_scale = None if cfg["wrist_lead_scale"] is None else float(cfg["wrist_lead_scale"])
        if "arm_lead_scale" in cfg:
            self.kin.arm_lead_scale = None if cfg["arm_lead_scale"] is None else float(cfg["arm_lead_scale"])
        if "catch_vel_filter_tau" in cfg:
            self.kin.catch_vel_filter_tau = float(cfg["catch_vel_filter_tau"])
        if "wrist_kv_extra" in cfg:
            self.kin.wrist_kv_extra = float(cfg["wrist_kv_extra"])
        if "feedback_damping_scale" in cfg:
            self.kin.feedback_damping_scale = float(cfg["feedback_damping_scale"])
        if "tactile_compliant_catch" in cfg:
            self.tactile_compliant_catch = bool(cfg["tactile_compliant_catch"])
        if "compliant_kp" in cfg:
            self.kin.compliant_kp = float(cfg["compliant_kp"])
        if "compliant_kv" in cfg:
            self.kin.compliant_kv = float(cfg["compliant_kv"])
        if "compliant_kp_z" in cfg:
            self.kin.compliant_kp_z = None if cfg["compliant_kp_z"] is None else float(cfg["compliant_kp_z"])
        if "compliant_kv_z" in cfg:
            self.kin.compliant_kv_z = None if cfg["compliant_kv_z"] is None else float(cfg["compliant_kv_z"])
        if "compliant_rot_kp_scale" in cfg:
            self.kin.compliant_rot_kp_scale = float(cfg["compliant_rot_kp_scale"])
        if "compliant_rot_kv_scale" in cfg:
            self.kin.compliant_rot_kv_scale = float(cfg["compliant_rot_kv_scale"])
        if "compliant_window" in cfg:
            self.compliant_window = float(cfg["compliant_window"])
        if "soft_pre_window" in cfg:
            self.soft_pre_window = float(cfg["soft_pre_window"])
        if "catch_only_arm_lead" in cfg:
            self.catch_only_arm_lead = bool(cfg["catch_only_arm_lead"])
        if "catch_rot_kp_scale" in cfg:
            self.catch_rot_kp_scale = float(cfg["catch_rot_kp_scale"])
        if "catch_rot_kv_scale" in cfg:
            self.catch_rot_kv_scale = float(cfg["catch_rot_kv_scale"])
        if "vm_window" in cfg:
            self.vm_window = float(cfg["vm_window"])
        if "vm_gain_z" in cfg:
            self.vm_gain_z = float(cfg["vm_gain_z"])
        if "vm_gain_xy" in cfg:
            self.vm_gain_xy = float(cfg["vm_gain_xy"])
        if "vm_max_vz" in cfg:
            self.vm_max_vz = float(cfg["vm_max_vz"])
        if "vm_sink_extra" in cfg:
            self.vm_sink_extra = float(cfg["vm_sink_extra"])
        if "refresh_feeder_arrival" in cfg:
            self.refresh_feeder_arrival = bool(cfg["refresh_feeder_arrival"])
        if "adapt_rls" in cfg:
            self.adapt_rls = bool(cfg["adapt_rls"])
        if "adapt_lr_xy" in cfg:
            self.adapt_lr_xy = float(cfg["adapt_lr_xy"])
        if "adapt_lr_z" in cfg:
            self.adapt_lr_z = float(cfg["adapt_lr_z"])
        if "adapt_lr_dt" in cfg:
            self.adapt_lr_dt = float(cfg["adapt_lr_dt"])
        if "adapt_gamma" in cfg:
            self.adapt_gamma = float(cfg["adapt_gamma"])
        if "adapt_reg" in cfg:
            self.adapt_reg = float(cfg["adapt_reg"])
        if "adapt_shrink" in cfg:
            self.adapt_shrink = float(cfg["adapt_shrink"])
        if "adapt_rls_deadzone_m" in cfg:
            self.adapt_rls_deadzone_m = float(cfg["adapt_rls_deadzone_m"])
        if "adapt_t_low" in cfg:
            self.adapt_t_low = float(cfg["adapt_t_low"])
        if "adapt_t_high" in cfg:
            self.adapt_t_high = float(cfg["adapt_t_high"])
        if "adapt_min_air_time" in cfg:
            self.adapt_min_air_time = float(cfg["adapt_min_air_time"])
        if "adapt_max_uncertainty" in cfg:
            self.adapt_max_uncertainty = float(cfg["adapt_max_uncertainty"])
        if "adapt_max_dv_xy" in cfg:
            self.adapt_max_dv_xy = float(cfg["adapt_max_dv_xy"])
        if "adapt_max_dv_z" in cfg:
            self.adapt_max_dv_z = float(cfg["adapt_max_dv_z"])
        if "adapt_max_dt" in cfg:
            self.adapt_max_dt = float(cfg["adapt_max_dt"])
        if "adapt_load_refresh" in cfg:
            self.adapt_load_refresh = bool(cfg["adapt_load_refresh"])
        if "event_weights" in cfg:
            ew = cfg["event_weights"]
            self.event_weights = None if ew is None else np.asarray(ew, dtype=float).reshape(4, 8)
        if "event_scale" in cfg:
            self.event_scale = np.asarray(cfg["event_scale"], dtype=float)
        if "aim_lock_window" in cfg:
            win = float(cfg["aim_lock_window"])
            if win <= 0.0:
                self.terminal_lock = False
            else:
                self.terminal_lock = self.hardened_vision
                self.terminal_window = win
        if "catch_orientation_relaxation" in cfg:
            self.catch_orientation_relaxation = float(cfg["catch_orientation_relaxation"])
        if "throw_vel_gain" in cfg:
            self.kin.throw_integral_gain = float(cfg["throw_vel_gain"])
        if "throw_speed_filter_tau" in cfg:
            self.kin.throw_speed_filter_tau = float(cfg["throw_speed_filter_tau"])
        if "late_adapt_tgo" in cfg:
            self.late_adapt_tgo = None if cfg["late_adapt_tgo"] is None else float(cfg["late_adapt_tgo"])
        if "adapt_deadzone_m" in cfg:
            self.adapt_deadzone_m = float(cfg["adapt_deadzone_m"])
        if "adaptation_gain" in cfg:
            self.adaptation_gain = float(cfg["adaptation_gain"])
        if "adaptive_timing" in cfg:
            self.adaptive_timing = bool(cfg["adaptive_timing"])
        if "feeder_min_dwell" in cfg:
            self.feeder_min_dwell = float(cfg["feeder_min_dwell"])
        if "adaptive_opening" in cfg:
            self.adaptive_opening = bool(cfg["adaptive_opening"])
        if "catch_only_wrist_lead" in cfg:
            self.catch_only_wrist_lead = bool(cfg["catch_only_wrist_lead"])
        for _key in (
            "anticoll_enable", "anticoll_time_only", "anticoll_include_opening",
            "anticoll_safe_trigger_m", "anticoll_target_clear_m", "anticoll_lead_s",
            "anticoll_return_min_s", "anticoll_horizon_s", "anticoll_samples",
            "anticoll_dx_m", "anticoll_dy_inward_m",
            "anticoll_dt_flight_min_s", "anticoll_dt_flight_max_s",
            "anticoll_dt_rel_min_s", "anticoll_dt_rel_max_s", "anticoll_reg_weight",
            "anticoll_replan_load", "anticoll_use_eff_model", "anticoll_dx_weight",
            "anticoll_dx_step_m", "anticoll_eff_dt", "anticoll_eff_dv_inward",
            "anticoll_dx_min_age_s", "anticoll_dx_max_unc", "anticoll_aim_dx_scale",
            "scoop_anticoll_enable", "scoop_dx_only",
            "finger_cradle", "finger_catch_thumb", "finger_catch_im",
            "finger_open_thumb", "finger_open_im",
            "finger_cradle_thumb", "finger_cradle_thumb2_scale", "finger_cradle_im",
            "finger_cradle_kp", "finger_cradle_kp_start", "finger_cradle_kv", "finger_cradle_kv_start",
            "finger_open_kp", "finger_open_kv",
            "finger_close_delay_s", "finger_close_dur_s", "finger_open_lead_s",
            "finger_smooth_cradle", "finger_smooth_open", "finger_tactile_gate",
            "relay_catch", "relay_pre_window", "relay_sweep_s", "relay_pre_lift",
            "relay_extra_sink", "relay_vm_gain_z", "relay_vm_gain_xy", "relay_max_vz",
            "relay_cond_xy_m", "relay_cond_eta_s", "relay_post_soft_alpha", "relay_post_window",
            "catch_ref_filter_wn", "catch_ref_filter_zeta", "catch_ref_acc_limit",
            "wrist_load_filter_s", "catch_wrist_filter_wn", "catch_wrist_acc_limit",
            "mod_fps_filter", "mod_fps_thresh", "mod_catch_limit", "mod_catch_ref_wn",
            "mod_catch_wrist_wn", "mod_catch_wrist_acc", "mod_wrist_wn", "mod_wrist_acc",
            "mod_ref_wn", "mod_wrist_lead_scale",
            "decoupled_vision_filter", "l2_catch_limit", "load_orient_relax_s",
            "edge_recenter", "edge_recenter_deadband_m", "edge_recenter_keep_x",
            "edge_recenter_keep_y", "edge_recenter_max_shift_x",
            "edge_recenter_max_outer_y", "edge_recenter_max_inward_y", "edge_recenter_low_ratio",
        ):
            if _key in cfg:
                cur = getattr(self, _key)
                if isinstance(cur, bool):
                    setattr(self, _key, bool(cfg[_key]))
                elif isinstance(cur, int):
                    setattr(self, _key, int(cfg[_key]))
                else:
                    setattr(self, _key, float(cfg[_key]))
        if "anticoll_eff_dv" in cfg:
            self.anticoll_eff_dv = np.asarray(cfg["anticoll_eff_dv"], dtype=float)
        if "finger_return_dv" in cfg:
            val = cfg["finger_return_dv"]
            self.finger_return_dv = None if val is None else np.asarray(val, dtype=float)
        if "finger_feeder_dv" in cfg:
            val = cfg["finger_feeder_dv"]
            self.finger_feeder_dv = None if val is None else np.asarray(val, dtype=float)
        if "finger_opening_dv" in cfg:
            val = cfg["finger_opening_dv"]
            self.finger_opening_dv = None if val is None else np.asarray(val, dtype=float)
        for _okey in (
            "finger_opening_cradle_thumb", "finger_opening_cradle_im",
            "finger_opening_thumb2_scale", "finger_opening_close_delay_s",
            "finger_opening_open_lead_s",
        ):
            if _okey in cfg:
                setattr(self, _okey, None if cfg[_okey] is None else float(cfg[_okey]))
        if "wrist_margin_relax_band" in cfg:
            self.kin.wrist_margin_relax_band = float(cfg["wrist_margin_relax_band"])
        if "wrist_margin_relax_max" in cfg:
            self.kin.wrist_margin_relax_max = float(cfg["wrist_margin_relax_max"])
        if self.decoupled_vision_filter and self.vision_settings is None:
            self.pattern = replace(self.pattern, catch_limit=self.l2_catch_limit)
            self.catch_ref_filter_wn = 0.0
            self.catch_wrist_filter_wn = 0.0
            self.catch_wrist_acc_limit = 0.0
            self.wrist_filter_wn = 42.0
            self.wrist_acc_limit = 60.0
            self.wrist_filter_catch_only = True
            self.ref_filter_wn = 42.0
            self.ref_acc_limit = 24.0
            self.ref_recover_only = True
            self.catch_only_wrist_lead = False
            self.kin.wrist_lead_scale = None
        if self.mod_fps_filter and self.vision_settings is not None and self.vision_settings.fps <= self.mod_fps_thresh:
            self.pattern = replace(self.pattern, catch_limit=self.mod_catch_limit)
            self.catch_ref_filter_wn = self.mod_catch_ref_wn
            self.catch_wrist_filter_wn = self.mod_catch_wrist_wn
            self.catch_wrist_acc_limit = self.mod_catch_wrist_acc
            self.wrist_filter_wn = self.mod_wrist_wn
            self.wrist_acc_limit = self.mod_wrist_acc
            self.ref_filter_wn = self.mod_ref_wn
            self.catch_only_wrist_lead = True
            self.kin.wrist_lead_scale = self.mod_wrist_lead_scale

    def set_curriculum_alpha(self, alpha: float) -> None:
        self.curriculum_alpha = float(np.clip(alpha, 0.0, 1.0))
        self.vision_settings = scale_vision_settings(
            self.base_vision_settings, self.curriculum_alpha, float(self.model.opt.timestep)
        )
        if self.disturbance is not None:
            self.disturbance.settings = scale_l2_settings(self.base_l2_settings, self.curriculum_alpha)

    def reset(
        self, xy_offsets: np.ndarray | None = None, *, rng: np.random.Generator | None = None,
    ) -> None:
        if self.disturbance is not None:
            if rng is None:
                raise ValueError("L2 reset requires an episode generator")
            self.disturbance.restore_plant()
        mujoco.mj_resetData(self.model, self.data)
        self.kin.enable_balls(3)
        self.kin.filtered_velocity.fill(0)
        self.kin.catch_filtered_velocity.fill(0)
        self.kin.filtered_speed_error.fill(0)
        self.kin.integral_torque.fill(0)
        self.kin.throwing.fill(False)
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
        self.release_trim = np.zeros((2, 2))
        self.rls_u = np.zeros((2, 4))
        self.rls_h = np.zeros((2, 2))
        self.last_throw_err = np.zeros((2, 3))
        self.adaptation_updates = []
        self.anticoll_triggers = 0
        self.impact_balls: set[int] = set()
        self.airborne = AirborneTracker(self.dt, 3) if self.use_airborne_tracker else None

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
        if self.vision is not None:
            return self.vision.positions[ball]
        if self.airborne is not None:
            return self.airborne.positions[ball]
        return self.ball_qpos[ball][:3]

    def sensed_velocity(self, ball: int) -> np.ndarray:
        if self.vision is not None:
            return self.vision.velocities[ball]
        if self.airborne is not None:
            return self.airborne.velocities[ball]
        return self.ball_qvel[ball][:3]

    def descending(self) -> list[bool]:
        return [self.sensed_velocity(ball)[2] < -0.15 for ball in range(3)]

    def update_vision(self) -> None:
        if self.vision is None and self.airborne is None:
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
        if self.airborne is not None:
            for geom, ball in self.ball_geoms.items():
                if supported[ball]:
                    self.airborne.occlude(ball)
                else:
                    self.airborne.observe(ball, self.data.geom_xpos[geom])
            return
        self.vision.update([qpos[:3] for qpos in self.ball_qpos], supported)
        true_q = self.data.qpos[self.sensor_qpos]
        true_dq = self.data.qvel[self.sensor_dofs]
        q, dq = self.vision.read_encoders(true_q, true_dq)
        self.kin.sensor_angle_error[self.sensor_dofs] = q - true_q
        self.kin.sensor_velocity_error[self.sensor_dofs] = dq - true_dq
        if self.hardened_vision:
            self.encoder_position, self.encoder_velocity = q, dq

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
        hand.tactile_supported = False
        hand.supported_palm_history.clear()
        hand.aim_locked = False
        hand.separated_at = None
        hand.release_correction[:] = 0.0

        position = self.data.site_xpos[hand.palm.site].copy()
        velocity = self.kin.palm_velocity(hand.palm)
        planned_release = self.pattern.release[side].copy()
        correction = RELEASE_VELOCITY_CORRECTION
        scoop_width = self.pattern.low_y
        calibration = self.throw_feedforward
        if calibration is not None:
            if flight is None:
                correction = correction + calibration.opening_velocity_trim[side]
                planned_release[0] += calibration.opening_depth_offset * (-1 if side == 0 else 1)
                if side == 1:
                    scoop_width += calibration.opening_right_scoop_offset
            else:
                correction = correction + calibration.return_velocity_trim
        if self.finger_cradle:
            if flight is None and self.finger_opening_dv is not None:
                dv_open = self.finger_opening_dv[side] if self.finger_opening_dv.ndim == 2 else self.finger_opening_dv
                correction = correction + dv_open
            elif flight is not None and flight.from_feeder and self.finger_feeder_dv is not None:
                correction = correction + self.finger_feeder_dv
            elif flight is not None and self.finger_return_dv is not None:
                correction = correction + self.finger_return_dv
        # Aim for the physical cradle below the preview plane.
        aim = self.pattern.catch[1 - side] - np.array([0.0, 0.0, RELEASE_AIM_DEPTH])
        planned_flight_time = float(self.pattern.flight_time)
        inward = -1.0 if side == 0 else 1.0
        edge_sx, edge_sy_in = 0.0, 0.0
        if self.edge_recenter and flight is not None:
            dx_c = float(position[0] - self.pattern.catch[side, 0])
            dy_c = float(position[1] - self.pattern.catch[side, 1])
            dy_in_c = inward * dy_c
            off_r = float(np.hypot(dx_c, dy_c))
            if off_r > self.edge_recenter_deadband_m:
                excess = (off_r - self.edge_recenter_deadband_m) / max(1e-6, off_r)
                edge_sx = float(np.clip(
                    self.edge_recenter_keep_x * excess * dx_c,
                    -self.edge_recenter_max_shift_x, self.edge_recenter_max_shift_x,
                ))
                edge_sy_in = float(np.clip(
                    self.edge_recenter_keep_y * excess * dy_in_c,
                    -self.edge_recenter_max_outer_y, self.edge_recenter_max_inward_y,
                ))
                planned_release[0] = float(np.clip(planned_release[0] + edge_sx, 0.215, 0.305))
                new_y = planned_release[1] + inward * edge_sy_in
                if side == 0:
                    planned_release[1] = float(np.clip(new_y, 0.035, 0.140))
                else:
                    planned_release[1] = float(np.clip(new_y, -0.140, -0.035))
        anticoll_checked = False
        if self.scoop_anticoll_enable and (self.anticoll_include_opening or flight is not None):
            anticoll_checked = not self.anticoll_enable
            cand = self._search_anticoll_candidate(
                side, planned_release, aim, planned_flight_time, float(release),
                min_throw_lead_s=0.012, exclude_ball=ball, dx_only=self.scoop_dx_only,
            )
            if cand is not None:
                _, _, _, new_rel_pos, new_aim, new_T, new_rel = cand
                planned_release = new_rel_pos
                aim = new_aim
                planned_flight_time = new_T
                release = new_rel
                hand.release_time = new_rel
                self.anticoll_triggers += 1
        hand.desired_velocity = launch_velocity(planned_release, aim, planned_flight_time)
        throw_start = release - THROW_STROKE
        command_velocity = hand.desired_velocity + correction * [1.0, inward, 1.0]
        if self.adaptation_gain:
            command_velocity[:2] += self.release_trim[side]
        x_shift = SCOOP_FORE_AFT * (planned_release[0] - self.pattern.catch[side, 0])
        low = self.pattern.catch[side] + [
            x_shift,
            inward * (scoop_width + self.edge_recenter_low_ratio * edge_sy_in),
            -self.pattern.load_depth,
        ]
        hand.base_command_velocity[:] = command_velocity
        hand.base_release_time = float(release)
        hand.planned_release[:] = planned_release
        hand.planned_aim[:] = aim
        hand.planned_flight_time = planned_flight_time
        hand.anticoll_checked = anticoll_checked
        hand.scoop_low[:] = low
        nom_dwell = self.pattern.feeder_dwell if (flight is not None and flight.from_feeder) else self.pattern.catch_to_release
        hand.event_features[:] = np.array([
            np.clip(self.last_throw_err[side, 0] / 0.08, -2.0, 2.0),
            np.clip(inward * self.last_throw_err[side, 1] / 0.08, -2.0, 2.0),
            np.clip(self.last_throw_err[side, 2] / 0.08, -2.0, 2.0),
            np.clip((position[0] - self.pattern.catch[side, 0]) / 0.05, -2.0, 2.0),
            np.clip(inward * (position[1] - self.pattern.catch[side, 1]) / 0.05, -2.0, 2.0),
            np.clip(((release - self.data.time) - nom_dwell) / 0.06, -2.0, 2.0),
            1.0 if (flight is not None and flight.from_feeder) else 0.0,
            1.0 if side == 1 else -1.0,
        ])
        hand.load = ScoopArc(self.data.time, throw_start, position, velocity, low)
        self._apply_throw_adaptation(side)
        hand.catch_offset[:] = 0.0
        hand.catch_offset_vel[:] = 0.0
        hand.tactile_impact_time = None

    def _apply_throw_adaptation(self, side: int) -> None:
        hand = self.hands[side]
        inward = -1.0 if side == 0 else 1.0
        command_velocity = hand.base_command_velocity.copy()
        release = hand.base_release_time
        if self.adapt_rls and hand.incoming_flight is not None:
            command_velocity += self.rls_u[side, :3]
            release = release + float(self.rls_u[side, 3])
        if self.event_weights is not None and hand.incoming_flight is not None:
            delta_ev = self.event_scale * np.tanh(self.event_weights @ hand.event_features)
            command_velocity[0] += float(delta_ev[0])
            command_velocity[1] += float(inward * delta_ev[1])
            command_velocity[2] += float(delta_ev[2])
            release = release + float(delta_ev[3])
        if self.adapt_rls or self.event_weights is not None:
            min_rel = self.data.time + THROW_STROKE + 0.020
            if hand.incoming_flight is not None and hand.incoming_flight.from_feeder and self.feeder_min_dwell > 0.0:
                min_rel = max(min_rel, hand.catch_since + self.feeder_min_dwell)
            if hand.load is not None:
                min_rel = max(min_rel, hand.load.start + THROW_STROKE + 0.025)
            release = max(release, min_rel)
            hand.release_time = release
            throw_start = release - THROW_STROKE
            if hand.load is not None:
                if self.data.time <= hand.load.start + 1e-9:
                    hand.load.end = throw_start
                    p0_t, v0_t, a0_t = hand.scoop_low, ZERO, ZERO
                elif throw_start < hand.load.end:
                    p0_t, v0_t, a0_t = hand.load.at(throw_start)
                else:
                    p0_t, v0_t, a0_t = hand.scoop_low, ZERO, ZERO
            else:
                p0_t, v0_t, a0_t = hand.scoop_low, ZERO, ZERO
            hand.throw = Quintic.between(
                throw_start, release, p0_t, v0_t, a0_t, hand.planned_release,
                command_velocity, STOP_ACCELERATION,
            )
            hand.recover = Quintic.between(
                release, release + self.pattern.recovery_time, hand.planned_release, command_velocity,
                STOP_ACCELERATION, self.pattern.catch[side], ZERO, ZERO,
            )
        else:
            throw_start = release - THROW_STROKE
            hand.throw = Quintic.between(
                throw_start, release, hand.scoop_low, ZERO, ZERO, hand.planned_release,
                command_velocity, STOP_ACCELERATION,
            )
            hand.recover = Quintic.between(
                release, release + self.pattern.recovery_time, hand.planned_release, command_velocity,
                STOP_ACCELERATION, self.pattern.catch[side], ZERO, ZERO,
            )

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
            self.feeder.start_time = self.data.time + self.pattern.feeder_delay
        self.flights[hand.ball] = Flight(
            1 - side, hand.release_time + hand.planned_flight_time, t,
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
            calibration = self.throw_feedforward
            if calibration is not None and side == 1 and hand.incoming_flight is None:
                progress = np.sin(np.pi * np.clip(u, 0., 1.))**2
                tilt[:2] += progress * np.asarray(calibration.opening_right_tilt)
            if hand.ball is not None and calibration is None and not self.slip_isolation:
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
        v_goal = np.zeros(3)
        tilt_goal = np.zeros(2)
        distance = float("inf")
        hand.incoming_eta = float("inf")
        hand.incoming_vel[:] = 0.0
        if self.terminal_lock:
            selected = None if incoming is None else incoming[1]
            if selected != hand.aim_ball:
                hand.aim_ball = selected
                hand.aim_locked = False
        if incoming is not None:
            planned_arrival, ball = incoming
            p = self.sensed_position(ball)
            v = self.sensed_velocity(ball)
            if v[2] < 0.0:
                hand.incoming_vel[:] = v
                distance = float(np.linalg.norm(p - self.data.site_xpos[hand.palm.site]))
                preview = predict_landing(p, v, self.pattern.catch[side, 2])
                if preview is not None and preview[1] < 0.28:
                    landing, eta = preview
                    hand.incoming_eta = float(eta)
                    tangential_capture = -0.65 * v[:2] * eta * smoothstep(1.0 - eta / 0.063)
                    goal[:2] = np.clip(
                        landing[:2] - self.pattern.catch[side, :2] + tangential_capture, -self.pattern.catch_limit, self.pattern.catch_limit
                    )
                    if self.terminal_lock and eta < self.terminal_window and not hand.aim_locked:
                        hand.aim_locked = True
                        hand.aim_xy[:] = goal[:2]
                    goal[2] = -self.pattern.catch_sink * smoothstep(1.0 - eta / 0.057)
                    if self.relay_catch and eta <= self.relay_pre_window:
                        w_rel = 1.0
                        if self.relay_cond_xy_m > 0.0 or self.relay_cond_eta_s > 0.0:
                            r_xy = (np.linalg.norm(goal[:2]) / self.relay_cond_xy_m) if self.relay_cond_xy_m > 0.0 else 0.0
                            r_et = (abs((now + eta) - planned_arrival) / self.relay_cond_eta_s) if self.relay_cond_eta_s > 0.0 else 0.0
                            w_rel = smoothstep(max(r_xy, r_et) - 0.3)
                        if w_rel > 1e-4:
                            sweep = min(self.relay_sweep_s, self.relay_pre_window - 0.005)
                            if self.relay_pre_lift <= 1e-6:
                                if eta <= sweep:
                                    u_dn = float(np.clip((sweep - eta) / max(1e-4, sweep), 0.0, 1.0))
                                    s_dn = smoothstep(u_dn)
                                    z_rel = -(self.pattern.catch_sink + self.relay_extra_sink * s_dn) * smoothstep(1.0 - eta / max(sweep, 0.057))
                                    vz_match = float(np.clip(self.relay_vm_gain_z * v[2], -self.relay_max_vz, 0.0))
                                    vz_rel = float(np.clip(s_dn * vz_match, -self.relay_max_vz, 0.0))
                                    if self.relay_vm_gain_xy > 0.0:
                                        v_goal[:2] = w_rel * s_dn * np.clip(self.relay_vm_gain_xy * v[:2], -0.45, 0.45)
                                    goal[2] = (1.0 - w_rel) * goal[2] + w_rel * z_rel
                                    v_goal[2] = w_rel * vz_rel
                            else:
                                if eta > sweep:
                                    u_up = float(np.clip((self.relay_pre_window - eta) / max(1e-4, self.relay_pre_window - sweep), 0.0, 1.0))
                                    z_rel = self.relay_pre_lift * smoothstep(u_up)
                                    vz_rel = self.relay_pre_lift * (30.0 * (u_up**2) * ((1.0 - u_up)**2) / max(1e-4, self.relay_pre_window - sweep))
                                else:
                                    u_dn = float(np.clip((sweep - eta) / max(1e-4, sweep), 0.0, 1.0))
                                    s_dn = smoothstep(u_dn)
                                    z_sink = -(self.pattern.catch_sink + self.relay_extra_sink)
                                    z_rel = self.relay_pre_lift * (1.0 - s_dn) + z_sink * s_dn
                                    vz_match = float(np.clip(self.relay_vm_gain_z * v[2], -self.relay_max_vz, 0.0))
                                    vz_rel = float(np.clip(s_dn * vz_match, -self.relay_max_vz, 0.0))
                                    if self.relay_vm_gain_xy > 0.0:
                                        v_goal[:2] = w_rel * s_dn * np.clip(self.relay_vm_gain_xy * v[:2], -0.45, 0.45)
                                goal[2] = (1.0 - w_rel) * goal[2] + w_rel * z_rel
                                v_goal[2] = w_rel * vz_rel
                            if hand.tactile_impact_time is not None:
                                v_goal *= 0.25
                    elif self.vm_window > 0.0 and eta <= self.vm_window:
                        u_vm = float(np.clip(1.0 - eta / self.vm_window, 0.0, 1.0))
                        w_vm = smoothstep(u_vm)
                        goal[2] -= self.vm_sink_extra * (u_vm ** 1.5)
                        v_goal[2] = w_vm * float(np.clip(self.vm_gain_z * v[2], -self.vm_max_vz, 0.0))
                        v_goal[:2] = w_vm * np.clip(self.vm_gain_xy * v[:2], -0.45, 0.45)
                    # Tilt the normal slightly upstream along the incoming tangent.
                    upstream = -v[:2] / max(1.0, -v[2])
                    tilt_goal = smoothstep(1.0 - eta / 0.13) * np.clip(
                        [-upstream[1] * 0.46, upstream[0] * 0.46], -0.15, 0.15
                    )
                elif planned_arrival - 0.11 < now < planned_arrival + 0.14:
                    goal = hand.catch_offset.copy()
                    tilt_goal = hand.catch_tilt.copy()
                    if self.vm_window > 0.0 and distance < 0.16 and now < planned_arrival + 0.05:
                        hand.incoming_eta = 0.0
                        v_goal[2] = float(np.clip(self.vm_gain_z * v[2], -self.vm_max_vz, 0.0)) * 0.5
        if self.terminal_lock and hand.aim_locked:
            goal[:2] = hand.aim_xy
        if self.recover_blend_s > 0.0 and hand.phase == HandPhase.RECOVER:
            blend = smoothstep((now - hand.release_time) / self.recover_blend_s)
            goal = goal * blend
            v_goal = v_goal * blend
            tilt_goal = tilt_goal * blend
        use_catch_ref = self.catch_ref_filter_wn > 0.0 and hand.phase == HandPhase.CATCH
        use_main_ref = self.ref_filter_wn > 0.0 and (not self.ref_recover_only or hand.phase == HandPhase.RECOVER)
        if use_catch_ref or use_main_ref:
            wn = self.catch_ref_filter_wn if use_catch_ref else self.ref_filter_wn
            zeta = self.catch_ref_filter_zeta if use_catch_ref else self.ref_filter_zeta
            acc_lim = self.catch_ref_acc_limit if use_catch_ref else self.ref_acc_limit
            acc_ref = np.clip(
                wn * wn * (goal - hand.catch_offset) + 2.0 * zeta * wn * (v_goal - hand.catch_offset_vel),
                -acc_lim, acc_lim,
            )
            hand.catch_offset_vel = np.clip(hand.catch_offset_vel + self.dt * acc_ref, -1.10, 1.10)
            hand.catch_offset += self.dt * hand.catch_offset_vel
            if self.ref_xy_only:
                old_z = float(hand.catch_offset[2] - self.dt * hand.catch_offset_vel[2])
                hand.catch_offset[2] = old_z + 0.13 * (goal[2] - old_z)
                vz_raw = (hand.catch_offset[2] - old_z) / self.dt
                if (self.vm_window > 0.0 or self.relay_catch) and abs(v_goal[2]) > 1e-6:
                    vz_raw = 0.5 * vz_raw + 0.5 * v_goal[2]
                hand.catch_offset_vel[2] = float(np.clip(vz_raw, -1.20, 1.10))
                acc_ref[2] = 0.0
            hand.catch_tilt += 0.10 * (tilt_goal - hand.catch_tilt)
            position += hand.catch_offset
            velocity += hand.catch_offset_vel
            acceleration += acc_ref
        else:
            old_offset = hand.catch_offset.copy()
            hand.catch_offset += 0.13 * (goal - hand.catch_offset)
            hand.catch_tilt += 0.10 * (tilt_goal - hand.catch_tilt)
            position += hand.catch_offset
            vel_add = np.clip((hand.catch_offset - old_offset) / self.dt, -0.85, 0.85)
            hand.catch_offset_vel[:] = vel_add
            if (self.vm_window > 0.0 or self.relay_catch) and abs(v_goal[2]) > 1e-6:
                vel_add[2] = float(np.clip(0.5 * vel_add[2] + 0.5 * v_goal[2], -1.20, 1.10))
            if self.relay_catch and np.linalg.norm(v_goal[:2]) > 1e-6:
                vel_add[:2] = np.clip(0.5 * vel_add[:2] + 0.5 * v_goal[:2], -0.85, 0.85)
            velocity += vel_add
        tilt[:2] += hand.catch_tilt
        return position, velocity, acceleration, tilt, distance

    def _search_anticoll_candidate(
        self,
        side: int,
        rel_pos_0: np.ndarray,
        aim_0: np.ndarray,
        T_0: float,
        t_rel_0: float,
        *,
        min_throw_lead_s: float = 0.002,
        exclude_ball: int | None = None,
        dx_only: bool = False,
    ) -> tuple[float, float, float, np.ndarray, np.ndarray, float, float] | None:
        now = self.data.time
        other_flights = [
            (b, fl) for b, fl in self.flights.items()
            if b not in self.dropped and b != exclude_ball
        ]
        if not other_flights:
            return None

        in_states: list[tuple[int, Flight, np.ndarray, np.ndarray]] = []
        t_incoming_arrive = float("inf")
        for b, fl in other_flights:
            if dx_only and self.vision is not None and fl.released_at is not None and (now - fl.released_at) < 0.06:
                continue
            p_b = self.sensed_position(b)
            v_b = self.sensed_velocity(b)
            in_states.append((b, fl, p_b, v_b))
            if fl.receiver == side:
                pr = predict_landing(p_b, v_b, self.pattern.catch[side, 2]) if v_b[2] < -0.15 else None
                arr = (now + pr[1]) if (pr is not None and 0.02 < pr[1] < 0.70) else fl.arrival
                t_incoming_arrive = min(t_incoming_arrive, arr)

        t_rel_0 = max(float(t_rel_0), now + THROW_STROKE + min_throw_lead_s)
        max_rel = t_incoming_arrive - self.anticoll_return_min_s if np.isfinite(t_incoming_arrive) else float("inf")
        inward = -1.0 if side == 0 else 1.0
        tau = np.linspace(0.02, self.anticoll_horizon_s, self.anticoll_samples)

        def _eval_single(rel_pos: np.ndarray, v_launch: np.ndarray, t_rel: np.ndarray) -> np.ndarray:
            pos_new = (
                rel_pos[:, None, :]
                + tau[None, :, None] * v_launch[:, None, :]
                + 0.5 * (tau[None, :, None] ** 2) * DOWN[None, None, :]
            )
            min_d = np.full(len(t_rel), float("inf"), dtype=float)
            for _, fl, p_b, v_b in in_states:
                recv_z = float(self.pattern.catch[fl.receiver, 2])
                t_abs = t_rel[:, None] + tau[None, :]
                dt_now = t_abs - now
                pos_b = (
                    p_b[None, None, :]
                    + dt_now[:, :, None] * v_b[None, None, :]
                    + 0.5 * (dt_now[:, :, None] ** 2) * DOWN[None, None, :]
                )
                active = (
                    (pos_b[:, :, 2] >= recv_z + 0.015)
                    & (pos_new[:, :, 2] >= recv_z - 0.04)
                    & (t_abs <= fl.arrival + 0.025)
                )
                dists = np.linalg.norm(pos_new - pos_b, axis=2)
                dists = np.where(active, dists, float("inf"))
                min_d = np.minimum(min_d, np.min(dists, axis=1))
            return min_d

        def eval_batch_min_dist(rel_pos: np.ndarray, v_launch: np.ndarray, t_rel: np.ndarray) -> np.ndarray:
            md = _eval_single(rel_pos, v_launch, t_rel)
            if self.anticoll_use_eff_model:
                eff_dv = (
                    np.array([self.anticoll_eff_dv[0], inward * self.anticoll_eff_dv[1], self.anticoll_eff_dv[2]])
                    if self.anticoll_eff_dv_inward
                    else self.anticoll_eff_dv
                )
                v_eff = v_launch + eff_dv[None, :]
                md = np.minimum(md, _eval_single(rel_pos, v_eff, t_rel + self.anticoll_eff_dt))
            return md

        v0_nom = launch_velocity(rel_pos_0, aim_0, T_0)
        d_nom = float(eval_batch_min_dist(rel_pos_0[None, :], v0_nom[None, :], np.array([t_rel_0]))[0])
        if d_nom >= self.anticoll_safe_trigger_m:
            return None

        if dx_only:
            dt_vals = [0.0]
        else:
            dt_raw = [self.anticoll_dt_rel_min_s, 0.0, 0.018, 0.036, self.anticoll_dt_rel_max_s]
            dt_vals = sorted({
                round(float(d), 4) for d in dt_raw
                if (t_rel_0 + d - THROW_STROKE >= now + min_throw_lead_s) and (d <= 0.0 or t_rel_0 + d <= max_rel)
            })
            if not dt_vals:
                dt_vals = [0.0]

        if self.anticoll_time_only:
            dx_vals = [0.0]
            dy_vals = [0.0]
            dT_vals = [0.0]
        else:
            allow_dx = self.anticoll_dx_m > 0.0 and (dx_only or not self.scoop_dx_only)
            if allow_dx and (self.anticoll_dx_min_age_s > 0.0 or self.anticoll_dx_max_unc < 0.9):
                for b_op, fl_op, _, _ in in_states:
                    if fl_op.released_at is not None and (now - fl_op.released_at) < self.anticoll_dx_min_age_s:
                        allow_dx = False
                        break
                    if self.vision is not None and self.anticoll_dx_max_unc < 0.9:
                        rem = max(0.05, float(fl_op.arrival - now))
                        unc = self.vision.landing_uncertainty(b_op, rem)
                        if unc is None or unc > self.anticoll_dx_max_unc:
                            allow_dx = False
                            break
            if allow_dx:
                step = self.anticoll_dx_step_m if self.anticoll_dx_step_m > 1e-6 else self.anticoll_dx_m
                dx_set = {0.0, -self.anticoll_dx_m, self.anticoll_dx_m}
                cur_x = step
                while cur_x < self.anticoll_dx_m - 1e-6:
                    dx_set.add(round(float(cur_x), 4))
                    dx_set.add(round(float(-cur_x), 4))
                    cur_x += step
                dx_vals = sorted(dx_set)
            else:
                dx_vals = [0.0]
            dy_vals = (
                sorted({0.0, 0.5 * self.anticoll_dy_inward_m, self.anticoll_dy_inward_m})
                if (self.anticoll_dy_inward_m > 0.0 and not dx_only)
                else [0.0]
            )
            if dx_only:
                dT_vals = [0.0]
            else:
                dT_raw = [self.anticoll_dt_flight_min_s, 0.5 * self.anticoll_dt_flight_min_s, 0.0, self.anticoll_dt_flight_max_s]
                dT_vals = sorted({round(float(dT), 4) for dT in dT_raw if 0.56 <= T_0 + dT <= 0.74})
                if 0.0 not in dT_vals:
                    dT_vals.append(0.0)

        grid = np.array(
            [(dx, dy, dT, dt) for dx in dx_vals for dy in dy_vals for dT in dT_vals for dt in dt_vals],
            dtype=float,
        )
        dx_c, dy_c, dT_c, dt_c = grid[:, 0], grid[:, 1], grid[:, 2], grid[:, 3]
        rel_c = np.repeat(rel_pos_0[None, :], len(grid), axis=0)
        aim_c = np.repeat(aim_0[None, :], len(grid), axis=0)
        rel_c[:, 0] = np.clip(rel_c[:, 0] + dx_c, 0.220, 0.305)
        aim_c[:, 0] = np.clip(aim_c[:, 0] + self.anticoll_aim_dx_scale * dx_c, 0.185, 0.275)
        rel_c[:, 1] = rel_c[:, 1] + inward * dy_c
        if side == 0:
            rel_c[:, 1] = np.maximum(rel_c[:, 1], 0.015)
        else:
            rel_c[:, 1] = np.minimum(rel_c[:, 1], -0.015)
        T_c = T_0 + dT_c
        t_rel_c = t_rel_0 + dt_c
        v_launch_c = (aim_c - rel_c) / T_c[:, None] - 0.5 * DOWN[None, :] * T_c[:, None]

        min_d = eval_batch_min_dist(rel_c, v_launch_c, t_rel_c)
        clear_deficit = np.maximum(0.0, self.anticoll_target_clear_m - min_d)
        reg = (
            self.anticoll_dx_weight * (dx_c / 0.030) ** 2
            + (dy_c / 0.030) ** 2
            + 1.2 * (dT_c / 0.060) ** 2
            + 0.8 * (dt_c / 0.045) ** 2
        )
        bonus = 0.08 * np.minimum(min_d, self.anticoll_target_clear_m + 0.025) / 0.025
        score = 200.0 * (clear_deficit / 0.030) ** 2 + self.anticoll_reg_weight * reg - bonus
        best = int(np.argmin(score))
        if min_d[best] <= d_nom + 0.003:
            return None
        return (
            float(dx_c[best]),
            float(dy_c[best]),
            float(dT_c[best]),
            rel_c[best],
            aim_c[best],
            float(T_c[best]),
            float(t_rel_c[best]),
        )

    def _plan_anticollision(self, side: int) -> None:
        hand = self.hands[side]
        if hand.ball is None or hand.phase != HandPhase.LOAD or hand.load is None or hand.throw is None:
            return
        now = self.data.time
        if hand.anticoll_checked or now < hand.throw.start - self.anticoll_lead_s:
            return
        hand.anticoll_checked = True
        if not self.anticoll_include_opening and hand.incoming_flight is None:
            return
        rel_pos_0 = hand.planned_release.copy()
        bias_vel = hand.base_command_velocity - hand.desired_velocity
        cand = self._search_anticoll_candidate(
            side, rel_pos_0, hand.planned_aim, float(hand.planned_flight_time),
            float(hand.release_time), min_throw_lead_s=0.002,
        )
        if cand is None:
            return
        dx_best, dy_best, _, new_rel_pos, new_aim, new_T, new_rel = cand
        self.anticoll_triggers += 1

        new_throw_start = new_rel - THROW_STROKE
        new_v_desired = launch_velocity(new_rel_pos, new_aim, new_T)
        new_v_cmd = new_v_desired + bias_vel

        if new_throw_start < hand.load.end:
            p0_t, v0_t, a0_t = hand.load.at(new_throw_start)
        else:
            p0_t, v0_t, a0_t = hand.scoop_low, ZERO, ZERO

        if self.anticoll_replan_load and (abs(dx_best) > 1e-6 or abs(dy_best) > 1e-6) and new_throw_start > now + 0.020:
            p_cur, v_cur, a_cur = hand.load.at(now) if now < hand.load.end else (hand.scoop_low, ZERO, ZERO)
            new_low = hand.scoop_low + np.array([
                SCOOP_FORE_AFT * (new_rel_pos[0] - rel_pos_0[0]),
                0.5 * (new_rel_pos[1] - rel_pos_0[1]),
                0.0,
            ])
            hand.scoop_low[:] = new_low
            hand.load = Quintic.between(now, new_throw_start, p_cur, v_cur, a_cur, new_low, ZERO, ZERO)
            p0_t, v0_t, a0_t = new_low, ZERO, ZERO

        hand.release_time = new_rel
        hand.base_release_time = new_rel
        hand.planned_release[:] = new_rel_pos
        hand.planned_aim[:] = new_aim
        hand.planned_flight_time = new_T
        hand.desired_velocity = new_v_desired
        hand.base_command_velocity[:] = new_v_cmd
        hand.throw = Quintic.between(
            new_throw_start, new_rel, p0_t, v0_t, a0_t,
            new_rel_pos, new_v_cmd, STOP_ACCELERATION,
        )
        hand.recover = Quintic.between(
            new_rel, new_rel + self.pattern.recovery_time,
            new_rel_pos, new_v_cmd, STOP_ACCELERATION,
            self.pattern.catch[side], ZERO, ZERO,
        )

    def _opening_right_release(self) -> float:
        nominal = self.pattern.first_release + self.pattern.opening_beat
        if (not self.adaptive_timing and not self.adaptive_opening) or 0 not in self.flights:
            return nominal
        # Check the two opposite flights while the right ball is still supported.
        # Prefer the earliest throw that clears a 120 mm center-to-center buffer.
        right_origin = self.pattern.release[1]
        right_velocity = launch_velocity(right_origin, self.pattern.catch[0], self.pattern.flight_time)
        left_origin, left_velocity = self.sensed_position(0), self.sensed_velocity(0)
        elapsed = np.linspace(0., .30, 31)[:, None]
        right_path = right_origin + elapsed * right_velocity + .5 * elapsed**2 * DOWN
        best = (float("-inf"), nominal)
        for delay in (0., .02, .04, .06, .08):
            release = nominal + delay
            horizon = release - self.data.time + elapsed
            left_path = left_origin + horizon * left_velocity + .5 * horizon**2 * DOWN
            clearance = float(np.min(np.linalg.norm(left_path - right_path, axis=1)))
            if clearance >= .120:
                return release
            if clearance > best[0]:
                best = (clearance, release)
        return best[1]

    def _command_fingers(self, side: int, distance: float) -> None:
        hand = self.hands[side]
        now = self.data.time
        is_opening = hand.phase in (HandPhase.LOAD, HandPhase.THROW) and hand.incoming_flight is None
        cradle_th = self.finger_cradle_thumb if (not is_opening or self.finger_opening_cradle_thumb is None) else self.finger_opening_cradle_thumb
        cradle_im = self.finger_cradle_im if (not is_opening or self.finger_opening_cradle_im is None) else self.finger_opening_cradle_im
        t2_scale = self.finger_cradle_thumb2_scale if (not is_opening or self.finger_opening_thumb2_scale is None) else self.finger_opening_thumb2_scale
        close_delay = self.finger_close_delay_s if (not is_opening or self.finger_opening_close_delay_s is None) else self.finger_opening_close_delay_s
        open_lead = self.finger_open_lead_s if (not is_opening or self.finger_opening_open_lead_s is None) else self.finger_opening_open_lead_s
        if hand.phase == HandPhase.THROW and now >= hand.release_time - open_lead:
            u_rel = smoothstep(1.0 - (hand.release_time - now) / max(1e-4, open_lead))
            th = cradle_th + u_rel * (self.finger_open_thumb - cradle_th)
            im = cradle_im + u_rel * (self.finger_open_im - cradle_im)
            amounts = np.array([0.0, th, th, im, im, im, im], dtype=float)
            self.kin.fingers_custom(
                hand.palm, amounts, self.finger_open_kp, self.finger_open_kv,
                self.finger_smooth_open, thumb2_scale=t2_scale,
            )
            return
        if hand.phase in (HandPhase.LOAD, HandPhase.THROW):
            has_touch = (
                hand.incoming_flight is None
                or not self.finger_tactile_gate
                or hand.tactile_supported
                or (now - hand.catch_since >= close_delay)
            )
            if has_touch:
                u_cl = smoothstep((now - hand.catch_since - close_delay) / max(1e-4, self.finger_close_dur_s))
                th = self.finger_catch_thumb + u_cl * (cradle_th - self.finger_catch_thumb)
                im = self.finger_catch_im + u_cl * (cradle_im - self.finger_catch_im)
                kp_c = self.finger_cradle_kp_start + u_cl * (self.finger_cradle_kp - self.finger_cradle_kp_start)
                kv_c = self.finger_cradle_kv_start + u_cl * (self.finger_cradle_kv - self.finger_cradle_kv_start)
                amounts = np.array([0.0, th, th, im, im, im, im], dtype=float)
                self.kin.fingers_custom(
                    hand.palm, amounts, kp_c, kv_c,
                    self.finger_smooth_cradle, thumb2_scale=t2_scale,
                )
                return
        if distance < 0.25:
            th, im, kp_o, kv_o = self.finger_catch_thumb, self.finger_catch_im, 1.55, 0.064
        else:
            th, im, kp_o, kv_o = max(self.finger_catch_thumb, 0.14), max(self.finger_catch_im, 0.14), 1.66, 0.070
        amounts = np.array([0.0, th, th, im, im, im, im], dtype=float)
        self.kin.fingers_custom(
            hand.palm, amounts, kp_o, kv_o,
            0.23, thumb2_scale=self.finger_cradle_thumb2_scale,
        )

    def command(self, residuals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.disturbance is not None:
            self.disturbance.read_encoders()
        if self.first_release_pending and self.data.time >= self.pattern.initial_settle:
            self.first_release_pending = False
            self._begin_scoop(0, 0, self.pattern.first_release, None)
        if self.right_release_pending and self.data.time >= self.pattern.initial_settle + self.pattern.opening_beat:
            awaiting_left = (self.adaptive_timing or self.adaptive_opening) and not self.opening_releases and (
                self.data.time < self.pattern.first_release + .055
            )
            if not awaiting_left:
                self.right_release_pending = False
                self._begin_scoop(1, 1, self._opening_right_release(), None)
        if self.feeder is not None:
            self.feeder.command()
        self.kin.qacc[:] = 0.0
        if self.anticoll_enable:
            for side in (0, 1):
                self._plan_anticollision(side)
        references, targets = np.empty((2, 3)), np.empty((2, 3))
        for side, hand in enumerate(self.hands):
            target, velocity, acceleration, tilt, distance = self._target(side)
            references[side] = target
            if residuals is not None:
                target = target + residuals[side]
            targets[side] = target
            impact_time = self.data.time - hand.catch_since
            if self.finger_cradle:
                self._command_fingers(side, distance)
            elif hand.phase == HandPhase.LOAD:
                self.kin.fingers(hand.palm, "cradle", (impact_time - 0.023) / 0.067)
            elif hand.phase == HandPhase.THROW:
                self.kin.fingers(hand.palm, "release",
                                 1.0 - (hand.release_time - self.data.time) / 0.047)
            else:
                self.kin.fingers(hand.palm, "open" if distance < 0.25 else "rest")

            in_catch_or_recover = hand.phase in (HandPhase.CATCH, HandPhase.RECOVER)
            in_wrist_filter_load = (
                self.wrist_load_filter_s > 0.0
                and hand.phase == HandPhase.LOAD
                and (self.data.time - hand.catch_since) < self.wrist_load_filter_s
            )
            if self.wrist_filter_wn > 0.0 and (not self.wrist_filter_catch_only or in_catch_or_recover or in_wrist_filter_load):
                wn_w = (
                    self.catch_wrist_filter_wn
                    if (self.catch_wrist_filter_wn > 0.0 and hand.phase == HandPhase.CATCH)
                    else self.wrist_filter_wn
                )
                acc_lim_w = (
                    self.catch_wrist_acc_limit
                    if (self.catch_wrist_acc_limit > 0.0 and hand.phase == HandPhase.CATCH)
                    else self.wrist_acc_limit
                )
                wrist_acceleration = np.clip(
                    wn_w * wn_w * (tilt - hand.wrist) - 2.0 * self.wrist_filter_zeta * wn_w * hand.wrist_speed,
                    -acc_lim_w, acc_lim_w,
                )
                hand.wrist_speed = np.clip(hand.wrist_speed + self.dt * wrist_acceleration, -4.5, 4.5)
                hand.wrist += self.dt * hand.wrist_speed
            else:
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
            if self.kin.throw_integral_gain:
                self.kin.throwing[hand.palm.dofs] = hand.phase == HandPhase.THROW
            if self.catch_only_wrist_lead:
                self.kin.wrist_lead_mask[side, :] = in_catch_or_recover
            if self.catch_only_arm_lead:
                self.kin.arm_lead_mask[side] = in_catch_or_recover
            extension = np.linalg.norm(hand.catch_offset[:2])
            relax = self.catch_orientation_relaxation * smoothstep((extension - .028) / .055)
            if not in_catch_or_recover:
                if (
                    self.load_orient_relax_s > 0.0
                    and hand.phase == HandPhase.LOAD
                    and hand.incoming_flight is not None
                    and impact_time < self.load_orient_relax_s
                ):
                    palm_ext = float(np.linalg.norm(references[side, :2] - self.pattern.catch[side, :2]))
                    relax = (
                        self.catch_orientation_relaxation
                        * smoothstep((palm_ext - 0.028) / 0.055)
                        * (1.0 - smoothstep(impact_time / self.load_orient_relax_s))
                    )
                else:
                    relax = 0.0
            tactile_impact = (
                self.tactile_compliant_catch
                and hand.tactile_impact_time is not None
                and (self.data.time - hand.tactile_impact_time) < self.compliant_window
            )
            soft_alpha = 0.0
            if self.soft_pre_window > 0.0 and in_catch_or_recover and hand.incoming_eta <= self.soft_pre_window:
                soft_alpha = max(soft_alpha, smoothstep(1.0 - hand.incoming_eta / self.soft_pre_window))
            if hand.ball is not None and impact_time < (self.compliant_window if self.tactile_compliant_catch else 0.035):
                post_w = self.compliant_window if self.tactile_compliant_catch else 0.035
                if self.tactile_compliant_catch and post_w > 0.025:
                    fade_start = 0.55 * post_w
                    soft_alpha = max(soft_alpha, 1.0 - smoothstep((impact_time - fade_start) / (post_w - fade_start)))
                else:
                    soft_alpha = max(soft_alpha, 1.0)
            elif tactile_impact:
                if self.tactile_compliant_catch:
                    soft_alpha = max(soft_alpha, 1.0)
            if (
                self.relay_post_soft_alpha > 0.0
                and hand.tactile_impact_time is not None
                and in_catch_or_recover
                and (self.data.time - hand.tactile_impact_time) < self.relay_post_window
            ):
                u_ps = (self.data.time - hand.tactile_impact_time) / max(1e-4, self.relay_post_window)
                soft_alpha = max(soft_alpha, self.relay_post_soft_alpha * (1.0 - smoothstep(u_ps)))
            if hand.phase == HandPhase.THROW:
                soft_alpha = 0.0
            self.kin.qacc[hand.palm.dofs] = self.kin.cartesian_acceleration(
                hand.palm, target, rotation, velocity, hand.wrist_speed,
                acceleration, wrist_acceleration,
                compliant=soft_alpha > 0.0,
                soft_alpha=soft_alpha,
                orientation_relaxation=relax,
                filter_catch_vel=in_catch_or_recover,
                rot_kp_scale=self.catch_rot_kp_scale if in_catch_or_recover else 1.0,
                rot_kv_scale=self.catch_rot_kv_scale if in_catch_or_recover else 1.0,
            )
        self.kin.write_arm_torques()
        return references, targets

    def _encoder_palm_state(self, side: int) -> tuple[np.ndarray, np.ndarray]:
        fk = self.tactile_fk
        q, dq = self.encoder_position, self.encoder_velocity
        if self.disturbance is not None and "encoder" in self.disturbance.effects:
            q = q + self.disturbance.position_error[self.sensor_dofs]
            dq = dq + self.disturbance.velocity_error[self.sensor_dofs]
        fk.qpos[self.sensor_qpos] = q
        mujoco.mj_kinematics(self.model, fk)
        mujoco.mj_comPos(self.model, fk)
        palm = self.hands[side].palm
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, fk, jac, None, palm.site)
        return fk.site_xpos[palm.site].copy(), jac[:, self.sensor_dofs] @ dq

    def _tactile_separation(self, side: int, hand: Hand, now: float) -> None:
        if not hand.tactile_supported or now < hand.release_time - .060:
            return
        if hand.separated_at is None:
            samples = [sample for sample in hand.supported_palm_history if now - sample[0] <= .012 + 1e-9]
            if not samples:
                return
            edge_time, position, _ = samples[-1]
            _, _, velocity = max(samples, key=lambda sample: sample[2][2])
            position = position + (now - edge_time) * velocity
            if velocity[2] <= .55:
                return
            hand.separated_at = now
            hand.separated_palm_z = float(position[2])
            hand.tactile_position[:] = position
            hand.tactile_velocity[:] = velocity
        if now - hand.separated_at >= .006 - 1e-9:
            dt = now - hand.separated_at
            position = hand.tactile_position + dt * hand.tactile_velocity + .5 * dt**2 * DOWN
            hand.separated_velocity[:] = hand.tactile_velocity + dt * DOWN
            self.vision.notify_release(hand.ball, position, hand.separated_velocity, velocity_sigma=.50)
            self._release(side)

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
                elif (self.adaptation_gain or self.adapt_rls or self.event_weights is not None) and ball in self.flights:
                    self.impact_balls.add(ball)
        held = {ball for _, ball in supported}
        if self.feeder is not None and self.feeder.supports_ball():
            held.add(2)
        airborne_collision = any(
            a not in held and b not in held and a not in self.dropped and b not in self.dropped
            for a, b in ball_contacts
        )
        if self.adaptation_gain or self.adapt_rls or self.event_weights is not None:
            self.impact_balls.update(ball for pair in ball_contacts for ball in pair)
            for _, ball in supported:
                if ball in self.flights:
                    self.flights[ball].contacted = True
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
                hand.tactile_supported = True
                hand.separated_at = None
                if self.tactile_release and now >= hand.release_time - .075:
                    position, velocity = self._encoder_palm_state(side)
                    hand.supported_palm_history.append((now, position, velocity))
                if not hand.catch_counted and hand.support_steps * self.dt >= 0.018:
                    self._capture(side)
            elif self.tactile_release:
                self._tactile_separation(side, hand, now)
            else:
                if hand.separated_at is None:
                    hand.separated_at = now
                    hand.separated_palm_z = float(self.data.site_xpos[hand.palm.site, 2])
                    hand.separated_velocity[:] = self.sensed_velocity(ball)
                if self.vision is not None or self.airborne is not None:
                    # A position-only tracker needs a second free sample after separation.
                    hand.separated_velocity[:] = self.sensed_velocity(ball)
                if (
                    now - hand.separated_at >= 0.004 - 1e-9
                    and hand.separated_at >= hand.release_time - 0.065
                    and hand.separated_velocity[2] > 0.85
                    and self.sensed_position(ball)[2] > self.data.site_xpos[hand.palm.site, 2] - 0.025
                ):
                    self._release(side)

        for side, hand in enumerate(self.hands):
            if hand.phase in (HandPhase.CATCH, HandPhase.RECOVER):
                if any(s == side for s, _ in supported):
                    if hand.tactile_impact_time is None:
                        hand.tactile_impact_time = now
                elif hand.tactile_impact_time is not None and now - hand.tactile_impact_time > 0.25:
                    hand.tactile_impact_time = None
            elif hand.phase == HandPhase.THROW:
                hand.tactile_impact_time = None
        for side, ball in sorted(supported):
            flight = self.flights.get(ball)
            hand = self.hands[side]
            if flight is None or flight.receiver != side or hand.ball is not None:
                continue
            upper_window = 0.30 if (self.refresh_feeder_arrival and self.vision is not None and flight.from_feeder) else 0.13
            in_catch_window = flight.arrival - 0.16 <= now <= flight.arrival + upper_window
            if not in_catch_window:
                continue
            # A confirmed local touch during the scheduled receiving window is
            # stronger evidence than a delayed frame at the instant of impact.
            if self.tactile_release or (self.airborne is not None and descending[ball]) or (
                self.airborne is None and descending[ball]
                and np.linalg.norm(self.sensed_position(ball) - self.data.site_xpos[hand.palm.site]) < 0.090
            ):
                release = flight.arrival + self.pattern.catch_to_release
                if self.adaptive_timing:
                    # Re-anchor the scoop budget at contact when disturbance has shifted the flight.
                    release = now + self.pattern.catch_to_release - .015
                if flight.from_feeder:
                    release = max(now + THROW_STROKE + 0.02, flight.arrival + self.pattern.feeder_dwell)
                    if self.feeder_min_dwell > 0.0:
                        release = max(release, now + self.feeder_min_dwell)
                self._begin_scoop(side, ball, release, flight)
                del self.flights[ball]

    def observe_contacts(self, descending: list[bool]) -> None:
        if self.feeder is None:
            feeder_released = False
        elif self.tactile_release:
            feeder_released = self.feeder.observe_tactile_release()
        else:
            feeder_released = self.feeder.observe_release(self.sensed_velocity(2)[2])
        if feeder_released:
            prediction = predict_landing(self.sensed_position(2), self.sensed_velocity(2), self.pattern.catch[0, 2])
            if prediction is not None:
                self.flights[2] = Flight(0, self.data.time + prediction[1], from_feeder=True)
            elif self.vision is not None:
                self.flights[2] = Flight(0, self.data.time + .40, from_feeder=True)
        for ball, flight in self.flights.items():
            flight.max_ball_z = max(flight.max_ball_z, float(self.sensed_position(ball)[2]))
            if self.refresh_feeder_arrival and self.vision is not None and flight.from_feeder:
                vel = self.sensed_velocity(ball)
                if vel[2] < -0.5:
                    pr = predict_landing(self.sensed_position(ball), vel, self.pattern.catch[flight.receiver, 2])
                    if pr is not None and 0.02 < pr[1] < 0.45:
                        flight.arrival = 0.7 * flight.arrival + 0.3 * (self.data.time + pr[1])
        self._contacts(descending)
        if (self.adaptation_gain or self.adapt_rls or self.event_weights is not None) and not self.air_collisions and not self.dropped:
            self._adapt_releases()

    def _adapt_releases(self) -> None:
        if self.adapt_rls or self.event_weights is not None:
            self._adapt_rls_releases()
            return
        min_air_time = 0.10 if self.late_adapt_tgo is not None else 0.16
        t_low = 0.02 if self.late_adapt_tgo is not None else 0.14
        t_high = self.late_adapt_tgo if self.late_adapt_tgo is not None else 0.56
        for ball, flight in self.flights.items():
            if (flight.from_feeder or flight.contacted or flight.adaptation_done or ball in self.impact_balls
                    or flight.released_at is None or self.data.time - flight.released_at < min_air_time):
                continue
            position, velocity = self.sensed_position(ball), self.sensed_velocity(ball)
            preview = predict_landing(position, velocity, self.pattern.catch[flight.receiver, 2])
            if preview is None or not t_low <= preview[1] <= t_high:
                continue
            landing, remaining = preview
            if self.vision is not None:
                uncertainty = self.vision.landing_uncertainty(ball, remaining)
                if uncertainty is None or uncertainty > .035:
                    continue
            elif not self.airborne.valid[ball]:
                continue
            nominal = self.pattern.catch[flight.receiver, :2]
            error = landing[:2] - nominal
            err_norm = float(np.linalg.norm(error))
            if err_norm > .22:
                continue
            if self.adapt_deadzone_m > 0.0:
                if err_norm <= self.adapt_deadzone_m:
                    flight.adaptation_done = True
                    continue
                error = error * ((err_norm - self.adapt_deadzone_m) / err_norm)
            side = 1 - flight.receiver
            correction = np.clip(-self.adaptation_gain * error / self.pattern.flight_time, -.045, .045)
            self.release_trim[side] = np.clip(self.release_trim[side] + correction,
                                              -self.adaptation_limit, self.adaptation_limit)
            flight.adaptation_done = True
            self.adaptation_updates.append({
                "time_s": float(self.data.time), "ball": ball, "throwing_hand": side,
                "landing_error_xy_m": error.tolist(), "dv_xy_mps": self.release_trim[side].tolist(),
            })

    def _adapt_rls_releases(self) -> None:
        now = self.data.time
        for ball, flight in self.flights.items():
            if (
                flight.from_feeder or flight.contacted or flight.adaptation_done
                or ball in self.impact_balls or flight.released_at is None
                or now - flight.released_at < self.adapt_min_air_time
            ):
                continue
            position, velocity = self.sensed_position(ball), self.sensed_velocity(ball)
            preview = predict_landing(position, velocity, self.pattern.catch[flight.receiver, 2])
            if preview is None or not self.adapt_t_low <= preview[1] <= self.adapt_t_high:
                continue
            landing, remaining = preview
            if self.vision is not None:
                uncertainty = self.vision.landing_uncertainty(ball, remaining)
                if uncertainty is None or uncertainty > self.adapt_max_uncertainty:
                    continue
            elif self.airborne is not None and not self.airborne.valid[ball]:
                continue
            nominal = self.pattern.catch[flight.receiver, :2]
            error_xy = landing[:2] - nominal
            err_norm = float(np.linalg.norm(error_xy))
            e_t = float((now + remaining) - flight.arrival)
            if err_norm > 0.22 or abs(e_t) > 0.18:
                continue
            side = 1 - flight.receiver
            self.last_throw_err[side, :2] = error_xy
            self.last_throw_err[side, 2] = e_t
            if self.adapt_rls:
                dz = self.adapt_rls_deadzone_m
                w_dz = (err_norm * err_norm) / (err_norm * err_norm + dz * dz) if dz > 0.0 else 1.0
                self.rls_h[side, 0] = self.adapt_gamma * self.rls_h[side, 0] + w_dz
                gain_xy = self.adapt_lr_xy * w_dz / (self.rls_h[side, 0] + self.adapt_reg)
                raw_dv_xy = -error_xy / self.pattern.flight_time
                step_xy = np.clip(gain_xy * raw_dv_xy, -self.adapt_step_cap_xy, self.adapt_step_cap_xy)
                self.rls_u[side, :2] = np.clip(
                    (1.0 - self.adapt_shrink) * self.rls_u[side, :2] + step_xy,
                    -self.adapt_max_dv_xy, self.adapt_max_dv_xy,
                )

                dz_t = max(dz / 2.5, 0.008)
                w_t = (e_t * e_t) / (e_t * e_t + dz_t * dz_t)
                self.rls_h[side, 1] = self.adapt_gamma * self.rls_h[side, 1] + w_t
                gain_z = self.adapt_lr_z * w_t / (self.rls_h[side, 1] + self.adapt_reg)
                raw_dv_z = -0.5 * GRAVITY * e_t
                step_z = float(np.clip(gain_z * raw_dv_z, -self.adapt_step_cap_z, self.adapt_step_cap_z))
                self.rls_u[side, 2] = float(np.clip(
                    (1.0 - self.adapt_shrink) * self.rls_u[side, 2] + step_z,
                    -self.adapt_max_dv_z, self.adapt_max_dv_z,
                ))
                gain_dt = self.adapt_lr_dt * w_t / (self.rls_h[side, 1] + self.adapt_reg)
                step_dt = float(np.clip(-gain_dt * e_t, -self.adapt_step_cap_dt, self.adapt_step_cap_dt))
                self.rls_u[side, 3] = float(np.clip(
                    (1.0 - self.adapt_shrink) * self.rls_u[side, 3] + step_dt,
                    -self.adapt_max_dt, self.adapt_max_dt,
                ))
                if self.adapt_load_refresh:
                    hand = self.hands[side]
                    if hand.phase == HandPhase.LOAD and hand.throw is not None and now < hand.throw.start - 0.015:
                        self._apply_throw_adaptation(side)
            flight.adaptation_done = True
            self.adaptation_updates.append({
                "time_s": float(now), "ball": ball, "throwing_hand": side,
                "landing_error_xy_m": error_xy.tolist(), "flight_time_err_s": e_t,
                "rls_u": self.rls_u[side].tolist(),
            })

    def step(self) -> None:
        descending = self.descending()
        self.command()
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.update_vision()
        self.observe_contacts(descending)
