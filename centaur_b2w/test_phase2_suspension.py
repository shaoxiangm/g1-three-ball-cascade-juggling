"""Phase 2 isolated verification: 5s suspension + wheel control with 8.1 ms lag under 2.5 Hz +/-15 Nm shoulder reaction."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from centaur_b2w.build_centaur_xml import OUT_XML, set_standing_qpos
from centaur_b2w.centaur_kinematics import CentaurKinematics
from centaur_b2w.lower_body_controller import B2WLowerBodyController
from src.controllers.cascade_controller import R023_PATTERN


OUT_JSON = Path("results/centaur_b2w/phase2_suspension.json")


def _init_sim() -> tuple[mujoco.MjModel, mujoco.MjData, CentaurKinematics, B2WLowerBodyController, dict]:
    model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    data = mujoco.MjData(model)
    kin = CentaurKinematics(model, data, motor_profile="realistic")
    set_standing_qpos(model, data)

    # Place G1 palms at nominal ready pose relative to current torso
    p_torso = data.xpos[kin.torso_body_id].copy()
    delta = p_torso - np.array([-0.0039635, 0.0, 0.894])
    for i, palm in enumerate(kin.palms):
        kin.place(palm, R023_PATTERN.catch[i] + delta)

    # Park balls far out of scene with gravcomp=1
    for bi in range(3):
        badr = model.joint(f"ball_{bi}_free").qposadr[0]
        data.qpos[badr : badr + 3] = [3.0 + 0.2 * bi, 0.0, 0.5]
        model.body_gravcomp[model.body(f"ball_{bi}").id] = 1.0
    mujoco.mj_forward(model, data)

    ctrl = B2WLowerBodyController(kin)
    ctrl.reset()

    arm_qpos = np.concatenate([p.qpos for p in kin.palms])
    arm_dofs = np.concatenate([p.dofs for p in kin.palms])
    arm_acts = np.concatenate([p.motors for p in kin.palms])
    arm_limits = model.actuator_forcerange[arm_acts].copy()
    arm_qref = data.qpos[arm_qpos].copy()
    # Indices of left & right shoulder pitch joints to inject +/-15 Nm reaction disturbance directly via xfrc_applied or motors
    shoulder_bodies = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_pitch_link"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link"),
    ]
    ctx = {
        "arm_qpos": arm_qpos,
        "arm_dofs": arm_dofs,
        "arm_acts": arm_acts,
        "arm_limits": arm_limits,
        "arm_qref": arm_qref,
        "shoulder_bodies": shoulder_bodies,
    }
    return model, data, kin, ctrl, ctx


def _step_upper_hold_and_disturb(model: mujoco.MjModel, data: mujoco.MjData, ctx: dict, t: float, amp_nm: float = 15.0) -> None:
    # Hold upper arms stiff and apply 2.5 Hz opposite-phase +/-15 Nm pitching reaction on torso/shoulders
    tau_arm = data.qfrc_bias[ctx["arm_dofs"]] + 320.0 * (ctx["arm_qref"] - data.qpos[ctx["arm_qpos"]]) - 24.0 * data.qvel[ctx["arm_dofs"]]
    data.ctrl[ctx["arm_acts"]] = np.clip(tau_arm, ctx["arm_limits"][:, 0], ctx["arm_limits"][:, 1])
    w = 2.0 * math.pi * 2.5
    tau_l = amp_nm * math.sin(w * t)
    tau_r = -amp_nm * math.sin(w * t)
    # Also apply net common pitch/roll reaction ripple (~half amp) so torso feels alternating + symmetric throws
    data.xfrc_applied[ctx["shoulder_bodies"][0], 4] = tau_l + 0.5 * amp_nm * math.sin(w * t)
    data.xfrc_applied[ctx["shoulder_bodies"][1], 4] = tau_r + 0.5 * amp_nm * math.sin(w * t)


def run_mode_a_test() -> dict:
    model, data, kin, ctrl, ctx = _init_sim()
    dt = float(model.opt.timestep)
    # 0.8s settle first, then 5.0s test under +/-15 Nm 2.5 Hz disturbance
    for _ in range(int(0.8 / dt)):
        _step_upper_hold_and_disturb(model, data, ctx, 0.0, amp_nm=0.0)
        ctrl.step_control(mode="A")
        mujoco.mj_step(model, data)

    st0 = ctrl.get_trunk_state()
    z0, x0 = st0["z"], st0["x"]
    zs, xs, rolls, pitches, leg_ratios, wheel_ratios = [], [], [], [], [], []
    n_steps = int(5.0 / dt)
    for k in range(n_steps):
        t = k * dt
        _step_upper_hold_and_disturb(model, data, ctx, t, amp_nm=15.0)
        m = ctrl.step_control(mode="A")
        mujoco.mj_step(model, data)
        zs.append(m["z"])
        xs.append(m["x"])
        rolls.append(m["roll_deg"])
        pitches.append(m["pitch_deg"])
        leg_ratios.append(m["leg_torque_ratio_max"])
        wheel_ratios.append(m["wheel_torque_ratio_max"])

    max_dz_cm = float(np.max(np.abs(np.array(zs) - ctrl.cfg.z_ref)) * 100.0)
    max_dx_cm = float(np.max(np.abs(np.array(xs) - x0)) * 100.0)
    max_roll = float(np.max(np.abs(rolls)))
    max_pitch = float(np.max(np.abs(pitches)))
    return {
        "z_settled_m": z0,
        "max_z_drift_from_ref_cm": max_dz_cm,
        "max_x_drift_cm": max_dx_cm,
        "max_roll_deg": max_roll,
        "max_pitch_deg": max_pitch,
        "max_leg_torque_ratio": float(np.max(leg_ratios)),
        "max_wheel_torque_ratio": float(np.max(wheel_ratios)),
        "passed": bool(max_dz_cm < 1.5 and max_dx_cm < 2.0 and max_roll < 1.5 and max_pitch < 1.5),
    }


def run_mode_b_test() -> dict:
    model, data, kin, ctrl, ctx = _init_sim()
    dt = float(model.opt.timestep)
    for _ in range(int(0.8 / dt)):
        _step_upper_hold_and_disturb(model, data, ctx, 0.0, amp_nm=0.0)
        ctrl.step_control(mode="A")
        mujoco.mj_step(model, data)

    ctrl.reset(x_anchor=ctrl.get_trunk_state()["x"], yaw_anchor=ctrl.get_trunk_state()["yaw"])
    x_start = ctrl.x_cmd
    target_step = x_start + 0.28  # 0.28 m forward chase step

    xs, x_cmds, rolls, pitches, yaws, leg_ratios, wheel_ratios = [], [], [], [], [], [], []
    n_steps = int(5.0 / dt)
    for k in range(n_steps):
        t = k * dt
        _step_upper_hold_and_disturb(model, data, ctx, t, amp_nm=15.0)
        m = ctrl.step_control(mode="B", x_goal=target_step)
        mujoco.mj_step(model, data)
        xs.append(m["x"])
        x_cmds.append(m["x_cmd"])
        rolls.append(m["roll_deg"])
        pitches.append(m["pitch_deg"])
        yaws.append(m["yaw_deg"])
        leg_ratios.append(m["leg_torque_ratio_max"])
        wheel_ratios.append(m["wheel_torque_ratio_max"])

    final_err_cm = abs(xs[-1] - target_step) * 100.0
    max_roll = float(np.max(np.abs(rolls)))
    max_pitch = float(np.max(np.abs(pitches)))
    max_yaw = float(np.max(np.abs(yaws)))
    return {
        "target_step_m": 0.28,
        "final_x_disp_m": float(xs[-1] - x_start),
        "final_tracking_error_cm": float(final_err_cm),
        "max_roll_deg": max_roll,
        "max_pitch_deg": max_pitch,
        "max_yaw_deg": max_yaw,
        "max_leg_torque_ratio": float(np.max(leg_ratios)),
        "max_wheel_torque_ratio": float(np.max(wheel_ratios)),
        "passed": bool(final_err_cm < 1.5 and max_pitch < 2.5 and max_roll < 2.0),
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    res_a = run_mode_a_test()
    res_b = run_mode_b_test()
    payload = {"mode_a_5s_15nm_2p5hz": res_a, "mode_b_5s_0p28m_step_15nm": res_b}
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Mode A (8.1ms lag + +/-15Nm 2.5Hz):", json.dumps(res_a))
    print("Mode B (8.1ms lag + 0.28m step + +/-15Nm 2.5Hz):", json.dumps(res_b))


if __name__ == "__main__":
    main()
