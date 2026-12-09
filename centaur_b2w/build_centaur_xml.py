"""Phase 1: Build Centaur B2-W + G1 MJCF, optimize x_mount CoM balance, and verify statics."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from centaur_b2w.centaur_kinematics import CentaurKinematics
from src.controllers.g1_kinematics import MOTOR_TAU
from src.controllers.cascade_controller import R023_PATTERN


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_B2W_XML = ROOT / "src" / "assets" / "b2w" / "official" / "b2w.xml"
G1_JUGGLER_XML = ROOT / "src" / "assets" / "juggler.xml"
OUT_XML = ROOT / "src" / "assets" / "b2w" / "centaur_b2w_g1.xml"
OUT_STATICS = ROOT / "results" / "centaur_b2w" / "phase1_statics.json"

LEG_NAMES = ("FL", "FR", "RL", "RR")
STANDING_HIP = 0.0
STANDING_THIGH = 0.7853981633974483  # 45 deg -> thigh + calf symmetric, axle directly below hip X
STANDING_CALF = -1.5707963267948966  # -90 deg
WHEEL_RADIUS = 0.113
WHEEL_HALF_WIDTH = 0.025
WHEEL_Y_OFFSET = 0.0458
TRUNK_Z_STAND = 0.70 * math.cos(STANDING_THIGH) + WHEEL_RADIUS  # 0.60797 m
G1_TORSO_IN_TRUNK_Z = 0.405  # world torso z ~ 1.013 m (ladar top is +0.239 m in trunk -> clear +16 cm!)


def _prefix_b2w_subtree(elem: ET.Element, body_names: set[str], mesh_names: set[str], joint_names: set[str], site_names: set[str]) -> None:
    if elem.tag == "body" and "name" in elem.attrib:
        old = elem.attrib["name"]
        new = "b2w_trunk" if old == "base_link" else f"b2w_{old}"
        body_names.add(old)
        elem.attrib["name"] = new
    elif elem.tag == "joint" and "name" in elem.attrib:
        old = elem.attrib["name"]
        joint_names.add(old)
        elem.attrib["name"] = f"b2w_{old}"
    elif elem.tag == "site" and "name" in elem.attrib:
        old = elem.attrib["name"]
        site_names.add(old)
        elem.attrib["name"] = f"b2w_{old}"
    elif elem.tag == "geom":
        if "name" in elem.attrib:
            elem.attrib["name"] = f"b2w_{elem.attrib['name']}"
        if "mesh" in elem.attrib and elem.attrib["mesh"] in mesh_names:
            elem.attrib["mesh"] = f"b2w_{elem.attrib['mesh']}"
        if elem.attrib.get("class") == "visual":
            elem.attrib["class"] = "b2w_visual"
        elif elem.attrib.get("class") == "collision":
            elem.attrib["class"] = "b2w_collision"
    for child in elem:
        _prefix_b2w_subtree(child, body_names, mesh_names, joint_names, site_names)


def _replace_wheel_collisions(trunk_elem: ET.Element) -> None:
    """Replace triangle-mesh wheel collisions with exact-aligned smooth cylinders and mark visual wheel meshes non-colliding."""
    y_signs = {"FL": 1.0, "FR": -1.0, "RL": 1.0, "RR": -1.0}
    for body in trunk_elem.iter("body"):
        bname = body.attrib.get("name", "")
        for leg, y_sign in y_signs.items():
            if bname == f"b2w_{leg}_wheel_link":
                to_remove = [
                    g for g in body.findall("geom")
                    if g.attrib.get("class") in ("b2w_collision", "collision")
                ]
                for g in to_remove:
                    body.remove(g)
                for g in body.findall("geom"):
                    g.attrib["class"] = "b2w_visual"
                    g.attrib["contype"] = "0"
                    g.attrib["conaffinity"] = "0"
                    g.attrib["group"] = "2"
                cyl = ET.SubElement(body, "geom")
                cyl.attrib["name"] = f"b2w_{leg}_wheel_col"
                cyl.attrib["class"] = "b2w_wheel_col"
                cyl.attrib["type"] = "cylinder"
                cyl.attrib["size"] = f"{WHEEL_RADIUS} {WHEEL_HALF_WIDTH}"
                cyl.attrib["pos"] = f"0 {y_sign * WHEEL_Y_OFFSET:.4f} 0"
                cyl.attrib["euler"] = "1.57079632679 0 0"


def _prefix_g1_mesh_refs(elem: ET.Element, g1_mesh_map: dict[str, str]) -> None:
    if elem.tag == "geom":
        if "mesh" in elem.attrib and elem.attrib["mesh"] in g1_mesh_map:
            elem.attrib["mesh"] = g1_mesh_map[elem.attrib["mesh"]]
    for child in elem:
        _prefix_g1_mesh_refs(child, g1_mesh_map)


def build_xml(x_mount: float = -0.05) -> str:
    b2w_tree = ET.parse(OFFICIAL_B2W_XML)
    g1_tree = ET.parse(G1_JUGGLER_XML)
    b2w_root = b2w_tree.getroot()
    g1_root = g1_tree.getroot()

    root = ET.Element("mujoco", {"model": "centaur_b2w_g1_juggling"})
    ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(
        root,
        "option",
        {"timestep": "0.002", "gravity": "0 0 -9.81", "integrator": "implicitfast", "cone": "elliptic", "iterations": "80"},
    )
    ET.SubElement(root, "statistic", {"center": "0.15 0 0.85", "extent": "1.65"})

    visual = copy.deepcopy(g1_root.find("visual"))
    visual.find("global").attrib["offwidth"] = "1440"
    visual.find("global").attrib["offheight"] = "900"
    root.append(visual)

    # Assets: merge G1 assets (pointing to ../unitree_g1 & ../sand_ball_band.obj) and B2-W meshes (official/assets/)
    asset = ET.SubElement(root, "asset")
    g1_asset = g1_root.find("asset")
    g1_mesh_map: dict[str, str] = {}
    for child in g1_asset:
        c = copy.deepcopy(child)
        if c.tag == "mesh":
            orig_file = c.attrib["file"]
            c.attrib["file"] = f"../{orig_file}"
            mname = c.attrib.get("name", Path(orig_file).stem)
            g1_mesh_map[mname] = mname
        elif c.tag == "texture" and c.attrib.get("name") == "floor_tiles":
            c.attrib["width"] = "1024"
            c.attrib["height"] = "1024"
        elif c.tag == "material" and c.attrib.get("name") == "tile":
            c.attrib["texrepeat"] = "12 12"
        asset.append(c)

    b2w_mesh_names: set[str] = set()
    for child in b2w_root.find("asset"):
        if child.tag == "mesh":
            c = copy.deepcopy(child)
            old_name = c.attrib["name"]
            b2w_mesh_names.add(old_name)
            c.attrib["name"] = f"b2w_{old_name}"
            c.attrib["file"] = f"official/assets/{c.attrib['file']}"
            asset.append(c)

    # Extra materials for Centaur mount bracket
    ET.SubElement(asset, "material", {"name": "b2w_mount_mat", "rgba": "0.16 0.19 0.24 1", "shininess": "0.45", "specular": "0.35"})

    # Defaults: keep G1 defaults + add isolated g1_upper (exact top-level juggler.xml joint defaults) + b2w defaults
    default_el = copy.deepcopy(g1_root.find("default"))
    g1_upper_def = ET.SubElement(default_el, "default", {"class": "g1_upper"})
    ET.SubElement(g1_upper_def, "joint", {"damping": "0.90", "armature": "0.021"})
    b2w_def = ET.SubElement(default_el, "default", {"class": "b2w"})
    ET.SubElement(b2w_def, "geom", {"type": "mesh"})
    ET.SubElement(b2w_def, "joint", {"damping": "0.8", "armature": "0.08"})
    b2w_vis = ET.SubElement(b2w_def, "default", {"class": "b2w_visual"})
    ET.SubElement(b2w_vis, "geom", {"contype": "0", "conaffinity": "0", "group": "2"})
    # B2-W collision geoms: contype=4, conaffinity=11 (bits 1|2|8 -> collides with balls(1), hands(2), floor(8))
    b2w_col = ET.SubElement(b2w_def, "default", {"class": "b2w_collision"})
    ET.SubElement(b2w_col, "geom", {"group": "3", "mass": "0", "density": "0", "contype": "4", "conaffinity": "11"})
    b2w_wcol = ET.SubElement(b2w_def, "default", {"class": "b2w_wheel_col"})
    ET.SubElement(
        b2w_wcol,
        "geom",
        {
            "group": "3", "mass": "0", "density": "0",
            "contype": "4", "conaffinity": "9", "condim": "4", "priority": "1",
            "friction": "1.0 0.005 0.0001", "solref": "0.006 1.5", "solimp": "0.95 0.99 0.001",
        },
    )
    b2w_drv = ET.SubElement(b2w_def, "default", {"class": "b2w_drive"})
    ET.SubElement(
        b2w_drv,
        "general",
        {"dyntype": "filterexact", "dynprm": f"{MOTOR_TAU}", "gainprm": "1", "gaintype": "fixed", "biastype": "none"},
    )
    root.append(default_el)

    # Worldbody
    wb = ET.SubElement(root, "worldbody")
    # Cameras: Centaur panoramic 3/4, side close-up, and front view
    ET.SubElement(
        wb,
        "camera",
        {
            "name": "obs_lab_34",
            "pos": "2.15 1.45 1.52",
            "xyaxes": "-0.559 0.829 0.000 -0.256 -0.173 0.951",
            "fovy": "50",
        },
    )
    ET.SubElement(
        wb,
        "camera",
        {
            "name": "obs_side",
            "pos": "0.18 -1.85 0.82",
            "xyaxes": "1 0 0 0 0.12 0.99",
            "fovy": "46",
        },
    )
    ET.SubElement(
        wb,
        "camera",
        {
            "name": "obs_front",
            "pos": "1.95 0.0 1.25",
            "xyaxes": "0 1 0 -0.22 0 0.975",
            "fovy": "52",
        },
    )
    ET.SubElement(wb, "light", {"name": "key", "pos": "0.8 -0.8 3.6", "dir": "-0.18 0.16 -1", "directional": "true", "castshadow": "true", "diffuse": "0.65 0.63 0.61"})
    ET.SubElement(wb, "light", {"name": "fill", "pos": "1.2 2.0 2.8", "dir": "-0.22 -0.42 -1", "directional": "true", "castshadow": "false", "diffuse": "0.32 0.36 0.42"})
    ET.SubElement(wb, "geom", {"name": "floor", "class": "skin", "type": "plane", "size": "12 12 0.08", "material": "tile", "contype": "8"})

    # Balls (parked at world parking coordinates matching v2.0 before reset)
    g1_wb = g1_root.find("worldbody")
    for bname in ("ball_0", "ball_1", "ball_2"):
        ball_el = copy.deepcopy(next(b for b in g1_wb.findall("body") if b.attrib.get("name") == bname))
        _prefix_g1_mesh_refs(ball_el, g1_mesh_map)
        wb.append(ball_el)

    # B2-W trunk + legs + mounted G1 pelvis/torso
    b2w_trunk = copy.deepcopy(b2w_root.find("worldbody").find("body"))
    body_names: set[str] = set()
    joint_names: set[str] = set()
    site_names: set[str] = set()
    _prefix_b2w_subtree(b2w_trunk, body_names, b2w_mesh_names, joint_names, site_names)
    _replace_wheel_collisions(b2w_trunk)
    b2w_trunk.attrib["pos"] = f"0 0 {TRUNK_Z_STAND:.5f}"
    b2w_trunk.attrib["childclass"] = "b2w"
    # Give trunk collision geoms bitmask 15 for torso-vs-ball & floor & hands, excluding adjacent below
    for g in b2w_trunk.findall("geom"):
        if g.attrib.get("class") == "b2w_collision":
            g.attrib["contype"] = "4"
            g.attrib["conaffinity"] = "11"

    # Rigid mount pedestal on b2w_trunk deck (z=+0.088 up to G1 pelvis)
    mount_body = ET.SubElement(b2w_trunk, "body", {"name": "centaur_mount", "pos": f"{x_mount:.5f} 0 0"})
    ET.SubElement(mount_body, "inertial", {"pos": "0 0 0.19", "mass": "1.20", "diaginertia": "0.010 0.010 0.005"})
    ET.SubElement(
        mount_body,
        "geom",
        {"name": "centaur_mount_plate", "type": "box", "pos": "0 0 0.095", "size": "0.11 0.10 0.015", "material": "b2w_mount_mat", "contype": "4", "conaffinity": "11"},
    )
    ET.SubElement(
        mount_body,
        "geom",
        {"name": "centaur_mount_post", "type": "cylinder", "pos": "0 0 0.225", "size": "0.055 0.125", "material": "b2w_mount_mat", "contype": "4", "conaffinity": "11"},
    )

    # G1 pelvis subtree (in juggler.xml, torso_link is at [-0.0039635, 0, +0.044] relative to pelvis)
    # Place pelvis at pos="0.0039635 0 (G1_TORSO_IN_TRUNK_Z - 0.044)" inside centaur_mount so torso_link is at (x_mount, 0, G1_TORSO_IN_TRUNK_Z)
    g1_pelvis = copy.deepcopy(next(b for b in g1_wb.findall("body") if b.attrib.get("name") == "pelvis"))
    _prefix_g1_mesh_refs(g1_pelvis, g1_mesh_map)
    g1_pelvis.attrib["pos"] = f"0.0039635 0 {G1_TORSO_IN_TRUNK_Z - 0.044:.6f}"
    # Assign g1_upper default class on G1 subtree so G1 joints keep exact damping=0.90, armature=0.021
    g1_pelvis.attrib["childclass"] = "g1_upper"
    mount_body.append(g1_pelvis)
    wb.append(b2w_trunk)

    # SideFeeder as mocap="true" base standing on floor so we can anchor it to T_w_torso0 @ T_torso_to_feeder after settle
    g1_feeder = copy.deepcopy(next(b for b in g1_wb.findall("body") if b.attrib.get("name") == "lab_feeder"))
    _prefix_g1_mesh_refs(g1_feeder, g1_mesh_map)
    g1_feeder.attrib["mocap"] = "true"
    wb.append(g1_feeder)

    # Contacts: keep feeder pairs + explicit adjacent exclusions around b2w trunk/mount/torso/hips
    contact_el = copy.deepcopy(g1_root.find("contact"))
    for leg in LEG_NAMES:
        ET.SubElement(contact_el, "exclude", {"body1": "b2w_trunk", "body2": f"b2w_{leg}_hip"})
        ET.SubElement(contact_el, "exclude", {"body1": "b2w_trunk", "body2": f"b2w_{leg}_thigh"})
        ET.SubElement(contact_el, "exclude", {"body1": f"b2w_{leg}_calf", "body2": f"b2w_{leg}_wheel_link"})
        ET.SubElement(contact_el, "exclude", {"body1": "centaur_mount", "body2": f"b2w_{leg}_hip"})
    for bname in ("b2w_trunk", "centaur_mount"):
        for gname in ("pelvis", "waist_yaw_link", "waist_roll_link", "torso_link"):
            ET.SubElement(contact_el, "exclude", {"body1": bname, "body2": gname})
    root.append(contact_el)

    # Actuators: G1 actuators first (or named), then B2-W 16 actuators with 8.1 ms lag
    act_el = copy.deepcopy(g1_root.find("actuator"))
    for act in b2w_root.find("actuator"):
        a = copy.deepcopy(act)
        aname = a.attrib["name"]
        jname = a.attrib["joint"]
        new_act = ET.Element("general", {"class": "b2w_drive"})
        new_act.attrib["name"] = f"b2w_{aname}_drive"
        new_act.attrib["joint"] = f"b2w_{jname}"
        if "wheel" in aname:
            new_act.attrib["ctrlrange"] = "-60 60"
            new_act.attrib["forcerange"] = "-60 60"
        else:
            cr = a.attrib["ctrlrange"]
            new_act.attrib["ctrlrange"] = cr
            new_act.attrib["forcerange"] = cr
        act_el.append(new_act)
    root.append(act_el)

    # Sensors: prefixed B2-W sensors
    sensor_el = ET.SubElement(root, "sensor")
    for s in b2w_root.find("sensor"):
        sc = copy.deepcopy(s)
        if "name" in sc.attrib:
            sc.attrib["name"] = f"b2w_{sc.attrib['name']}"
        if "joint" in sc.attrib:
            sc.attrib["joint"] = f"b2w_{sc.attrib['joint']}"
        if "site" in sc.attrib:
            sc.attrib["site"] = f"b2w_{sc.attrib['site']}"
        if "objname" in sc.attrib:
            sc.attrib["objname"] = f"b2w_{sc.attrib['objname']}"
        sensor_el.append(sc)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def set_standing_qpos(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetData(model, data)
    fq = model.joint("b2w_floating_base_joint").qposadr[0]
    data.qpos[fq : fq + 7] = [0.0, 0.0, TRUNK_Z_STAND, 1.0, 0.0, 0.0, 0.0]
    for leg in LEG_NAMES:
        data.qpos[model.joint(f"b2w_{leg}_hip_joint").qposadr[0]] = STANDING_HIP
        data.qpos[model.joint(f"b2w_{leg}_thigh_joint").qposadr[0]] = STANDING_THIGH
        data.qpos[model.joint(f"b2w_{leg}_calf_joint").qposadr[0]] = STANDING_CALF
        data.qpos[model.joint(f"b2w_{leg}_wheel_joint").qposadr[0]] = 0.0
    mujoco.mj_forward(model, data)


def measure_statics(xml_path: Path) -> dict:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    kin = CentaurKinematics(model, data, motor_profile="realistic")
    set_standing_qpos(model, data)

    # Place G1 palms in nominal catch posture shifted to torso_link current world position
    torso_id = model.body("torso_link").id
    p_torso = data.xpos[torso_id].copy()
    # Nominal v2 torso_link was [-0.0039635, 0.0, 0.894]
    delta_torso = p_torso - np.array([-0.0039635, 0.0, 0.894])
    for i, palm in enumerate(kin.palms):
        kin.place(palm, R023_PATTERN.catch[i] + delta_torso)
    # Park balls far off with gravcomp=1 during chassis-only statics test
    for bi in range(3):
        badr = model.joint(f"ball_{bi}_free").qposadr[0]
        data.qpos[badr : badr + 3] = [1.8 + 0.1 * bi, 0.0, 0.25]
        model.body_gravcomp[model.body(f"ball_{bi}").id] = 1.0
    mujoco.mj_forward(model, data)

    # CoM without balls
    ball_bodies = {model.body(f"ball_{i}").id for i in range(3)} | {model.body("lab_feeder").id, model.body("feeder_carriage").id}
    robot_mass = 0.0
    com = np.zeros(3)
    for b in range(1, model.nbody):
        if b in ball_bodies:
            continue
        m_b = float(model.body_mass[b])
        if m_b > 0:
            robot_mass += m_b
            com += m_b * data.xipos[b]
    com /= robot_mass

    # Wheel contact X center & static vertical wheel force measurement (step 200ms with high PD leg lock)
    wheel_pos = {
        leg: data.xpos[model.body(f"b2w_{leg}_wheel_link").id].copy().tolist()
        for leg in LEG_NAMES
    }
    wheel_center_x = float(np.mean([wheel_pos[l][0] for l in LEG_NAMES]))

    # Check static wheel normal load over a short 0.2s settle with stiff leg PD
    leg_act = [model.actuator(f"b2w_{l}_{j}_drive").id for l in LEG_NAMES for j in ("hip", "thigh", "calf")]
    leg_jnt = [model.joint(f"b2w_{l}_{j}_joint").id for l in LEG_NAMES for j in ("hip", "thigh", "calf")]
    q_ref = data.qpos[model.jnt_qposadr[leg_jnt]].copy()
    dofs = model.jnt_dofadr[leg_jnt]
    qpos_adr = model.jnt_qposadr[leg_jnt]
    g1_dofs = np.concatenate([p.dofs for p in kin.palms])
    g1_qpos = np.concatenate([p.qpos for p in kin.palms])
    g1_motors = np.concatenate([p.motors for p in kin.palms])
    g1_qref = data.qpos[g1_qpos].copy()
    g1_fmotors = np.concatenate([p.fingers for p in kin.palms])
    wheel_act = [model.actuator(f"b2w_{l}_wheel_drive").id for l in LEG_NAMES]
    wheel_jnt = [model.joint(f"b2w_{l}_wheel_joint").id for l in LEG_NAMES]

    wheel_thigh_q = [model.joint(f"b2w_{l}_thigh_joint").qposadr[0] for l in LEG_NAMES]
    wheel_calf_q = [model.joint(f"b2w_{l}_calf_joint").qposadr[0] for l in LEG_NAMES]
    wheel_thigh_dq = [model.joint(f"b2w_{l}_thigh_joint").dofadr[0] for l in LEG_NAMES]
    wheel_calf_dq = [model.joint(f"b2w_{l}_calf_joint").dofadr[0] for l in LEG_NAMES]
    w_q0 = data.qpos[model.jnt_qposadr[wheel_jnt]].copy() + data.qpos[wheel_thigh_q] + data.qpos[wheel_calf_q]
    jacp_foot = np.zeros((3, model.nv))
    fz_per_wheel = robot_mass * 9.81 / 4.0

    for _ in range(350):
        # Static leg support feedforward: gravity bias + (-J_wheel^T @ [0, 0, +fz_per_wheel]) + PD
        tau_leg = data.qfrc_bias[dofs].copy()
        for li, leg in enumerate(LEG_NAMES):
            wb_id = model.body(f"b2w_{leg}_wheel_link").id
            mujoco.mj_jacBody(model, data, jacp_foot, None, wb_id)
            l_dofs = [model.joint(f"b2w_{leg}_{jn}_joint").dofadr[0] for jn in ("hip", "thigh", "calf")]
            tau_leg[li * 3 : li * 3 + 3] -= jacp_foot[2, l_dofs] * fz_per_wheel
        tau_leg += 900.0 * (q_ref - data.qpos[qpos_adr]) - 70.0 * data.qvel[dofs]
        data.ctrl[leg_act] = np.clip(tau_leg, model.actuator_forcerange[leg_act, 0], model.actuator_forcerange[leg_act, 1])
        # Hold wheel world orientation = constant so knee flexion does not roll chassis backward
        w_err = (w_q0 - data.qpos[wheel_thigh_q] - data.qpos[wheel_calf_q]) - data.qpos[model.jnt_qposadr[wheel_jnt]]
        w_vel = data.qvel[model.jnt_dofadr[wheel_jnt]] + data.qvel[wheel_thigh_dq] + data.qvel[wheel_calf_dq]
        data.ctrl[wheel_act] = np.clip(25.0 * w_err - 4.0 * w_vel, -60.0, 60.0)
        tau_arm = data.qfrc_bias[g1_dofs] + 300.0 * (g1_qref - data.qpos[g1_qpos]) - 25.0 * data.qvel[g1_dofs]
        data.ctrl[g1_motors] = np.clip(tau_arm, model.actuator_forcerange[g1_motors, 0], model.actuator_forcerange[g1_motors, 1])
        mujoco.mj_step(model, data)

    # Measure floor-wheel normal forces
    floor_id = model.geom("floor").id
    wheel_cols = {model.geom(f"b2w_{l}_wheel_col").id: l for l in LEG_NAMES}
    loads = {l: 0.0 for l in LEG_NAMES}
    c_frc = np.zeros(6)
    other_contacts = []
    for ci in range(data.ncon):
        c = data.contact[ci]
        if c.efc_address < 0:
            continue
        g1_id, g2_id = int(c.geom[0]), int(c.geom[1])
        if (g1_id == floor_id and g2_id in wheel_cols) or (g2_id == floor_id and g1_id in wheel_cols):
            leg = wheel_cols[g2_id if g1_id == floor_id else g1_id]
            mujoco.mj_contactForce(model, data, ci, c_frc)
            loads[leg] += abs(float(c_frc[0]))  # contact frame x is normal force!
        else:
            other_contacts.append((model.geom(g1_id).name, model.geom(g2_id).name))

    total_load = sum(loads.values())
    front_load = loads["FL"] + loads["FR"]
    rear_load = loads["RL"] + loads["RR"]
    front_pct = 100.0 * front_load / max(1e-6, total_load)
    rear_pct = 100.0 * rear_load / max(1e-6, total_load)

    # Build explicit name->id map
    mapping = {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "robot_mass_kg": float(robot_mass),
        "com_world_m": [float(v) for v in com],
        "wheel_center_x_m": wheel_center_x,
        "com_offset_from_wheel_center_x_mm": float((com[0] - wheel_center_x) * 1000.0),
        "wheel_loads_N": loads,
        "front_rear_load_ratio_pct": [round(front_pct, 2), round(rear_pct, 2)],
        "unexpected_contacts": other_contacts,
        "trunk_z_settled_m": float(data.xpos[model.body("b2w_trunk").id, 2]),
        "torso_world_pos_settled_m": [float(v) for v in data.xpos[torso_id]],
        "b2w_joints": {
            model.joint(j).name: {
                "joint_id": int(j),
                "qpos_adr": int(model.jnt_qposadr[j]),
                "dof_adr": int(model.jnt_dofadr[j]),
            }
            for j in range(model.njnt) if model.joint(j).name.startswith("b2w_")
        },
        "b2w_actuators": {
            model.actuator(a).name: int(a)
            for a in range(model.nu) if model.actuator(a).name.startswith("b2w_")
        },
        "g1_arm_actuators": [model.actuator(int(a)).name for p in kin.palms for a in p.motors],
        "g1_finger_actuators": [model.actuator(int(a)).name for p in kin.palms for a in p.fingers],
    }
    return mapping


def main() -> None:
    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    OUT_STATICS.parent.mkdir(parents=True, exist_ok=True)

    best_x = -0.05
    best_score = float("inf")
    scan_rows = []
    for x_m in (-0.08, -0.05, -0.02, 0.0, 0.02, 0.05, 0.08):
        OUT_XML.write_text(build_xml(x_mount=x_m), encoding="utf-8")
        st = measure_statics(OUT_XML)
        dx_mm = abs(st["com_offset_from_wheel_center_x_mm"])
        load_imb = abs(st["front_rear_load_ratio_pct"][0] - 50.0)
        score = dx_mm + 2.0 * load_imb
        scan_rows.append((x_m, st["com_offset_from_wheel_center_x_mm"], st["front_rear_load_ratio_pct"], st["unexpected_contacts"]))
        if score < best_score:
            best_score = score
            best_x = x_m

    # Refine near best_x
    refined_x = best_x
    for dx in np.linspace(-0.02, 0.02, 5):
        cand_x = best_x + float(dx)
        OUT_XML.write_text(build_xml(x_mount=cand_x), encoding="utf-8")
        st = measure_statics(OUT_XML)
        dx_mm = abs(st["com_offset_from_wheel_center_x_mm"])
        load_imb = abs(st["front_rear_load_ratio_pct"][0] - 50.0)
        score = dx_mm + 2.0 * load_imb
        if score < best_score:
            best_score = score
            refined_x = cand_x

    OUT_XML.write_text(build_xml(x_mount=refined_x), encoding="utf-8")
    final_statics = measure_statics(OUT_XML)
    final_statics["selected_x_mount_m"] = float(refined_x)
    final_statics["x_mount_scan"] = [
        {"x_mount_m": r[0], "com_dx_mm": round(r[1], 2), "front_rear_pct": r[2], "unexpected_contacts": r[3]}
        for r in scan_rows
    ]
    OUT_STATICS.write_text(json.dumps(final_statics, indent=2), encoding="utf-8")
    print(f"Built {OUT_XML} with x_mount={refined_x:.4f} m")
    print(f"Total robot mass: {final_statics['robot_mass_kg']:.3f} kg | nq={final_statics['nq']} nv={final_statics['nv']} nu={final_statics['nu']}")
    print(f"CoM X offset from wheel center: {final_statics['com_offset_from_wheel_center_x_mm']:+.2f} mm")
    print(f"Front/Rear static load ratio: {final_statics['front_rear_load_ratio_pct']}")
    print(f"Settled trunk z: {final_statics['trunk_z_settled_m']:.4f} m | G1 torso z: {final_statics['torso_world_pos_settled_m'][2]:.4f} m")
    print(f"Unexpected contacts: {final_statics['unexpected_contacts']}")


if __name__ == "__main__":
    main()
