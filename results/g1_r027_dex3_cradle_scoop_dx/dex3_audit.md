# Dex3-1 Left/Right Finger Model Audit (`src/assets/juggler.xml`)

- **Model path**: `src/assets/juggler.xml` (no XML edits required; `R018 legacy` SHA-256 bit-exact match naturally preserved).
- **Actuation & DOFs**: Both `left` and `right` Dex3-1 hands already contain **7 actuated revolute joints per hand** (14 total) using MuJoCo position servos (`dynprm=[0.005, 0, 0]`, `forcerange=[-1.4, 1.4]`, nominal `kp=2.6`, `kv=0.079`, `dof_damping=0.035`, `armature=0.0002`).

## 1. Joint & Actuator Table

| Side | Joint / Drive | Body | Axis | Joint Range (rad) | Force Range (Nm) | `G1Kinematics` Sign / Bias |
|---|---|---|---|---|---|---|
| Left | `thumb_0_joint` | `left_hand_thumb_0_link` | `[0, 1, 0]` | `[-1.0472, +1.0472]` | `[-1.4, 1.4]` | sign `0.0`, bias `0.0` |
| Left | `thumb_1_joint` | `left_hand_thumb_1_link` | `[0, 0, 1]` | `[-0.7243, +1.0472]` | `[-1.4, 1.4]` | sign `+1.0`, bias `-0.57` |
| Left | `thumb_2_joint` | `left_hand_thumb_2_link` | `[0, 0, 1]` | `[0.0000, +1.7453]` | `[-1.4, 1.4]` | sign `+0.25`, bias `0.0` |
| Left | `middle_0_joint` | `left_hand_middle_0_link` | `[0, 0, 1]` | `[-1.5708, 0.0000]` | `[-1.4, 1.4]` | sign `-1.0`, bias `0.0` |
| Left | `middle_1_joint` | `left_hand_middle_1_link` | `[0, 0, 1]` | `[-1.7453, 0.0000]` | `[-1.4, 1.4]` | sign `-1.0`, bias `0.0` |
| Left | `index_0_joint` | `left_hand_index_0_link` | `[0, 0, 1]` | `[-1.5708, 0.0000]` | `[-1.4, 1.4]` | sign `-1.0`, bias `0.0` |
| Left | `index_1_joint` | `left_hand_index_1_link` | `[0, 0, 1]` | `[-1.7453, 0.0000]` | `[-1.4, 1.4]` | sign `-1.0`, bias `0.0` |
| Right | `thumb_0..index_1` | mirrored | mirrored | mirrored (`±` flipped) | `[-1.4, 1.4]` | sign `[0, -1, -0.25, +1..+1]`, bias `[0, +0.57, 0..0]` |

## 2. Collision Capsule Geometry (Ball `r = 33 mm` resting at `palm_center = [0, 0, 0]`)

- `palm_pad` box (`size=[0.050, 0.015, 0.045]`, center `[ -1, 0, -48 ] mm`, top surface at `-33 mm`), side rails at `y = ±40 mm, z = -33 mm` (`r=11 mm`), palm heel at `x = -42 mm, z = -35 mm` (`r=14 mm`).
- All 7 finger pad capsules per hand have `radius = 10 mm`, `contype = 2`, `conaffinity = 1`, `friction = [1.38, 0.022, 0.007]`.
- Key finding under legacy `finger_pose("cradle")` (`amount = 0.33`):
  - `thumb_2_pad` stops at `x = -48.1 mm, z = +36.3 mm` (`17.3 mm` clearance from ball surface);
  - `middle_1_pad` / `index_1_pad` stop at `x = +74.5 mm, y = ±28.5 mm, z = -22.2 mm` (`39.8 mm` away from ball surface — leaving almost no front wall against `ScoopArc` acceleration or micro-hop).
- At `thumb ≈ +0.38..+0.42`, `index/middle ≈ +0.85..+1.00`: `middle/index_1_pad` wraps up to `[+28..+42, ±28.5, 0..+1] mm` (`~2–8 mm` gentle fence clearance around the ball equator without pinching), and at `open ≈ 0.00..+0.05`, fingertips flatten cleanly (`> 50 mm` clearance).

## 3. L2 Realism Gap Identified (`src/controllers/realism.py`)

- `L2Disturbance` previously only applied motor torque noise, cogging, communication delay jitter, `tau_drift`, encoder bias/backlash, and `gain/damping` drift to the **14 arm actuators** (`p.motors`), leaving the **14 finger actuators** idealized.
- In R027, when `finger_cradle` is enabled (`include_fingers=True`), `L2Disturbance` is extended to inject the exact same L2 disturbance model (`torque`, `delay`, `encoder`, `physics` scaling on `kp`, `dof_damping`, `actuator_dynprm`, delay queue, torque-equivalent command noise & cogging) onto all 14 finger actuators while keeping `include_fingers=False` 100% bit-exact for R018–R026 baselines.
