# R026 Step 1: R025-SoftBase Failure Forensics (Dev Seeds 20-49)

## l2_mild (n=30: full=5, coll=7, drop=18)

- **Collision pairs**: `{'1-2': 4, '0-1': 3}` | **Flight state**: `{'rising_vs_falling': 7}`
- **Collision timing (throws)**: `{'<=4 throws (opening/early)': 7, '5-8 throws (cycle 2)': 0, '>=9 throws': 0}` | **Mean rising age**: `0.079 s`
- **Mean |dx, dy, dz| at collision (mm)**: `[34.2, 29.1, 44.3]`
- **Drop causes**: `{'out_of_workspace_missed_palm': 18}` | **Dropped balls**: `{'1': 4, '2': 13, '0': 1}`

| Seed | Outcome | Step | Time (s) | Throws | Detail |
|---:|---|---:|---:|---:|---|
| 21 | drop | 126 | 2.508 | 7 | ball=1 `out_of_workspace_missed_palm` min_palm=198.1mm err=[-22.0, -21.2] |
| 22 | coll | 58 | 1.158 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.042s,vz=2.41) f_ball=1(vz=-2.2) rel=(40.0,-17.6,-49.5)mm z=1.163m |
| 23 | drop | 96 | 1.902 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=201.1mm err=[-58.0, -330.2] |
| 24 | drop | 96 | 1.908 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=263.6mm err=[36.1, 414.1] |
| 26 | coll | 59 | 1.164 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.052s,vz=2.39) f_ball=1(vz=-2.19) rel=(19.9,-25.3,-55.4)mm z=1.191m |
| 27 | drop | 92 | 1.834 | 4 | ball=1 `out_of_workspace_missed_palm` min_palm=Nonemm err=None |
| 28 | drop | 97 | 1.924 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=122.4mm err=[-105.4, -239.6] |
| 30 | drop | 108 | 2.142 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-110.6, -153.9] |
| 32 | drop | 92 | 1.828 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=184.1mm err=[-17.8, -328.2] |
| 33 | drop | 113 | 2.258 | 6 | ball=0 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-8.7, -53.1] |
| 35 | drop | 96 | 1.918 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=105.3mm err=[-116.0, -221.7] |
| 36 | coll | 58 | 1.156 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.044s,vz=2.39) f_ball=1(vz=-2.2) rel=(37.4,17.9,-50.5)mm z=1.16m |
| 37 | drop | 97 | 1.922 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=120.4mm err=[-100.9, -237.7] |
| 38 | coll | 59 | 1.166 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.066s,vz=1.97) f_ball=1(vz=-2.32) rel=(40.0,-44.6,-25.7)mm z=1.137m |
| 39 | coll | 39 | 0.774 | 2 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.132s,vz=1.54) f_ball=0(vz=-1.47) rel=(32.3,31.0,-48.2)mm z=1.34m |
| 40 | coll | 38 | 0.754 | 2 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.11s,vz=1.75) f_ball=0(vz=-1.44) rel=(37.7,39.5,-32.8)mm z=1.297m |
| 41 | drop | 152 | 3.028 | 7 | ball=1 `out_of_workspace_missed_palm` min_palm=143.6mm err=[-216.3, -602.3] |
| 42 | drop | 86 | 1.716 | 4 | ball=2 `out_of_workspace_missed_palm` min_palm=95.1mm err=[33.1, -193.8] |
| 43 | drop | 104 | 2.078 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-105.9, -160.8] |
| 44 | drop | 109 | 2.162 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=260.9mm err=[-13.3, 770.2] |
| 45 | drop | 97 | 1.928 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=98.4mm err=[-105.6, -213.6] |
| 46 | coll | 38 | 0.75 | 2 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.106s,vz=1.8) f_ball=0(vz=-1.39) rel=(32.2,27.6,-48.3)mm z=1.301m |
| 47 | drop | 110 | 2.194 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-104.0, -147.5] |
| 48 | drop | 123 | 2.448 | 6 | ball=2 `out_of_workspace_missed_palm` min_palm=193.0mm err=[-751.0, 4.8] |
| 49 | drop | 128 | 2.548 | 7 | ball=1 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-38.0, 195.5] |

## l3_vision_mild (n=30: full=5, coll=16, drop=9)

- **Collision pairs**: `{'1-2': 6, '0-2': 6, '0-1': 4}` | **Flight state**: `{'rising_vs_falling': 16}`
- **Collision timing (throws)**: `{'<=4 throws (opening/early)': 13, '5-8 throws (cycle 2)': 3, '>=9 throws': 0}` | **Mean rising age**: `0.104 s`
- **Mean |dx, dy, dz| at collision (mm)**: `[25.4, 28.1, 44.2]`
- **Drop causes**: `{'out_of_workspace_missed_palm': 8, 'post_touch_bounce_or_rim_roll': 1}` | **Dropped balls**: `{'2': 6, '1': 3}`

| Seed | Outcome | Step | Time (s) | Throws | Detail |
|---:|---|---:|---:|---:|---|
| 20 | coll | 85 | 1.684 | 5 | pair `1-2` (rising_vs_falling) r_ball=1(age=0.02s,vz=2.73) f_ball=2(vz=-2.62) rel=(24.9,-37.8,-40.1)mm z=1.089m |
| 21 | coll | 126 | 2.516 | 7 | pair `0-2` (rising_vs_falling) r_ball=0(age=0.148s,vz=1.46) f_ball=2(vz=-0.92) rel=(-17.3,56.7,-22.4)mm z=1.352m |
| 22 | coll | 38 | 0.758 | 2 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.116s,vz=1.73) f_ball=0(vz=-1.42) rel=(31.6,36.7,-44.1)mm z=1.314m |
| 23 | coll | 75 | 1.498 | 4 | pair `0-2` (rising_vs_falling) r_ball=0(age=0.154s,vz=1.42) f_ball=2(vz=-0.84) rel=(-14.3,19.0,-58.8)mm z=1.38m |
| 24 | drop | 103 | 2.054 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=252.3mm err=[-42.0, 502.5] |
| 25 | coll | 38 | 0.758 | 2 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.116s,vz=1.73) f_ball=0(vz=-1.42) rel=(31.7,30.2,-46.5)mm z=1.316m |
| 27 | drop | 107 | 2.132 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=270.2mm err=[-41.6, 587.6] |
| 28 | drop | 85 | 1.682 | 4 | ball=1 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-5.6, -168.2] |
| 29 | coll | 76 | 1.502 | 4 | pair `0-2` (rising_vs_falling) r_ball=0(age=0.158s,vz=1.38) f_ball=2(vz=-0.91) rel=(42.8,2.5,-46.7)mm z=1.379m |
| 30 | coll | 77 | 1.522 | 4 | pair `0-2` (rising_vs_falling) r_ball=0(age=0.178s,vz=1.18) f_ball=2(vz=-1.04) rel=(-28.0,-56.8,-15.7)mm z=1.389m |
| 33 | coll | 58 | 1.156 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.038s,vz=2.48) f_ball=1(vz=-2.21) rel=(26.4,-36.0,-45.8)mm z=1.159m |
| 34 | coll | 58 | 1.15 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.032s,vz=2.53) f_ball=1(vz=-2.2) rel=(3.1,24.9,-51.4)mm z=1.145m |
| 35 | coll | 39 | 0.764 | 2 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.122s,vz=1.67) f_ball=0(vz=-1.47) rel=(33.1,48.2,-29.6)mm z=1.317m |
| 36 | drop | 96 | 1.902 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=155.8mm err=[-70.2, -279.4] |
| 37 | drop | 107 | 2.134 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=254.3mm err=[-81.2, 712.2] |
| 38 | coll | 58 | 1.156 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.04s,vz=2.47) f_ball=1(vz=-2.18) rel=(27.6,-3.8,-59.2)mm z=1.167m |
| 39 | drop | 147 | 2.928 | 6 | ball=1 `post_touch_bounce_or_rim_roll` min_palm=5.1mm err=[9.0, -133.8] |
| 40 | coll | 126 | 2.52 | 7 | pair `0-2` (rising_vs_falling) r_ball=0(age=0.152s,vz=1.43) f_ball=2(vz=-0.84) rel=(17.2,13.3,-62.2)mm z=1.379m |
| 41 | coll | 58 | 1.158 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.042s,vz=2.39) f_ball=1(vz=-2.25) rel=(41.4,-24.1,-41.7)mm z=1.145m |
| 42 | coll | 76 | 1.52 | 4 | pair `0-2` (rising_vs_falling) r_ball=0(age=0.178s,vz=1.19) f_ball=2(vz=-0.99) rel=(-1.7,-52.7,-37.8)mm z=1.397m |
| 43 | coll | 58 | 1.16 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.052s,vz=2.2) f_ball=1(vz=-2.25) rel=(38.2,-5.7,-47.6)mm z=1.147m |
| 44 | drop | 177 | 3.526 | 10 | ball=1 `out_of_workspace_missed_palm` min_palm=161.2mm err=[-20.2, 18.1] |
| 46 | drop | 111 | 2.21 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-99.9, -141.0] |
| 47 | drop | 82 | 1.626 | 4 | ball=2 `out_of_workspace_missed_palm` min_palm=100.1mm err=[92.9, -78.5] |
| 48 | coll | 38 | 0.758 | 2 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.116s,vz=1.69) f_ball=0(vz=-1.41) rel=(26.3,-1.8,-58.3)mm z=1.314m |

## l3_vision_moderate (n=30: full=0, coll=12, drop=18)

- **Collision pairs**: `{'0-1': 4, '0-2': 4, '1-2': 4}` | **Flight state**: `{'rising_vs_falling': 11, 'both_rising': 1}`
- **Collision timing (throws)**: `{'<=4 throws (opening/early)': 9, '5-8 throws (cycle 2)': 3, '>=9 throws': 0}` | **Mean rising age**: `0.106 s`
- **Mean |dx, dy, dz| at collision (mm)**: `[22.8, 29.0, 45.4]`
- **Drop causes**: `{'out_of_workspace_missed_palm': 18}` | **Dropped balls**: `{'1': 4, '0': 5, '2': 9}`

| Seed | Outcome | Step | Time (s) | Throws | Detail |
|---:|---|---:|---:|---:|---|
| 20 | drop | 90 | 1.794 | 4 | ball=1 `out_of_workspace_missed_palm` min_palm=Nonemm err=None |
| 21 | coll | 92 | 1.836 | 5 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.09s,vz=2.07) f_ball=0(vz=-1.88) rel=(46.5,31.2,-28.0)mm z=1.257m |
| 22 | coll | 90 | 1.796 | 5 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.11s,vz=1.87) f_ball=0(vz=-1.53) rel=(37.8,40.9,-35.1)mm z=1.297m |
| 23 | drop | 98 | 1.948 | 4 | ball=1 `out_of_workspace_missed_palm` min_palm=123.6mm err=[279.1, 304.0] |
| 24 | coll | 39 | 0.768 | 2 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.126s,vz=1.68) f_ball=0(vz=-1.49) rel=(-2.5,-58.6,-24.6)mm z=1.328m |
| 25 | drop | 65 | 1.294 | 3 | ball=0 `out_of_workspace_missed_palm` min_palm=Nonemm err=[52.6, 175.1] |
| 26 | drop | 166 | 3.316 | 9 | ball=0 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-40.3, -169.9] |
| 27 | drop | 94 | 1.872 | 4 | ball=2 `out_of_workspace_missed_palm` min_palm=181.2mm err=[-61.4, -309.3] |
| 28 | coll | 75 | 1.5 | 4 | pair `0-2` (rising_vs_falling) r_ball=0(age=0.156s,vz=1.43) f_ball=2(vz=-0.81) rel=(14.6,11.4,-61.5)mm z=1.39m |
| 29 | coll | 59 | 1.162 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.048s,vz=2.61) f_ball=1(vz=-2.09) rel=(19.2,28.6,-49.8)mm z=1.172m |
| 30 | drop | 112 | 2.23 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-105.1, -142.9] |
| 31 | drop | 110 | 2.184 | 6 | ball=0 `out_of_workspace_missed_palm` min_palm=230.8mm err=[-30.7, 29.7] |
| 32 | coll | 77 | 1.528 | 4 | pair `0-2` (rising_vs_falling) r_ball=0(age=0.184s,vz=1.11) f_ball=2(vz=-0.98) rel=(16.1,-31.2,-54.4)mm z=1.41m |
| 33 | drop | 111 | 2.218 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=Nonemm err=[-110.2, -140.9] |
| 34 | drop | 109 | 2.176 | 5 | ball=0 `out_of_workspace_missed_palm` min_palm=172.4mm err=[-19.0, 32.6] |
| 35 | drop | 135 | 2.684 | 7 | ball=1 `out_of_workspace_missed_palm` min_palm=Nonemm err=[16.2, 63.5] |
| 36 | drop | 89 | 1.768 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=128.3mm err=[18.8, -271.4] |
| 37 | coll | 58 | 1.158 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.038s,vz=2.56) f_ball=1(vz=-2.1) rel=(8.0,1.3,-56.5)mm z=1.149m |
| 38 | coll | 59 | 1.162 | 3 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.04s,vz=2.44) f_ball=1(vz=-2.09) rel=(-20.0,16.8,-59.2)mm z=1.169m |
| 39 | coll | 55 | 1.09 | 2 | pair `0-2` (both_rising) r_ball=0(age=Nones,vz=0.17) f_ball=2(vz=1.25) rel=(-31.0,-53.2,-23.4)mm z=0.891m |
| 40 | drop | 98 | 1.952 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=85.2mm err=[-73.9, 193.6] |
| 41 | coll | 39 | 0.768 | 2 | pair `0-1` (rising_vs_falling) r_ball=1(age=0.124s,vz=1.62) f_ball=0(vz=-1.47) rel=(29.3,40.9,-41.4)mm z=1.324m |
| 42 | drop | 59 | 1.166 | 3 | ball=0 `out_of_workspace_missed_palm` min_palm=136.4mm err=[99.8, 245.1] |
| 43 | coll | 112 | 2.224 | 6 | pair `1-2` (rising_vs_falling) r_ball=2(age=0.084s,vz=2.16) f_ball=1(vz=-1.74) rel=(20.4,13.2,-58.9)mm z=1.268m |
| 44 | drop | 138 | 2.75 | 7 | ball=1 `out_of_workspace_missed_palm` min_palm=120.6mm err=[-169.9, 166.6] |
| 45 | drop | 87 | 1.73 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=138.2mm err=[54.8, -246.2] |
| 46 | drop | 116 | 2.306 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=210.3mm err=[92.1, 875.6] |
| 47 | drop | 150 | 2.996 | 8 | ball=2 `out_of_workspace_missed_palm` min_palm=240.9mm err=[-36.6, 20.7] |
| 48 | coll | 76 | 1.504 | 4 | pair `0-2` (rising_vs_falling) r_ball=0(age=0.162s,vz=1.46) f_ball=2(vz=-0.78) rel=(28.5,-20.9,-52.0)mm z=1.407m |
| 49 | drop | 93 | 1.85 | 5 | ball=2 `out_of_workspace_missed_palm` min_palm=195.0mm err=[-16.8, -329.8] |
