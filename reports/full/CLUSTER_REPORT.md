# Sugarscape Auto-Ablation: Behavioral Clustering & Attractor Report (`full`)

- **Updated**: `2026-12-24T13:12:45+00:00`
- **Active Trajectory**: `Trajectory #8` (`7` plateau resets completed)
- **Total Attempts Logged**: `377` (`249` with full behavioral vectors)

![Behavioral Attractor Map](./attractor_map.svg)

---

## 1. Multi-Trajectory Compression & Plateau Reset History

Each trajectory starts from the canonical flattened Mesa Sugarscape (`canonical_strategy.py`), compresses complexity $C$ until a statistically significant plateau is reached, and resets to explore an independent ablation path.

| Trajectory | Status | Generations | Attempts | Origin $C$ | Champion $C$ | Saved ($\Delta C$) | NCD vs. Canonical | Modified Mechanisms | Plateau Reason |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **T1** | ✅ Plateaued & Reset | 10 | 21 | `6158` B | `6142` B (`6bcb34abcfe2fdf2`) | **-16 B** | `0.173` | mrs_stop:removed | diminishing_returns: relative C reduction over last 6 generations is 0.0000% (< 0.20% threshold) with 0 mechanism-level acceptances |
| **T2** | ✅ Plateaued & Reset | 15 | 61 | `6158` B | `1175` B (`5869928c303c094b`) | **-4983 B** | `0.858` | mesa_framework:replaced | frontier_stagnation: 6 generations (27 attempts) without C_min improvement (95% upper bound on per-attempt improvement rate p < 0.105) |
| **T3** | ✅ Plateaued & Reset | 17 | 59 | `6158` B | `1074` B (`ced26fba3b702b5f`) | **-5084 B** | `0.875` | move_tiebreak:replaced, mesa_framework:replaced | diminishing_returns: relative C reduction over last 6 generations is 0.0000% (< 0.20% threshold) with 0 mechanism-level acceptances |
| **T4** | ✅ Plateaued & Reset | 12 | 53 | `6158` B | `6078` B (`b39f5cf77847dbc9`) | **-80 B** | `0.450` | move_tiebreak:replaced | frontier_stagnation: 6 generations (27 attempts) without C_min improvement (95% upper bound on per-attempt improvement rate p < 0.105) |
| **T5** | ✅ Plateaued & Reset | 14 | 52 | `6158` B | `1197` B (`030c8657853b01dc`) | **-4961 B** | `0.852` | none | frontier_stagnation: 6 generations (24 attempts) without C_min improvement (95% upper bound on per-attempt improvement rate p < 0.117) |
| **T6** | ✅ Plateaued & Reset | 8 | 33 | `6158` B | `6102` B (`93c18eeb23a9426b`) | **-56 B** | `0.331` | none | frontier_stagnation: 6 generations (28 attempts) without C_min improvement (95% upper bound on per-attempt improvement rate p < 0.101) |
| **T7** | ✅ Plateaued & Reset | 9 | 33 | `6158` B | `6142` B (`6bcb34abcfe2fdf2`) | **-16 B** | `0.173` | mrs_stop:removed | frontier_stagnation: 6 generations (21 attempts) without C_min improvement (95% upper bound on per-attempt improvement rate p < 0.133) |
| **T8** | 🔄 Active | — | — | — | `1136` B (`e72cde6d9490a584`) | — | `0.878` | (in progress) | active trajectory |

### Cross-Trajectory Champion Convergence (Pairwise AST Normalized Compression Distance)

| Champion | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T1** | `0.000` | `0.860` | `0.877` | `0.443` | `0.849` | `0.322` | `0.000` | `0.878` |
| **T2** | `0.867` | `0.000` | `0.785` | `0.866` | `0.796` | `0.856` | `0.867` | `0.759` |
| **T3** | `0.882` | `0.776` | `0.000` | `0.879` | `0.742` | `0.876` | `0.882` | `0.673` |
| **T4** | `0.436` | `0.854` | `0.872` | `0.000` | `0.848` | `0.476` | `0.436` | `0.881` |
| **T5** | `0.854` | `0.793` | `0.748` | `0.850` | `0.000` | `0.845` | `0.854` | `0.713` |
| **T6** | `0.313` | `0.843` | `0.869` | `0.494` | `0.845` | `0.000` | `0.313` | `0.862` |
| **T7** | `0.000` | `0.860` | `0.877` | `0.443` | `0.849` | `0.322` | `0.000` | `0.878` |
| **T8** | `0.878` | `0.762` | `0.669` | `0.881` | `0.716` | `0.865` | `0.878` | `0.000` |

---

## 2. Failure Attractors (Clustered Rejection Modes)

Rejected attempts are clustered in standardized behavioral response space and matched against the 17 pre-registered calibration controls/knockouts.

| Cluster | Archetype | Count | Trajectories Hit | Cross-Trajectory? | Failed Features | Top Failing Statistics | Nearest Control | Targeted Mechanisms |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **`F1`** | E3+E2 Breakdown (~ko_no_mrs_stop) | `29` | T1, T2, T3, T4, T5, T6, T7, T8 | 🔥 **YES** | `E3, E2, E5, E1, E4` | `pop_traj(l2), plateau_frac(l2), disp_traj(l2)` | `ko_no_mrs_stop` | move_tiebreak (16), mesa_framework (4), two_goods (3) |
| **`F2`** | E1+E2 Breakdown (~ko_ignore_regrowth) | `9` | T1, T2, T3, T4, T5, T6, T8 | 🔥 **YES** | `E1, E2, E3, E4, E5` | `loghill_T(slope), disp_late(slope), moran_T(slope)` | `ko_ignore_regrowth` | mesa_framework (3), move_tiebreak (2), growback (1) |
| **`F3`** | E1+E2 Breakdown (~null_static_agents) | `4` | T4, T5, T8 | 🔥 **YES** | `E1, E2, E3, E4, E5` | `exch_rate(slope), exch_rate(l2)` | `null_static_agents` | trade (3), welfare (1) |
| **`F4`** | E3+E1 Breakdown (~ko_ignore_endowment) | `3` | T2, T7, T8 | 🔥 **YES** | `E3, E1, E2, E4` | `—` | `ko_ignore_endowment` | mesa_framework (2), heterogeneity (1) |
| **`F5`** | E1+E2 Breakdown (~ko_ignore_regrowth) | `2` | T2 | No | `E1, E2, E3, E4, E5` | `plateau_frac(slope), pop_traj(l2), disp_late(slope)` | `ko_ignore_regrowth` | heterogeneity (1), none (1) |
| **`G0`** | Stage 0 Gate Rejection (Complexity / Guard / Smoke) | `155` | T1, T2, T3, T4, T5, T6, T7, T8 | 🔥 **YES** | `Stage 0/1` | `—` | `stage_0_gate` | mesa_framework (43), none (31), two_goods (26) |
| **`G1`** | Stage 1 Gate Rejection (Complexity / Guard / Smoke) | `4` | T2, T3, T6 | 🔥 **YES** | `Stage 0/1` | `—` | `stage_1_gate` | none (2), mesa_framework (2) |

---

## 3. Mechanism Necessity & Feature Sensitivity Matrix

Worst-case feature discrepancy ratio ($\text{ratio} < 1.0$ passes equivalence; $\ge 1.0$ fails) observed when each Sugarscape mechanism was targeted for ablation.

| Mechanism | Classification | Attempts (Acc / Rej) | Trajectories Modified | Max E1 | Max E2 | Max E3 | Max E4 | Max E5 | Primary Failure Attractor |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`growback`** | compressible | `6` (`1` / `5`) | — | `1.99` | `1.61` | `1.81` | `1.58` | `3.13` | `G0` |
| **`move_welfare`** | untested/under-explored | `0` (`0` / `0`) | — | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `none` |
| **`move_tiebreak`** | compressible | `40` (`10` / `30`) | T3, T4, T8 | `2.18` | `3.22` | `2.27` | `3.60` | `6.36` | `F1` |
| **`welfare`** | compressible | `4` (`1` / `3`) | — | `2.48` | `1.72` | `20.44` | `1.60` | `23.61` | `G0` |
| **`metabolism`** | untested/under-explored | `1` (`0` / `1`) | — | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `G0` |
| **`death`** | untested/under-explored | `0` (`0` / `0`) | — | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `none` |
| **`vision`** | untested/under-explored | `0` (`0` / `0`) | — | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `none` |
| **`trade`** | compressible | `15` (`4` / `11`) | — | `1.57` | `2.32` | `26.57` | `1.67` | `33.43` | `G0` |
| **`mrs_stop`** | compressible | `10` (`4` / `6`) | T1, T7 | `0.79` | `0.68` | `1.03` | `0.56` | `0.78` | `G0` |
| **`price_rule`** | compressible | `10` (`1` / `9`) | — | `2.26` | `1.32` | `3.12` | `1.35` | `4.16` | `G0` |
| **`heterogeneity`** | load-bearing (candidate) | `5` (`0` / `5`) | — | `2.98` | `9.85` | `4.36` | `4.94` | `14.59` | `G0` |
| **`two_goods`** | compressible | `30` (`1` / `29`) | — | `1.10` | `1.77` | `1.36` | `1.22` | `1.64` | `G0` |
| **`random_activation`** | compressible | `12` (`1` / `11`) | — | `1.36` | `0.79` | `0.87` | `0.91` | `1.19` | `G0` |
| **`mesa_framework`** | compressible | `60` (`6` / `54`) | T2, T3, T8 | `2.20` | `2.14` | `3.52` | `1.50` | `11.71` | `G0` |
