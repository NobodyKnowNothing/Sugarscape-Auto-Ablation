# Sugarscape Auto-Ablation: Behavioral Clustering & Attractor Report (`full`)

- **Updated**: `2027-01-02T13:04:55+00:00`
- **Active Trajectory**: `Trajectory #9` (`8` plateau resets completed)
- **Total Attempts Logged**: `450` (`295` with full behavioral vectors)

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
| **T8** | ✅ Plateaued & Reset | 26 | 102 | `6158` B | `1109` B (`467349e5d4322b83`) | **-5049 B** | `0.876` | move_tiebreak:replaced, heterogeneity:merged, mesa_framework:replaced | frontier_stagnation: 6 generations (27 attempts) without C_min improvement (95% upper bound on per-attempt improvement rate p < 0.105) |
| **T9** | 🔄 Active | — | — | — | `6150` B (`575e4a100c567fd0`) | — | `0.323` | (in progress) | active trajectory |

### Cross-Trajectory Champion Convergence (Pairwise AST Normalized Compression Distance)

| Champion | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T1** | `0.000` | `0.860` | `0.877` | `0.443` | `0.849` | `0.322` | `0.000` | `0.878` | `0.237` |
| **T2** | `0.867` | `0.000` | `0.785` | `0.866` | `0.796` | `0.856` | `0.867` | `0.768` | `0.871` |
| **T3** | `0.882` | `0.776` | `0.000` | `0.879` | `0.742` | `0.876` | `0.882` | `0.684` | `0.883` |
| **T4** | `0.436` | `0.854` | `0.872` | `0.000` | `0.848` | `0.476` | `0.436` | `0.878` | `0.440` |
| **T5** | `0.854` | `0.793` | `0.748` | `0.850` | `0.000` | `0.845` | `0.854` | `0.710` | `0.858` |
| **T6** | `0.313` | `0.843` | `0.869` | `0.494` | `0.845` | `0.000` | `0.313` | `0.864` | `0.427` |
| **T7** | `0.000` | `0.860` | `0.877` | `0.443` | `0.849` | `0.322` | `0.000` | `0.878` | `0.237` |
| **T8** | `0.878` | `0.769` | `0.684` | `0.878` | `0.713` | `0.867` | `0.878` | `0.000` | `0.879` |
| **T9** | `0.225` | `0.861` | `0.879` | `0.440` | `0.853` | `0.436` | `0.225` | `0.879` | `0.000` |

---

## 2. Failure Attractors (Clustered Rejection Modes)

Rejected attempts are clustered in standardized behavioral response space and matched against the 17 pre-registered calibration controls/knockouts.

| Cluster | Archetype | Count | Trajectories Hit | Cross-Trajectory? | Failed Features | Top Failing Statistics | Nearest Control | Targeted Mechanisms |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **`F1`** | E3+E2 Breakdown (~ko_no_mrs_stop) | `39` | T1, T2, T3, T4, T5, T6, T7, T8, T9 | 🔥 **YES** | `E3, E2, E5, E1, E4` | `pop_traj(l2), plateau_frac(l2), disp_traj(l2)` | `ko_no_mrs_stop` | move_tiebreak (18), mesa_framework (6), none (5) |
| **`F2`** | E1+E2 Breakdown (~ko_ignore_regrowth) | `19` | T1, T2, T3, T4, T5, T6, T8, T9 | 🔥 **YES** | `E1, E2, E3, E4, E5` | `exch_rate(slope), disp_late(slope), loghill_T(slope)` | `ko_ignore_regrowth` | mesa_framework (4), move_tiebreak (4), trade (4) |
| **`G0`** | Stage 0 Gate Rejection (Complexity / Guard / Smoke) | `184` | T1, T2, T3, T4, T5, T6, T7, T8, T9 | 🔥 **YES** | `Stage 0/1` | `—` | `stage_0_gate` | mesa_framework (50), none (34), two_goods (29) |
| **`G1`** | Stage 1 Gate Rejection (Complexity / Guard / Smoke) | `4` | T2, T3, T6 | 🔥 **YES** | `Stage 0/1` | `—` | `stage_1_gate` | none (2), mesa_framework (2) |

---

## 3. Mechanism Necessity & Feature Sensitivity Matrix

Worst-case feature discrepancy ratio ($\text{ratio} < 1.0$ passes equivalence; $\ge 1.0$ fails) observed when each Sugarscape mechanism was targeted for ablation.

| Mechanism | Classification | Attempts (Acc / Rej) | Trajectories Modified | Max E1 | Max E2 | Max E3 | Max E4 | Max E5 | Primary Failure Attractor |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`growback`** | compressible | `7` (`1` / `6`) | — | `1.99` | `1.61` | `1.81` | `1.58` | `3.13` | `G0` |
| **`move_welfare`** | compressible | `1` (`1` / `0`) | — | `0.80` | `0.69` | `0.72` | `0.55` | `0.63` | `none` |
| **`move_tiebreak`** | compressible | `49` (`12` / `37`) | T3, T4, T8, T9 | `2.18` | `3.22` | `3.20` | `4.22` | `8.50` | `F1` |
| **`welfare`** | compressible | `6` (`1` / `5`) | — | `2.48` | `1.72` | `20.44` | `1.60` | `23.61` | `G0` |
| **`metabolism`** | load-bearing (candidate) | `2` (`0` / `2`) | — | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `G0` |
| **`death`** | untested/under-explored | `0` (`0` / `0`) | — | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `none` |
| **`vision`** | untested/under-explored | `1` (`0` / `1`) | — | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `G0` |
| **`trade`** | compressible | `19` (`4` / `15`) | — | `1.90` | `2.32` | `26.57` | `1.68` | `33.43` | `G0` |
| **`mrs_stop`** | compressible | `10` (`4` / `6`) | T1, T7 | `0.79` | `0.68` | `1.03` | `0.56` | `0.78` | `G0` |
| **`price_rule`** | compressible | `11` (`1` / `10`) | — | `2.26` | `1.32` | `3.12` | `1.35` | `4.16` | `G0` |
| **`heterogeneity`** | compressible | `14` (`2` / `12`) | T8 | `2.98` | `9.85` | `4.36` | `4.94` | `14.59` | `G0` |
| **`two_goods`** | compressible | `34` (`2` / `32`) | — | `1.10` | `1.77` | `1.36` | `1.22` | `1.64` | `G0` |
| **`random_activation`** | compressible | `12` (`1` / `11`) | — | `1.36` | `0.79` | `0.87` | `0.91` | `1.19` | `G0` |
| **`mesa_framework`** | compressible | `68` (`6` / `62`) | T2, T3, T8 | `2.74` | `4.40` | `3.52` | `1.86` | `11.71` | `G0` |
