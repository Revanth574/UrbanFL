# Planner loop summary: palu-tsunami

Source: `results/silo3_plan/palu-tsunami/e2e/metrics.json`; run started at commit 03774d0 (dirty: False; the write-time record is 7fe4d0a, dirty: True); seeds 0, 1, 2; 200 draws per seed, the same for every input and loop; 30 variants. Patients are simulated (seeded draws from the true damage).

Provenance note: the tree changed during the run (start 03774d0, write-time 7fe4d0a, dirty at write: True); no file under src/ or experiments/ differs between the two commits, so the code that ran is the start commit's. The start commit is the provenance.

## 1. Regret against the oracle of the same loop (default assumptions)

Per seed: mean over draws. Shown: mean ± sd over seeds (sd with ddof = 1).

**open loop (ablation)**

| input | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) | dispatches / visits |
|---|---|---|---|---|---|
| oracle | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 48.0 ± 22.5 |
| centralized | 7.70 ± 4.89 | 7.70 ± 4.89 | 143.87 ± 103.26 | 490.78 ± 330.67 | 51.3 ± 18.1 |
| local_only | 2.28 ± 0.68 | 2.28 ± 0.68 | 48.76 ± 22.02 | 154.61 ± 59.45 | 92.0 ± 24.6 |
| fedavg | 17.43 ± 13.68 | 17.43 ± 13.68 | 316.20 ± 214.42 | 1083.25 ± 779.52 | 73.0 ± 33.5 |
| fedavg_ft | 9.72 ± 10.60 | 9.72 ± 10.60 | 162.75 ± 152.46 | 583.51 ± 589.01 | 97.3 ± 17.2 |
| hazard | 30.03 ± 17.83 | 30.03 ± 17.83 | 578.14 ± 267.62 | 1916.58 ± 974.10 | 12.0 ± 9.0 |

**closed loop (primary)**

| input | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) | dispatches / visits |
|---|---|---|---|---|---|
| oracle | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 49.2 ± 27.7 |
| centralized | 0.12 ± 0.12 | 0.12 ± 0.12 | 2.38 ± 1.66 | 7.91 ± 7.00 | 61.3 ± 31.6 |
| local_only | 0.73 ± 1.27 | 0.73 ± 1.27 | 18.12 ± 30.50 | 53.51 ± 91.78 | 67.0 ± 28.2 |
| fedavg | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.16 ± 2.52 | 2.16 ± 2.52 | 69.7 ± 24.2 |
| fedavg_ft | 8.50 ± 11.17 | 8.50 ± 11.17 | 136.20 ± 161.62 | 501.98 ± 627.91 | 58.8 ± 17.5 |
| hazard | 14.21 ± 16.62 | 14.21 ± 16.62 | 301.72 ± 373.98 | 969.86 ± 1173.96 | 29.1 ± 31.3 |

## 2. Oracle outcomes per loop (default; absolute, mean ± sd over seeds)

| loop | patients | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) |
|---|---|---|---|---|---|
| open loop (ablation) | 63.3 ± 5.9 | 27.09 ± 18.80 | 27.09 ± 18.80 | 734.34 ± 363.30 | 2007.57 ± 1308.70 |
| closed loop (primary) | 63.3 ± 5.9 | 24.60 ± 19.04 | 24.60 ± 19.04 | 683.15 ± 369.59 | 1844.19 ± 1323.04 |

## 3. Sign robustness across the variants (regret difference A − B; negative = A better)

| loop | comparison | outcome | default mean ± sd over seeds | holds in all variants | variants disagreeing |
|---|---|---|---|---|---|
| priority | fedavg_vs_local_only | untreated 24 h | +15.148 ± 14.286 | yes | 0 |
| priority | fedavg_vs_local_only | untreated 72 h | +15.148 ± 14.286 | yes | 0 |
| priority | fedavg_vs_local_only | restricted mean 24 h (min) | +267.437 ± 232.427 | yes | 0 |
| priority | fedavg_vs_local_only | restricted mean 72 h (min) | +928.643 ± 829.959 | yes | 0 |
| priority | fedavg_vs_centralized | untreated 24 h | +9.725 ± 10.662 | yes | 0 |
| priority | fedavg_vs_centralized | untreated 72 h | +9.725 ± 10.662 | yes | 0 |
| priority | fedavg_vs_centralized | restricted mean 24 h (min) | +172.323 ± 160.442 | yes | 0 |
| priority | fedavg_vs_centralized | restricted mean 72 h (min) | +592.469 ± 594.948 | yes | 0 |
| priority | fedavg_ft_vs_local_only | untreated 24 h | +7.437 ± 11.270 | no | 5 |
| priority | fedavg_ft_vs_local_only | untreated 72 h | +7.437 ± 11.270 | no | 5 |
| priority | fedavg_ft_vs_local_only | restricted mean 24 h (min) | +113.989 ± 174.156 | no | 6 |
| priority | fedavg_ft_vs_local_only | restricted mean 72 h (min) | +428.900 ± 647.682 | no | 5 |
| priority | fedavg_ft_vs_centralized | untreated 24 h | +2.013 ± 9.292 | no | 9 |
| priority | fedavg_ft_vs_centralized | untreated 72 h | +2.013 ± 9.292 | no | 9 |
| priority | fedavg_ft_vs_centralized | restricted mean 24 h (min) | +18.876 ± 155.657 | no | 9 |
| priority | fedavg_ft_vs_centralized | restricted mean 72 h (min) | +92.726 ± 560.232 | no | 9 |
| priority | fedavg_ft_vs_fedavg | untreated 24 h | -7.712 ± 4.855 | yes | 0 |
| priority | fedavg_ft_vs_fedavg | untreated 72 h | -7.712 ± 4.855 | yes | 0 |
| priority | fedavg_ft_vs_fedavg | restricted mean 24 h (min) | -153.447 ± 103.097 | yes | 0 |
| priority | fedavg_ft_vs_fedavg | restricted mean 72 h (min) | -499.743 ± 333.610 | yes | 0 |
| priority | local_only_vs_centralized | untreated 24 h | -5.423 ± 5.153 | yes | 0 |
| priority | local_only_vs_centralized | untreated 72 h | -5.423 ± 5.153 | yes | 0 |
| priority | local_only_vs_centralized | restricted mean 24 h (min) | -95.114 ± 108.345 | yes | 0 |
| priority | local_only_vs_centralized | restricted mean 72 h (min) | -336.174 ± 347.608 | yes | 0 |
| priority | centralized_vs_hazard | untreated 24 h | -22.323 ± 14.929 | yes | 0 |
| priority | centralized_vs_hazard | untreated 72 h | -22.323 ± 14.929 | yes | 0 |
| priority | centralized_vs_hazard | restricted mean 24 h (min) | -434.266 ± 212.918 | yes | 0 |
| priority | centralized_vs_hazard | restricted mean 72 h (min) | -1425.799 ± 790.913 | yes | 0 |
| priority | local_only_vs_hazard | untreated 24 h | -27.747 ± 18.457 | yes | 0 |
| priority | local_only_vs_hazard | untreated 72 h | -27.747 ± 18.457 | yes | 0 |
| priority | local_only_vs_hazard | restricted mean 24 h (min) | -529.380 ± 286.043 | yes | 0 |
| priority | local_only_vs_hazard | restricted mean 72 h (min) | -1761.973 ± 1025.756 | yes | 0 |
| priority | fedavg_vs_hazard | untreated 24 h | -12.598 ± 4.271 | yes | 0 |
| priority | fedavg_vs_hazard | untreated 72 h | -12.598 ± 4.271 | yes | 0 |
| priority | fedavg_vs_hazard | restricted mean 24 h (min) | -261.943 ± 54.059 | yes | 0 |
| priority | fedavg_vs_hazard | restricted mean 72 h (min) | -833.330 ± 198.472 | yes | 0 |
| priority | fedavg_ft_vs_hazard | untreated 24 h | -20.310 ± 7.999 | yes | 0 |
| priority | fedavg_ft_vs_hazard | untreated 72 h | -20.310 ± 7.999 | yes | 0 |
| priority | fedavg_ft_vs_hazard | restricted mean 24 h (min) | -415.391 ± 142.655 | yes | 0 |
| priority | fedavg_ft_vs_hazard | restricted mean 72 h (min) | -1333.073 ± 471.911 | yes | 0 |
| closed | fedavg_vs_local_only | untreated 24 h | -0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_vs_local_only | untreated 72 h | -0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_vs_local_only | restricted mean 24 h (min) | -15.967 ± 28.024 | no | 1: zone_cell_m_x2 |
| closed | fedavg_vs_local_only | restricted mean 72 h (min) | -51.353 ± 89.296 | no | 1: zone_cell_m_x2 |
| closed | fedavg_vs_centralized | untreated 24 h | -0.118 ± 0.115 | no | 2: bed_fraction_x0.5, beds_default_x0.5 |
| closed | fedavg_vs_centralized | untreated 72 h | -0.118 ± 0.115 | no | 2: bed_fraction_x0.5, beds_default_x0.5 |
| closed | fedavg_vs_centralized | restricted mean 24 h (min) | -0.220 ± 4.088 | no | 10 |
| closed | fedavg_vs_centralized | restricted mean 72 h (min) | -5.752 ± 9.408 | no | 6 |
| closed | fedavg_ft_vs_local_only | untreated 24 h | +7.768 ± 12.046 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed | fedavg_ft_vs_local_only | untreated 72 h | +7.768 ± 12.046 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed | fedavg_ft_vs_local_only | restricted mean 24 h (min) | +118.072 ± 184.335 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed | fedavg_ft_vs_local_only | restricted mean 72 h (min) | +448.474 ± 693.843 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed | fedavg_ft_vs_centralized | untreated 24 h | +8.382 ± 11.068 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_ft_vs_centralized | untreated 72 h | +8.382 ± 11.068 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_ft_vs_centralized | restricted mean 24 h (min) | +133.818 ± 159.994 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_ft_vs_centralized | restricted mean 72 h (min) | +494.075 ± 621.287 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_ft_vs_fedavg | untreated 24 h | +8.500 ± 11.175 | yes | 0 |
| closed | fedavg_ft_vs_fedavg | untreated 72 h | +8.500 ± 11.175 | yes | 0 |
| closed | fedavg_ft_vs_fedavg | restricted mean 24 h (min) | +134.039 ± 163.682 | no | 1: zone_cell_m_x2 |
| closed | fedavg_ft_vs_fedavg | restricted mean 72 h (min) | +499.826 ± 629.901 | no | 1: zone_cell_m_x2 |
| closed | local_only_vs_centralized | untreated 24 h | +0.613 ± 1.371 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_centralized | untreated 72 h | +0.613 ± 1.371 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_centralized | restricted mean 24 h (min) | +15.746 ± 31.886 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_centralized | restricted mean 72 h (min) | +45.601 ± 97.996 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | centralized_vs_hazard | untreated 24 h | -14.093 ± 16.596 | yes | 0 |
| closed | centralized_vs_hazard | untreated 72 h | -14.093 ± 16.596 | yes | 0 |
| closed | centralized_vs_hazard | restricted mean 24 h (min) | -299.341 ± 373.851 | yes | 0 |
| closed | centralized_vs_hazard | restricted mean 72 h (min) | -961.950 ± 1172.651 | yes | 0 |
| closed | local_only_vs_hazard | untreated 24 h | -13.480 ± 17.478 | yes | 0 |
| closed | local_only_vs_hazard | untreated 72 h | -13.480 ± 17.478 | yes | 0 |
| closed | local_only_vs_hazard | restricted mean 24 h (min) | -283.594 ± 393.659 | yes | 0 |
| closed | local_only_vs_hazard | restricted mean 72 h (min) | -916.349 ± 1234.008 | yes | 0 |
| closed | fedavg_vs_hazard | untreated 24 h | -14.212 ± 16.623 | yes | 0 |
| closed | fedavg_vs_hazard | untreated 72 h | -14.212 ± 16.623 | yes | 0 |
| closed | fedavg_vs_hazard | restricted mean 24 h (min) | -299.561 ± 375.176 | yes | 0 |
| closed | fedavg_vs_hazard | restricted mean 72 h (min) | -967.702 ± 1175.219 | yes | 0 |
| closed | fedavg_ft_vs_hazard | untreated 24 h | -5.712 ± 21.287 | yes | 0 |
| closed | fedavg_ft_vs_hazard | untreated 72 h | -5.712 ± 21.287 | yes | 0 |
| closed | fedavg_ft_vs_hazard | restricted mean 24 h (min) | -165.522 ± 424.886 | yes | 0 |
| closed | fedavg_ft_vs_hazard | restricted mean 72 h (min) | -467.875 ± 1403.800 | yes | 0 |

## 4. Per-seed region and hazard-prior statistics

| seed | tiles | buildings | true states (none/minor/major/destroyed) | major+destroyed | tiles with major+destroyed | zones | unreachable place pairs (true graph) | median coast distance m: all / major+destroyed / no damage | major+destroyed with a runup ≤ 5 km | major+destroyed beyond L | depth > 0: major+destroyed / no damage | hazard AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 18 | 5,749 | [5405, 0, 42, 302] | 344 | 14 | 41 | 390 | 800 / 87 / 823 | 77.9% | 30.5% | 69.5% / 5.9% | 0.832 |
| 1 | 15 | 7,486 | [6342, 0, 117, 1027] | 1,144 | 12 | 30 | 528 | 1,115 / 8,201 / 1,051 | 12.8% | 88.7% | 11.3% / 4.2% | 0.538 |
| 2 | 16 | 4,115 | [3757, 0, 48, 310] | 358 | 13 | 24 | 380 | 951 / 68 / 982 | 100.0% | 29.6% | 70.4% / 1.9% | 0.847 |
