# Planner loop summary: palu-tsunami

Source: `results/silo3_plan/palu-tsunami/e2e/metrics.json`; run started at commit 55d63b8 (dirty: False; the write-time record is 55d63b8, dirty: False); seeds 0, 1, 2; 200 draws per seed, the same for every input and loop; 30 variants. Patients are simulated (seeded draws from the true damage).

The tree did not change during the run.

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
| occupancy_only | 25.45 ± 16.90 | 25.45 ± 16.90 | 479.92 ± 253.13 | 1608.58 ± 928.46 | 64.0 ± 6.1 |
| hazard | 30.03 ± 17.83 | 30.03 ± 17.83 | 578.14 ± 267.62 | 1916.58 ± 974.10 | 12.0 ± 9.0 |

**closed loop (primary)**

| input | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) | dispatches / visits |
|---|---|---|---|---|---|
| oracle | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 49.2 ± 27.7 |
| centralized | 0.12 ± 0.12 | 0.12 ± 0.12 | 2.38 ± 1.66 | 7.91 ± 7.00 | 61.3 ± 31.6 |
| local_only | 0.73 ± 1.27 | 0.73 ± 1.27 | 18.12 ± 30.50 | 53.51 ± 91.78 | 67.0 ± 28.2 |
| fedavg | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.16 ± 2.52 | 2.16 ± 2.52 | 69.7 ± 24.2 |
| fedavg_ft | 8.50 ± 11.17 | 8.50 ± 11.17 | 136.20 ± 161.62 | 501.98 ± 627.91 | 58.8 ± 17.5 |
| occupancy_only | 0.00 ± 0.00 | 0.00 ± 0.00 | 6.13 ± 2.37 | 6.13 ± 2.37 | 76.2 ± 30.3 |
| hazard | 14.21 ± 16.62 | 14.21 ± 16.62 | 301.72 ± 373.98 | 969.86 ± 1173.96 | 29.1 ± 31.3 |

**closed loop + sweep fallback (post-hoc ablation)**

| input | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) | dispatches / visits |
|---|---|---|---|---|---|
| oracle | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 62.6 ± 33.8 |
| centralized | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.42 ± 0.53 | 0.42 ± 0.53 | 63.0 ± 33.8 |
| local_only | 0.73 ± 1.27 | 0.73 ± 1.27 | 18.13 ± 30.49 | 53.51 ± 91.78 | 67.7 ± 29.3 |
| fedavg | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.16 ± 2.51 | 2.16 ± 2.51 | 70.4 ± 25.3 |
| fedavg_ft | 8.50 ± 11.17 | 8.50 ± 11.17 | 136.20 ± 161.62 | 501.99 ± 627.91 | 59.1 ± 18.0 |
| occupancy_only | 0.00 ± 0.00 | 0.00 ± 0.00 | 6.13 ± 2.37 | 6.13 ± 2.37 | 76.2 ± 30.3 |
| hazard | 0.01 ± 0.01 | 0.00 ± 0.00 | 10.00 ± 13.88 | 10.01 ± 13.91 | 61.2 ± 33.5 |

## 2. Oracle outcomes per loop (default; absolute, mean ± sd over seeds)

| loop | patients | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) |
|---|---|---|---|---|---|
| open loop (ablation) | 63.3 ± 5.9 | 27.09 ± 18.80 | 27.09 ± 18.80 | 734.34 ± 363.30 | 2007.57 ± 1308.70 |
| closed loop (primary) | 63.3 ± 5.9 | 24.60 ± 19.04 | 24.60 ± 19.04 | 683.15 ± 369.59 | 1844.19 ± 1323.04 |
| closed loop + sweep fallback (post-hoc ablation) | 63.3 ± 5.9 | 24.60 ± 19.04 | 24.60 ± 19.04 | 683.15 ± 369.59 | 1844.19 ± 1323.04 |

## 2b. Untreated patients split (default; absolute, mean ± sd over seeds)

Unreachable = patients in zones cut off on the true graph; the same for every input on a draw, so the regret of reachable untreated equals the regret of untreated.

| loop | input | unreachable | reachable untreated 24 h | reachable untreated 72 h | untreated 72 h |
|---|---|---|---|---|---|
| open loop (ablation) | oracle | 22.67 ± 21.87 | 4.42 ± 3.09 | 4.42 ± 3.09 | 27.09 ± 18.80 |
| open loop (ablation) | centralized | 22.67 ± 21.87 | 12.12 ± 7.00 | 12.12 ± 7.00 | 34.80 ± 16.16 |
| open loop (ablation) | local_only | 22.67 ± 21.87 | 6.70 ± 2.43 | 6.70 ± 2.43 | 29.38 ± 19.45 |
| open loop (ablation) | fedavg | 22.67 ± 21.87 | 21.85 ± 16.67 | 21.85 ± 16.67 | 44.52 ± 5.53 |
| open loop (ablation) | fedavg_ft | 22.67 ± 21.87 | 14.14 ± 13.69 | 14.14 ± 13.69 | 36.81 ± 8.60 |
| open loop (ablation) | occupancy_only | 22.67 ± 21.87 | 29.88 ± 19.94 | 29.88 ± 19.94 | 52.55 ± 2.02 |
| open loop (ablation) | hazard | 22.67 ± 21.87 | 34.45 ± 20.86 | 34.45 ± 20.86 | 57.12 ± 1.54 |
| closed loop (primary) | oracle | 22.67 ± 21.87 | 1.93 ± 3.34 | 1.93 ± 3.34 | 24.60 ± 19.04 |
| closed loop (primary) | centralized | 22.67 ± 21.87 | 2.05 ± 3.44 | 2.05 ± 3.44 | 24.72 ± 18.92 |
| closed loop (primary) | local_only | 22.67 ± 21.87 | 2.66 ± 2.92 | 2.66 ± 2.92 | 25.33 ± 20.19 |
| closed loop (primary) | fedavg | 22.67 ± 21.87 | 1.93 ± 3.34 | 1.93 ± 3.34 | 24.60 ± 19.04 |
| closed loop (primary) | fedavg_ft | 22.67 ± 21.87 | 10.43 ± 14.47 | 10.43 ± 14.47 | 33.10 ± 9.85 |
| closed loop (primary) | occupancy_only | 22.67 ± 21.87 | 1.93 ± 3.34 | 1.93 ± 3.34 | 24.60 ± 19.04 |
| closed loop (primary) | hazard | 22.67 ± 21.87 | 16.14 ± 15.84 | 16.14 ± 15.84 | 38.81 ± 21.68 |
| closed loop + sweep fallback (post-hoc ablation) | oracle | 22.67 ± 21.87 | 1.93 ± 3.34 | 1.93 ± 3.34 | 24.60 ± 19.04 |
| closed loop + sweep fallback (post-hoc ablation) | centralized | 22.67 ± 21.87 | 1.93 ± 3.34 | 1.93 ± 3.34 | 24.60 ± 19.04 |
| closed loop + sweep fallback (post-hoc ablation) | local_only | 22.67 ± 21.87 | 2.66 ± 2.92 | 2.66 ± 2.92 | 25.33 ± 20.19 |
| closed loop + sweep fallback (post-hoc ablation) | fedavg | 22.67 ± 21.87 | 1.93 ± 3.34 | 1.93 ± 3.34 | 24.60 ± 19.04 |
| closed loop + sweep fallback (post-hoc ablation) | fedavg_ft | 22.67 ± 21.87 | 10.43 ± 14.47 | 10.43 ± 14.47 | 33.10 ± 9.85 |
| closed loop + sweep fallback (post-hoc ablation) | occupancy_only | 22.67 ± 21.87 | 1.93 ± 3.34 | 1.93 ± 3.34 | 24.60 ± 19.04 |
| closed loop + sweep fallback (post-hoc ablation) | hazard | 22.67 ± 21.87 | 1.93 ± 3.35 | 1.93 ± 3.34 | 24.60 ± 19.04 |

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
| priority | centralized_vs_occupancy_only | untreated 24 h | -17.750 ± 14.145 | yes | 0 |
| priority | centralized_vs_occupancy_only | untreated 72 h | -17.750 ± 14.145 | yes | 0 |
| priority | centralized_vs_occupancy_only | restricted mean 24 h (min) | -336.043 ± 205.411 | yes | 0 |
| priority | centralized_vs_occupancy_only | restricted mean 72 h (min) | -1117.797 ± 762.375 | yes | 0 |
| priority | local_only_vs_occupancy_only | untreated 24 h | -23.173 ± 17.530 | yes | 0 |
| priority | local_only_vs_occupancy_only | untreated 72 h | -23.173 ± 17.530 | yes | 0 |
| priority | local_only_vs_occupancy_only | restricted mean 24 h (min) | -431.157 ± 272.236 | yes | 0 |
| priority | local_only_vs_occupancy_only | restricted mean 72 h (min) | -1453.971 ± 981.450 | yes | 0 |
| priority | fedavg_vs_occupancy_only | untreated 24 h | -8.025 ± 3.507 | yes | 0 |
| priority | fedavg_vs_occupancy_only | untreated 72 h | -8.025 ± 3.507 | yes | 0 |
| priority | fedavg_vs_occupancy_only | restricted mean 24 h (min) | -163.720 ± 45.203 | yes | 0 |
| priority | fedavg_vs_occupancy_only | restricted mean 72 h (min) | -525.328 ± 168.529 | yes | 0 |
| priority | fedavg_ft_vs_occupancy_only | untreated 24 h | -15.737 ± 6.958 | yes | 0 |
| priority | fedavg_ft_vs_occupancy_only | untreated 72 h | -15.737 ± 6.958 | yes | 0 |
| priority | fedavg_ft_vs_occupancy_only | restricted mean 24 h (min) | -317.168 ± 122.770 | yes | 0 |
| priority | fedavg_ft_vs_occupancy_only | restricted mean 72 h (min) | -1025.071 ± 410.837 | yes | 0 |
| priority | hazard_vs_occupancy_only | untreated 24 h | +4.573 ± 1.051 | no | 1: inundation_distance_factor_x2 |
| priority | hazard_vs_occupancy_only | untreated 72 h | +4.573 ± 1.051 | no | 1: inundation_distance_factor_x2 |
| priority | hazard_vs_occupancy_only | restricted mean 24 h (min) | +98.223 ± 21.351 | no | 1: inundation_distance_factor_x2 |
| priority | hazard_vs_occupancy_only | restricted mean 72 h (min) | +308.002 ± 64.444 | no | 1: inundation_distance_factor_x2 |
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
| closed | centralized_vs_occupancy_only | untreated 24 h | +0.118 ± 0.115 | no | 2: bed_fraction_x0.5, beds_default_x0.5 |
| closed | centralized_vs_occupancy_only | untreated 72 h | +0.118 ± 0.115 | no | 2: bed_fraction_x0.5, beds_default_x0.5 |
| closed | centralized_vs_occupancy_only | restricted mean 24 h (min) | -3.751 ± 1.665 | no | 5 |
| closed | centralized_vs_occupancy_only | restricted mean 72 h (min) | +1.780 ± 5.739 | no | 7 |
| closed | local_only_vs_occupancy_only | untreated 24 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_occupancy_only | untreated 72 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_occupancy_only | restricted mean 24 h (min) | +11.995 ± 31.051 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_occupancy_only | restricted mean 72 h (min) | +47.381 ± 92.319 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_vs_occupancy_only | untreated 24 h | +0.000 ± 0.000 | no | 0 |
| closed | fedavg_vs_occupancy_only | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed | fedavg_vs_occupancy_only | restricted mean 24 h (min) | -3.971 ± 4.039 | no | 3: occupancy_household_size, on_scene_min_x2, speed_factor_x2 |
| closed | fedavg_vs_occupancy_only | restricted mean 72 h (min) | -3.971 ± 4.039 | no | 3: occupancy_household_size, on_scene_min_x2, speed_factor_x2 |
| closed | fedavg_ft_vs_occupancy_only | untreated 24 h | +8.500 ± 11.175 | yes | 0 |
| closed | fedavg_ft_vs_occupancy_only | untreated 72 h | +8.500 ± 11.175 | yes | 0 |
| closed | fedavg_ft_vs_occupancy_only | restricted mean 24 h (min) | +130.067 ± 159.644 | no | 4: bed_fraction_x0.5, beds_default_x0.5, closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_ft_vs_occupancy_only | restricted mean 72 h (min) | +495.855 ± 625.875 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | hazard_vs_occupancy_only | untreated 24 h | +14.212 ± 16.623 | yes | 0 |
| closed | hazard_vs_occupancy_only | untreated 72 h | +14.212 ± 16.623 | yes | 0 |
| closed | hazard_vs_occupancy_only | restricted mean 24 h (min) | +295.590 ± 375.510 | yes | 0 |
| closed | hazard_vs_occupancy_only | restricted mean 72 h (min) | +963.730 ± 1175.427 | yes | 0 |
| closed_sweep | fedavg_vs_local_only | untreated 24 h | -0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_local_only | untreated 72 h | -0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_local_only | restricted mean 24 h (min) | -15.968 ± 28.023 | no | 1: zone_cell_m_x2 |
| closed_sweep | fedavg_vs_local_only | restricted mean 72 h (min) | -51.354 ± 89.295 | no | 1: zone_cell_m_x2 |
| closed_sweep | fedavg_vs_centralized | untreated 24 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_centralized | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_centralized | restricted mean 24 h (min) | +1.736 ± 2.342 | yes | 0 |
| closed_sweep | fedavg_vs_centralized | restricted mean 72 h (min) | +1.736 ± 2.342 | yes | 0 |
| closed_sweep | fedavg_ft_vs_local_only | untreated 24 h | +7.768 ± 12.046 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed_sweep | fedavg_ft_vs_local_only | untreated 72 h | +7.768 ± 12.046 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed_sweep | fedavg_ft_vs_local_only | restricted mean 24 h (min) | +118.073 ± 184.336 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed_sweep | fedavg_ft_vs_local_only | restricted mean 72 h (min) | +448.474 ± 693.844 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed_sweep | fedavg_ft_vs_centralized | untreated 24 h | +8.500 ± 11.175 | yes | 0 |
| closed_sweep | fedavg_ft_vs_centralized | untreated 72 h | +8.500 ± 11.175 | yes | 0 |
| closed_sweep | fedavg_ft_vs_centralized | restricted mean 24 h (min) | +135.776 ± 161.528 | no | 1: zone_cell_m_x2 |
| closed_sweep | fedavg_ft_vs_centralized | restricted mean 72 h (min) | +501.564 ± 627.796 | yes | 0 |
| closed_sweep | fedavg_ft_vs_fedavg | untreated 24 h | +8.500 ± 11.175 | yes | 0 |
| closed_sweep | fedavg_ft_vs_fedavg | untreated 72 h | +8.500 ± 11.175 | yes | 0 |
| closed_sweep | fedavg_ft_vs_fedavg | restricted mean 24 h (min) | +134.040 ± 163.684 | no | 1: zone_cell_m_x2 |
| closed_sweep | fedavg_ft_vs_fedavg | restricted mean 72 h (min) | +499.828 ± 629.903 | no | 1: zone_cell_m_x2 |
| closed_sweep | local_only_vs_centralized | untreated 24 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_centralized | untreated 72 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_centralized | restricted mean 24 h (min) | +17.703 ± 30.194 | no | 1: zone_cell_m_x2 |
| closed_sweep | local_only_vs_centralized | restricted mean 72 h (min) | +53.089 ± 91.482 | no | 1: zone_cell_m_x2 |
| closed_sweep | centralized_vs_hazard | untreated 24 h | -0.005 ± 0.009 | no | 15 |
| closed_sweep | centralized_vs_hazard | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | centralized_vs_hazard | restricted mean 24 h (min) | -9.578 ± 13.711 | yes | 0 |
| closed_sweep | centralized_vs_hazard | restricted mean 72 h (min) | -9.592 ± 13.735 | yes | 0 |
| closed_sweep | local_only_vs_hazard | untreated 24 h | +0.727 ± 1.272 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_hazard | untreated 72 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_hazard | restricted mean 24 h (min) | +8.126 ± 40.053 | no | 3: closure_radius_m_x0.5, speed_factor_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_hazard | restricted mean 72 h (min) | +43.498 ± 100.529 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_hazard | untreated 24 h | -0.005 ± 0.009 | no | 15 |
| closed_sweep | fedavg_vs_hazard | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_hazard | restricted mean 24 h (min) | -7.842 ± 15.760 | no | 1: zone_cell_m_x0.5 |
| closed_sweep | fedavg_vs_hazard | restricted mean 72 h (min) | -7.856 ± 15.783 | no | 1: zone_cell_m_x0.5 |
| closed_sweep | fedavg_ft_vs_hazard | untreated 24 h | +8.495 ± 11.166 | yes | 0 |
| closed_sweep | fedavg_ft_vs_hazard | untreated 72 h | +8.500 ± 11.175 | yes | 0 |
| closed_sweep | fedavg_ft_vs_hazard | restricted mean 24 h (min) | +126.198 ± 147.967 | no | 4: bed_fraction_x0.5, beds_default_x0.5, closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_ft_vs_hazard | restricted mean 72 h (min) | +491.972 ± 614.123 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | centralized_vs_occupancy_only | untreated 24 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | centralized_vs_occupancy_only | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | centralized_vs_occupancy_only | restricted mean 24 h (min) | -5.708 ± 2.041 | yes | 0 |
| closed_sweep | centralized_vs_occupancy_only | restricted mean 72 h (min) | -5.708 ± 2.041 | yes | 0 |
| closed_sweep | local_only_vs_occupancy_only | untreated 24 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_occupancy_only | untreated 72 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_occupancy_only | restricted mean 24 h (min) | +11.995 ± 31.052 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_occupancy_only | restricted mean 72 h (min) | +47.381 ± 92.319 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_occupancy_only | untreated 24 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_occupancy_only | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_occupancy_only | restricted mean 24 h (min) | -3.973 ± 4.041 | no | 3: occupancy_household_size, on_scene_min_x2, speed_factor_x2 |
| closed_sweep | fedavg_vs_occupancy_only | restricted mean 72 h (min) | -3.973 ± 4.041 | no | 3: occupancy_household_size, on_scene_min_x2, speed_factor_x2 |
| closed_sweep | fedavg_ft_vs_occupancy_only | untreated 24 h | +8.500 ± 11.175 | yes | 0 |
| closed_sweep | fedavg_ft_vs_occupancy_only | untreated 72 h | +8.500 ± 11.175 | yes | 0 |
| closed_sweep | fedavg_ft_vs_occupancy_only | restricted mean 24 h (min) | +130.068 ± 159.645 | no | 4: bed_fraction_x0.5, beds_default_x0.5, closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_ft_vs_occupancy_only | restricted mean 72 h (min) | +495.855 ± 625.876 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | hazard_vs_occupancy_only | untreated 24 h | +0.005 ± 0.009 | no | 15 |
| closed_sweep | hazard_vs_occupancy_only | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | hazard_vs_occupancy_only | restricted mean 24 h (min) | +3.869 ± 11.745 | no | 5 |
| closed_sweep | hazard_vs_occupancy_only | restricted mean 72 h (min) | +3.883 ± 11.769 | no | 5 |

## 4. Per-seed region and hazard-prior statistics

| seed | tiles | buildings | true states (none/minor/major/destroyed) | major+destroyed | tiles with major+destroyed | zones | unreachable place pairs (true graph) | median coast distance m: all / major+destroyed / no damage | major+destroyed with a runup ≤ 5 km | major+destroyed beyond L | depth > 0: major+destroyed / no damage | hazard AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 18 | 5,749 | [5405, 0, 42, 302] | 344 | 14 | 41 | 390 | 800 / 87 / 823 | 77.9% | 30.5% | 69.5% / 5.9% | 0.832 |
| 1 | 15 | 7,486 | [6342, 0, 117, 1027] | 1,144 | 12 | 30 | 528 | 1,115 / 8,201 / 1,051 | 12.8% | 88.7% | 11.3% / 4.2% | 0.538 |
| 2 | 16 | 4,115 | [3757, 0, 48, 310] | 358 | 13 | 24 | 380 | 951 / 68 / 982 | 100.0% | 29.6% | 70.4% / 1.9% | 0.847 |

## 5. Zones cut off on the true graph (default)

| seed | zones | of all zones | buildings | oracle expected demand | patients (mean over draws) |
|---|---|---|---|---|---|
| 0 | 3 | 41 | 120 | 0.77 | 0.73 |
| 1 | 5 | 30 | 637 | 22.87 | 22.82 |
| 2 | 4 | 24 | 282 | 45.23 | 44.47 |

## 6. Exploratory: cut-off detection per input (default)

Predicted: zones the input believes are cut off with its expected demand > 0. True: zones cut off on the true graph with oracle expected demand > 0. Descriptive only.

| input | seed 0: TP / FP / FN, precision, recall | seed 1: TP / FP / FN, precision, recall | seed 2: TP / FP / FN, precision, recall |
|---|---|---|---|
| centralized | 1 / 0 / 1, 1.00, 0.50 | 2 / 0 / 3, 1.00, 0.40 | 2 / 0 / 2, 1.00, 0.50 |
| local_only | 2 / 0 / 0, 1.00, 1.00 | 4 / 0 / 1, 1.00, 0.80 | 2 / 1 / 2, 0.67, 0.50 |
| fedavg | 0 / 0 / 2, n/a, 0.00 | 1 / 0 / 4, 1.00, 0.20 | 2 / 0 / 2, 1.00, 0.50 |
| fedavg_ft | 2 / 2 / 0, 0.50, 1.00 | 4 / 1 / 1, 0.80, 0.80 | 2 / 1 / 2, 0.67, 0.50 |
| occupancy_only | 0 / 0 / 2, n/a, 0.00 | 0 / 0 / 5, n/a, 0.00 | 0 / 0 / 4, n/a, 0.00 |
| hazard | 0 / 0 / 2, n/a, 0.00 | 0 / 0 / 5, n/a, 0.00 | 0 / 0 / 4, n/a, 0.00 |
| (true zones) | 2 | 5 | 4 |
