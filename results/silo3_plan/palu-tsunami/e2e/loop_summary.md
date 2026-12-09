# Planner loop summary: palu-tsunami

Source: `results/silo3_plan/palu-tsunami/e2e/metrics.json`; run started at commit 2b9dfae (dirty: False; the write-time record is 2b9dfae, dirty: False); seeds 0, 1, 2; 200 draws per seed, the same for every input and loop; 30 variants. Patients are simulated (seeded draws from the true damage).

The tree did not change during the run.

## 1. Regret against the oracle of the same loop (default assumptions)

Per seed: mean over draws. Shown: mean ± sd over seeds (sd with ddof = 1).

**open loop (ablation)**

| input | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) | dispatches / visits |
|---|---|---|---|---|---|
| oracle | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 48.0 ± 22.5 |
| centralized | 6.81 ± 4.91 | 6.81 ± 4.91 | 131.28 ± 107.53 | 443.64 ± 343.46 | 51.3 ± 18.1 |
| local_only | 1.99 ± 1.18 | 1.99 ± 1.18 | 43.75 ± 29.91 | 137.96 ± 87.12 | 92.0 ± 24.6 |
| fedavg | 16.54 ± 12.50 | 16.54 ± 12.50 | 299.81 ± 199.82 | 1032.32 ± 724.35 | 73.0 ± 33.5 |
| fedavg_ft | 8.82 ± 9.16 | 8.82 ± 9.16 | 148.43 ± 132.02 | 534.65 ± 514.14 | 97.3 ± 17.2 |
| occupancy_only | 24.56 ± 15.62 | 24.56 ± 15.62 | 462.34 ± 235.78 | 1556.46 ± 866.30 | 64.0 ± 6.1 |
| hazard | 29.13 ± 16.58 | 29.13 ± 16.58 | 560.00 ± 251.33 | 1863.90 ± 914.66 | 12.0 ± 9.0 |

**closed loop (primary)**

| input | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) | dispatches / visits |
|---|---|---|---|---|---|
| oracle | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 48.5 ± 26.7 |
| centralized | 0.07 ± 0.07 | 0.07 ± 0.07 | 1.67 ± 0.91 | 5.18 ± 4.02 | 60.4 ± 30.7 |
| local_only | 0.73 ± 1.27 | 0.73 ± 1.27 | 18.03 ± 30.57 | 53.42 ± 91.86 | 65.9 ± 27.2 |
| fedavg | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.09 ± 2.44 | 2.09 ± 2.44 | 68.3 ± 23.9 |
| fedavg_ft | 7.17 ± 8.93 | 7.17 ± 8.93 | 115.69 ± 128.39 | 428.64 ± 505.86 | 57.9 ± 17.9 |
| occupancy_only | 0.00 ± 0.00 | 0.00 ± 0.00 | 4.23 ± 1.12 | 4.23 ± 1.12 | 74.6 ± 29.6 |
| hazard | 13.21 ± 17.27 | 13.21 ± 17.27 | 284.60 ± 379.72 | 911.52 ± 1207.59 | 29.2 ± 31.4 |

**closed loop + sweep fallback (post-hoc ablation)**

| input | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) | dispatches / visits |
|---|---|---|---|---|---|
| oracle | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 61.8 ± 32.8 |
| centralized | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.37 ± 0.32 | 0.37 ± 0.32 | 62.1 ± 32.8 |
| local_only | 0.73 ± 1.27 | 0.73 ± 1.27 | 18.03 ± 30.57 | 53.42 ± 91.86 | 66.6 ± 28.3 |
| fedavg | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.09 ± 2.44 | 2.09 ± 2.44 | 69.0 ± 25.0 |
| fedavg_ft | 7.17 ± 8.93 | 7.17 ± 8.93 | 115.69 ± 128.39 | 428.64 ± 505.86 | 58.2 ± 18.4 |
| occupancy_only | 0.00 ± 0.00 | 0.00 ± 0.00 | 4.23 ± 1.12 | 4.23 ± 1.12 | 74.6 ± 29.6 |
| hazard | 0.00 ± 0.00 | 0.00 ± 0.00 | 8.50 ± 12.51 | 8.50 ± 12.51 | 60.5 ± 32.4 |

## 2. Oracle outcomes per loop (default; absolute, mean ± sd over seeds)

| loop | patients | untreated 24 h | untreated 72 h | restricted mean 24 h (min) | restricted mean 72 h (min) |
|---|---|---|---|---|---|
| open loop (ablation) | 63.3 ± 5.9 | 27.99 ± 17.49 | 27.99 ± 17.49 | 752.80 ± 340.66 | 2060.56 ± 1234.82 |
| closed loop (primary) | 63.3 ± 5.9 | 25.93 ± 17.19 | 25.93 ± 17.19 | 708.48 ± 339.84 | 1922.36 ± 1218.73 |
| closed loop + sweep fallback (post-hoc ablation) | 63.3 ± 5.9 | 25.93 ± 17.19 | 25.93 ± 17.19 | 708.48 ± 339.84 | 1922.36 ± 1218.73 |

## 2b. Untreated patients split (default; absolute, mean ± sd over seeds)

Unreachable = patients in zones cut off on the true graph; the same for every input on a draw, so the regret of reachable untreated equals the regret of untreated.

| loop | input | unreachable | reachable untreated 24 h | reachable untreated 72 h | untreated 72 h |
|---|---|---|---|---|---|
| open loop (ablation) | oracle | 22.67 ± 21.87 | 5.32 ± 4.56 | 5.32 ± 4.56 | 27.99 ± 17.49 |
| open loop (ablation) | centralized | 22.67 ± 21.87 | 12.12 ± 7.00 | 12.12 ± 7.00 | 34.80 ± 16.16 |
| open loop (ablation) | local_only | 22.67 ± 21.87 | 7.31 ± 3.40 | 7.31 ± 3.40 | 29.98 ± 18.55 |
| open loop (ablation) | fedavg | 22.67 ± 21.87 | 21.85 ± 16.67 | 21.85 ± 16.67 | 44.52 ± 5.53 |
| open loop (ablation) | fedavg_ft | 22.67 ± 21.87 | 14.14 ± 13.69 | 14.14 ± 13.69 | 36.81 ± 8.60 |
| open loop (ablation) | occupancy_only | 22.67 ± 21.87 | 29.88 ± 19.94 | 29.88 ± 19.94 | 52.55 ± 2.02 |
| open loop (ablation) | hazard | 22.67 ± 21.87 | 34.45 ± 20.86 | 34.45 ± 20.86 | 57.12 ± 1.54 |
| closed loop (primary) | oracle | 22.67 ± 21.87 | 3.26 ± 5.64 | 3.26 ± 5.64 | 25.93 ± 17.19 |
| closed loop (primary) | centralized | 22.67 ± 21.87 | 3.33 ± 5.66 | 3.33 ± 5.66 | 26.00 ± 17.14 |
| closed loop (primary) | local_only | 22.67 ± 21.87 | 3.99 ± 5.12 | 3.99 ± 5.12 | 26.66 ± 18.38 |
| closed loop (primary) | fedavg | 22.67 ± 21.87 | 3.26 ± 5.64 | 3.26 ± 5.64 | 25.93 ± 17.19 |
| closed loop (primary) | fedavg_ft | 22.67 ± 21.87 | 10.43 ± 14.47 | 10.43 ± 14.47 | 33.10 ± 9.85 |
| closed loop (primary) | occupancy_only | 22.67 ± 21.87 | 3.26 ± 5.64 | 3.26 ± 5.64 | 25.93 ± 17.19 |
| closed loop (primary) | hazard | 22.67 ± 21.87 | 16.46 ± 15.78 | 16.46 ± 15.78 | 39.14 ± 21.13 |
| closed loop + sweep fallback (post-hoc ablation) | oracle | 22.67 ± 21.87 | 3.26 ± 5.64 | 3.26 ± 5.64 | 25.93 ± 17.19 |
| closed loop + sweep fallback (post-hoc ablation) | centralized | 22.67 ± 21.87 | 3.26 ± 5.64 | 3.26 ± 5.64 | 25.93 ± 17.19 |
| closed loop + sweep fallback (post-hoc ablation) | local_only | 22.67 ± 21.87 | 3.99 ± 5.12 | 3.99 ± 5.12 | 26.66 ± 18.38 |
| closed loop + sweep fallback (post-hoc ablation) | fedavg | 22.67 ± 21.87 | 3.26 ± 5.64 | 3.26 ± 5.64 | 25.93 ± 17.19 |
| closed loop + sweep fallback (post-hoc ablation) | fedavg_ft | 22.67 ± 21.87 | 10.43 ± 14.47 | 10.43 ± 14.47 | 33.10 ± 9.85 |
| closed loop + sweep fallback (post-hoc ablation) | occupancy_only | 22.67 ± 21.87 | 3.26 ± 5.64 | 3.26 ± 5.64 | 25.93 ± 17.19 |
| closed loop + sweep fallback (post-hoc ablation) | hazard | 22.67 ± 21.87 | 3.26 ± 5.64 | 3.26 ± 5.64 | 25.93 ± 17.19 |

## 3. Sign robustness across the variants (regret difference A − B; negative = A better)

| loop | comparison | outcome | default mean ± sd over seeds | holds in all variants | variants disagreeing |
|---|---|---|---|---|---|
| priority | fedavg_vs_local_only | untreated 24 h | +14.543 ± 13.464 | yes | 0 |
| priority | fedavg_vs_local_only | untreated 72 h | +14.543 ± 13.464 | yes | 0 |
| priority | fedavg_vs_local_only | restricted mean 24 h (min) | +256.057 ± 221.397 | yes | 0 |
| priority | fedavg_vs_local_only | restricted mean 72 h (min) | +894.353 ± 790.673 | yes | 0 |
| priority | fedavg_vs_centralized | untreated 24 h | +9.725 ± 10.662 | yes | 0 |
| priority | fedavg_vs_centralized | untreated 72 h | +9.725 ± 10.662 | yes | 0 |
| priority | fedavg_vs_centralized | restricted mean 24 h (min) | +168.529 ± 154.993 | yes | 0 |
| priority | fedavg_vs_centralized | restricted mean 72 h (min) | +588.675 ± 589.333 | yes | 0 |
| priority | fedavg_ft_vs_local_only | untreated 24 h | +6.832 ± 10.290 | no | 6 |
| priority | fedavg_ft_vs_local_only | untreated 72 h | +6.832 ± 10.290 | no | 6 |
| priority | fedavg_ft_vs_local_only | restricted mean 24 h (min) | +104.683 ± 160.468 | no | 6 |
| priority | fedavg_ft_vs_local_only | restricted mean 72 h (min) | +396.683 ± 597.471 | no | 6 |
| priority | fedavg_ft_vs_centralized | untreated 24 h | +2.013 ± 9.292 | no | 9 |
| priority | fedavg_ft_vs_centralized | untreated 72 h | +2.013 ± 9.292 | no | 9 |
| priority | fedavg_ft_vs_centralized | restricted mean 24 h (min) | +17.154 ± 150.496 | no | 9 |
| priority | fedavg_ft_vs_centralized | restricted mean 72 h (min) | +91.005 ± 555.072 | no | 9 |
| priority | fedavg_ft_vs_fedavg | untreated 24 h | -7.712 ± 4.855 | yes | 0 |
| priority | fedavg_ft_vs_fedavg | untreated 72 h | -7.712 ± 4.855 | yes | 0 |
| priority | fedavg_ft_vs_fedavg | restricted mean 24 h (min) | -151.374 ± 101.356 | yes | 0 |
| priority | fedavg_ft_vs_fedavg | restricted mean 72 h (min) | -497.670 ± 331.776 | yes | 0 |
| priority | local_only_vs_centralized | untreated 24 h | -4.818 ± 4.974 | yes | 0 |
| priority | local_only_vs_centralized | untreated 72 h | -4.818 ± 4.974 | yes | 0 |
| priority | local_only_vs_centralized | restricted mean 24 h (min) | -87.528 ± 108.046 | yes | 0 |
| priority | local_only_vs_centralized | restricted mean 72 h (min) | -305.678 ± 345.104 | yes | 0 |
| priority | centralized_vs_hazard | untreated 24 h | -22.323 ± 14.929 | yes | 0 |
| priority | centralized_vs_hazard | untreated 72 h | -22.323 ± 14.929 | yes | 0 |
| priority | centralized_vs_hazard | restricted mean 24 h (min) | -428.725 ± 206.650 | yes | 0 |
| priority | centralized_vs_hazard | restricted mean 72 h (min) | -1420.258 ± 784.347 | yes | 0 |
| priority | local_only_vs_hazard | untreated 24 h | -27.142 ± 17.595 | yes | 0 |
| priority | local_only_vs_hazard | untreated 72 h | -27.142 ± 17.595 | yes | 0 |
| priority | local_only_vs_hazard | restricted mean 24 h (min) | -516.254 ± 273.857 | yes | 0 |
| priority | local_only_vs_hazard | restricted mean 72 h (min) | -1725.936 ± 983.993 | yes | 0 |
| priority | fedavg_vs_hazard | untreated 24 h | -12.598 ± 4.271 | yes | 0 |
| priority | fedavg_vs_hazard | untreated 72 h | -12.598 ± 4.271 | yes | 0 |
| priority | fedavg_vs_hazard | restricted mean 24 h (min) | -260.197 ± 53.194 | yes | 0 |
| priority | fedavg_vs_hazard | restricted mean 72 h (min) | -831.583 ± 197.497 | yes | 0 |
| priority | fedavg_ft_vs_hazard | untreated 24 h | -20.310 ± 7.999 | yes | 0 |
| priority | fedavg_ft_vs_hazard | untreated 72 h | -20.310 ± 7.999 | yes | 0 |
| priority | fedavg_ft_vs_hazard | restricted mean 24 h (min) | -411.571 ± 140.369 | yes | 0 |
| priority | fedavg_ft_vs_hazard | restricted mean 72 h (min) | -1329.253 ± 469.417 | yes | 0 |
| priority | centralized_vs_occupancy_only | untreated 24 h | -17.750 ± 14.145 | yes | 0 |
| priority | centralized_vs_occupancy_only | untreated 72 h | -17.750 ± 14.145 | yes | 0 |
| priority | centralized_vs_occupancy_only | restricted mean 24 h (min) | -331.066 ± 199.091 | yes | 0 |
| priority | centralized_vs_occupancy_only | restricted mean 72 h (min) | -1112.820 ± 755.878 | yes | 0 |
| priority | local_only_vs_occupancy_only | untreated 24 h | -22.568 ± 16.652 | yes | 0 |
| priority | local_only_vs_occupancy_only | untreated 72 h | -22.568 ± 16.652 | yes | 0 |
| priority | local_only_vs_occupancy_only | restricted mean 24 h (min) | -418.594 ± 259.449 | yes | 0 |
| priority | local_only_vs_occupancy_only | restricted mean 72 h (min) | -1418.498 ± 938.058 | yes | 0 |
| priority | fedavg_vs_occupancy_only | untreated 24 h | -8.025 ± 3.507 | yes | 0 |
| priority | fedavg_vs_occupancy_only | untreated 72 h | -8.025 ± 3.507 | yes | 0 |
| priority | fedavg_vs_occupancy_only | restricted mean 24 h (min) | -162.537 ± 44.369 | yes | 0 |
| priority | fedavg_vs_occupancy_only | restricted mean 72 h (min) | -524.145 ± 167.682 | yes | 0 |
| priority | fedavg_ft_vs_occupancy_only | untreated 24 h | -15.737 ± 6.958 | yes | 0 |
| priority | fedavg_ft_vs_occupancy_only | untreated 72 h | -15.737 ± 6.958 | yes | 0 |
| priority | fedavg_ft_vs_occupancy_only | restricted mean 24 h (min) | -313.911 ± 120.435 | yes | 0 |
| priority | fedavg_ft_vs_occupancy_only | restricted mean 72 h (min) | -1021.815 ± 408.365 | yes | 0 |
| priority | hazard_vs_occupancy_only | untreated 24 h | +4.573 ± 1.051 | no | 1: inundation_distance_factor_x2 |
| priority | hazard_vs_occupancy_only | untreated 72 h | +4.573 ± 1.051 | no | 1: inundation_distance_factor_x2 |
| priority | hazard_vs_occupancy_only | restricted mean 24 h (min) | +97.659 ± 21.418 | no | 1: inundation_distance_factor_x2 |
| priority | hazard_vs_occupancy_only | restricted mean 72 h (min) | +307.438 ± 64.460 | no | 1: inundation_distance_factor_x2 |
| closed | fedavg_vs_local_only | untreated 24 h | -0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_vs_local_only | untreated 72 h | -0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_vs_local_only | restricted mean 24 h (min) | -15.945 ± 28.130 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_vs_local_only | restricted mean 72 h (min) | -51.331 ± 89.416 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_vs_centralized | untreated 24 h | -0.073 ± 0.065 | no | 2: bed_fraction_x0.5, beds_default_x0.5 |
| closed | fedavg_vs_centralized | untreated 72 h | -0.073 ± 0.065 | no | 2: bed_fraction_x0.5, beds_default_x0.5 |
| closed | fedavg_vs_centralized | restricted mean 24 h (min) | +0.420 ± 3.309 | no | 7 |
| closed | fedavg_vs_centralized | restricted mean 72 h (min) | -3.098 ± 6.414 | no | 5 |
| closed | fedavg_ft_vs_local_only | untreated 24 h | +6.442 ± 9.854 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed | fedavg_ft_vs_local_only | untreated 72 h | +6.442 ± 9.854 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed | fedavg_ft_vs_local_only | restricted mean 24 h (min) | +97.660 ± 152.898 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed | fedavg_ft_vs_local_only | restricted mean 72 h (min) | +375.225 ± 576.058 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed | fedavg_ft_vs_centralized | untreated 24 h | +7.100 ± 8.898 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_ft_vs_centralized | untreated 72 h | +7.100 ± 8.898 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_ft_vs_centralized | restricted mean 24 h (min) | +114.025 ± 127.960 | no | 1: zone_cell_m_x2 |
| closed | fedavg_ft_vs_centralized | restricted mean 72 h (min) | +423.458 ± 503.705 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_ft_vs_fedavg | untreated 24 h | +7.173 ± 8.931 | yes | 0 |
| closed | fedavg_ft_vs_fedavg | untreated 72 h | +7.173 ± 8.931 | yes | 0 |
| closed | fedavg_ft_vs_fedavg | restricted mean 24 h (min) | +113.605 ± 130.287 | no | 4: bed_fraction_x0.5, beds_default_x0.5, closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_ft_vs_fedavg | restricted mean 72 h (min) | +426.556 ± 507.652 | no | 1: zone_cell_m_x2 |
| closed | local_only_vs_centralized | untreated 24 h | +0.658 ± 1.331 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_centralized | untreated 72 h | +0.658 ± 1.331 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_centralized | restricted mean 24 h (min) | +16.365 ± 31.428 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_centralized | restricted mean 72 h (min) | +48.234 ± 95.765 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | centralized_vs_hazard | untreated 24 h | -13.135 ± 17.223 | yes | 0 |
| closed | centralized_vs_hazard | untreated 72 h | -13.135 ± 17.223 | yes | 0 |
| closed | centralized_vs_hazard | restricted mean 24 h (min) | -282.933 ± 378.966 | yes | 0 |
| closed | centralized_vs_hazard | restricted mean 72 h (min) | -906.335 ± 1204.572 | yes | 0 |
| closed | local_only_vs_hazard | untreated 24 h | -12.477 ± 18.035 | yes | 0 |
| closed | local_only_vs_hazard | untreated 72 h | -12.477 ± 18.035 | yes | 0 |
| closed | local_only_vs_hazard | restricted mean 24 h (min) | -266.568 ± 397.852 | yes | 0 |
| closed | local_only_vs_hazard | restricted mean 72 h (min) | -858.102 ± 1262.267 | yes | 0 |
| closed | fedavg_vs_hazard | untreated 24 h | -13.208 ± 17.272 | yes | 0 |
| closed | fedavg_vs_hazard | untreated 72 h | -13.208 ± 17.272 | yes | 0 |
| closed | fedavg_vs_hazard | restricted mean 24 h (min) | -282.513 ± 381.071 | yes | 0 |
| closed | fedavg_vs_hazard | restricted mean 72 h (min) | -909.433 ± 1208.970 | yes | 0 |
| closed | fedavg_ft_vs_hazard | untreated 24 h | -6.035 ± 20.858 | yes | 0 |
| closed | fedavg_ft_vs_hazard | untreated 72 h | -6.035 ± 20.858 | yes | 0 |
| closed | fedavg_ft_vs_hazard | restricted mean 24 h (min) | -168.908 ± 413.526 | yes | 0 |
| closed | fedavg_ft_vs_hazard | restricted mean 72 h (min) | -482.877 ± 1377.402 | yes | 0 |
| closed | centralized_vs_occupancy_only | untreated 24 h | +0.073 ± 0.065 | no | 2: bed_fraction_x0.5, beds_default_x0.5 |
| closed | centralized_vs_occupancy_only | untreated 72 h | +0.073 ± 0.065 | no | 2: bed_fraction_x0.5, beds_default_x0.5 |
| closed | centralized_vs_occupancy_only | restricted mean 24 h (min) | -2.562 ± 2.004 | no | 4: casualty_rate_factor_x0.5, closure_radius_m_x2, occupancy_factor_x0.5, zone_cell_m_x0.5 |
| closed | centralized_vs_occupancy_only | restricted mean 72 h (min) | +0.955 ± 5.118 | no | 9 |
| closed | local_only_vs_occupancy_only | untreated 24 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_occupancy_only | untreated 72 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_occupancy_only | restricted mean 24 h (min) | +13.803 ± 29.453 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | local_only_vs_occupancy_only | restricted mean 72 h (min) | +49.189 ± 90.740 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | fedavg_vs_occupancy_only | untreated 24 h | +0.000 ± 0.000 | no | 0 |
| closed | fedavg_vs_occupancy_only | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed | fedavg_vs_occupancy_only | restricted mean 24 h (min) | -2.142 ± 1.325 | no | 2: on_scene_min_x2, speed_factor_x2 |
| closed | fedavg_vs_occupancy_only | restricted mean 72 h (min) | -2.142 ± 1.325 | no | 2: on_scene_min_x2, speed_factor_x2 |
| closed | fedavg_ft_vs_occupancy_only | untreated 24 h | +7.173 ± 8.931 | yes | 0 |
| closed | fedavg_ft_vs_occupancy_only | untreated 72 h | +7.173 ± 8.931 | yes | 0 |
| closed | fedavg_ft_vs_occupancy_only | restricted mean 24 h (min) | +111.463 ± 129.233 | no | 6 |
| closed | fedavg_ft_vs_occupancy_only | restricted mean 72 h (min) | +424.413 ± 506.653 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed | hazard_vs_occupancy_only | untreated 24 h | +13.208 ± 17.272 | yes | 0 |
| closed | hazard_vs_occupancy_only | untreated 72 h | +13.208 ± 17.272 | yes | 0 |
| closed | hazard_vs_occupancy_only | restricted mean 24 h (min) | +280.371 ± 380.370 | yes | 0 |
| closed | hazard_vs_occupancy_only | restricted mean 72 h (min) | +907.290 ± 1208.255 | yes | 0 |
| closed_sweep | fedavg_vs_local_only | untreated 24 h | -0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_local_only | untreated 72 h | -0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_local_only | restricted mean 24 h (min) | -15.945 ± 28.130 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_local_only | restricted mean 72 h (min) | -51.331 ± 89.416 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_centralized | untreated 24 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_centralized | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_centralized | restricted mean 24 h (min) | +1.720 ± 2.172 | yes | 0 |
| closed_sweep | fedavg_vs_centralized | restricted mean 72 h (min) | +1.720 ± 2.172 | yes | 0 |
| closed_sweep | fedavg_ft_vs_local_only | untreated 24 h | +6.442 ± 9.854 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed_sweep | fedavg_ft_vs_local_only | untreated 72 h | +6.442 ± 9.854 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed_sweep | fedavg_ft_vs_local_only | restricted mean 24 h (min) | +97.660 ± 152.898 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed_sweep | fedavg_ft_vs_local_only | restricted mean 72 h (min) | +375.225 ± 576.058 | no | 4: bed_fraction_x0.5, beds_default_x0.5, casualty_rate_factor_x2, occupancy_factor_x2 |
| closed_sweep | fedavg_ft_vs_centralized | untreated 24 h | +7.173 ± 8.931 | yes | 0 |
| closed_sweep | fedavg_ft_vs_centralized | untreated 72 h | +7.173 ± 8.931 | yes | 0 |
| closed_sweep | fedavg_ft_vs_centralized | restricted mean 24 h (min) | +115.325 ± 128.507 | no | 1: zone_cell_m_x2 |
| closed_sweep | fedavg_ft_vs_centralized | restricted mean 72 h (min) | +428.276 ± 505.957 | yes | 0 |
| closed_sweep | fedavg_ft_vs_fedavg | untreated 24 h | +7.173 ± 8.931 | yes | 0 |
| closed_sweep | fedavg_ft_vs_fedavg | untreated 72 h | +7.173 ± 8.931 | yes | 0 |
| closed_sweep | fedavg_ft_vs_fedavg | restricted mean 24 h (min) | +113.605 ± 130.287 | no | 4: bed_fraction_x0.5, beds_default_x0.5, closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_ft_vs_fedavg | restricted mean 72 h (min) | +426.556 ± 507.652 | no | 1: zone_cell_m_x2 |
| closed_sweep | local_only_vs_centralized | untreated 24 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_centralized | untreated 72 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_centralized | restricted mean 24 h (min) | +17.665 ± 30.293 | no | 1: zone_cell_m_x2 |
| closed_sweep | local_only_vs_centralized | restricted mean 72 h (min) | +53.051 ± 91.582 | no | 1: zone_cell_m_x2 |
| closed_sweep | centralized_vs_hazard | untreated 24 h | -0.002 ± 0.003 | no | 23 |
| closed_sweep | centralized_vs_hazard | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | centralized_vs_hazard | restricted mean 24 h (min) | -8.130 ± 12.537 | yes | 0 |
| closed_sweep | centralized_vs_hazard | restricted mean 72 h (min) | -8.130 ± 12.537 | yes | 0 |
| closed_sweep | local_only_vs_hazard | untreated 24 h | +0.730 ± 1.269 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_hazard | untreated 72 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_hazard | restricted mean 24 h (min) | +9.535 ± 38.728 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_hazard | restricted mean 72 h (min) | +44.921 ± 99.219 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_hazard | untreated 24 h | -0.002 ± 0.003 | no | 23 |
| closed_sweep | fedavg_vs_hazard | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_hazard | restricted mean 24 h (min) | -6.411 ± 14.006 | no | 1: zone_cell_m_x0.5 |
| closed_sweep | fedavg_vs_hazard | restricted mean 72 h (min) | -6.411 ± 14.006 | no | 1: zone_cell_m_x0.5 |
| closed_sweep | fedavg_ft_vs_hazard | untreated 24 h | +7.172 ± 8.928 | yes | 0 |
| closed_sweep | fedavg_ft_vs_hazard | untreated 72 h | +7.173 ± 8.931 | yes | 0 |
| closed_sweep | fedavg_ft_vs_hazard | restricted mean 24 h (min) | +107.194 ± 116.492 | no | 6 |
| closed_sweep | fedavg_ft_vs_hazard | restricted mean 72 h (min) | +420.145 ± 493.712 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | centralized_vs_occupancy_only | untreated 24 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | centralized_vs_occupancy_only | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | centralized_vs_occupancy_only | restricted mean 24 h (min) | -3.862 ± 0.851 | yes | 0 |
| closed_sweep | centralized_vs_occupancy_only | restricted mean 72 h (min) | -3.862 ± 0.851 | yes | 0 |
| closed_sweep | local_only_vs_occupancy_only | untreated 24 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_occupancy_only | untreated 72 h | +0.732 ± 1.267 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_occupancy_only | restricted mean 24 h (min) | +13.803 ± 29.453 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | local_only_vs_occupancy_only | restricted mean 72 h (min) | +49.189 ± 90.740 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | fedavg_vs_occupancy_only | untreated 24 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_occupancy_only | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | fedavg_vs_occupancy_only | restricted mean 24 h (min) | -2.142 ± 1.325 | no | 2: on_scene_min_x2, speed_factor_x2 |
| closed_sweep | fedavg_vs_occupancy_only | restricted mean 72 h (min) | -2.142 ± 1.325 | no | 2: on_scene_min_x2, speed_factor_x2 |
| closed_sweep | fedavg_ft_vs_occupancy_only | untreated 24 h | +7.173 ± 8.931 | yes | 0 |
| closed_sweep | fedavg_ft_vs_occupancy_only | untreated 72 h | +7.173 ± 8.931 | yes | 0 |
| closed_sweep | fedavg_ft_vs_occupancy_only | restricted mean 24 h (min) | +111.463 ± 129.233 | no | 6 |
| closed_sweep | fedavg_ft_vs_occupancy_only | restricted mean 72 h (min) | +424.414 ± 506.653 | no | 2: closure_radius_m_x0.5, zone_cell_m_x2 |
| closed_sweep | hazard_vs_occupancy_only | untreated 24 h | +0.002 ± 0.003 | no | 23 |
| closed_sweep | hazard_vs_occupancy_only | untreated 72 h | +0.000 ± 0.000 | no | 0 |
| closed_sweep | hazard_vs_occupancy_only | restricted mean 24 h (min) | +4.268 ± 13.129 | no | 5 |
| closed_sweep | hazard_vs_occupancy_only | restricted mean 72 h (min) | +4.268 ± 13.129 | no | 5 |

## 4. Per-seed region and hazard-prior statistics

| seed | tiles | buildings | true states (none/minor/major/destroyed) | major+destroyed | tiles with major+destroyed | zones | unreachable place pairs (true graph) | median coast distance m: all / major+destroyed / no damage | major+destroyed with a runup ≤ 5 km | major+destroyed beyond L | depth > 0: major+destroyed / no damage | hazard AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 18 | 5,749 | [5405, 0, 42, 302] | 344 | 14 | 41 | 378 | 800 / 87 / 823 | 77.9% | 30.5% | 69.5% / 5.9% | 0.832 |
| 1 | 15 | 7,486 | [6342, 0, 117, 1027] | 1,144 | 12 | 30 | 508 | 1,115 / 8,201 / 1,051 | 12.8% | 88.7% | 11.3% / 4.2% | 0.538 |
| 2 | 16 | 4,115 | [3757, 0, 48, 310] | 358 | 13 | 24 | 364 | 951 / 68 / 982 | 100.0% | 29.6% | 70.4% / 1.9% | 0.847 |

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
