# ECE 563 Benchmark Summary Tables

## 1. Multi-Seed Falsification Benchmark (Baseline PPO)

| Scenario | Solver | Falsif. Rate | Coll. Seed Rate | 1st Viol. Iter | 1st Coll. Iter | Mean Min $\rho_{\text{safe}}$ (m) | Best Min $\rho_{\text{safe}}$ (m) | Mean Eval (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Scenario_A_CutIn | Uniform Random Search | 100% | 0% | 1.8 ± 1.2 | N/A | -18.87 ± 0.83 | -19.58 | 0.072 |
| Scenario_A_CutIn | CMA-ES Global Search | 100% | 0% | 1.4 ± 0.5 | N/A | -20.80 ± 0.65 | -21.39 | 0.063 |
| Scenario_A_CutIn | Bayesian Opt. (GP-LCB) | 100% | 0% | 1.8 ± 1.2 | N/A | -21.51 ± 0.01 | -21.53 | 0.188 |
| Scenario_B_EmergencyBraking | Uniform Random Search | 100% | 100% | 3.2 ± 2.0 | 12.2 ± 9.4 | -16.26 ± 0.46 | -16.78 | 0.061 |
| Scenario_B_EmergencyBraking | CMA-ES Global Search | 100% | 100% | 3.0 ± 1.8 | 5.6 ± 2.9 | -18.78 ± 0.56 | -19.60 | 0.057 |
| Scenario_B_EmergencyBraking | Bayesian Opt. (GP-LCB) | 100% | 100% | 3.2 ± 2.0 | 6.6 ± 2.1 | -19.95 ± 0.00 | -19.95 | 0.158 |
| Scenario_C_LowFrictionSplitMu | Uniform Random Search | 100% | 80% | 3.2 ± 2.0 | 7.5 ± 6.3 | -14.70 ± 0.64 | -15.79 | 0.061 |
| Scenario_C_LowFrictionSplitMu | CMA-ES Global Search | 100% | 100% | 3.6 ± 1.5 | 11.6 ± 4.7 | -17.11 ± 0.55 | -17.87 | 0.061 |
| Scenario_C_LowFrictionSplitMu | Bayesian Opt. (GP-LCB) | 100% | 100% | 3.2 ± 2.0 | 6.0 ± 3.0 | -17.92 ± 0.09 | -18.05 | 0.200 |

## 2. Vectorized STLMonitor & LTLMonitor Runtime Latency

Evaluated over 500 runs on a 161-step trajectory (`dt = 0.05 s`).

| Monitor Method | Mean (ms) | Median (ms) | P95 (ms) | Max (ms) |
|---|---:|---:|---:|---:|
| `STL eval_safety` | 0.0180 | 0.0160 | 0.0290 | 0.0871 |
| `STL eval_nonsafety` | 0.1922 | 0.1689 | 0.3374 | 0.5942 |
| `LTL eval_all` | 0.0782 | 0.0670 | 0.1424 | 0.2711 |
| `Unified eval_composite` | 0.3019 | 0.2602 | 0.5674 | 1.5591 |

## 3. Safety vs. Non-Safety STL & LTL Specification Profile (3 Core Specs)

| Scenario | Safety LTL | Progress LTL | Comfort LTL | Safe-but-NonSafety-Fail | Mean $\rho_{\text{ns}}$ |
|---|---:|---:|---:|---:|---:|
| Scenario_A_CutIn | 30.0% | 35.0% | 100.0% | 18.3% | 0.18 |
| Scenario_B_EmergencyBraking | 61.7% | 100.0% | 100.0% | 0.0% | 1.11 |
| Scenario_C_LowFrictionSplitMu | 71.7% | 100.0% | 100.0% | 0.0% | 1.00 |

## 4. Quantitative STL vs. Qualitative Boolean LTL Falsification (GP-LCB)

| Scenario | Spec Class | Guidance | Mean Worst True $\rho$ | Best True $\rho$ | Falsif. Rate |
|---|---|---|---:|---:|---:|
| Scenario_A_CutIn | Safety | Quantitative STL | -21.51 ± 0.01 | -21.53 | 100% |
| Scenario_A_CutIn | Safety | Boolean LTLf | -10.44 ± 5.08 | -14.55 | 100% |
| Scenario_A_CutIn | Non-Safety | Quantitative STL | -3.18 ± 0.03 | -3.20 | 100% |
| Scenario_A_CutIn | Non-Safety | Boolean LTLf | -0.78 ± 2.06 | -2.29 | 100% |
| Scenario_B_EmergencyBraking | Safety | Quantitative STL | -19.95 ± 0.00 | -19.95 | 100% |
| Scenario_B_EmergencyBraking | Safety | Boolean LTLf | -8.18 ± 3.25 | -12.52 | 100% |
| Scenario_B_EmergencyBraking | Non-Safety | Quantitative STL | -0.60 ± 0.00 | -0.60 | 100% |
| Scenario_B_EmergencyBraking | Non-Safety | Boolean LTLf | 1.11 ± 0.18 | 0.86 | 0% |
| Scenario_C_LowFrictionSplitMu | Safety | Quantitative STL | -17.97 ± 0.08 | -18.05 | 100% |
| Scenario_C_LowFrictionSplitMu | Safety | Boolean LTLf | -9.09 ± 4.06 | -14.09 | 100% |
| Scenario_C_LowFrictionSplitMu | Non-Safety | Quantitative STL | -0.50 ± 0.00 | -0.50 | 100% |
| Scenario_C_LowFrictionSplitMu | Non-Safety | Boolean LTLf | 1.05 ± 0.31 | 0.61 | 0% |

## 5. Baseline PPO vs. STL-Retrained PPO (100-Sample Monte Carlo Stress Test)

| Scenario | Policy | Safety Viol. | Non-Safety Viol. | Coll. Rate | Mean $\rho_{\text{safe}}$ | Mean $\rho_{\text{ns}}$ | LTL All-NS Sat. |
|---|---|---:|---:|---:|---:|---:|---:|
| Scenario_A_CutIn | Baseline PPO | 68.0% | 46.0% | 0.0% | -4.91 ± 7.63 | -0.02 ± 1.89 | 28.0% |
| Scenario_A_CutIn | STL-Retrained PPO | 44.0% | 43.0% | 0.0% | 1.32 ± 7.19 | 0.15 ± 0.90 | 31.0% |
| Scenario_B_EmergencyBraking | Baseline PPO | 37.0% | 1.0% | 15.0% | 0.66 ± 9.76 | 1.08 ± 0.31 | 100.0% |
| Scenario_B_EmergencyBraking | STL-Retrained PPO | 0.0% | 79.0% | 0.0% | 7.27 ± 4.04 | -0.07 ± 0.24 | 21.0% |
| Scenario_C_LowFrictionSplitMu | Baseline PPO | 28.0% | 1.0% | 10.0% | 2.76 ± 8.73 | 0.96 ± 0.40 | 100.0% |
| Scenario_C_LowFrictionSplitMu | STL-Retrained PPO | 0.0% | 73.0% | 0.0% | 7.27 ± 4.04 | -0.04 ± 0.25 | 27.0% |
