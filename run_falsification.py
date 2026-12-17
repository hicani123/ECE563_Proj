"""
Adversarial Falsification Benchmarking Suite across 3 Automotive Traffic Scenarios
ECE 563: Hybrid Control Systems

Compares 3 black-box falsification solvers across multiple random seeds:
  1. Uniform Random Search
  2. CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
  3. Bayesian Optimization with GP-LCB (Lower Confidence Bound)

Also benchmarks pure-NumPy STLMonitor runtime latency (< 1 ms verification).
"""

import json
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from ppo_network import ActorCritic, load_policy
from highway_driving_env import HighwayDrivingEnv
from adversarial_engine import DisturbanceDomain, FalsificationEngine, FalsificationResult
from paths import CHECKPOINT_DIR, RESULTS_DIR
from robustness import STLMonitor

N_ITERATIONS = 40
SEEDS = [42, 43, 44, 45, 46]


def build_scenarios() -> Dict[str, DisturbanceDomain]:
    """
    Three traffic scenarios. Every domain must start from a safe state (rho_safe(0) > 0) so a
    counterexample reflects a dynamic controller failure, not a bad initial condition; this is
    verified with ``assert_initially_safe`` before each benchmark.

    d_init is the initial centre-to-centre distance to the lead (bumper gap = d_init - 4.5). With
    the ego at 20 m/s the in-lane spec needs a gap >= 1.2*20 + 5 = 29 m, i.e. d_init >= 33.5.
    """
    return {
        "Scenario_A_CutIn": DisturbanceDomain({
            "t_cut_in": (1.0, 4.0),
            "duration_cut_in": (1.5, 3.0),
            "d_init": (15.0, 40.0),
            "v0_lead": (16.0, 22.0),
            "y_target": (-0.3, 0.3)
        }, fixed={"y0_lead": 3.5}),
        "Scenario_B_EmergencyBraking": DisturbanceDomain({
            "t_brake": (1.0, 3.5),
            "a_brake": (-7.0, -2.5),
            "d_init": (34.0, 48.0),
            "v0_lead": (20.0, 24.0)
        }),
        "Scenario_C_LowFrictionSplitMu": DisturbanceDomain({
            "t_brake": (1.2, 3.8),
            "a_brake": (-6.5, -2.5),
            "d_init": (34.0, 48.0),
            "mu_road": (0.35, 0.70)
        })
    }


def find_checkpoint(preferred: str = "best_ppo_model.pt"):
    candidates = [CHECKPOINT_DIR / preferred, CHECKPOINT_DIR / "best_ppo_model.pt", CHECKPOINT_DIR / "final_ppo_model.pt"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No checkpoint found (looked for {[str(p) for p in candidates]}). Train the policy first: "
        f"python train_ppo.py")


def aggregate_method_runs(runs: List[FalsificationResult], domain: DisturbanceDomain) -> Dict[str, Any]:
    """Aggregate multi-seed FalsificationResult objects into summary statistics + per-seed records."""
    run_dicts = [r.to_json_dict(domain) for r in runs]
    running_bests = np.array([np.minimum.accumulate(r.robustness_history) for r in runs], dtype=np.float64)

    min_rhos = np.array([r.min_robustness for r in runs], dtype=np.float64)
    n_viols = np.array([sum(c < 0 for c in r.robustness_history) for r in runs], dtype=np.float64)
    n_colls = np.array([sum(r.collision_history) for r in runs], dtype=np.float64)
    eval_times = np.array([float(np.mean(r.eval_times)) if r.eval_times else 0.0 for r in runs], dtype=np.float64)

    viol_iters = [r.first_violation_iter for r in runs if r.first_violation_iter > 0]
    coll_iters = [r.first_collision_iter for r in runs if r.first_collision_iter > 0]

    worst_idx = int(np.argmin(min_rhos))
    worst_dict = run_dicts[worst_idx]

    return {
        "n_seeds": len(runs),
        "n_iterations": len(runs[0].robustness_history) if runs else 0,
        "falsification_rate": float(np.mean([r.falsified for r in runs])),
        "collision_seed_rate": float(np.mean([r.first_collision_iter > 0 for r in runs])),
        "mean_first_violation_iter": float(np.mean(viol_iters)) if viol_iters else -1.0,
        "std_first_violation_iter": float(np.std(viol_iters)) if viol_iters else 0.0,
        "mean_first_collision_iter": float(np.mean(coll_iters)) if coll_iters else -1.0,
        "std_first_collision_iter": float(np.std(coll_iters)) if coll_iters else 0.0,
        "mean_n_violations": float(np.mean(n_viols)),
        "std_n_violations": float(np.std(n_viols)),
        "mean_n_collisions": float(np.mean(n_colls)),
        "std_n_collisions": float(np.std(n_colls)),
        "mean_min_robustness": float(np.mean(min_rhos)),
        "std_min_robustness": float(np.std(min_rhos)),
        "min_robustness": float(np.min(min_rhos)),
        "mean_eval_time": float(np.mean(eval_times)),
        "mean_running_best": running_bests.mean(axis=0).tolist(),
        "std_running_best": running_bests.std(axis=0).tolist(),
        "best_theta": worst_dict["best_theta"],
        "worst_stats": worst_dict["worst_stats"],
        "robustness_history": worst_dict["robustness_history"],
        "seeds": run_dicts,
    }


def benchmark_policy(policy: ActorCritic,
                     seeds: List[int] = SEEDS,
                     n_iterations: int = N_ITERATIONS,
                     objective: str = "safety") -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run all 3 falsification methods across all 3 scenarios and all seeds."""
    env = HighwayDrivingEnv(dt=0.05, episode_duration=8.0, v_des=22.0)
    all_results: Dict[str, Any] = {}
    trajectories_to_save: Dict[str, np.ndarray] = {}

    for sc_name, domain in build_scenarios().items():
        print(f"\n======================================================================")
        print(f"  BENCHMARK: {sc_name} [objective={objective}] ({len(seeds)} seeds x {n_iterations} iters)")
        print(f"======================================================================")
        check_engine = FalsificationEngine(env, policy, domain, objective="safety", seed=seeds[0])
        rho0 = check_engine.assert_initially_safe()
        print(f"Initial-state check passed: min rho_safe(t=0) = {rho0:.2f} > 0")

        method_runs: Dict[str, List[FalsificationResult]] = {
            "Uniform_Random": [],
            "CMA_ES": [],
            "Bayesian_Optimization_LCB": [],
        }

        for seed in seeds:
            print(f"\n  [Seed {seed}]")
            engine = FalsificationEngine(env, policy, domain, objective=objective, seed=seed)
            method_runs["Uniform_Random"].append(engine.run_random_search(n_iterations=n_iterations))
            method_runs["CMA_ES"].append(engine.run_cma_es(n_iterations=n_iterations))
            method_runs["Bayesian_Optimization_LCB"].append(
                engine.run_bayesian_optimization(n_iterations=n_iterations, n_init=8, kappa=2.0)
            )

        all_results[sc_name] = {
            m_name: aggregate_method_runs(runs, domain)
            for m_name, runs in method_runs.items()
        }

        all_flat = [r for runs in method_runs.values() for r in runs]
        worst_res = min(all_flat, key=lambda r: r.min_robustness)
        if worst_res.worst_trajectory is not None:
            t_obj = worst_res.worst_trajectory
            trajectories_to_save[f"{sc_name}_time"] = t_obj.time
            for sig_name, sig_arr in t_obj.signals.items():
                trajectories_to_save[f"{sc_name}_{sig_name}"] = sig_arr

    return all_results, trajectories_to_save


def benchmark_stl_vs_ltl_and_nonsafety(policy: ActorCritic,
                                       seeds: List[int] = SEEDS[:3],
                                       n_iterations: int = 30,
                                       mc_samples: int = 60) -> Dict[str, Any]:
    """
    Integrates STL and LTL analysis with a focus on non-safety specifications:
      1. Multi-spec Safety vs. Non-Safety Monte Carlo profile (STL robustness + LTLf satisfaction +
         "hidden non-safety failures" where safety holds but a non-safety property fails).
      2. Direct comparison of Quantitative STL vs. Qualitative Boolean LTL falsification
         (GP-LCB on safety and non-safety objectives), measuring true STL violation depth achieved
         by each guidance signal.
    """
    env = HighwayDrivingEnv(dt=0.05, episode_duration=8.0, v_des=22.0)
    scenarios = build_scenarios()
    monitor = STLMonitor(tau_headway=env.tau_headway, d_min=env.d_min, v_des=env.v_des)

    report: Dict[str, Any] = {
        "specs": monitor.ltl_monitor.describe_specs(),
        "scenarios": {},
    }

    for sc_name, domain in scenarios.items():
        print(f"\n--- STL + LTL Non-Safety Analysis: {sc_name} ---")
        mc_engine = FalsificationEngine(env, policy, domain, objective="safety", seed=123)
        rng = np.random.default_rng(123)
        records = []
        for _ in range(mc_samples):
            theta = domain.sample_uniform(rng)
            _, ev, _ = mc_engine.simulate_and_evaluate(theta)
            records.append(ev)

        def mean_key(k: str) -> float:
            return float(np.mean([float(r[k]) for r in records]))

        def min_key(k: str) -> float:
            return float(np.min([float(r[k]) for r in records]))

        safe_but_ns_fail = float(np.mean([
            (not r["is_unsafe"]) and r["is_nonsafety_violated"] for r in records
        ]))

        profile = {
            "n_samples": mc_samples,
            "stl_mean": {
                "safety": mean_key("rho_safe"),
                "progress": mean_key("rho_progress"),
                "comfort": mean_key("rho_comfort"),
                "nonsafety": mean_key("rho_nonsafety"),
                "composite": mean_key("rho_total"),
            },
            "stl_min": {
                "safety": min_key("rho_safe"),
                "progress": min_key("rho_progress"),
                "comfort": min_key("rho_comfort"),
                "nonsafety": min_key("rho_nonsafety"),
            },
            "ltl_satisfaction_rate": {
                "safety": mean_key("ltl_safety"),
                "progress": mean_key("ltl_progress"),
                "comfort": mean_key("ltl_comfort"),
                "all_safety": mean_key("ltl_all_safety"),
                "all_nonsafety": mean_key("ltl_all_nonsafety"),
                "all_satisfied": mean_key("ltl_all_satisfied"),
            },
            "safe_but_nonsafety_violated_rate": safe_but_ns_fail,
            "stl_ltl_sound_rate": mean_key("stl_ltl_sound"),
        }

        def run_guidance_comparison(quant_obj: str, bool_obj: str, true_rho_key: str) -> Dict[str, Any]:
            out_cmp: Dict[str, Any] = {}
            for label, obj in [("quantitative_stl", quant_obj), ("boolean_ltl", bool_obj)]:
                runs = []
                true_min_rhos = []
                for seed in seeds:
                    eng = FalsificationEngine(env, policy, domain, objective=obj, seed=seed)
                    r = eng.run_bayesian_optimization(n_iterations=n_iterations, n_init=8, kappa=2.0)
                    runs.append(r)
                    true_rho = float(r.worst_stats.get(true_rho_key, r.min_robustness))
                    true_min_rhos.append(true_rho)
                agg = aggregate_method_runs(runs, domain)
                agg["mean_true_min_rho"] = float(np.mean(true_min_rhos))
                agg["std_true_min_rho"] = float(np.std(true_min_rhos))
                agg["best_true_min_rho"] = float(np.min(true_min_rhos))
                out_cmp[label] = agg
            return out_cmp

        stl_vs_ltl_safety = run_guidance_comparison("safety", "ltl_boolean", "rho_safe")
        stl_vs_ltl_nonsafety = run_guidance_comparison("nonsafety", "ltl_nonsafety_boolean", "rho_nonsafety")

        targeted_ns: Dict[str, Any] = {}
        for ns_obj in ("progress", "comfort"):
            eng = FalsificationEngine(env, policy, domain, objective=ns_obj, seed=seeds[0])
            r = eng.run_bayesian_optimization(n_iterations=n_iterations, n_init=8, kappa=2.0)
            targeted_ns[ns_obj] = r.to_json_dict(domain)

        report["scenarios"][sc_name] = {
            "mc_profile": profile,
            "stl_vs_ltl_safety": stl_vs_ltl_safety,
            "stl_vs_ltl_nonsafety": stl_vs_ltl_nonsafety,
            "targeted_nonsafety_falsification": targeted_ns,
        }

    return report


def benchmark_stl_monitor(policy: ActorCritic, n_runs: int = 1000) -> Dict[str, Any]:
    """Measure pure-NumPy STLMonitor & LTLMonitor runtime latency on a standard 161-step trajectory."""
    env = HighwayDrivingEnv(dt=0.05, episode_duration=8.0, v_des=22.0)
    obs, _ = env.reset()
    done = False
    while not done:
        obs, _, term, trunc, _ = env.step(policy.act_numpy(obs, deterministic=True))
        done = term or trunc
    traj = env.get_trajectory()
    monitor = STLMonitor(tau_headway=env.tau_headway, d_min=env.d_min, v_des=env.v_des)

    for _ in range(20):
        monitor.eval_composite(traj)

    safety_ms, nonsafety_ms, ltl_ms, composite_ms = [], [], [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        monitor.eval_safety(traj)
        safety_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        monitor.eval_nonsafety(traj)
        nonsafety_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        monitor.ltl_monitor.eval_all(traj)
        ltl_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        monitor.eval_composite(traj)
        composite_ms.append((time.perf_counter() - t0) * 1000.0)

    def _summarize(arr: List[float]) -> Dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }

    stats = {
        "n_runs": n_runs,
        "trajectory_length": int(traj.length),
        "dt": float(traj.dt),
        "eval_safety_ms": _summarize(safety_ms),
        "eval_nonsafety_ms": _summarize(nonsafety_ms),
        "eval_ltl_all_ms": _summarize(ltl_ms),
        "eval_composite_ms": _summarize(composite_ms),
    }
    print(f"\n[+] Monitor Latency ({n_runs} runs, {traj.length} steps): "
          f"STL safety = {stats['eval_safety_ms']['mean']:.3f} ms, "
          f"STL nonsafety = {stats['eval_nonsafety_ms']['mean']:.3f} ms, "
          f"LTL all = {stats['eval_ltl_all_ms']['mean']:.3f} ms, "
          f"Composite = {stats['eval_composite_ms']['mean']:.3f} ms")
    return stats


def run_benchmarks():
    print("=" * 70)
    print("  ECE 563: Multi-Seed Adversarial Falsification Suite (STL + LTL)")
    print("=" * 70)

    checkpoint_path = find_checkpoint()
    policy = load_policy(checkpoint_path)
    print(f"Loaded trained policy from {checkpoint_path}")

    all_results, trajectories_to_save = benchmark_policy(policy, seeds=SEEDS, n_iterations=N_ITERATIONS)
    stl_ltl_report = benchmark_stl_vs_ltl_and_nonsafety(policy, seeds=SEEDS[:3], n_iterations=30, mc_samples=60)
    monitor_stats = benchmark_stl_monitor(policy, n_runs=1000)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "falsification_benchmark.json", "w") as f:
        json.dump(all_results, f, indent=2)

    with open(RESULTS_DIR / "stl_ltl_comparison.json", "w") as f:
        json.dump(stl_ltl_report, f, indent=2)

    with open(RESULTS_DIR / "stl_monitor_benchmark.json", "w") as f:
        json.dump(monitor_stats, f, indent=2)

    np.savez(RESULTS_DIR / "worst_trajectories.npz", **trajectories_to_save)
    print("\n[+] Benchmark complete. Saved falsification_benchmark.json, stl_ltl_comparison.json, "
          "stl_monitor_benchmark.json, and worst_trajectories.npz.")


if __name__ == "__main__":
    run_benchmarks()
