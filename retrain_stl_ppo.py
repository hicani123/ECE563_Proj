
import json
from typing import Any, Dict, List

import numpy as np
import torch

from ppo_network import ActorCritic, load_policy
from ppo_trainer import PPOTrainer
from highway_driving_env import HighwayDrivingEnv
from run_falsification import N_ITERATIONS, SEEDS, benchmark_policy, build_scenarios, find_checkpoint
from adversarial_engine import FalsificationEngine, NOMINAL_DISTURBANCE
from paths import CHECKPOINT_DIR, RESULTS_DIR
from robustness import STLMonitor

RETRAIN_TIMESTEPS = 150_000


def adversarial_disturbance_sampler(rng: np.random.Generator) -> Dict[str, float]:
    """Mix nominal driving with all three adversarial scenario distributions."""
    r = rng.random()
    if r < 0.25:
        braking = rng.random() < 0.5
        return {
            **NOMINAL_DISTURBANCE,
            "x0_lead": float(rng.uniform(30.0, 48.0)),
            "v0_lead": float(rng.uniform(18.0, 24.0)),
            "v0_ego": float(rng.uniform(18.0, 22.0)),
            "t_brake": float(rng.uniform(1.5, 4.5)) if braking else 999.0,
            "a_brake": float(rng.uniform(-4.0, -1.0)) if braking else 0.0,
        }
    if r < 0.50:
        return {
            **NOMINAL_DISTURBANCE,
            "x0_lead": float(rng.uniform(15.0, 40.0)),
            "y0_lead": 3.5,
            "v0_lead": float(rng.uniform(16.0, 22.0)),
            "t_cut_in": float(rng.uniform(1.0, 4.0)),
            "duration_cut_in": float(rng.uniform(1.5, 3.0)),
            "y_target": float(rng.uniform(-0.3, 0.3)),
        }
    if r < 0.75:
        return {
            **NOMINAL_DISTURBANCE,
            "x0_lead": float(rng.uniform(34.0, 48.0)),
            "v0_lead": float(rng.uniform(20.0, 24.0)),
            "t_brake": float(rng.uniform(1.0, 3.5)),
            "a_brake": float(rng.uniform(-7.0, -2.5)),
        }
    return {
        **NOMINAL_DISTURBANCE,
        "x0_lead": float(rng.uniform(34.0, 48.0)),
        "t_brake": float(rng.uniform(1.2, 3.8)),
        "a_brake": float(rng.uniform(-6.5, -2.5)),
        "mu_road": float(rng.uniform(0.35, 0.70)),
    }


def make_ablation_eval_configs() -> List[Dict[str, float]]:
    """Deterministic 12-scenario evaluation suite spanning nominal + Scenarios A, B, C."""
    base = NOMINAL_DISTURBANCE
    return [
        {**base, "x0_lead": 40.0, "v0_lead": 22.0},
        {**base, "x0_lead": 36.0, "v0_lead": 20.0, "t_brake": 2.5, "a_brake": -2.5},
        {**base, "x0_lead": 44.0, "v0_lead": 23.0, "t_brake": 2.0, "a_brake": -3.5},
        {**base, "x0_lead": 20.0, "y0_lead": 3.5, "v0_lead": 17.0, "t_cut_in": 1.5, "duration_cut_in": 1.8, "y_target": 0.0},
        {**base, "x0_lead": 26.0, "y0_lead": 3.5, "v0_lead": 18.0, "t_cut_in": 2.0, "duration_cut_in": 2.0, "y_target": 0.1},
        {**base, "x0_lead": 16.0, "y0_lead": 3.5, "v0_lead": 16.5, "t_cut_in": 2.5, "duration_cut_in": 1.6, "y_target": -0.1},
        {**base, "x0_lead": 35.0, "v0_lead": 20.0, "t_brake": 1.2, "a_brake": -6.5},
        {**base, "x0_lead": 38.0, "v0_lead": 21.0, "t_brake": 1.5, "a_brake": -5.5},
        {**base, "x0_lead": 34.5, "v0_lead": 20.5, "t_brake": 1.0, "a_brake": -7.0},
        {**base, "x0_lead": 36.0, "t_brake": 1.5, "a_brake": -6.0, "mu_road": 0.40},
        {**base, "x0_lead": 38.0, "t_brake": 1.8, "a_brake": -5.0, "mu_road": 0.45},
        {**base, "x0_lead": 35.0, "t_brake": 1.3, "a_brake": -6.5, "mu_road": 0.35},
    ]


def monte_carlo_stress_test(policy: ActorCritic, n_samples: int = 100, seed: int = 123) -> Dict[str, Any]:
    """Fixed 100-sample Monte Carlo evaluation per scenario for apples-to-apples policy comparison."""
    env = HighwayDrivingEnv(dt=0.05, episode_duration=8.0, v_des=22.0)
    scenarios = build_scenarios()
    out: Dict[str, Any] = {}

    for sc_name, domain in scenarios.items():
        engine = FalsificationEngine(env, policy, domain, objective="safety", seed=seed)
        rng = np.random.default_rng(seed)
        rhos, rhos_ns, rhos_prog, rhos_comf = [], [], [], []
        colls, off_roads, min_dists = [], [], []
        ltl_s, ltl_p, ltl_c, ltl_all_ns, ltl_all, sound = [], [], [], [], [], []
        for _ in range(n_samples):
            theta = domain.sample_uniform(rng)
            cost, stats, _ = engine.simulate_and_evaluate(theta)
            rhos.append(cost)
            rhos_ns.append(float(stats["rho_nonsafety"]))
            rhos_prog.append(float(stats["rho_progress"]))
            rhos_comf.append(float(stats["rho_comfort"]))
            colls.append(bool(stats["collision"]))
            off_roads.append(bool(stats["off_road"]))
            min_dists.append(float(stats["min_distance"]))
            ltl_s.append(bool(stats["ltl_safety"]))
            ltl_p.append(bool(stats["ltl_progress"]))
            ltl_c.append(bool(stats["ltl_comfort"]))
            ltl_all_ns.append(bool(stats["ltl_all_nonsafety"]))
            ltl_all.append(bool(stats["ltl_all_satisfied"]))
            sound.append(bool(stats["stl_ltl_sound"]))

        rhos_arr = np.array(rhos, dtype=np.float64)
        rhos_ns_arr = np.array(rhos_ns, dtype=np.float64)
        out[sc_name] = {
            "n_samples": n_samples,
            "violation_rate": float(np.mean(rhos_arr < 0.0)),
            "nonsafety_violation_rate": float(np.mean(rhos_ns_arr < 0.0)),
            "collision_rate": float(np.mean(colls)),
            "off_road_rate": float(np.mean(off_roads)),
            "mean_rho_safe": float(np.mean(rhos_arr)),
            "std_rho_safe": float(np.std(rhos_arr)),
            "min_rho_safe": float(np.min(rhos_arr)),
            "mean_rho_nonsafety": float(np.mean(rhos_ns_arr)),
            "std_rho_nonsafety": float(np.std(rhos_ns_arr)),
            "mean_rho_progress": float(np.mean(rhos_prog)),
            "mean_rho_comfort": float(np.mean(rhos_comf)),
            "mean_min_distance": float(np.mean(min_dists)),
            "ltl_safety_rate": float(np.mean(ltl_s)),
            "ltl_progress_rate": float(np.mean(ltl_p)),
            "ltl_comfort_rate": float(np.mean(ltl_c)),
            "ltl_all_nonsafety_rate": float(np.mean(ltl_all_ns)),
            "ltl_all_satisfied_rate": float(np.mean(ltl_all)),
            "stl_ltl_sound_rate": float(np.mean(sound)),
        }

    env.set_disturbance({
        "x0_lead": 40.0, "y0_lead": 0.0, "v0_lead": 22.0, "v0_ego": 20.0,
        "t_cut_in": 999.0, "duration_cut_in": 2.5, "y_target": 0.0,
        "t_brake": 999.0, "a_brake": 0.0, "mu_road": 1.0,
    })
    obs, _ = env.reset()
    done = False
    nom_return = 0.0
    while not done:
        obs, rew, term, trunc, _ = env.step(policy.act_numpy(obs, deterministic=True))
        nom_return += rew
        done = term or trunc
    traj = env.get_trajectory()
    monitor = STLMonitor(tau_headway=env.tau_headway, d_min=env.d_min, v_des=env.v_des)
    nom_eval = monitor.eval_composite(traj)
    out["Nominal"] = {
        "return": float(nom_return),
        "mean_v_ego": float(np.mean(traj.get("v_ego"))),
        "rho_safe": float(nom_eval["rho_safe"]),
        "rho_nonsafety": float(nom_eval["rho_nonsafety"]),
        "rho_progress": float(nom_eval["rho_progress"]),
        "rho_comfort": float(nom_eval["rho_comfort"]),
        "ltl_all_safety": bool(nom_eval["ltl_all_safety"]),
        "ltl_all_nonsafety": bool(nom_eval["ltl_all_nonsafety"]),
        "ltl_all_satisfied": bool(nom_eval["ltl_all_satisfied"]),
    }
    return out


def main():
    print("=" * 70)
    print("  ECE 563: STL-Robustness-Guided Safety Retraining & Ablation")
    print("=" * 70)

    baseline_ckpt = find_checkpoint("best_ppo_model.pt")
    print(f"Initializing from baseline checkpoint: {baseline_ckpt}")

    env = HighwayDrivingEnv(
        dt=0.05, episode_duration=8.0, v_des=22.0,
        stl_reward_weight=0.5, stl_nonsafety_weight=0.25,
    )
    trainer = PPOTrainer(
        env=env,
        lr=1.5e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=5e-4,
        seed=1,
        disturbance_sampler=adversarial_disturbance_sampler,
        eval_configs=make_ablation_eval_configs(),
    )

    ckpt = torch.load(baseline_ckpt, weights_only=True, map_location="cpu")
    trainer.policy.load_state_dict(ckpt["model_state_dict"])
    with torch.no_grad():
        trainer.policy.log_std.copy_(torch.log(torch.tensor([0.25, 0.08], dtype=torch.float32)))

    history = trainer.train(
        total_timesteps=RETRAIN_TIMESTEPS,
        rollout_steps=2048,
        batch_size=64,
        n_epochs=10,
        checkpoint_dir=CHECKPOINT_DIR,
        eval_interval=2,
        best_filename="stl_retrained_ppo_model.pt",
        final_filename="stl_retrained_final_ppo_model.pt",
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "retraining_history.json", "w") as f:
        json.dump(history, f, indent=2)

    baseline_policy = load_policy(baseline_ckpt)
    retrained_policy = load_policy(CHECKPOINT_DIR / "stl_retrained_ppo_model.pt")

    print("\n--- Running 100-Sample Monte Carlo Stress Tests (Baseline vs. STL-Retrained) ---")
    mc_baseline = monte_carlo_stress_test(baseline_policy, n_samples=100, seed=123)
    mc_retrained = monte_carlo_stress_test(retrained_policy, n_samples=100, seed=123)

    print("\n--- Running Multi-Seed Falsification Benchmark on STL-Retrained Policy ---")
    retrained_bench, _ = benchmark_policy(retrained_policy, seeds=SEEDS, n_iterations=N_ITERATIONS)

    bench_path = RESULTS_DIR / "falsification_benchmark.json"
    if bench_path.exists():
        with open(bench_path, "r") as f:
            baseline_bench = json.load(f)
    else:
        baseline_bench, _ = benchmark_policy(baseline_policy, seeds=SEEDS, n_iterations=N_ITERATIONS)

    ablation = {
        "monte_carlo_100": {
            "baseline_ppo": mc_baseline,
            "stl_retrained_ppo": mc_retrained,
        },
        "falsification_benchmark": {
            "baseline_ppo": baseline_bench,
            "stl_retrained_ppo": retrained_bench,
        },
    }
    with open(RESULTS_DIR / "ablation_comparison.json", "w") as f:
        json.dump(ablation, f, indent=2)

    print("\n[+] Ablation complete! Saved retraining_history.json and ablation_comparison.json.")


if __name__ == "__main__":
    main()
