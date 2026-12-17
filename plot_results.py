"""
Visualization, Robustness Heatmaps, and Summary Table Generation for ECE 563 Final Report & Poster
Generates:
  - results/training_curves.png
  - results/fig2_falsification_convergence.png (multi-seed mean +/- std across 3 solvers)
  - results/fig3_all_counterexample_traces.png (Scenarios A, B, C counterexample traces incl. lateral cut-in)
  - results/fig4_robustness_heatmaps.png (2D parameter-slice STL robustness heatmaps across 3 scenarios)
  - results/fig5_ablation_comparison.png (Baseline PPO vs. STL-Retrained PPO ablation)
  - results/fig6_stl_ltl_nonsafety.png (Safety vs. Non-Safety STL/LTL profile & STL-vs-LTL guidance comparison)
  - results/benchmark_summary.md & results/benchmark_summary.csv
"""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from ppo_network import load_policy
from highway_driving_env import HighwayDrivingEnv
from run_falsification import build_scenarios, find_checkpoint
from adversarial_engine import FalsificationEngine
from paths import RESULTS_DIR
from robustness import STLMonitor, STLTrajectory

SCENARIO_TITLES = {
    "Scenario_A_CutIn": "Scenario A: Aggressive Cut-In",
    "Scenario_B_EmergencyBraking": "Scenario B: Sudden Emergency Braking",
    "Scenario_C_LowFrictionSplitMu": "Scenario C: Low-Friction Braking"
}

METHOD_COLORS = {
    "Uniform_Random": "#64748B",
    "CMA_ES": "#1E40AF",
    "Bayesian_Optimization_LCB": "#B91C1C",
    "Bayesian_Optimization": "#B91C1C",
}

METHOD_LABELS = {
    "Uniform_Random": "Uniform Random Search",
    "CMA_ES": "CMA-ES Global Search",
    "Bayesian_Optimization_LCB": "Bayesian Opt. (GP-LCB)",
    "Bayesian_Optimization": "Bayesian Opt. (GP-LCB)",
}


def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
        "lines.linewidth": 1.8,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.45
    })


def plot_training_curves():
    json_path = RESULTS_DIR / "training_history.json"
    if not json_path.exists():
        print(f"File {json_path} not found. Train the policy first.")
        return

    with open(json_path, "r") as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(range(1, len(history["loss"]) + 1), history["loss"], color="#1A365D")
    axes[0].set_yscale("symlog")
    axes[0].set_title("PPO Total Loss", fontweight="bold")
    axes[0].set_xlabel("Policy Update Iteration")
    axes[0].set_ylabel("Total Loss (policy + value)")

    axes[1].plot(range(1, len(history["mean_reward"]) + 1), history["mean_reward"], color="#166534")
    axes[1].set_title("Mean Training Episode Reward (last 10)", fontweight="bold")
    axes[1].set_xlabel("Policy Update Iteration")
    axes[1].set_ylabel("Cumulative Reward")

    if history.get("eval_update"):
        axes[2].plot(history["eval_update"], history["eval_rho_safe"], color="#7C3AED", marker="o", ms=3.5)
        axes[2].axhline(0.0, color="#DC2626", linestyle=":", lw=1.5)
    axes[2].set_title("Evaluation STL Safety Robustness", fontweight="bold")
    axes[2].set_xlabel("Policy Update Iteration")
    axes[2].set_ylabel(r"Mean $\rho_{\mathrm{safe}}$ (m)")

    plt.tight_layout()
    out_path = RESULTS_DIR / "training_curves.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_falsification_convergence():
    json_path = RESULTS_DIR / "falsification_benchmark.json"
    if not json_path.exists():
        print(f"File {json_path} not found. Run falsification benchmark first.")
        return

    with open(json_path, "r") as f:
        data = json.load(f)

    n_scenarios = len(data)
    fig, axes = plt.subplots(1, n_scenarios, figsize=(5.2 * n_scenarios, 4.6), sharey=True, squeeze=False)
    axes = axes[0]

    all_vals = []
    for sc_name, sc_data in data.items():
        for m_data in sc_data.values():
            if "mean_running_best" in m_data:
                mean_c = np.array(m_data["mean_running_best"])
                std_c = np.array(m_data["std_running_best"])
                all_vals.append(mean_c - std_c)
                all_vals.append(mean_c + std_c)
            else:
                all_vals.append(np.minimum.accumulate(m_data["robustness_history"]))

    all_concat = np.concatenate(all_vals)
    y_lo = min(0.0, float(all_concat.min())) - 2.0
    y_hi = max(0.0, float(all_concat.max())) + 2.0

    for idx, (sc_name, sc_data) in enumerate(data.items()):
        ax = axes[idx]
        for method, m_data in sc_data.items():
            color = METHOD_COLORS.get(method, "#000000")
            label = METHOD_LABELS.get(method, method)
            if "mean_running_best" in m_data:
                mean_c = np.array(m_data["mean_running_best"])
                std_c = np.array(m_data["std_running_best"])
                xs = np.arange(1, len(mean_c) + 1)
                ax.plot(xs, mean_c, label=label, color=color, lw=2.0)
                ax.fill_between(xs, mean_c - std_c, mean_c + std_c, color=color, alpha=0.16)
            else:
                cum_min = np.minimum.accumulate(m_data["robustness_history"])
                xs = np.arange(1, len(cum_min) + 1)
                ax.plot(xs, cum_min, label=label, color=color, lw=2.0)

        ax.axhline(0.0, color="#DC2626", linestyle=":", lw=1.5, label=r"Falsification Threshold ($\rho = 0$)")
        ax.axhspan(y_lo, 0.0, color="#FEE2E2", alpha=0.28)

        ax.set_title(SCENARIO_TITLES.get(sc_name, sc_name), fontweight="bold")
        ax.set_xlabel("Falsification Iteration")
        if idx == 0:
            ax.set_ylabel(r"Running Best STL Robustness $\rho_{\mathrm{safe}}$ (m)")
        ax.set_ylim(y_lo, y_hi)

    axes[0].legend(loc="upper right", framealpha=0.92)
    plt.tight_layout()
    out_path = RESULTS_DIR / "fig2_falsification_convergence.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def _load_traj(npz_data, sc: str) -> STLTrajectory:
    prefix = f"{sc}_"
    signals = {k[len(prefix):]: npz_data[k] for k in npz_data.files if k.startswith(prefix) and k != prefix + "time"}
    return STLTrajectory(npz_data[prefix + "time"], signals)


def plot_all_counterexample_traces():
    """3-column figure showing worst counterexample traces for Scenarios A, B, and C."""
    npz_path = RESULTS_DIR / "worst_trajectories.npz"
    if not npz_path.exists():
        print(f"File {npz_path} not found. Run benchmark first.")
        return

    data = np.load(npz_path)
    ordered = ["Scenario_A_CutIn", "Scenario_B_EmergencyBraking", "Scenario_C_LowFrictionSplitMu"]
    scenarios = [s for s in ordered if f"{s}_time" in data.files]
    if not scenarios:
        return

    monitor = STLMonitor()
    fig, axes = plt.subplots(4, len(scenarios), figsize=(5.2 * len(scenarios), 10.5), sharex="col", squeeze=False)

    for col, sc in enumerate(scenarios):
        traj = _load_traj(data, sc)
        _, rho_t = monitor.eval_safety(traj)
        t = traj.time
        d_rel = traj.get("d_rel")
        v_ego = traj.get("v_ego")
        v_lead = traj.get("v_lead")
        y_ego = traj.get("y_ego")
        y_lead = traj.get("y_lead")
        d_safe = monitor.tau_headway * v_ego + monitor.d_min

        ax = axes[0, col]
        ax.plot(t, d_rel, label=r"Headway $d(t)$", color="#1E3A8A", lw=2.0)
        ax.plot(t, d_safe, label=r"Safe bound $\tau v + d_{\min}$", color="#DC2626", linestyle="--", lw=1.6)
        ax.set_title(SCENARIO_TITLES.get(sc, sc), fontweight="bold")
        if col == 0:
            ax.set_ylabel("Distance (m)")
        ax.legend(loc="upper right", fontsize=8)

        ax = axes[1, col]
        ax.plot(t, v_ego, label=r"$v_{\mathrm{ego}}(t)$", color="#047857", lw=2.0)
        ax.plot(t, v_lead, label=r"$v_{\mathrm{lead}}(t)$", color="#B45309", linestyle="-.", lw=1.8)
        if col == 0:
            ax.set_ylabel("Speed (m/s)")
        ax.legend(loc="upper right", fontsize=8)

        ax = axes[2, col]
        ax.plot(t, y_ego, label=r"$y_{\mathrm{ego}}(t)$", color="#0F766E", lw=2.0)
        ax.plot(t, y_lead, label=r"$y_{\mathrm{lead}}(t)$", color="#9333EA", linestyle="--", lw=1.8)
        ax.axhspan(-1.8, 1.8, color="#CBD5E1", alpha=0.25, label=r"In-lane band ($|y| < 1.8$ m)")
        if col == 0:
            ax.set_ylabel(r"Lateral $y$ (m)")
        ax.set_ylim(-2.5, 4.2)
        ax.legend(loc="upper right", fontsize=7.5)

        ax = axes[3, col]
        rho_vis = np.clip(rho_t, float(np.min(rho_t)) - 2.0, 25.0)
        ax.plot(t, rho_vis, label=r"$\rho_{\mathrm{safe}}(t)$", color="#7C3AED", lw=2.0)
        ax.axhline(0.0, color="#DC2626", linestyle=":", lw=1.4)
        ax.fill_between(t, np.minimum(0.0, rho_vis), 0.0, color="#FCA5A5", alpha=0.5, label=r"Violation ($\rho < 0$)")
        if col == 0:
            ax.set_ylabel("Robustness (m)")
        ax.set_xlabel("Time (s)")
        ax.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    out_path = RESULTS_DIR / "fig3_all_counterexample_traces.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_robustness_heatmaps(grid_n: int = 21):
    """Generate 2D parameter-slice STL robustness heatmaps across all 3 scenarios."""
    ckpt = find_checkpoint("best_ppo_model.pt")
    policy = load_policy(ckpt)
    env = HighwayDrivingEnv(dt=0.05, episode_duration=8.0, v_des=22.0)
    scenarios = build_scenarios()

    slice_specs = [
        ("Scenario_A_CutIn", "d_init", "v0_lead",
         {"t_cut_in": 2.0, "duration_cut_in": 2.0, "y_target": 0.0},
         r"Initial Gap $d_{\mathrm{init}}$ (m)", r"Lead Speed $v_{0,\mathrm{lead}}$ (m/s)"),
        ("Scenario_B_EmergencyBraking", "d_init", "a_brake",
         {"t_brake": 1.5, "v0_lead": 21.0},
         r"Initial Gap $d_{\mathrm{init}}$ (m)", r"Lead Braking $a_{\mathrm{brake}}$ ($\mathrm{m/s}^2$)"),
        ("Scenario_C_LowFrictionSplitMu", "mu_road", "a_brake",
         {"t_brake": 1.5, "d_init": 38.0},
         r"Road Friction $\mu_{\mathrm{road}}$", r"Lead Braking $a_{\mathrm{brake}}$ ($\mathrm{m/s}^2$)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for ax, (sc_name, x_key, y_key, fixed_vals, xlabel, ylabel) in zip(axes, slice_specs):
        domain = scenarios[sc_name]
        engine = FalsificationEngine(env, policy, domain, objective="safety", seed=42)
        xs = np.linspace(domain.bounds[x_key][0], domain.bounds[x_key][1], grid_n)
        ys = np.linspace(domain.bounds[y_key][0], domain.bounds[y_key][1], grid_n)
        Z = np.zeros((grid_n, grid_n), dtype=np.float64)

        for i, yv in enumerate(ys):
            for j, xv in enumerate(xs):
                theta_dict = {**fixed_vals, x_key: float(xv), y_key: float(yv)}
                theta = np.array([theta_dict[k] for k in domain.param_names], dtype=np.float64)
                cost, _, _ = engine.simulate_and_evaluate(theta)
                Z[i, j] = cost

        vabs = max(abs(float(Z.min())), abs(float(Z.max())), 5.0)
        im = ax.pcolormesh(xs, ys, Z, shading="auto", cmap="RdYlGn", vmin=-vabs, vmax=vabs)
        if Z.min() < 0.0 < Z.max():
            cs = ax.contour(xs, ys, Z, levels=[0.0], colors=["#111827"], linewidths=2.0, linestyles=["--"])
            ax.clabel(cs, fmt=r"$\rho=0$", fontsize=8)

        min_idx = np.unravel_index(int(np.argmin(Z)), Z.shape)
        ax.scatter([xs[min_idx[1]]], [ys[min_idx[0]]], marker="*", s=140, color="#111827",
                   edgecolor="white", linewidth=0.8, zorder=5, label=rf"Min $\rho$ = {Z[min_idx]:.1f} m")

        ax.set_title(SCENARIO_TITLES[sc_name], fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(loc="lower right", framealpha=0.9, fontsize=8)
        cbar = fig.colorbar(im, ax=ax, shrink=0.92)
        cbar.set_label(r"$\rho_{\mathrm{safe}}$ (m)")

    plt.tight_layout()
    out_path = RESULTS_DIR / "fig4_robustness_heatmaps.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_ablation_comparison():
    """Compare Baseline PPO vs. STL-Retrained PPO across all 3 scenarios."""
    json_path = RESULTS_DIR / "ablation_comparison.json"
    if not json_path.exists():
        print(f"File {json_path} not found. Run retrain_stl_ppo.py first.")
        return

    with open(json_path, "r") as f:
        ablation = json.load(f)

    mc_base = ablation["monte_carlo_100"]["baseline_ppo"]
    mc_stl = ablation["monte_carlo_100"]["stl_retrained_ppo"]
    scenarios = ["Scenario_A_CutIn", "Scenario_B_EmergencyBraking", "Scenario_C_LowFrictionSplitMu"]
    short_labels = ["Scenario A\n(Cut-In)", "Scenario B\n(Hard Brake)", "Scenario C\n(Low Friction)"]

    x = np.arange(len(scenarios))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    base_v = [100.0 * mc_base[s]["violation_rate"] for s in scenarios]
    stl_v = [100.0 * mc_stl[s]["violation_rate"] for s in scenarios]
    axes[0].bar(x - w / 2, base_v, w, label="Baseline PPO", color="#94A3B8", edgecolor="#334155")
    axes[0].bar(x + w / 2, stl_v, w, label="STL-Retrained PPO", color="#1D4ED8", edgecolor="#1E3A8A")
    axes[0].set_ylabel("Safety Violation Rate (%)")
    axes[0].set_title("STL Violation Rate (100 MC Samples)", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_ylim(0, 110)
    axes[0].legend()

    base_c = [100.0 * mc_base[s]["collision_rate"] for s in scenarios]
    stl_c = [100.0 * mc_stl[s]["collision_rate"] for s in scenarios]
    axes[1].bar(x - w / 2, base_c, w, label="Baseline PPO", color="#FCA5A5", edgecolor="#991B1B")
    axes[1].bar(x + w / 2, stl_c, w, label="STL-Retrained PPO", color="#10B981", edgecolor="#065F46")
    axes[1].set_ylabel("Collision Rate (%)")
    axes[1].set_title("Collision Rate (100 MC Samples)", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels)
    axes[1].set_ylim(0, max(max(base_c + stl_c) + 15, 25))
    axes[1].legend()

    base_r = [mc_base[s]["mean_rho_safe"] for s in scenarios]
    stl_r = [mc_stl[s]["mean_rho_safe"] for s in scenarios]
    axes[2].bar(x - w / 2, base_r, w, label="Baseline PPO", color="#CBD5E1", edgecolor="#475569")
    axes[2].bar(x + w / 2, stl_r, w, label="STL-Retrained PPO", color="#7C3AED", edgecolor="#4C1D95")
    axes[2].axhline(0.0, color="#DC2626", linestyle=":", lw=1.4)
    axes[2].set_ylabel(r"Mean $\rho_{\mathrm{safe}}$ (m)")
    axes[2].set_title("Mean STL Safety Robustness", fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_labels)
    axes[2].legend()

    plt.tight_layout()
    out_path = RESULTS_DIR / "fig5_ablation_comparison.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_stl_ltl_nonsafety_analysis():
    """3-panel figure integrating Safety vs. Non-Safety STL/LTL specs and STL-vs-LTL falsification."""
    json_path = RESULTS_DIR / "stl_ltl_comparison.json"
    if not json_path.exists():
        print(f"File {json_path} not found. Run run_falsification.py first.")
        return

    with open(json_path, "r") as f:
        report = json.load(f)

    scenarios_data = report.get("scenarios", {})
    scenarios = [s for s in ["Scenario_A_CutIn", "Scenario_B_EmergencyBraking", "Scenario_C_LowFrictionSplitMu"]
                 if s in scenarios_data]
    if not scenarios:
        return
    short_labels = ["Scenario A\n(Cut-In)", "Scenario B\n(Hard Brake)", "Scenario C\n(Low Friction)"][:len(scenarios)]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    spec_keys = ["safety", "progress", "comfort"]
    spec_labels = [
        "Safety\n(\u25a1)",
        "Progress\n(\u25a1 " + r"$\rightarrow$" + " \u25c7)",
        "Comfort\n(\u25a1(" + r"$\neg\mathrm{emerg} \rightarrow \mathrm{comf}$" + "))",
    ]
    x_s = np.arange(len(spec_keys))
    w = 0.25
    sc_colors = ["#1D4ED8", "#B91C1C", "#047857"]

    for i, sc in enumerate(scenarios):
        means = [scenarios_data[sc]["mc_profile"]["stl_mean"][k] for k in spec_keys]
        axes[0].bar(x_s + (i - 1) * w, means, w, label=short_labels[i].replace("\n", " "),
                    color=sc_colors[i % len(sc_colors)], alpha=0.88)
    axes[0].axhline(0.0, color="#111827", linestyle=":", lw=1.4)
    axes[0].set_xticks(x_s)
    axes[0].set_xticklabels(spec_labels, fontsize=9)
    axes[0].set_ylabel("Mean Quantitative STL Robustness")
    axes[0].set_title("Safety vs. Non-Safety STL Robustness", fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower left")

    ltl_keys = ["safety", "progress", "comfort"]
    for i, sc in enumerate(scenarios):
        rates = [100.0 * scenarios_data[sc]["mc_profile"]["ltl_satisfaction_rate"][k] for k in ltl_keys]
        axes[1].bar(x_s + (i - 1) * w, rates, w, label=short_labels[i].replace("\n", " "),
                    color=sc_colors[i % len(sc_colors)], alpha=0.88)
    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels(spec_labels, fontsize=9)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel(r"$\mathrm{LTL}_f$ Satisfaction Rate (%)")
    axes[1].set_title(r"Qualitative $\mathrm{LTL}_f$ Satisfaction by Spec", fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower right")

    x_sc = np.arange(len(scenarios))
    w2 = 0.18
    stl_s = [scenarios_data[sc]["stl_vs_ltl_safety"]["quantitative_stl"]["mean_true_min_rho"] for sc in scenarios]
    ltl_s = [scenarios_data[sc]["stl_vs_ltl_safety"]["boolean_ltl"]["mean_true_min_rho"] for sc in scenarios]
    stl_ns = [scenarios_data[sc]["stl_vs_ltl_nonsafety"]["quantitative_stl"]["mean_true_min_rho"] for sc in scenarios]
    ltl_ns = [scenarios_data[sc]["stl_vs_ltl_nonsafety"]["boolean_ltl"]["mean_true_min_rho"] for sc in scenarios]

    axes[2].bar(x_sc - 1.5 * w2, stl_s, w2, label="STL-Guided (Safety)", color="#1E40AF")
    axes[2].bar(x_sc - 0.5 * w2, ltl_s, w2, label="LTL-Boolean (Safety)", color="#93C5FD", edgecolor="#1E40AF")
    axes[2].bar(x_sc + 0.5 * w2, stl_ns, w2, label="STL-Guided (Non-Safety)", color="#B91C1C")
    axes[2].bar(x_sc + 1.5 * w2, ltl_ns, w2, label="LTL-Boolean (Non-Safety)", color="#FCA5A5", edgecolor="#B91C1C")
    axes[2].axhline(0.0, color="#111827", linestyle=":", lw=1.4)
    axes[2].set_xticks(x_sc)
    axes[2].set_xticklabels(short_labels)
    axes[2].set_ylabel("Mean Worst True STL Robustness Found (lower = deeper fault)")
    axes[2].set_title("Quantitative STL vs. Boolean LTL Guidance", fontweight="bold")
    axes[2].legend(fontsize=7.5, loc="lower left")

    plt.tight_layout()
    out_path = RESULTS_DIR / "fig6_stl_ltl_nonsafety.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def export_summary_tables():
    """Write automated Markdown and CSV benchmark summary tables from JSON results."""
    bench_path = RESULTS_DIR / "falsification_benchmark.json"
    if not bench_path.exists():
        print(f"File {bench_path} not found.")
        return

    with open(bench_path, "r") as f:
        bench = json.load(f)

    rows = []
    md_lines = [
        "# ECE 563 Benchmark Summary Tables\n",
        "## 1. Multi-Seed Falsification Benchmark (Baseline PPO)\n",
        "| Scenario | Solver | Falsif. Rate | Coll. Seed Rate | 1st Viol. Iter | 1st Coll. Iter | Mean Min $\\rho_{\\text{safe}}$ (m) | Best Min $\\rho_{\\text{safe}}$ (m) | Mean Eval (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sc_name, sc_data in bench.items():
        for m_name, m in sc_data.items():
            f_rate = f"{100 * m['falsification_rate']:.0f}%"
            c_rate = f"{100 * m['collision_seed_rate']:.0f}%"
            v_iter = f"{m['mean_first_violation_iter']:.1f} ± {m['std_first_violation_iter']:.1f}" if m['mean_first_violation_iter'] > 0 else "N/A"
            c_iter = f"{m['mean_first_collision_iter']:.1f} ± {m['std_first_collision_iter']:.1f}" if m['mean_first_collision_iter'] > 0 else "N/A"
            mean_rho = f"{m['mean_min_robustness']:.2f} ± {m['std_min_robustness']:.2f}"
            best_rho = f"{m['min_robustness']:.2f}"
            eval_t = f"{m['mean_eval_time']:.3f}"
            md_lines.append(f"| {sc_name} | {METHOD_LABELS.get(m_name, m_name)} | {f_rate} | {c_rate} | {v_iter} | {c_iter} | {mean_rho} | {best_rho} | {eval_t} |")
            rows.append({
                "scenario": sc_name, "solver": m_name,
                "falsification_rate": m["falsification_rate"],
                "collision_seed_rate": m["collision_seed_rate"],
                "mean_first_violation_iter": m["mean_first_violation_iter"],
                "mean_first_collision_iter": m["mean_first_collision_iter"],
                "mean_min_robustness": m["mean_min_robustness"],
                "std_min_robustness": m["std_min_robustness"],
                "best_min_robustness": m["min_robustness"],
                "mean_eval_time_s": m["mean_eval_time"],
            })

    mon_path = RESULTS_DIR / "stl_monitor_benchmark.json"
    if mon_path.exists():
        with open(mon_path, "r") as f:
            mon = json.load(f)
        md_lines.extend([
            "\n## 2. Vectorized STLMonitor & LTLMonitor Runtime Latency\n",
            f"Evaluated over {mon['n_runs']} runs on a {mon['trajectory_length']}-step trajectory (`dt = {mon['dt']} s`).\n",
            "| Monitor Method | Mean (ms) | Median (ms) | P95 (ms) | Max (ms) |",
            "|---|---:|---:|---:|---:|",
            f"| `STL eval_safety` | {mon['eval_safety_ms']['mean']:.4f} | {mon['eval_safety_ms']['median']:.4f} | {mon['eval_safety_ms']['p95']:.4f} | {mon['eval_safety_ms']['max']:.4f} |",
        ])
        if "eval_nonsafety_ms" in mon:
            md_lines.append(
                f"| `STL eval_nonsafety` | {mon['eval_nonsafety_ms']['mean']:.4f} | {mon['eval_nonsafety_ms']['median']:.4f} | {mon['eval_nonsafety_ms']['p95']:.4f} | {mon['eval_nonsafety_ms']['max']:.4f} |"
            )
        if "eval_ltl_all_ms" in mon:
            md_lines.append(
                f"| `LTL eval_all` | {mon['eval_ltl_all_ms']['mean']:.4f} | {mon['eval_ltl_all_ms']['median']:.4f} | {mon['eval_ltl_all_ms']['p95']:.4f} | {mon['eval_ltl_all_ms']['max']:.4f} |"
            )
        md_lines.append(
            f"| `Unified eval_composite` | {mon['eval_composite_ms']['mean']:.4f} | {mon['eval_composite_ms']['median']:.4f} | {mon['eval_composite_ms']['p95']:.4f} | {mon['eval_composite_ms']['max']:.4f} |"
        )

    stl_ltl_path = RESULTS_DIR / "stl_ltl_comparison.json"
    if stl_ltl_path.exists():
        with open(stl_ltl_path, "r") as f:
            stl_ltl = json.load(f)
        sc_map = stl_ltl.get("scenarios", {})
        if sc_map:
            md_lines.extend([
                "\n## 3. Safety vs. Non-Safety STL & LTL Specification Profile (3 Core Specs)\n",
                "| Scenario | Safety LTL | Progress LTL | Comfort LTL | Safe-but-NonSafety-Fail | Mean $\\rho_{\\text{ns}}$ |",
                "|---|---:|---:|---:|---:|---:|",
            ])
            for sc, d in sc_map.items():
                p = d["mc_profile"]
                lr = p["ltl_satisfaction_rate"]
                md_lines.append(
                    f"| {sc} | {100*lr['safety']:.1f}% | {100*lr['progress']:.1f}% | "
                    f"{100*lr['comfort']:.1f}% | "
                    f"{100*p['safe_but_nonsafety_violated_rate']:.1f}% | {p['stl_mean']['nonsafety']:.2f} |"
                )

            md_lines.extend([
                "\n## 4. Quantitative STL vs. Qualitative Boolean LTL Falsification (GP-LCB)\n",
                "| Scenario | Spec Class | Guidance | Mean Worst True $\\rho$ | Best True $\\rho$ | Falsif. Rate |",
                "|---|---|---|---:|---:|---:|",
            ])
            for sc, d in sc_map.items():
                for cls_label, key in [("Safety", "stl_vs_ltl_safety"), ("Non-Safety", "stl_vs_ltl_nonsafety")]:
                    for g_label, g_key in [("Quantitative STL", "quantitative_stl"), ("Boolean LTLf", "boolean_ltl")]:
                        g = d[key][g_key]
                        md_lines.append(
                            f"| {sc} | {cls_label} | {g_label} | "
                            f"{g['mean_true_min_rho']:.2f} ± {g['std_true_min_rho']:.2f} | "
                            f"{g['best_true_min_rho']:.2f} | {100*g['falsification_rate']:.0f}% |"
                        )

    abl_path = RESULTS_DIR / "ablation_comparison.json"
    if abl_path.exists():
        with open(abl_path, "r") as f:
            abl = json.load(f)
        mc_b = abl["monte_carlo_100"]["baseline_ppo"]
        mc_s = abl["monte_carlo_100"]["stl_retrained_ppo"]
        has_ns = "mean_rho_nonsafety" in mc_b.get("Scenario_A_CutIn", {})
        if has_ns:
            md_lines.extend([
                "\n## 5. Baseline PPO vs. STL-Retrained PPO (100-Sample Monte Carlo Stress Test)\n",
                "| Scenario | Policy | Safety Viol. | Non-Safety Viol. | Coll. Rate | Mean $\\rho_{\\text{safe}}$ | Mean $\\rho_{\\text{ns}}$ | LTL All-NS Sat. |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ])
            for sc in ["Scenario_A_CutIn", "Scenario_B_EmergencyBraking", "Scenario_C_LowFrictionSplitMu"]:
                for label, d in [("Baseline PPO", mc_b[sc]), ("STL-Retrained PPO", mc_s[sc])]:
                    md_lines.append(
                        f"| {sc} | {label} | {100*d['violation_rate']:.1f}% | {100*d['nonsafety_violation_rate']:.1f}% | "
                        f"{100*d['collision_rate']:.1f}% | {d['mean_rho_safe']:.2f} ± {d['std_rho_safe']:.2f} | "
                        f"{d['mean_rho_nonsafety']:.2f} ± {d['std_rho_nonsafety']:.2f} | {100*d['ltl_all_nonsafety_rate']:.1f}% |"
                    )
        else:
            md_lines.extend([
                "\n## 5. Baseline PPO vs. STL-Retrained PPO (100-Sample Monte Carlo Stress Test)\n",
                "| Scenario | Policy | Violation Rate | Collision Rate | Mean $\\rho_{\\text{safe}}$ (m) | Min $\\rho_{\\text{safe}}$ (m) |",
                "|---|---|---:|---:|---:|---:|",
            ])
            for sc in ["Scenario_A_CutIn", "Scenario_B_EmergencyBraking", "Scenario_C_LowFrictionSplitMu"]:
                for label, d in [("Baseline PPO", mc_b[sc]), ("STL-Retrained PPO", mc_s[sc])]:
                    md_lines.append(
                        f"| {sc} | {label} | {100*d['violation_rate']:.1f}% | {100*d['collision_rate']:.1f}% | "
                        f"{d['mean_rho_safe']:.2f} ± {d['std_rho_safe']:.2f} | {d['min_rho_safe']:.2f} |"
                    )

    md_path = RESULTS_DIR / "benchmark_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved: {md_path}")

    csv_path = RESULTS_DIR / "benchmark_summary.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {csv_path}")


def generate_all_plots():
    set_style()
    plot_training_curves()
    plot_falsification_convergence()
    plot_all_counterexample_traces()
    plot_robustness_heatmaps()
    plot_ablation_comparison()
    plot_stl_ltl_nonsafety_analysis()
    export_summary_tables()


if __name__ == "__main__":
    generate_all_plots()
