import itertools
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import cma
import numpy as np
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from ppo_network import ActorCritic
from highway_driving_env import HighwayDrivingEnv
from robustness import STLMonitor, STLTrajectory

NOMINAL_DISTURBANCE: Dict[str, float] = {
    "x0_lead": 40.0, "y0_lead": 0.0, "v0_lead": 22.0, "v0_ego": 20.0,
    "t_cut_in": 999.0, "duration_cut_in": 2.5, "y_target": 0.0,
    "t_brake": 999.0, "a_brake": 0.0, "mu_road": 1.0,
}

PARAM_ALIASES = {"d_init": "x0_lead"}


class DisturbanceDomain:
    """
    Bounds for the searched disturbance parameters (the box Theta), plus ``fixed`` scenario parameters
    applied to every rollout but not searched (e.g. ``{"y0_lead": 3.5}`` for an adjacent-lane cut-in).

    The search algorithms work in the normalized unit cube [0, 1]^d so that no parameter's physical
    scale dominates the GP kernel length-scales or the CMA-ES covariance; ``from_unit`` maps back.
    """
    def __init__(self, bounds: Dict[str, Tuple[float, float]], fixed: Optional[Dict[str, float]] = None):
        self.bounds = bounds
        self.fixed = dict(fixed or {})
        self.param_names = list(bounds.keys())
        self.dim = len(self.param_names)
        self.lows = np.array([bounds[k][0] for k in self.param_names], dtype=np.float64)
        self.highs = np.array([bounds[k][1] for k in self.param_names], dtype=np.float64)
        self.spans = self.highs - self.lows

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        """Map a point of [0,1]^d to physical parameter values."""
        return self.lows + np.clip(u, 0.0, 1.0) * self.spans

    def to_unit(self, theta: np.ndarray) -> np.ndarray:
        return (np.asarray(theta) - self.lows) / np.where(self.spans > 0, self.spans, 1.0)

    def sample_uniform(self, rng: np.random.Generator) -> np.ndarray:
        return self.from_unit(rng.random(self.dim))

    def to_dict(self, theta: np.ndarray) -> Dict[str, float]:
        theta_clipped = np.clip(theta, self.lows, self.highs)
        return {name: float(theta_clipped[i]) for i, name in enumerate(self.param_names)}


class FalsificationResult:
    """Container for falsification experiment results."""
    def __init__(self, method_name: str):
        self.method_name = method_name
        self.iterations = 0
        self.falsified = False
        self.first_violation_iter = -1
        self.collision_history: List[bool] = []
        self.first_collision_iter = -1
        self.min_robustness = float("inf")
        self.best_theta: Optional[np.ndarray] = None
        self.robustness_history: List[float] = []
        self.theta_history: List[np.ndarray] = []
        self.eval_times: List[float] = []
        self.worst_trajectory: Optional[STLTrajectory] = None
        self.worst_stats: Dict[str, Any] = {}

    def to_json_dict(self, domain: DisturbanceDomain) -> Dict[str, Any]:
        """JSON-serializable summary of this run."""
        return {
            "falsified": bool(self.falsified),
            "first_violation_iter": int(self.first_violation_iter),
            "n_violations": int(sum(c < 0 for c in self.robustness_history)),
            "first_collision_iter": int(self.first_collision_iter),
            "n_collisions": int(sum(self.collision_history)),
            "min_robustness": float(self.min_robustness),
            "best_theta": domain.to_dict(self.best_theta) if self.best_theta is not None else {},
            "worst_stats": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
                            for k, v in self.worst_stats.items()},
            "robustness_history": [float(c) for c in self.robustness_history],
            "mean_eval_time": float(np.mean(self.eval_times)) if self.eval_times else 0.0,
        }


class FalsificationEngine:
    """
    Executes black-box adversarial search to solve:
        min_{theta in Theta} rho(Phi, x(theta))

    Supported ``objective`` values (from ``STLMonitor.VALID_OBJECTIVES``):
      - ``"safety"`` (default): minimizes rho_safe (invariance headway safety)
      - ``"progress"``: minimizes conditional liveness robustness rho_progress
      - ``"comfort"``: minimizes conditional non-emergency comfort rho_comfort
      - ``"nonsafety"``: minimizes min(rho_progress, rho_comfort)
      - ``"composite"``: minimizes min(rho_safe, 0.5 * rho_nonsafety)
      - ``"ltl_boolean"``: qualitative +1/-1 LTLf safety objective (flat landscape baseline)
      - ``"ltl_nonsafety_boolean"``: qualitative +1/-1 LTLf non-safety objective
    """
    def __init__(self, env: HighwayDrivingEnv, policy: ActorCritic, domain: DisturbanceDomain,
                 objective: str = "safety", seed: int = 42):
        if objective not in STLMonitor.VALID_OBJECTIVES:
            raise ValueError(f"objective must be one of {STLMonitor.VALID_OBJECTIVES}, got '{objective}'")
        self.env = env
        self.policy = policy
        self.domain = domain
        self.objective = objective
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.monitor = STLMonitor(
            tau_headway=env.tau_headway,
            d_min=env.d_min,
            v_des=env.v_des,
        )

    def _env_params(self, theta: np.ndarray) -> Dict[str, float]:
        params = dict(NOMINAL_DISTURBANCE)
        params.update(self.domain.fixed)
        for name, value in self.domain.to_dict(theta).items():
            params[PARAM_ALIASES.get(name, name)] = value
        return params

    def simulate_and_evaluate(self, theta: np.ndarray) -> Tuple[float, Dict[str, Any], STLTrajectory]:
        """
        Runs a full closed-loop rollout under disturbance theta and evaluates STL robustness.
        Returns (cost, evaluation dict, trajectory).
        """
        self.env.set_disturbance(self._env_params(theta))
        obs, _ = self.env.reset()
        done = False
        collided = off_road = False

        while not done:
            action = self.policy.act_numpy(obs, deterministic=True)
            obs, _, term, trunc, info = self.env.step(action)
            done = term or trunc
            collided = collided or info["is_collision"]
            off_road = off_road or info["is_off_road"]

        traj = self.env.get_trajectory()
        cost, eval_dict = self.monitor.eval_objective(traj, self.objective)
        eval_dict["collision"] = collided
        eval_dict["off_road"] = off_road

        return cost, eval_dict, traj

    def initial_robustness(self, theta: np.ndarray) -> float:
        """rho_safe at t = 0 only (no simulation): must be > 0 or the 'counterexample' is trivial."""
        self.env.set_disturbance(self._env_params(theta))
        self.env.reset()
        rho0, _ = self.monitor.eval_safety(self.env.get_trajectory())
        return rho0

    def assert_initially_safe(self, n_random: int = 200) -> float:
        """
        Checks every box corner plus random interior points. Raises if any initial condition in the
        domain already violates the safety spec at t = 0 (which would make falsification trivial).
        Returns the minimum initial robustness found.
        """
        rng = np.random.default_rng(0)
        corners = [np.array(c) for c in itertools.product(*zip(self.domain.lows, self.domain.highs))]
        points = corners + [self.domain.sample_uniform(rng) for _ in range(n_random)]
        rho_min = min(self.initial_robustness(p) for p in points)
        if rho_min <= 0.0:
            raise ValueError(
                f"Disturbance domain contains initial states that already violate the safety spec "
                f"(min rho_safe(0) = {rho_min:.2f} <= 0). Tighten the bounds (e.g. increase d_init).")
        return rho_min

    def _evaluate_and_record(self, res: FalsificationResult, theta: np.ndarray, t_start: float, tag: str) -> float:
        """Simulate theta, update the running result record, and return the cost."""
        cost, eval_dict, traj = self.simulate_and_evaluate(theta)

        res.iterations += 1
        res.robustness_history.append(cost)
        res.theta_history.append(theta)
        res.eval_times.append(time.time() - t_start)
        collided = bool(eval_dict["collision"])
        res.collision_history.append(collided)
        if collided and res.first_collision_iter < 0:
            res.first_collision_iter = res.iterations

        if cost < res.min_robustness:
            res.min_robustness = cost
            res.best_theta = theta
            res.worst_trajectory = traj
            res.worst_stats = eval_dict

        if cost < 0 and not res.falsified:
            res.falsified = True
            res.first_violation_iter = res.iterations
            print(f"  [!] Falsification achieved at {tag} {res.iterations}! rho = {cost:.2f}")

        return cost

    def run_random_search(self, n_iterations: int = 50) -> FalsificationResult:
        res = FalsificationResult("Uniform Random Search")
        rng = np.random.default_rng(self.seed)
        print(f"--- Running {res.method_name} ({n_iterations} iterations) ---")

        for _ in range(n_iterations):
            t_start = time.time()
            theta = self.domain.sample_uniform(rng)
            self._evaluate_and_record(res, theta, t_start, "iteration")

        print(f"Random Search Done: Min rho = {res.min_robustness:.2f}, Falsified = {res.falsified}")
        return res

    def run_bayesian_optimization(self, n_iterations: int = 50, n_init: int = 10,
                                  kappa: float = 2.0, min_dist: float = 1e-2) -> FalsificationResult:
        res = FalsificationResult("Bayesian Optimization (GP-LCB)")
        rng = np.random.default_rng(self.seed)
        print(f"--- Running {res.method_name} ({n_iterations} iterations) ---")

        dim = self.domain.dim
        kernel = Matern(length_scale=np.ones(dim), length_scale_bounds=(1e-2, 1e2), nu=2.5)
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, alpha=1e-4,
                                      normalize_y=True, random_state=self.seed)

        X_train: List[np.ndarray] = []
        y_train: List[float] = []

        for _ in range(min(n_init, n_iterations)):
            t_start = time.time()
            u = rng.random(dim)
            cost = self._evaluate_and_record(res, self.domain.from_unit(u), t_start, "initial sample")
            X_train.append(u)
            y_train.append(cost)

        for _ in range(n_init, n_iterations):
            t_start = time.time()
            X_arr = np.array(X_train)
            y_arr = np.array(y_train)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                gp.fit(X_arr, y_arr)

            def eval_acq_batch(pts: np.ndarray) -> np.ndarray:
                mu, sigma = gp.predict(pts, return_std=True)
                return mu - kappa * sigma

            def acq_single(x: np.ndarray) -> float:
                return float(eval_acq_batch(x.reshape(1, -1))[0])

            candidates = rng.random((500, dim))
            cand_vals = eval_acq_batch(candidates)
            top_indices = np.argsort(cand_vals)[:5]

            best_u = None
            best_val = float("inf")
            for idx in top_indices:
                opt_res = minimize(acq_single, candidates[idx], method="L-BFGS-B", bounds=[(0.0, 1.0)] * dim)
                u_cand = np.clip(opt_res.x, 0.0, 1.0)
                dists = np.linalg.norm(X_arr - u_cand, axis=1)
                if np.min(dists) >= min_dist and opt_res.fun < best_val:
                    best_val = float(opt_res.fun)
                    best_u = u_cand

            if best_u is None:
                dists_all = np.min(np.linalg.norm(candidates[:, None, :] - X_arr[None, :, :], axis=2), axis=1)
                valid = np.where(dists_all >= min_dist)[0]
                if len(valid) > 0:
                    best_u = candidates[valid[np.argmin(cand_vals[valid])]]
                else:
                    best_u = candidates[np.argmin(cand_vals)]

            cost = self._evaluate_and_record(res, self.domain.from_unit(best_u), t_start, "BO-LCB iteration")
            X_train.append(best_u)
            y_train.append(cost)

        print(f"{res.method_name} Done: Min rho = {res.min_robustness:.2f}, Falsified = {res.falsified}")
        return res

    def run_cma_es(self, n_iterations: int = 50) -> FalsificationResult:
        res = FalsificationResult("CMA-ES")
        print(f"--- Running {res.method_name} ({n_iterations} iterations) ---")

        dim = self.domain.dim
        es = cma.CMAEvolutionStrategy(0.5 * np.ones(dim), 0.25, {
            'bounds': [0.0, 1.0],
            'maxfevals': n_iterations,
            'verbose': -9,
            'seed': self.seed
        })

        while not es.stop() and res.iterations < n_iterations:
            solutions = es.ask()
            costs = []
            for u in solutions:
                if res.iterations >= n_iterations:
                    break
                t_start = time.time()
                theta = self.domain.from_unit(np.clip(u, 0.0, 1.0))
                costs.append(self._evaluate_and_record(res, theta, t_start, "CMA-ES eval"))
            if len(costs) < len(solutions):
                break
            es.tell(solutions, costs)

        print(f"CMA-ES Done: Min rho = {res.min_robustness:.2f}, Falsified = {res.falsified}")
        return res
