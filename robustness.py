

from typing import Any, Callable, Dict, Tuple

import numpy as np

from vehicle import LATERAL_OVERLAP_M, LONGITUDINAL_OVERLAP_M
from ltl import LTLMonitor

_TIME_TOL = 1e-9


class STLTrajectory:
    """Stores continuous and sampled signals from vehicle simulation."""
    def __init__(self, time: np.ndarray, signals: Dict[str, np.ndarray]):
        self.time = np.asarray(time, dtype=np.float64)
        self.signals = {k: np.asarray(v, dtype=np.float64) for k, v in signals.items()}
        self.dt = float(self.time[1] - self.time[0]) if len(self.time) > 1 else 0.05
        self.length = len(self.time)

    def get(self, name: str) -> np.ndarray:
        if name not in self.signals:
            raise KeyError(f"Signal '{name}' not found in trajectory. Available: {list(self.signals.keys())}")
        return self.signals[name]


class STLMonitor:
    """
    Vectorized STL Quantitative Robustness Evaluator with Integrated LTLf Bridge.

    Covers the 3 core driving specifications:
      - Safety (invariance):
          * phi_safe:     G( d_eff(t) >= tau * v_ego(t) + d_min )
      - Non-Safety (conditional liveness & ride quality):
          * phi_progress: G_[0, T-tau_p]( road_clear -> F_[0, tau_p]( cruising | !road_clear ) )
          * phi_comfort:  G( !emergency -> (|a| <= a_max & |delta| <= delta_max) )
    """

    VALID_OBJECTIVES = (
        "safety",
        "progress",
        "comfort",
        "nonsafety",
        "composite",
        "ltl_boolean",
        "ltl_nonsafety_boolean",
    )

    def __init__(self,
                 tau_headway: float = 1.2,
                 d_min: float = 5.0,
                 a_comfort_max: float = 3.0,
                 delta_max: float = np.deg2rad(20.0),
                 v_des: float = 22.0,
                 v_margin: float = 4.0,
                 tau_progress: float = 3.0,
                 lane_half_width: float = LATERAL_OVERLAP_M,
                 emergency_margin: float = 2.0,
                 d_sense: float = 200.0):
        self.tau_headway = tau_headway
        self.d_min = d_min
        self.a_comfort_max = a_comfort_max
        self.delta_max = delta_max
        self.v_des = v_des
        self.v_margin = v_margin
        self.tau_progress = tau_progress
        self.lane_half_width = lane_half_width
        self.emergency_margin = emergency_margin
        self.d_sense = d_sense

        self.ltl_monitor = LTLMonitor(
            tau_headway=tau_headway,
            d_min=d_min,
            a_comfort_max=a_comfort_max,
            delta_max=delta_max,
            v_des=v_des,
            v_margin=v_margin,
            lane_half_width=lane_half_width,
            emergency_margin=emergency_margin,
            d_sense=d_sense,
        )

    @staticmethod
    def neg(signal: np.ndarray) -> np.ndarray:
        return -np.asarray(signal, dtype=np.float64)

    @staticmethod
    def conj(sig1: np.ndarray, sig2: np.ndarray) -> np.ndarray:
        return np.minimum(sig1, sig2)

    @staticmethod
    def disj(sig1: np.ndarray, sig2: np.ndarray) -> np.ndarray:
        return np.maximum(sig1, sig2)

    @staticmethod
    def implies(antecedent: np.ndarray, consequent: np.ndarray) -> np.ndarray:
        return np.maximum(-np.asarray(antecedent, dtype=np.float64),
                          np.asarray(consequent, dtype=np.float64))

    @staticmethod
    def always(signal: np.ndarray) -> float:
        return float(np.min(signal))

    @staticmethod
    def eventually(signal: np.ndarray) -> float:
        return float(np.max(signal))

    @staticmethod
    def _window_reduce(time: np.ndarray, signal: np.ndarray, a: float, b: float,
                       reducer: Callable, pad: float) -> np.ndarray:
        """
        out[i] = reducer(signal[j] for j with time[i]+a <= time[j] <= time[i]+b), vectorized.
        Windows that run past the end of the trace are truncated; an empty window falls back to the last sample.
        """
        n = len(time)
        lo = np.searchsorted(time, time + a - _TIME_TOL, side="left")
        hi = np.searchsorted(time, time + b + _TIME_TOL, side="right")
        width = int(np.max(hi - lo)) if n else 0
        if width <= 0:
            return np.full(n, signal[-1], dtype=np.float64)

        padded = np.concatenate([signal, np.full(width, pad)])
        idx = lo[:, None] + np.arange(width)[None, :]
        windows = np.where(idx < hi[:, None], padded[idx], pad)
        out = reducer(windows, axis=1)
        return np.where(hi > lo, out, signal[-1])

    @staticmethod
    def bounded_always(time: np.ndarray, signal: np.ndarray, a: float, b: float) -> np.ndarray:
        return STLMonitor._window_reduce(time, signal, a, b, np.min, np.inf)

    @staticmethod
    def bounded_eventually(time: np.ndarray, signal: np.ndarray, a: float, b: float) -> np.ndarray:
        return STLMonitor._window_reduce(time, signal, a, b, np.max, -np.inf)

    @classmethod
    def response(cls, time: np.ndarray, trigger: np.ndarray, target: np.ndarray,
                 horizon: float) -> Tuple[float, np.ndarray]:
        """Bounded Response: G_[0, T - horizon]( trigger -> F_[0, horizon]( target ) )."""
        f_target = cls.bounded_eventually(time, target, 0.0, horizon)
        imp = cls.implies(trigger, f_target)
        valid_mask = time <= (time[-1] - horizon + _TIME_TOL)
        rho = float(np.min(imp[valid_mask])) if np.any(valid_mask) else float(np.min(imp))
        return rho, imp

    def _effective_headway(self, traj: STLTrajectory) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (d_eff, lead_blocking_mask, headway_margin)."""
        d_rel = traj.get("d_rel")
        v_ego = traj.get("v_ego")
        if "y_lead" in traj.signals and "y_ego" in traj.signals:
            in_lane = np.abs(traj.get("y_lead") - traj.get("y_ego")) < self.lane_half_width
            blocking = in_lane & (d_rel > -LONGITUDINAL_OVERLAP_M)
            d_eff = np.where(blocking, d_rel, self.d_sense)
        else:
            blocking = np.ones(len(d_rel), dtype=bool)
            d_eff = d_rel
        margin = d_eff - (self.tau_headway * v_ego + self.d_min)
        return d_eff, blocking, margin

    def _pred_emergency(self, traj: STLTrajectory, blocking: np.ndarray,
                        headway_margin: np.ndarray) -> np.ndarray:
        """Quantitative emergency predicate (> 0 iff blocking & (margin < emergency_margin | closing > 3 m/s))."""
        v_ego = traj.get("v_ego")
        v_lead = traj.get("v_lead") if "v_lead" in traj.signals else np.full(traj.length, self.v_des)
        p_close = self.emergency_margin - headway_margin
        p_closing = (v_ego - v_lead) - 3.0
        p_emerg = np.maximum(p_close, p_closing)
        return np.where(blocking, p_emerg, -self.d_sense)

    def _pred_road_clear(self, traj: STLTrajectory, d_eff: np.ndarray,
                         blocking: np.ndarray) -> np.ndarray:
        """Quantitative road_clear predicate (> 0 iff unblocked or lead is cruising with clear headway)."""
        v_lead = traj.get("v_lead") if "v_lead" in traj.signals else np.full(traj.length, self.v_des)
        d_clear_req = self.tau_headway * self.v_des + self.d_min
        p_lead_fast = v_lead - (self.v_des - self.v_margin)
        p_lead_far = d_eff - d_clear_req
        p_clear_if_blocking = np.minimum(p_lead_fast, p_lead_far)
        return np.where(blocking, p_clear_if_blocking, self.v_margin)

    def eval_safety(self, traj: STLTrajectory) -> Tuple[float, np.ndarray]:
        """
        1. Safety Specification (Invariance — lane-gated time headway):
            phi_safe = G( d_eff(t) - (tau * v_ego(t) + d_min) >= 0 )
        """
        _, _, pred_safety = self._effective_headway(traj)
        rho_safe = float(np.min(pred_safety))
        return rho_safe, pred_safety

    def eval_progress(self, traj: STLTrajectory, conditional: bool = True) -> Tuple[float, np.ndarray]:
        """
        2. Progress Specification (Non-Safety — Conditional Liveness):
            phi_progress = G_[0, T - tau_p]( road_clear(t) ->
                               F_[0, tau_p]( v_ego(t) >= v_des - v_margin OR !road_clear(t) ) )
        """
        v_ego = traj.get("v_ego")
        pred_speed = v_ego - (self.v_des - self.v_margin)

        if not conditional:
            f_speed = self.bounded_eventually(traj.time, pred_speed, 0.0, self.tau_progress)
            valid_mask = traj.time <= (traj.time[-1] - self.tau_progress + _TIME_TOL)
            rho = float(np.min(f_speed[valid_mask])) if np.any(valid_mask) else float(np.min(f_speed))
            return rho, f_speed

        d_eff, blocking, _ = self._effective_headway(traj)
        pred_clear = self._pred_road_clear(traj, d_eff, blocking)
        target = self.disj(pred_speed, -pred_clear)
        return self.response(traj.time, pred_clear, target, self.tau_progress)

    def eval_comfort(self, traj: STLTrajectory, conditional: bool = True) -> Tuple[float, np.ndarray]:
        """
        3. Comfort Specification (Non-Safety — Conditional Ride Quality):
            phi_comfort = G( !emergency(t) -> (|a(t)| <= a_max AND |delta(t)| <= delta_max) )
        """
        a = traj.get("a")
        delta = traj.get("delta")

        pred_accel = self.a_comfort_max - np.abs(a)
        steer_scale = self.a_comfort_max / max(self.delta_max, 1e-6)
        pred_steer = (self.delta_max - np.abs(delta)) * steer_scale
        pred_raw = np.minimum(pred_accel, pred_steer)

        if not conditional:
            return float(np.min(pred_raw)), pred_raw

        _, blocking, margin = self._effective_headway(traj)
        pred_not_emerg = -self._pred_emergency(traj, blocking, margin)
        pred_comfort = self.implies(pred_not_emerg, pred_raw)
        rho_comfort = float(np.min(pred_comfort))
        return rho_comfort, pred_comfort

    def eval_nonsafety(self, traj: STLTrajectory) -> Dict[str, float]:
        """Evaluate the 2 non-safety STL specifications (Progress and Comfort)."""
        rho_progress, _ = self.eval_progress(traj, conditional=True)
        rho_comfort, _ = self.eval_comfort(traj, conditional=True)
        rho_nonsafety = min(rho_progress, rho_comfort)
        return {
            "rho_progress": float(rho_progress),
            "rho_comfort": float(rho_comfort),
            "rho_nonsafety": float(rho_nonsafety),
        }

    def eval_composite(self, traj: STLTrajectory) -> Dict[str, Any]:
        """
        Evaluates the unified 3-spec STL + LTLf system specification:
          - Quantitative STL robustness: rho_safe, rho_progress, rho_comfort, rho_nonsafety, rho_total
          - Qualitative LTLf satisfaction: ltl_safety, ltl_progress, ltl_comfort
          - Soundness verification checking that rho > 0 => LTL satisfied
        """
        rho_safe, _ = self.eval_safety(traj)
        ns = self.eval_nonsafety(traj)
        ltl = self.ltl_monitor.eval_all(traj)

        rho_total = min(rho_safe, 0.5 * ns["rho_nonsafety"])

        sound_safety = (not (rho_safe > 0.0)) or bool(ltl["ltl_safety"])
        sound_comfort = (not (ns["rho_comfort"] > 0.0)) or bool(ltl["ltl_comfort"])

        return {
            "rho_total": float(rho_total),
            "rho_safe": float(rho_safe),
            "rho_nonsafety": float(ns["rho_nonsafety"]),
            "rho_progress": float(ns["rho_progress"]),
            "rho_comfort": float(ns["rho_comfort"]),
            "min_distance": float(np.min(traj.get("d_rel"))),
            "is_unsafe": bool(rho_safe < 0.0),
            "is_nonsafety_violated": bool(ns["rho_nonsafety"] < 0.0),
            "is_violated": bool(rho_total < 0.0),
            "ltl_safety": bool(ltl["ltl_safety"]),
            "ltl_progress": bool(ltl["ltl_progress"]),
            "ltl_comfort": bool(ltl["ltl_comfort"]),
            "ltl_all_safety": bool(ltl["ltl_all_safety"]),
            "ltl_all_nonsafety": bool(ltl["ltl_all_nonsafety"]),
            "ltl_all_satisfied": bool(ltl["ltl_all_satisfied"]),
            "ltl_nonsafety_rate": float(ltl["ltl_nonsafety_rate"]),
            "stl_ltl_sound": bool(sound_safety and sound_comfort),
        }

    _OBJECTIVE_KEYS = {
        "safety": "rho_safe",
        "progress": "rho_progress",
        "comfort": "rho_comfort",
        "nonsafety": "rho_nonsafety",
        "composite": "rho_total",
    }

    def eval_objective(self, traj: STLTrajectory, objective: str = "safety") -> Tuple[float, Dict[str, Any]]:
        """Evaluate a trajectory and return (scalar_cost, full_eval_dict) for the requested objective."""
        if objective not in self.VALID_OBJECTIVES:
            raise ValueError(f"Unknown objective '{objective}'. Must be one of {self.VALID_OBJECTIVES}")
        eval_dict = self.eval_composite(traj)
        if objective in self._OBJECTIVE_KEYS:
            cost = eval_dict[self._OBJECTIVE_KEYS[objective]]
        elif objective == "ltl_boolean":
            cost = 1.0 if eval_dict["ltl_safety"] else -1.0
        else:
            cost = 1.0 if eval_dict["ltl_all_nonsafety"] else -1.0
        return float(cost), eval_dict
