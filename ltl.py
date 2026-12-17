

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from vehicle import LATERAL_OVERLAP_M, LONGITUDINAL_OVERLAP_M


class LTLFormula:
    """Base class for finite-trace Linear Temporal Logic (LTLf) formulas."""

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        """Return Boolean array of length T where out[t] == (trace, t |= phi)."""
        raise NotImplementedError

    def satisfied(self, aps: Dict[str, np.ndarray]) -> bool:
        """Return True iff trace |= phi at t = 0."""
        res = self.eval_trace(aps)
        return bool(res[0]) if len(res) > 0 else False

    def __invert__(self) -> LTLFormula:
        return Not(self)

    def __and__(self, other: LTLFormula) -> LTLFormula:
        return And(self, other)

    def __or__(self, other: LTLFormula) -> LTLFormula:
        return Or(self, other)

    def __rshift__(self, other: LTLFormula) -> LTLFormula:
        """Logical implication: (phi >> psi) represents (phi -> psi)."""
        return Implies(self, other)


@dataclass(frozen=True)
class AP(LTLFormula):
    """Atomic proposition evaluated directly from a named Boolean signal."""
    name: str

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        if self.name not in aps:
            raise KeyError(f"Atomic proposition '{self.name}' not found. Available: {list(aps.keys())}")
        return np.asarray(aps[self.name], dtype=bool)

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Not(LTLFormula):
    sub: LTLFormula

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        return ~self.sub.eval_trace(aps)

    def __str__(self) -> str:
        return f"!({self.sub})"


@dataclass(frozen=True)
class And(LTLFormula):
    left: LTLFormula
    right: LTLFormula

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        return self.left.eval_trace(aps) & self.right.eval_trace(aps)

    def __str__(self) -> str:
        return f"({self.left} & {self.right})"


@dataclass(frozen=True)
class Or(LTLFormula):
    left: LTLFormula
    right: LTLFormula

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        return self.left.eval_trace(aps) | self.right.eval_trace(aps)

    def __str__(self) -> str:
        return f"({self.left} | {self.right})"


@dataclass(frozen=True)
class Implies(LTLFormula):
    antecedent: LTLFormula
    consequent: LTLFormula

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        return (~self.antecedent.eval_trace(aps)) | self.consequent.eval_trace(aps)

    def __str__(self) -> str:
        return f"({self.antecedent} -> {self.consequent})"


@dataclass(frozen=True)
class Next(LTLFormula):
    """Strong Next (X phi): true at t iff t + 1 < T and phi holds at t + 1."""
    sub: LTLFormula

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        val = self.sub.eval_trace(aps)
        out = np.zeros_like(val, dtype=bool)
        if len(val) > 1:
            out[:-1] = val[1:]
        return out

    def __str__(self) -> str:
        return f"X({self.sub})"


@dataclass(frozen=True)
class Always(LTLFormula):
    """Globally (G phi): out[t] = AND_{k=t}^{T-1} phi[k]."""
    sub: LTLFormula

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        val = self.sub.eval_trace(aps)
        if len(val) == 0:
            return val
        return np.logical_and.accumulate(val[::-1])[::-1]

    def __str__(self) -> str:
        return f"G({self.sub})"


@dataclass(frozen=True)
class Eventually(LTLFormula):
    """Finally (F phi): out[t] = OR_{k=t}^{T-1} phi[k]."""
    sub: LTLFormula

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        val = self.sub.eval_trace(aps)
        if len(val) == 0:
            return val
        return np.logical_or.accumulate(val[::-1])[::-1]

    def __str__(self) -> str:
        return f"F({self.sub})"


@dataclass(frozen=True)
class Until(LTLFormula):
    """Strong Until (phi U psi): exists k >= t with psi[k] and phi[j] for all t <= j < k."""
    left: LTLFormula
    right: LTLFormula

    def eval_trace(self, aps: Dict[str, np.ndarray]) -> np.ndarray:
        p = self.left.eval_trace(aps)
        q = self.right.eval_trace(aps)
        n = len(p)
        out = np.zeros(n, dtype=bool)
        if n == 0:
            return out
        out[-1] = q[-1]
        for t in range(n - 2, -1, -1):
            out[t] = q[t] or (p[t] and out[t + 1])
        return out

    def __str__(self) -> str:
        return f"({self.left} U {self.right})"


def X(phi: LTLFormula) -> LTLFormula: return Next(phi)
def G(phi: LTLFormula) -> LTLFormula: return Always(phi)
def F(phi: LTLFormula) -> LTLFormula: return Eventually(phi)
def U(phi: LTLFormula, psi: LTLFormula) -> LTLFormula: return Until(phi, psi)


@dataclass(frozen=True)
class SpecDescriptor:
    """Metadata describing a temporal logic specification and its class."""
    name: str
    category: str
    property_type: str
    formula_str: str
    formula: LTLFormula


class LTLMonitor:
    """
    Finite-trace LTL (LTLf) monitor for autonomous highway driving covering
    the 3 core specifications: Safety, Conditional Progress, and Conditional Comfort.
    """

    def __init__(self,
                 tau_headway: float = 1.2,
                 d_min: float = 5.0,
                 a_comfort_max: float = 3.0,
                 delta_max: float = np.deg2rad(20.0),
                 v_des: float = 22.0,
                 v_margin: float = 4.0,
                 lane_half_width: float = LATERAL_OVERLAP_M,
                 emergency_margin: float = 2.0,
                 d_sense: float = 200.0):
        self.tau_headway = tau_headway
        self.d_min = d_min
        self.a_comfort_max = a_comfort_max
        self.delta_max = delta_max
        self.v_des = v_des
        self.v_margin = v_margin
        self.lane_half_width = lane_half_width
        self.emergency_margin = emergency_margin
        self.d_sense = d_sense

        self.specs: Dict[str, SpecDescriptor] = self._build_specs()

    def _build_specs(self) -> Dict[str, SpecDescriptor]:
        lead_blocking = AP("lead_blocking")
        safe_headway = AP("safe_headway")
        road_clear = AP("road_clear")
        cruising = AP("cruising")
        emergency = AP("emergency")
        comfortable = AP("comfortable")

        specs = [
            SpecDescriptor(
                name="ltl_safety",
                category="safety",
                property_type="invariance",
                formula_str="G(lead_blocking -> safe_headway)",
                formula=G(lead_blocking >> safe_headway),
            ),
            SpecDescriptor(
                name="ltl_progress",
                category="non-safety",
                property_type="liveness",
                formula_str="G(road_clear -> F(cruising | !road_clear))",
                formula=G(road_clear >> F(cruising | ~road_clear)),
            ),
            SpecDescriptor(
                name="ltl_comfort",
                category="non-safety",
                property_type="comfort",
                formula_str="G(!emergency -> comfortable)",
                formula=G((~emergency) >> comfortable),
            ),
        ]
        return {s.name: s for s in specs}

    def extract_atomic_propositions(self, traj) -> Dict[str, np.ndarray]:
        """Convert continuous signals in an STLTrajectory into named Boolean AP traces."""
        d_rel = traj.get("d_rel")
        v_ego = traj.get("v_ego")
        a = traj.get("a")
        delta = traj.get("delta")

        n = len(d_rel)
        y_ego = traj.get("y_ego") if "y_ego" in traj.signals else np.zeros(n, dtype=np.float64)
        v_lead = traj.get("v_lead") if "v_lead" in traj.signals else np.full(n, self.v_des, dtype=np.float64)

        if "y_lead" in traj.signals and "y_ego" in traj.signals:
            in_lane = np.abs(traj.get("y_lead") - y_ego) < self.lane_half_width
            lead_blocking = in_lane & (d_rel > -LONGITUDINAL_OVERLAP_M)
            d_eff = np.where(lead_blocking, d_rel, self.d_sense)
        else:
            lead_blocking = np.ones(n, dtype=bool)
            d_eff = d_rel

        d_safe = self.tau_headway * v_ego + self.d_min
        headway_margin = d_eff - d_safe

        safe_headway = headway_margin >= 0.0

        d_clear_req = self.tau_headway * self.v_des + self.d_min
        road_clear = (~lead_blocking) | (
            (v_lead >= (self.v_des - self.v_margin)) & (d_eff >= d_clear_req)
        )
        cruising = v_ego >= (self.v_des - self.v_margin)

        emergency = lead_blocking & (
            (headway_margin < self.emergency_margin) | ((v_lead - v_ego) < -3.0)
        )
        comfortable = (np.abs(a) <= self.a_comfort_max) & (np.abs(delta) <= self.delta_max)

        return {
            "lead_blocking": lead_blocking,
            "safe_headway": safe_headway,
            "road_clear": road_clear,
            "cruising": cruising,
            "emergency": emergency,
            "comfortable": comfortable,
        }

    def eval_spec(self, name: str, traj) -> Tuple[bool, np.ndarray]:
        """Evaluate a single named LTL specification on a trajectory."""
        aps = self.extract_atomic_propositions(traj)
        trace = self.specs[name].formula.eval_trace(aps)
        return bool(trace[0]) if len(trace) > 0 else False, trace

    def eval_all(self, traj) -> Dict[str, bool | float]:
        """Evaluate all 3 LTL specifications (Safety, Progress, Comfort) on ``traj``."""
        aps = self.extract_atomic_propositions(traj)
        results: Dict[str, bool | float] = {}
        safety_vals: List[bool] = []
        nonsafety_vals: List[bool] = []

        for name, desc in self.specs.items():
            sat = desc.formula.satisfied(aps)
            results[name] = sat
            if desc.category == "safety":
                safety_vals.append(sat)
            else:
                nonsafety_vals.append(sat)

        results["ltl_all_safety"] = all(safety_vals)
        results["ltl_all_nonsafety"] = all(nonsafety_vals)
        results["ltl_all_satisfied"] = all(safety_vals) and all(nonsafety_vals)
        results["ltl_nonsafety_rate"] = float(np.mean(nonsafety_vals)) if nonsafety_vals else 1.0
        return results

    def describe_specs(self) -> List[Dict[str, str]]:
        """Return structured metadata for reporting/tables."""
        return [
            {
                "name": s.name,
                "category": s.category,
                "property_type": s.property_type,
                "formula": s.formula_str,
            }
            for s in self.specs.values()
        ]
