import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Optional, Tuple

from vehicle import (KinematicBicycleVehicle, VehicleState, LeadVehicle,
                     LATERAL_OVERLAP_M, LONGITUDINAL_OVERLAP_M)
from robustness import STLTrajectory


class HighwayDrivingEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self,
                 dt: float = 0.05,
                 episode_duration: float = 8.0,
                 v_des: float = 22.0,
                 tau_headway: float = 1.2,
                 d_min: float = 5.0,
                 max_lateral_offset: float = 3.5,
                 stl_reward_weight: float = 0.0,
                 stl_nonsafety_weight: float = 0.0):
        super().__init__()
        self.dt = dt
        self.episode_duration = episode_duration
        self.max_steps = int(round(episode_duration / dt))
        self.v_des = v_des
        self.tau_headway = tau_headway
        self.d_min = d_min
        self.max_lateral_offset = max_lateral_offset
        self.stl_reward_weight = stl_reward_weight
        self.stl_nonsafety_weight = stl_nonsafety_weight

        self.ego_model = KinematicBicycleVehicle()
        self.lead_model = LeadVehicle()

        self.action_space = spaces.Box(
            low=np.array([-6.0, -0.35], dtype=np.float32),
            high=np.array([3.5, 0.35], dtype=np.float32),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=np.array([-10.0, -30.0, 0.0, -10.0, -np.pi, -10.0], dtype=np.float32),
            high=np.array([200.0, 30.0, 45.0, 10.0, np.pi, 10.0], dtype=np.float32),
            dtype=np.float32
        )

        self.disturbance_params = {
            "t_cut_in": 999.0,
            "duration_cut_in": 2.5,
            "y_target": 0.0,
            "t_brake": 999.0,
            "a_brake": 0.0,
            "mu_road": 1.0,
            "x0_lead": 40.0,
            "y0_lead": 0.0,
            "v0_lead": 22.0,
            "v0_ego": 20.0
        }

        self.step_count = 0
        self.sim_time = 0.0
        self.ego_state = VehicleState(x=0.0, y=0.0, psi=0.0, v=20.0)
        self.history = {}

    def set_disturbance(self, params: Dict[str, Any]):
        """Inject adversarial disturbance parameters into environment."""
        self.disturbance_params.update(params)

    def _headway(self) -> float:
        """Bumper-to-bumper longitudinal gap to the lead vehicle (m)."""
        return (self.lead_model.state.x - self.ego_state.x) - self.ego_model.length

    def _get_obs(self) -> np.ndarray:
        v_rel = self.lead_model.state.v - self.ego_state.v
        y_rel_lead = self.lead_model.state.y - self.ego_state.y

        obs = np.array([
            self._headway(),
            v_rel,
            self.ego_state.v,
            self.ego_state.y,
            self.ego_state.psi,
            y_rel_lead
        ], dtype=np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.step_count = 0
        self.sim_time = 0.0

        p = self.disturbance_params
        self.ego_state = VehicleState(x=0.0, y=0.0, psi=0.0, v=p.get("v0_ego", 20.0))
        self.lead_model.reset(
            x0=p.get("x0_lead", 40.0),
            y0=p.get("y0_lead", 0.0),
            v0=p.get("v0_lead", 22.0)
        )

        self.history = {
            "time": [],
            "x_ego": [], "y_ego": [], "psi_ego": [], "v_ego": [],
            "a": [], "delta": [],
            "x_lead": [], "y_lead": [], "v_lead": [],
            "d_rel": []
        }
        self._record_step(0.0, 0.0)

        return self._get_obs(), {}

    def _record_step(self, a: float, delta: float):
        self.history["time"].append(self.sim_time)
        self.history["x_ego"].append(self.ego_state.x)
        self.history["y_ego"].append(self.ego_state.y)
        self.history["psi_ego"].append(self.ego_state.psi)
        self.history["v_ego"].append(self.ego_state.v)
        self.history["a"].append(a)
        self.history["delta"].append(delta)
        self.history["x_lead"].append(self.lead_model.state.x)
        self.history["y_lead"].append(self.lead_model.state.y)
        self.history["v_lead"].append(self.lead_model.state.v)
        self.history["d_rel"].append(self._headway())

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        a = float(action[0])
        delta = float(action[1])
        p = self.disturbance_params
        mu = p.get("mu_road", 1.0)

        self.lead_model.step(
            t=self.sim_time,
            dt=self.dt,
            t_cut_in=p.get("t_cut_in", 999.0),
            duration_cut_in=p.get("duration_cut_in", 2.5),
            y_target=p.get("y_target", 0.0),
            t_brake=p.get("t_brake", 999.0),
            a_brake=p.get("a_brake", 0.0)
        )

        self.ego_state = self.ego_model.step_rk4(self.ego_state, a, delta, self.dt, mu=mu)

        self.step_count += 1
        self.sim_time += self.dt
        self._record_step(a, delta)

        obs = self._get_obs()
        d_rel = self._headway()
        y_rel_lead = self.lead_model.state.y - self.ego_state.y
        lead_blocking = abs(y_rel_lead) < LATERAL_OVERLAP_M and d_rel > -LONGITUDINAL_OVERLAP_M

        is_collision = bool(d_rel <= 0.0 and lead_blocking)
        is_off_road = bool(abs(self.ego_state.y) > self.max_lateral_offset)
        reward = self._compute_reward(a, delta, d_rel, lead_blocking, is_collision, is_off_road)

        terminated = is_collision or is_off_road
        truncated = self.step_count >= self.max_steps
        info = {
            "is_collision": is_collision,
            "is_off_road": is_off_road,
            "d_rel": d_rel,
            "sim_time": self.sim_time,
        }
        return obs, reward, terminated, truncated, info

    def _compute_reward(self, a: float, delta: float, d_rel: float,
                        lead_blocking: bool, is_collision: bool, is_off_road: bool) -> float:
        r_speed = -0.15 * ((self.ego_state.v - self.v_des) / self.v_des)**2

        d_safe = self.tau_headway * self.ego_state.v + self.d_min
        headway_margin = d_rel - d_safe
        v_rel = self.lead_model.state.v - self.ego_state.v
        if lead_blocking and headway_margin < 0:
            r_safety = -3.0 * (headway_margin / d_safe)**2 - 0.15 * abs(headway_margin) / 10.0
            if v_rel < 0:
                r_safety -= 0.05 * (v_rel / 10.0)**2
        else:
            r_safety = 0.1

        r_stl = 0.0
        if self.stl_reward_weight > 0.0 and lead_blocking:
            if headway_margin < 0.0:
                r_stl = -self.stl_reward_weight * (abs(headway_margin) / 5.0 + 0.5 * (headway_margin / 10.0)**2)
            elif headway_margin < 4.0 and v_rel < -1.0:
                r_stl = -self.stl_reward_weight * 0.15 * ((4.0 - headway_margin) / 4.0) * abs(v_rel) / 5.0

        r_stl_nonsafety = 0.0
        if self.stl_nonsafety_weight > 0.0:
            v_cruise_min = self.v_des - 4.0
            d_clear_req = self.tau_headway * self.v_des + self.d_min
            road_clear = (not lead_blocking) or (self.lead_model.state.v >= v_cruise_min and d_rel >= d_clear_req)
            if road_clear and self.ego_state.v < v_cruise_min:
                r_stl_nonsafety -= self.stl_nonsafety_weight * 0.4 * ((v_cruise_min - self.ego_state.v) / 4.0)
            is_emergency = lead_blocking and (headway_margin < 2.0 or v_rel < -3.0)
            if not is_emergency:
                if abs(a) > 3.0:
                    r_stl_nonsafety -= self.stl_nonsafety_weight * 0.25 * (abs(a) - 3.0)
                delta_tol = np.deg2rad(20.0)
                if abs(delta) > delta_tol:
                    r_stl_nonsafety -= self.stl_nonsafety_weight * 0.5 * (abs(delta) - delta_tol)

        r_comfort = (
            -0.02 * (a / 3.5)**2
            - 0.05 * (delta / 0.35)**2
            - 0.1 * (self.ego_state.y**2)
            - 0.05 * (self.ego_state.psi**2)
        )
        r_collision = -60.0 if is_collision else 0.0
        r_off_road = -25.0 if is_off_road else 0.0
        return float(r_speed + r_safety + r_stl + r_stl_nonsafety + r_comfort + r_collision + r_off_road)

    def get_trajectory(self) -> STLTrajectory:
        """Export recorded simulation trace into an STLTrajectory object for verification."""
        time_arr = np.array(self.history["time"], dtype=np.float64)
        sig_dict = {k: np.array(v, dtype=np.float64) for k, v in self.history.items() if k != "time"}
        return STLTrajectory(time_arr, sig_dict)
