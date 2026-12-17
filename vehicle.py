
import numpy as np

LATERAL_OVERLAP_M = 1.8

LONGITUDINAL_OVERLAP_M = 9.0


class VehicleState:
    """Represents continuous state of a vehicle."""
    def __init__(self, x=0.0, y=0.0, psi=0.0, v=0.0):
        self.x = float(x)
        self.y = float(y)
        self.psi = float(psi)
        self.v = float(v)

    def to_array(self):
        return np.array([self.x, self.y, self.psi, self.v], dtype=np.float32)

    def copy(self):
        return VehicleState(self.x, self.y, self.psi, self.v)

    def __repr__(self):
        return f"VehicleState(x={self.x:.2f}, y={self.y:.2f}, psi={self.psi:.2f}, v={self.v:.2f})"


class KinematicBicycleVehicle:
    """
    Kinematic Bicycle Model for vehicle motion.
    Governed by:
        x_dot = v * cos(psi + beta)
        y_dot = v * sin(psi + beta)
        psi_dot = (v / lr) * sin(beta)
        v_dot = a
    where beta = arctan((lr / (lf + lr)) * tan(delta))
    """
    def __init__(self, 
                 lf=1.2, 
                 lr=1.6, 
                 max_accel=3.5, 
                 min_accel=-6.0, 
                 max_steer=np.deg2rad(25.0),
                 length=4.5,
                 width=2.0):
        self.lf = lf
        self.lr = lr
        self.L = lf + lr
        self.max_accel = max_accel
        self.min_accel = min_accel
        self.max_steer = max_steer
        self.length = length
        self.width = width

    def compute_derivatives(self, state: VehicleState, a: float, delta: float, mu: float = 1.0):
        """Compute state derivatives with physical saturation and tire friction limit mu."""
        g = 9.81
        max_total_accel = mu * g
        
        delta_clipped = np.clip(delta, -self.max_steer, self.max_steer)
        
        beta = np.arctan((self.lr / self.L) * np.tan(delta_clipped))
        
        a_effective = np.clip(a, max(self.min_accel, -max_total_accel), min(self.max_accel, max_total_accel))
        
        v = max(state.v, 0.0)
        
        x_dot = v * np.cos(state.psi + beta)
        y_dot = v * np.sin(state.psi + beta)
        psi_dot = (v / self.lr) * np.sin(beta)
        v_dot = a_effective
        
        if state.v <= 0.0 and a_effective < 0:
            v_dot = 0.0

        return np.array([x_dot, y_dot, psi_dot, v_dot]), a_effective, delta_clipped

    def step_rk4(self, state: VehicleState, a: float, delta: float, dt: float, mu: float = 1.0) -> VehicleState:
        """4th-order Runge-Kutta numerical integration step."""
        s0 = state.to_array()
        
        k1, a_eff, delta_eff = self.compute_derivatives(state, a, delta, mu)
        
        s_mid1 = VehicleState(*(s0 + 0.5 * dt * k1))
        k2, _, _ = self.compute_derivatives(s_mid1, a, delta, mu)
        
        s_mid2 = VehicleState(*(s0 + 0.5 * dt * k2))
        k3, _, _ = self.compute_derivatives(s_mid2, a, delta, mu)
        
        s_end = VehicleState(*(s0 + dt * k3))
        k4, _, _ = self.compute_derivatives(s_end, a, delta, mu)
        
        s_next = s0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        next_v = max(0.0, float(s_next[3]))
        
        return VehicleState(x=float(s_next[0]), y=float(s_next[1]), psi=float(s_next[2]), v=next_v)


class LeadVehicle:
    """
    Parametric lead vehicle executing scripted disturbance maneuvers:
    - Cruising at velocity v_lead
    - Sudden emergency braking at t_brake with deceleration a_brake
    - Cut-in maneuver from lane y_start to y_target starting at t_cut_in
    """
    def __init__(self, x0=35.0, y0=0.0, v0=22.0):
        self.state = VehicleState(x=x0, y=y0, psi=0.0, v=v0)
        self.x0 = x0
        self.y0 = y0
        self.v0 = v0

    def reset(self, x0=None, y0=None, v0=None):
        if x0 is not None: self.x0 = x0
        if y0 is not None: self.y0 = y0
        if v0 is not None: self.v0 = v0
        self.state = VehicleState(x=self.x0, y=self.y0, psi=0.0, v=self.v0)

    def step(self, t: float, dt: float, 
             t_cut_in: float = 999.0, 
             duration_cut_in: float = 2.5, 
             y_target: float = 0.0,
             t_brake: float = 999.0, 
             a_brake: float = 0.0):
        """Update lead vehicle state based on time-dependent disturbance parameters."""
        if t >= t_brake:
            a = a_brake
        else:
            a = 0.0
            
        next_v = max(0.0, self.state.v + a * dt)
        
        if t_cut_in <= t <= (t_cut_in + duration_cut_in):
            progress = (t - t_cut_in) / duration_cut_in
            y_diff = y_target - self.y0
            next_y = self.y0 + y_diff * (3.0 * progress**2 - 2.0 * progress**3)
        elif t > (t_cut_in + duration_cut_in):
            next_y = y_target
        else:
            next_y = self.y0
            
        next_x = self.state.x + 0.5 * (self.state.v + next_v) * dt
        
        self.state = VehicleState(x=next_x, y=next_y, psi=0.0, v=next_v)
        return self.state
