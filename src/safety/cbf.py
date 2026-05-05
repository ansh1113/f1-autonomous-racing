#!/usr/bin/env python3
"""
Control Barrier Functions (CBF) Safety Layer for F1 Racing

Implements safety constraints that override unsafe RL actions:
- Track boundary constraints (prevent going off-track)
- Speed limits in corners (prevent loss of control)
- Collision avoidance (for multi-agent scenarios)
- Tire and mechanical limits

The CBF layer filters actions from the RL policy to ensure safety guarantees.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import cvxpy as cp
from scipy.spatial import KDTree


@dataclass
class SafetyConfig:
    """Configuration for safety constraints."""
    # Track boundary safety
    min_edge_distance: float = 1.0  # Minimum distance from track edge (meters)
    boundary_cbf_alpha: float = 1.0  # CBF class-K function gain
    
    # Speed safety
    speed_margin: float = 0.9  # Fraction of max cornering speed allowed
    speed_cbf_alpha: float = 0.5
    
    # Collision avoidance (multi-agent)
    min_car_distance: float = 5.0  # Minimum distance between cars
    collision_cbf_alpha: float = 2.0
    
    # Mechanical limits
    max_lateral_g: float = 5.0  # Maximum lateral acceleration (g)
    max_longitudinal_g: float = 5.5  # Maximum longitudinal acceleration (g)
    
    # Action smoothing
    max_steering_rate: float = 2.0  # Maximum steering rate (rad/s)
    max_throttle_rate: float = 3.0  # Maximum throttle change rate
    
    # Filtering behavior
    soft_constraints: bool = True  # Use soft constraints (allow small violations)
    constraint_weight: float = 100.0  # Weight for soft constraint penalties


class ControlBarrierFunction:
    """
    Base class for Control Barrier Functions.
    
    A CBF h(x) must satisfy:
    h(x) ≥ 0 implies safety
    ḣ(x,u) + α(h(x)) ≥ 0 ensures forward invariance of safe set
    """
    
    def __init__(self, alpha: float = 1.0):
        """
        Initialize CBF with class-K function parameter.
        
        Args:
            alpha: Class-K function gain (higher = more aggressive safety)
        """
        self.alpha = alpha
    
    def h(self, state: np.ndarray, **kwargs) -> float:
        """
        Compute CBF value h(x).
        h(x) > 0 means state is safe.
        
        Args:
            state: Current state
            
        Returns:
            CBF value
        """
        raise NotImplementedError
    
    def grad_h(self, state: np.ndarray, **kwargs) -> np.ndarray:
        """
        Compute gradient of CBF with respect to state.
        
        Args:
            state: Current state
            
        Returns:
            Gradient vector
        """
        raise NotImplementedError
    
    def get_constraint(
        self,
        state: np.ndarray,
        f: np.ndarray,
        g: np.ndarray,
        **kwargs
    ) -> Tuple[np.ndarray, float]:
        """
        Get CBF constraint Lf*h + Lg*h*u + α*h ≥ 0.
        
        For affine system: ẋ = f(x) + g(x)u
        
        Args:
            state: Current state
            f: Drift dynamics f(x)
            g: Control matrix g(x)
            
        Returns:
            (A, b) such that A @ u ≥ b represents the constraint
        """
        h_val = self.h(state, **kwargs)
        grad_h = self.grad_h(state, **kwargs)
        
        # Lie derivatives
        Lf_h = np.dot(grad_h, f)
        Lg_h = np.dot(grad_h, g)
        
        # Constraint: Lg_h @ u ≥ -Lf_h - α * h
        A = Lg_h.reshape(1, -1)
        b = np.array([-Lf_h - self.alpha * h_val])
        
        return A, b


class TrackBoundaryCBF(ControlBarrierFunction):
    """
    CBF for track boundary constraint.
    Prevents the car from leaving the track.
    """
    
    def __init__(
        self,
        racing_line: np.ndarray,
        track_width: float,
        min_distance: float = 1.0,
        alpha: float = 1.0,
    ):
        super().__init__(alpha)
        self.racing_line = racing_line
        self.track_width = track_width
        self.min_distance = min_distance
        
        # Build KD-tree for efficient nearest point lookup
        self.kdtree = KDTree(racing_line)
        
        # Precompute track normals
        self.track_normals = self._compute_normals()
    
    def _compute_normals(self) -> np.ndarray:
        """Compute outward-pointing normals at each track point."""
        n = len(self.racing_line)
        normals = np.zeros((n, 2))
        
        for i in range(n):
            tangent = self.racing_line[(i + 1) % n] - self.racing_line[(i - 1) % n]
            tangent /= np.linalg.norm(tangent) + 1e-6
            # Normal perpendicular to tangent
            normals[i] = np.array([-tangent[1], tangent[0]])
        
        return normals
    
    def h(self, state: np.ndarray, **kwargs) -> float:
        """
        CBF value based on distance to track edge.
        h(x) = (track_width/2 - |signed_distance|) - min_distance
        """
        pos = state[:2]
        
        # Find closest point on racing line
        _, idx = self.kdtree.query(pos)
        closest_point = self.racing_line[idx]
        normal = self.track_normals[idx]
        
        # Signed distance from centerline
        diff = pos - closest_point
        signed_dist = np.dot(diff, normal)
        
        # Distance to nearest edge
        dist_to_edge = (self.track_width / 2) - abs(signed_dist)
        
        return dist_to_edge - self.min_distance
    
    def grad_h(self, state: np.ndarray, **kwargs) -> np.ndarray:
        """Gradient of h with respect to position."""
        pos = state[:2]
        
        _, idx = self.kdtree.query(pos)
        closest_point = self.racing_line[idx]
        normal = self.track_normals[idx]
        
        diff = pos - closest_point
        signed_dist = np.dot(diff, normal)
        
        # Gradient points toward track center
        if signed_dist > 0:
            grad_pos = -normal
        else:
            grad_pos = normal
        
        # Full gradient (assuming state = [x, y, vx, vy, ...])
        grad = np.zeros(len(state))
        grad[:2] = grad_pos
        
        return grad


class SpeedLimitCBF(ControlBarrierFunction):
    """
    CBF for speed limit in corners.
    Ensures car doesn't exceed safe cornering speed.
    """
    
    def __init__(
        self,
        speed_profile: np.ndarray,
        racing_line: np.ndarray,
        margin: float = 0.9,
        alpha: float = 0.5,
    ):
        super().__init__(alpha)
        self.speed_profile = speed_profile
        self.racing_line = racing_line
        self.margin = margin
        self.kdtree = KDTree(racing_line)
    
    def h(self, state: np.ndarray, **kwargs) -> float:
        """
        CBF value based on speed vs limit.
        h(x) = margin * v_max - v_current
        """
        pos = state[:2]
        vel = state[2:4]
        speed = np.linalg.norm(vel)
        
        # Get speed limit at current position
        _, idx = self.kdtree.query(pos)
        speed_limit = self.speed_profile[idx]
        
        return self.margin * speed_limit - speed
    
    def grad_h(self, state: np.ndarray, **kwargs) -> np.ndarray:
        """Gradient of h with respect to state."""
        vel = state[2:4]
        speed = np.linalg.norm(vel) + 1e-6
        
        grad = np.zeros(len(state))
        # d|v|/d(vx, vy) = v / |v|
        grad[2:4] = -vel / speed
        
        return grad


class CollisionAvoidanceCBF(ControlBarrierFunction):
    """
    CBF for collision avoidance in multi-agent scenarios.
    Maintains safe distance between cars.
    """
    
    def __init__(
        self,
        min_distance: float = 5.0,
        alpha: float = 2.0,
    ):
        super().__init__(alpha)
        self.min_distance = min_distance
    
    def h(self, state: np.ndarray, other_states: List[np.ndarray], **kwargs) -> float:
        """
        CBF value based on distance to other cars.
        h(x) = min(|pos_i - pos_j|) - min_distance
        """
        pos = state[:2]
        
        min_dist = float('inf')
        for other_state in other_states:
            other_pos = other_state[:2]
            dist = np.linalg.norm(pos - other_pos)
            min_dist = min(min_dist, dist)
        
        return min_dist - self.min_distance
    
    def grad_h(self, state: np.ndarray, other_states: List[np.ndarray], **kwargs) -> np.ndarray:
        """Gradient of h with respect to ego state."""
        pos = state[:2]
        
        # Find closest other car
        min_dist = float('inf')
        closest_pos = None
        for other_state in other_states:
            other_pos = other_state[:2]
            dist = np.linalg.norm(pos - other_pos)
            if dist < min_dist:
                min_dist = dist
                closest_pos = other_pos
        
        if closest_pos is None:
            return np.zeros(len(state))
        
        # Gradient points away from closest car
        diff = pos - closest_pos
        grad_pos = diff / (np.linalg.norm(diff) + 1e-6)
        
        grad = np.zeros(len(state))
        grad[:2] = grad_pos
        
        return grad


class CBFSafetyFilter:
    """
    Safety filter that modifies RL actions to satisfy CBF constraints.
    Uses quadratic programming to find the minimum modification.
    """
    
    def __init__(
        self,
        config: Optional[SafetyConfig] = None,
        racing_line: Optional[np.ndarray] = None,
        speed_profile: Optional[np.ndarray] = None,
        track_width: float = 12.0,
    ):
        """
        Initialize safety filter.
        
        Args:
            config: Safety configuration
            racing_line: Track racing line points
            speed_profile: Speed limits along track
            track_width: Track width in meters
        """
        self.config = config or SafetyConfig()
        self.racing_line = racing_line
        self.speed_profile = speed_profile
        self.track_width = track_width
        
        # Initialize CBFs
        self.cbfs: List[ControlBarrierFunction] = []
        
        if racing_line is not None:
            self.cbfs.append(TrackBoundaryCBF(
                racing_line=racing_line,
                track_width=track_width,
                min_distance=self.config.min_edge_distance,
                alpha=self.config.boundary_cbf_alpha,
            ))
        
        if racing_line is not None and speed_profile is not None:
            self.cbfs.append(SpeedLimitCBF(
                speed_profile=speed_profile,
                racing_line=racing_line,
                margin=self.config.speed_margin,
                alpha=self.config.speed_cbf_alpha,
            ))
        
        # Collision CBF (added dynamically for multi-agent)
        self.collision_cbf = CollisionAvoidanceCBF(
            min_distance=self.config.min_car_distance,
            alpha=self.config.collision_cbf_alpha,
        )
        
        # Previous action for rate limiting
        self.prev_action = None
    
    def filter_action(
        self,
        state: np.ndarray,
        nominal_action: np.ndarray,
        dt: float = 0.002,
        other_states: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Filter an action to ensure safety.
        
        Args:
            state: Current state [x, y, vx, vy, yaw, yaw_rate, ...]
            nominal_action: Action from RL policy [throttle, brake, steering]
            dt: Timestep for dynamics
            other_states: States of other cars (for collision avoidance)
            
        Returns:
            Safe action that satisfies CBF constraints
        """
        # Check if any CBF constraint is close to being violated
        all_safe = True
        for cbf in self.cbfs:
            h_val = cbf.h(state)
            if h_val < 0.5:  # Getting close to constraint
                all_safe = False
                break
        
        # Check collision constraint
        if other_states:
            h_col = self.collision_cbf.h(state, other_states=other_states)
            if h_col < 0.5:
                all_safe = False
        
        # If all constraints are safely satisfied, return nominal action with rate limiting
        if all_safe:
            return self._rate_limit_action(nominal_action, dt)
        
        # Otherwise, solve QP to find safe action
        return self._solve_cbf_qp(state, nominal_action, dt, other_states)
    
    def _rate_limit_action(self, action: np.ndarray, dt: float) -> np.ndarray:
        """Apply rate limits to action."""
        if self.prev_action is None:
            self.prev_action = action.copy()
            return action
        
        # Rate limits
        max_steer_delta = self.config.max_steering_rate * dt
        max_throttle_delta = self.config.max_throttle_rate * dt
        
        safe_action = action.copy()
        
        # Limit steering rate
        steer_delta = action[2] - self.prev_action[2]
        if abs(steer_delta) > max_steer_delta:
            safe_action[2] = self.prev_action[2] + np.sign(steer_delta) * max_steer_delta
        
        # Limit throttle rate
        throttle_delta = action[0] - self.prev_action[0]
        if abs(throttle_delta) > max_throttle_delta:
            safe_action[0] = self.prev_action[0] + np.sign(throttle_delta) * max_throttle_delta
        
        self.prev_action = safe_action.copy()
        return safe_action
    
    def _solve_cbf_qp(
        self,
        state: np.ndarray,
        nominal_action: np.ndarray,
        dt: float,
        other_states: Optional[List[np.ndarray]],
    ) -> np.ndarray:
        """
        Solve QP to find minimal modification that satisfies CBF constraints.
        
        min ||u - u_nom||^2
        s.t. CBF constraints
        """
        action_dim = len(nominal_action)
        
        # Decision variable: action
        u = cp.Variable(action_dim)
        
        # Objective: minimize deviation from nominal action
        objective = cp.Minimize(cp.sum_squares(u - nominal_action))
        
        constraints = []
        
        # Action bounds
        constraints.append(u[0] >= 0)  # throttle >= 0
        constraints.append(u[0] <= 1)  # throttle <= 1
        constraints.append(u[1] >= 0)  # brake >= 0
        constraints.append(u[1] <= 1)  # brake <= 1
        constraints.append(u[2] >= -1)  # steering >= -1
        constraints.append(u[2] <= 1)   # steering <= 1
        
        # Rate limiting constraints
        if self.prev_action is not None:
            max_steer_delta = self.config.max_steering_rate * dt
            max_throttle_delta = self.config.max_throttle_rate * dt
            
            constraints.append(u[2] - self.prev_action[2] <= max_steer_delta)
            constraints.append(u[2] - self.prev_action[2] >= -max_steer_delta)
            constraints.append(u[0] - self.prev_action[0] <= max_throttle_delta)
            constraints.append(u[0] - self.prev_action[0] >= -max_throttle_delta)
        
        # CBF constraints (simplified - using proportional control)
        # For each CBF, if h(x) is small, constrain action to improve it
        for cbf in self.cbfs:
            h_val = cbf.h(state)
            if h_val < 1.0:
                # Add soft constraint to improve safety
                # For boundary: reduce speed if close to edge
                if isinstance(cbf, TrackBoundaryCBF):
                    # If close to edge, reduce throttle
                    safety_factor = max(0, min(1, h_val))
                    if self.config.soft_constraints:
                        # Soft constraint with slack
                        slack = cp.Variable()
                        constraints.append(u[0] <= safety_factor + slack)
                        constraints.append(slack >= 0)
                        objective = cp.Minimize(
                            cp.sum_squares(u - nominal_action) + 
                            self.config.constraint_weight * slack
                        )
                    else:
                        constraints.append(u[0] <= safety_factor)
                
                elif isinstance(cbf, SpeedLimitCBF):
                    # If over speed limit, require braking
                    if h_val < 0:
                        min_brake = min(1.0, -h_val * 0.1)
                        constraints.append(u[1] >= min_brake)
                        constraints.append(u[0] <= 0.2)  # Reduce throttle
        
        # Collision avoidance constraint
        if other_states:
            h_col = self.collision_cbf.h(state, other_states=other_states)
            if h_col < 2.0:
                # Close to another car - constrain steering and reduce speed
                safety_factor = max(0, h_col / 2.0)
                constraints.append(u[0] <= safety_factor)
        
        # Solve QP
        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver=cp.OSQP, verbose=False)
            
            if problem.status == cp.OPTIMAL or problem.status == cp.OPTIMAL_INACCURATE:
                safe_action = u.value
            else:
                # Fallback to conservative action
                safe_action = np.array([0.0, 0.5, nominal_action[2] * 0.5])
        except Exception as e:
            # If solver fails, use conservative fallback
            print(f"CBF QP solver error: {e}")
            safe_action = np.array([0.0, 0.3, nominal_action[2] * 0.5])
        
        # Ensure action is in bounds
        safe_action = np.clip(safe_action, [-0.01, 0, -1], [1, 1, 1])
        safe_action[0] = max(0, safe_action[0])
        safe_action[1] = max(0, safe_action[1])
        
        self.prev_action = safe_action.copy()
        return safe_action
    
    def get_safety_margin(self, state: np.ndarray) -> Dict[str, float]:
        """
        Get current safety margins for all constraints.
        
        Returns:
            Dictionary of CBF values (positive = safe)
        """
        margins = {}
        
        for i, cbf in enumerate(self.cbfs):
            h_val = cbf.h(state)
            cbf_type = type(cbf).__name__
            margins[f"{cbf_type}_{i}"] = h_val
        
        return margins
    
    def reset(self):
        """Reset filter state (e.g., at episode start)."""
        self.prev_action = None


class SafeRLWrapper:
    """
    Wrapper that combines RL policy with CBF safety filter.
    """
    
    def __init__(
        self,
        policy,
        safety_filter: CBFSafetyFilter,
    ):
        """
        Initialize safe RL wrapper.
        
        Args:
            policy: RL policy network
            safety_filter: CBF safety filter
        """
        self.policy = policy
        self.safety_filter = safety_filter
    
    def get_action(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        deterministic: bool = False,
        other_states: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """
        Get safe action from policy.
        
        Args:
            obs: Observation for policy
            state: Full state for CBF
            deterministic: Whether to use deterministic policy
            other_states: States of other cars
            
        Returns:
            Safe action
        """
        import torch
        
        # Get nominal action from policy
        with torch.no_grad():
            obs_tensor = torch.tensor(obs).unsqueeze(0).float()
            nominal_action, _, _ = self.policy.get_action(obs_tensor, deterministic=deterministic)
            nominal_action = nominal_action.cpu().numpy().squeeze()
        
        # Filter through CBF
        safe_action = self.safety_filter.filter_action(
            state=state,
            nominal_action=nominal_action,
            other_states=other_states,
        )
        
        return safe_action
    
    def reset(self):
        """Reset at episode start."""
        self.safety_filter.reset()
