#!/usr/bin/env python3
"""
Multi-Agent F1 Racing Environment

Simulates multiple F1 cars racing on the same track with:
- Slipstream/DRS effects
- Collision detection and avoidance
- Independent RL agents for each car
- Race strategy coordination
"""

import numpy as np
import mujoco
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import gymnasium as gym
from gymnasium import spaces

from ..core.track_loader import TrackLoader, TRACK_CONFIGS, NIGHT_TRACKS
from ..safety.cbf import CBFSafetyFilter, SafetyConfig


@dataclass 
class MultiAgentConfig:
    """Configuration for multi-agent racing."""
    n_cars: int = 4
    grid_spacing: float = 8.0  # Starting grid spacing (meters)
    slipstream_distance: float = 20.0  # Max slipstream effect distance
    slipstream_strength: float = 0.15  # Drag reduction in slipstream
    collision_penalty: float = -50.0
    overtake_bonus: float = 10.0
    position_reward_scale: float = 1.0
    use_safety_filter: bool = True


class CarAgent:
    """
    Individual car agent with its own state and policy.
    """
    
    def __init__(
        self,
        car_id: int,
        start_position: int,
        color: Tuple[float, float, float, float] = (0.8, 0.2, 0.2, 1.0),
    ):
        self.car_id = car_id
        self.start_position = start_position
        self.color = color
        
        # Racing state
        self.lap_count = 0
        self.best_lap_time = float('inf')
        self.current_lap_time = 0.0
        self.sector_times = [0.0, 0.0, 0.0]
        self.current_sector = 1
        self.passed_mid = False
        
        # Physics state
        self.tire_temp = 90.0
        self.fuel = 100.0
        self.ers_soc = 4.0e6
        self.drs_available = False
        
        # Track position
        self.track_index = 0
        self.position = 0  # Race position (1st, 2nd, etc.)
        self.total_distance = 0.0
        
        # Collision state
        self.collision_count = 0
        self.time_since_collision = 0.0
        
    def reset(self, start_idx: int):
        """Reset agent state for new race."""
        self.lap_count = 0
        self.best_lap_time = float('inf')
        self.current_lap_time = 0.0
        self.sector_times = [0.0, 0.0, 0.0]
        self.current_sector = 1
        self.passed_mid = False
        self.tire_temp = 90.0
        self.fuel = 100.0
        self.ers_soc = 4.0e6
        self.drs_available = False
        self.track_index = start_idx
        self.position = self.start_position
        self.total_distance = 0.0
        self.collision_count = 0
        self.time_since_collision = 0.0


class MultiAgentRacingEnv(gym.Env):
    """
    Multi-agent F1 racing environment.
    
    Each agent controls its own car with the same action/observation space.
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 50}
    
    def __init__(
        self,
        track_name: str = "silverstone",
        config: Optional[MultiAgentConfig] = None,
        render_mode: Optional[str] = None,
        year: int = 2023,
    ):
        super().__init__()
        
        self.track_name = track_name.lower()
        self.config = config or MultiAgentConfig()
        self.render_mode = render_mode
        self.year = year
        
        # Load track
        self.track_config = TRACK_CONFIGS.get(self.track_name, TRACK_CONFIGS['default'])
        self.is_night = self.track_name in NIGHT_TRACKS
        self._load_track()
        
        # Initialize agents
        self.agents: List[CarAgent] = []
        self._init_agents()
        
        # Define spaces (same for each agent)
        self.single_obs_dim = 30  # Extended for multi-agent awareness
        self.single_action_dim = 3
        
        # Multi-agent observation/action spaces
        self.observation_space = spaces.Dict({
            f'car_{i}': spaces.Box(
                low=-np.inf, high=np.inf, 
                shape=(self.single_obs_dim,), dtype=np.float32
            )
            for i in range(self.config.n_cars)
        })
        
        self.action_space = spaces.Dict({
            f'car_{i}': spaces.Box(
                low=np.array([0.0, 0.0, -1.0]),
                high=np.array([1.0, 1.0, 1.0]),
                dtype=np.float32
            )
            for i in range(self.config.n_cars)
        })
        
        # Build MuJoCo model
        self._build_model()
        
        # Safety filters (one per car)
        if self.config.use_safety_filter:
            self.safety_filters = [
                CBFSafetyFilter(
                    racing_line=self.racing_line,
                    speed_profile=self.speed_profile,
                    track_width=self.track_config['mesh'],
                )
                for _ in range(self.config.n_cars)
            ]
        else:
            self.safety_filters = None
        
        self.viewer = None
        self.step_count = 0
        
    def _load_track(self):
        """Load track data."""
        loader = TrackLoader()
        raw_track = loader.get_real_scale_track(self.track_name, self.year)
        self.centerline = loader.interpolate_smooth(raw_track)
        self.racing_line = loader.optimize_racing_line(self.centerline, self.track_config)
        self.speed_profile, self.curvature = loader.analyze_track(
            self.racing_line, self.track_config
        )
        self.track_len = len(self.racing_line)
        self.sector_indices = [
            int(self.track_len / 3),
            int(2 * self.track_len / 3),
            self.track_len - 1
        ]
        
    def _init_agents(self):
        """Initialize car agents."""
        colors = [
            (0.8, 0.2, 0.2, 1.0),  # Red
            (0.2, 0.2, 0.8, 1.0),  # Blue
            (0.2, 0.8, 0.2, 1.0),  # Green
            (0.8, 0.8, 0.2, 1.0),  # Yellow
            (0.8, 0.2, 0.8, 1.0),  # Purple
            (0.2, 0.8, 0.8, 1.0),  # Cyan
            (0.8, 0.5, 0.2, 1.0),  # Orange
            (0.5, 0.5, 0.5, 1.0),  # Gray
        ]
        
        self.agents = []
        for i in range(self.config.n_cars):
            agent = CarAgent(
                car_id=i,
                start_position=i + 1,
                color=colors[i % len(colors)],
            )
            self.agents.append(agent)
            
    def _build_model(self):
        """Build MuJoCo model with multiple cars."""
        xml = self._generate_multi_car_xml()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        
    def _generate_multi_car_xml(self) -> str:
        """Generate MuJoCo XML with multiple cars."""
        cx, cy = self.centerline.mean(axis=0)
        
        # Generate track geometry (same as single car)
        collision_geoms = []
        for i in range(0, len(self.centerline), 4):
            p1 = self.centerline[i]
            p2 = self.centerline[(i + 4) % len(self.centerline)]
            mx, my = (p1 + p2) / 2
            vec = p2 - p1
            angle = np.arctan2(vec[1], vec[0])
            length = np.linalg.norm(vec)
            collision_geoms.append(
                f'<geom type="box" size="{length/2+0.5} {self.track_config["mesh"]/2} 1.0" '
                f'pos="{mx:.2f} {my:.2f} -1.0" euler="0 0 {angle:.4f}" '
                f'rgba="0.2 0.2 0.2 1" friction="1.8 0.005 0.0001"/>'
            )
        collision_str = '\n'.join(collision_geoms)
        
        # Lighting
        if self.is_night:
            visual_settings = '<visual><rgba haze="0.05 0.05 0.1 1"/></visual>'
            light_obj = '<light directional="true" pos="0 0 50" dir="0 0 -1" diffuse="0.9 0.9 1.0" specular="0.5 0.5 0.5"/>'
        else:
            visual_settings = '<visual><rgba haze="0.15 0.25 0.35 1"/></visual>'
            light_obj = '<light directional="true" pos="0 0 1000" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>'
        
        # Generate car bodies
        car_bodies = []
        car_actuators = []
        friction = self.track_config['grip_d']
        steer_range = self.track_config['steer']
        
        for i, agent in enumerate(self.agents):
            # Calculate start position on grid
            grid_offset = i * self.config.grid_spacing
            start_idx = int(grid_offset / 2) % self.track_len
            
            sx, sy = self.racing_line[start_idx]
            
            # Calculate heading
            next_idx = (start_idx + 5) % self.track_len
            dx = self.racing_line[next_idx, 0] - sx
            dy = self.racing_line[next_idx, 1] - sy
            heading = np.arctan2(dy, dx)
            
            # Offset to side of track for grid positions
            side_offset = 3.0 if i % 2 == 0 else -3.0
            normal = np.array([-np.sin(heading), np.cos(heading)])
            sx += normal[0] * side_offset
            sy += normal[1] * side_offset
            
            r, g, b, a = agent.color
            
            car_body = f'''
        <body name="car_{i}" pos="{sx} {sy} 0.3" euler="0 0 {heading}">
            <joint name="root_{i}" type="free"/>
            <inertial pos="0 0 0.0" mass="798" diaginertia="150 900 1000"/>
            
            <geom name="chassis_{i}" type="box" size="1.5 0.4 0.15" pos="0 0 0.1" rgba="{r} {g} {b} {a}"/>
            <geom name="nose_{i}" type="box" size="1.0 0.12 0.08" pos="2.3 0 0.0" rgba="{r} {g} {b} {a}"/>
            <geom name="wing_f_{i}" type="box" size="0.12 0.95 0.03" pos="3.4 0 -0.1" rgba="{r*0.8} {g*0.8} {b*0.8} {a}"/>
            <geom name="wing_r_{i}" type="box" size="0.08 0.5 0.015" pos="-2.2 0 0.55" rgba="{r*0.8} {g*0.8} {b*0.8} {a}"/>
            <geom name="sidepod_l_{i}" type="box" size="0.5 0.22 0.15" pos="0.3 0.55 0.1" rgba="{r} {g} {b} {a}"/>
            <geom name="sidepod_r_{i}" type="box" size="0.5 0.22 0.15" pos="0.3 -0.55 0.1" rgba="{r} {g} {b} {a}"/>
            
            <body name="fl_wheel_{i}" pos="2.2 0.95 0">
                <joint name="fl_steer_{i}" type="hinge" axis="0 0 1" range="-{steer_range} {steer_range}" damping="200"/>
                <joint name="fl_spin_{i}" type="hinge" axis="0 1 0" damping="1.0"/>
                <geom type="cylinder" size="0.33 0.18" euler="1.57 0 0" rgba="0.1 0.1 0.1 1" friction="{friction + 0.2}"/>
            </body>
            <body name="fr_wheel_{i}" pos="2.2 -0.95 0">
                <joint name="fr_steer_{i}" type="hinge" axis="0 0 1" range="-{steer_range} {steer_range}" damping="200"/>
                <joint name="fr_spin_{i}" type="hinge" axis="0 1 0" damping="1.0"/>
                <geom type="cylinder" size="0.33 0.18" euler="1.57 0 0" rgba="0.1 0.1 0.1 1" friction="{friction + 0.2}"/>
            </body>
            <body name="rl_wheel_{i}" pos="-1.6 0.95 0">
                <joint name="rl_spin_{i}" type="hinge" axis="0 1 0" damping="1.0"/>
                <geom type="cylinder" size="0.33 0.22" euler="1.57 0 0" rgba="0.1 0.1 0.1 1" friction="{friction + 0.4}"/>
            </body>
            <body name="rr_wheel_{i}" pos="-1.6 -0.95 0">
                <joint name="rr_spin_{i}" type="hinge" axis="0 1 0" damping="1.0"/>
                <geom type="cylinder" size="0.33 0.22" euler="1.57 0 0" rgba="0.1 0.1 0.1 1" friction="{friction + 0.4}"/>
            </body>
        </body>'''
            car_bodies.append(car_body)
            
            # Actuators for this car
            actuator = f'''
        <motor name="rl_drive_{i}" joint="rl_spin_{i}" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="rr_drive_{i}" joint="rr_spin_{i}" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="fl_brake_{i}" joint="fl_spin_{i}" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="fr_brake_{i}" joint="fr_spin_{i}" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <position name="fl_steer_{i}" joint="fl_steer_{i}" kp="15000" kv="1000" ctrlrange="-{steer_range} {steer_range}"/>
        <position name="fr_steer_{i}" joint="fr_steer_{i}" kp="15000" kv="1000" ctrlrange="-{steer_range} {steer_range}"/>
        <motor name="downforce_{i}" joint="root_{i}" gear="0 0 5.0 0 0 0" ctrllimited="true" ctrlrange="-30000 0"/>
        <motor name="yaw_damp_{i}" joint="root_{i}" gear="0 0 0 0 0 1" ctrllimited="true" ctrlrange="-6000 6000"/>'''
            car_actuators.append(actuator)
        
        cars_str = '\n'.join(car_bodies)
        actuators_str = '\n'.join(car_actuators)
        
        xml = f'''<?xml version="1.0"?>
<mujoco model="f1_multiagent_{self.track_name}">
    <compiler angle="radian"/>
    <option timestep="0.002" gravity="0 0 -9.81"/>
    
    {visual_settings}

    <default>
        <geom condim="3" friction="{friction} 0.005 0.0001" solref="0.004 1"/>
        <joint damping="5.0"/> 
    </default>
    
    <worldbody>
        {light_obj}
        <geom name="floor" type="plane" size="10000 10000 1" pos="{cx} {cy} -0.05" 
              rgba="0.1 0.15 0.1 1" friction="0.6 0.005 0.0001"/>
        {collision_str}
        {cars_str}
    </worldbody>
    
    <actuator>
        {actuators_str}
    </actuator>
</mujoco>'''
        return xml
    
    def _get_car_state(self, car_id: int) -> np.ndarray:
        """Get full state of a specific car."""
        # Each car has 7 qpos (3 pos + 4 quat) and 6 qvel
        # Plus wheel joints
        car_body_id = self.model.body(f'car_{car_id}').id
        
        # Get position from qpos
        qpos_start = 7 * car_id  # Approximate - depends on joint ordering
        qvel_start = 6 * car_id
        
        pos = self.data.qpos[qpos_start:qpos_start+3][:2]  # x, y
        quat = self.data.qpos[qpos_start+3:qpos_start+7]
        vel = self.data.qvel[qvel_start:qvel_start+3][:2]  # vx, vy
        yaw_rate = self.data.qvel[qvel_start+5]
        
        # Compute yaw from quaternion
        w, x, y, z = quat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        
        speed = np.linalg.norm(vel)
        
        return np.array([
            pos[0], pos[1], vel[0], vel[1], yaw, yaw_rate, speed
        ])
    
    def _get_observation(self, car_id: int) -> np.ndarray:
        """Get observation for a specific car (includes awareness of other cars)."""
        agent = self.agents[car_id]
        state = self._get_car_state(car_id)
        
        pos = state[:2]
        vel = state[2:4]
        yaw = state[4]
        yaw_rate = state[5]
        speed = state[6]
        
        # Find track position
        dists = np.linalg.norm(self.racing_line - pos, axis=1)
        track_idx = np.argmin(dists)
        cross_track_error = dists[track_idx]
        
        # Heading error
        if track_idx < self.track_len - 1:
            track_dir = self.racing_line[track_idx + 1] - self.racing_line[track_idx]
        else:
            track_dir = self.racing_line[0] - self.racing_line[track_idx]
        track_heading = np.arctan2(track_dir[1], track_dir[0])
        heading_error = (track_heading - yaw + np.pi) % (2 * np.pi) - np.pi
        
        # Curvature and speed limits ahead
        curvature_ahead = np.zeros(5)
        speed_ahead = np.zeros(5)
        for i in range(5):
            idx = (track_idx + i * 10) % self.track_len
            curvature_ahead[i] = self.curvature[idx]
            speed_ahead[i] = self.speed_profile[idx]
        
        # Relative positions of other cars
        other_cars_obs = np.zeros(8)  # Up to 4 other cars: [rel_x, rel_y] each
        other_car_count = 0
        
        for other_id, other_agent in enumerate(self.agents):
            if other_id == car_id:
                continue
            if other_car_count >= 4:
                break
                
            other_state = self._get_car_state(other_id)
            other_pos = other_state[:2]
            
            # Relative position in car frame
            rel_pos = other_pos - pos
            # Rotate to car frame
            cos_yaw = np.cos(-yaw)
            sin_yaw = np.sin(-yaw)
            rel_x = rel_pos[0] * cos_yaw - rel_pos[1] * sin_yaw
            rel_y = rel_pos[0] * sin_yaw + rel_pos[1] * cos_yaw
            
            other_cars_obs[other_car_count * 2] = rel_x / 100.0
            other_cars_obs[other_car_count * 2 + 1] = rel_y / 100.0
            other_car_count += 1
        
        # Check slipstream
        slipstream = 0.0
        for other_id in range(self.config.n_cars):
            if other_id == car_id:
                continue
            other_state = self._get_car_state(other_id)
            other_pos = other_state[:2]
            
            # Check if other car is ahead and close
            rel_pos = other_pos - pos
            cos_yaw = np.cos(-yaw)
            sin_yaw = np.sin(-yaw)
            rel_x = rel_pos[0] * cos_yaw - rel_pos[1] * sin_yaw
            rel_y = rel_pos[0] * sin_yaw + rel_pos[1] * cos_yaw
            
            if 0 < rel_x < self.config.slipstream_distance and abs(rel_y) < 3.0:
                # In slipstream
                slipstream_factor = 1.0 - rel_x / self.config.slipstream_distance
                slipstream = max(slipstream, slipstream_factor * self.config.slipstream_strength)
        
        # DRS availability (simplified - available if in slipstream)
        drs_available = 1.0 if slipstream > 0.05 else 0.0
        
        obs = np.array([
            pos[0] / 1000.0, pos[1] / 1000.0,
            vel[0] / 100.0, vel[1] / 100.0,
            yaw, yaw_rate,
            speed / 100.0,
            cross_track_error / 10.0,
            heading_error,
            *curvature_ahead,
            *(speed_ahead / 100.0),
            agent.tire_temp / 100.0,
            agent.fuel / 100.0,
            track_idx / self.track_len,
            slipstream,
            drs_available,
            agent.position / self.config.n_cars,
            *other_cars_obs,
        ], dtype=np.float32)
        
        return obs
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """Reset the environment."""
        super().reset(seed=seed)
        
        mujoco.mj_resetData(self.model, self.data)
        
        # Reset agents
        for i, agent in enumerate(self.agents):
            start_idx = int(i * self.config.grid_spacing / 2) % self.track_len
            agent.reset(start_idx)
        
        if self.safety_filters:
            for sf in self.safety_filters:
                sf.reset()
        
        self.step_count = 0
        
        obs = {f'car_{i}': self._get_observation(i) for i in range(self.config.n_cars)}
        info = self._get_info()
        
        return obs, info
    
    def step(
        self,
        actions: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict]:
        """Step all agents."""
        self.step_count += 1
        
        # Apply actions for each car
        for i in range(self.config.n_cars):
            action = actions[f'car_{i}']
            
            # Safety filter if enabled
            if self.safety_filters:
                state = self._get_car_state(i)
                other_states = [self._get_car_state(j) for j in range(self.config.n_cars) if j != i]
                action = self.safety_filters[i].filter_action(
                    state=state,
                    nominal_action=action,
                    other_states=other_states,
                )
            
            self._apply_car_action(i, action)
        
        # Step physics
        mujoco.mj_step(self.model, self.data)
        
        # Update agent states and compute rewards
        rewards = {}
        terminateds = {}
        truncateds = {}
        
        for i, agent in enumerate(self.agents):
            self._update_agent_state(i)
            rewards[f'car_{i}'] = self._compute_car_reward(i)
            terminateds[f'car_{i}'] = self._check_car_terminated(i)
            truncateds[f'car_{i}'] = False
        
        # Update race positions
        self._update_positions()
        
        obs = {f'car_{i}': self._get_observation(i) for i in range(self.config.n_cars)}
        info = self._get_info()
        
        # Episode terminates if all cars crash or after max steps
        terminateds['__all__'] = all(terminateds.values())
        truncateds['__all__'] = self.step_count >= 10000
        
        return obs, rewards, terminateds, truncateds, info
    
    def _apply_car_action(self, car_id: int, action: np.ndarray):
        """Apply action to a specific car."""
        throttle = np.clip(action[0], 0.0, 1.0)
        brake = np.clip(action[1], 0.0, 1.0)
        steering = np.clip(action[2], -1.0, 1.0)
        
        state = self._get_car_state(car_id)
        speed = state[6]
        speed_kmh = speed * 3.6
        yaw_rate = state[5]
        
        # Actuator indices for this car (8 actuators per car)
        base_idx = car_id * 8
        
        # Steering
        max_steer = np.interp(speed_kmh, [50, 200, 320], [self.track_config['steer'], 0.25, 0.10])
        steer_cmd = steering * max_steer
        
        if throttle > brake:
            self.data.ctrl[base_idx + 0] = throttle  # rl_drive
            self.data.ctrl[base_idx + 1] = throttle  # rr_drive
            self.data.ctrl[base_idx + 2] = 0  # fl_brake
            self.data.ctrl[base_idx + 3] = 0  # fr_brake
        else:
            bias = self.track_config['bias']
            rear = 1.0 - bias
            self.data.ctrl[base_idx + 0] = -brake * rear
            self.data.ctrl[base_idx + 1] = -brake * rear
            self.data.ctrl[base_idx + 2] = -brake * bias
            self.data.ctrl[base_idx + 3] = -brake * bias
        
        self.data.ctrl[base_idx + 4] = steer_cmd
        self.data.ctrl[base_idx + 5] = steer_cmd
        
        # Aero and yaw damping
        aero_coeff = self.track_config['aero']
        self.data.ctrl[base_idx + 6] = -((speed ** 2) * aero_coeff)
        self.data.ctrl[base_idx + 7] = -yaw_rate * 25.0
    
    def _update_agent_state(self, car_id: int):
        """Update agent racing state."""
        agent = self.agents[car_id]
        state = self._get_car_state(car_id)
        pos = state[:2]
        
        # Find track position
        dists = np.linalg.norm(self.racing_line - pos, axis=1)
        track_idx = np.argmin(dists)
        
        # Update distance traveled
        if track_idx > agent.track_index or (agent.track_index > self.track_len * 0.9 and track_idx < self.track_len * 0.1):
            agent.total_distance += np.linalg.norm(self.racing_line[track_idx] - self.racing_line[agent.track_index])
        
        agent.track_index = track_idx
        
        # Check lap completion
        if track_idx < 100 and agent.passed_mid:
            if agent.current_lap_time > 30:
                agent.lap_count += 1
                agent.best_lap_time = min(agent.best_lap_time, agent.current_lap_time)
                agent.fuel -= 1.5
                agent.current_lap_time = 0.0
                agent.passed_mid = False
                agent.current_sector = 1
        
        if track_idx > self.track_len / 2:
            agent.passed_mid = True
        
        agent.current_lap_time += self.model.opt.timestep
    
    def _update_positions(self):
        """Update race positions based on total distance."""
        # Sort by (lap_count, total_distance) descending
        sorted_agents = sorted(
            enumerate(self.agents),
            key=lambda x: (x[1].lap_count, x[1].total_distance),
            reverse=True
        )
        
        for position, (idx, agent) in enumerate(sorted_agents):
            agent.position = position + 1
    
    def _compute_car_reward(self, car_id: int) -> float:
        """Compute reward for a specific car."""
        agent = self.agents[car_id]
        state = self._get_car_state(car_id)
        speed = state[6]
        
        reward = 0.0
        
        # Speed reward
        reward += speed * 0.01
        
        # Position reward
        reward += (self.config.n_cars - agent.position + 1) * self.config.position_reward_scale * 0.01
        
        # Track position penalty
        pos = state[:2]
        dists = np.linalg.norm(self.racing_line - pos, axis=1)
        cross_track = np.min(dists)
        if cross_track > 2.0:
            reward -= 0.5 * (cross_track - 2.0)
        
        return reward
    
    def _check_car_terminated(self, car_id: int) -> bool:
        """Check if a car should terminate."""
        agent = self.agents[car_id]
        state = self._get_car_state(car_id)
        pos = state[:2]
        
        # Check if off track
        dists = np.linalg.norm(self.racing_line - pos, axis=1)
        cross_track = np.min(dists)
        if cross_track > self.track_config['mesh'] / 2:
            return True
        
        # Check fuel
        if agent.fuel <= 0:
            return True
        
        return False
    
    def _get_info(self) -> Dict[str, Any]:
        """Get info dictionary."""
        return {
            'agents': [
                {
                    'car_id': agent.car_id,
                    'position': agent.position,
                    'lap_count': agent.lap_count,
                    'best_lap_time': agent.best_lap_time,
                    'fuel': agent.fuel,
                    'tire_temp': agent.tire_temp,
                }
                for agent in self.agents
            ]
        }
    
    def render(self):
        """Render the environment."""
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self.viewer.cam.trackbodyid = self.model.body('car_0').id
                self.viewer.cam.distance = 30.0
                self.viewer.cam.elevation = -30
            self.viewer.sync()
    
    def close(self):
        """Clean up."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
