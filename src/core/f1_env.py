#!/usr/bin/env python3
"""
F1 Autonomous Racing Environment
Gymnasium-compatible environment wrapping the MuJoCo F1 simulation.
Implements Exponential Multiplicative Rewards for mathematically stable PPO convergence.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer
from typing import Optional, Tuple, Dict, Any

from .track_loader import TrackLoader, TRACK_CONFIGS, NIGHT_TRACKS

class F1RacingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}
    
    def __init__(
        self,
        track_name: str = "silverstone",
        render_mode: Optional[str] = None,
        max_episode_steps: int = 60000,
        year: int = 2023,
        reward_config: Optional[Dict] = None,
    ):
        super().__init__()
        
        self.track_name = track_name.lower()
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.year = year
        
        self.config = TRACK_CONFIGS.get(self.track_name, TRACK_CONFIGS['default'])
        self.is_night = self.track_name in NIGHT_TRACKS
        
        self.track_loader = TrackLoader()
        self._load_track()
        self._build_model()
        
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(26,), dtype=np.float32)
        # Action Space: [Throttle, Brake, Steering]
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0]),
            high=np.array([1.0, 1.0, 1.0]),
            dtype=np.float32
        )
        
        self._reset_state()
        self.viewer = None
        
    def _load_track(self):
        raw_track = self.track_loader.get_real_scale_track(self.track_name, self.year)
        self.centerline = self.track_loader.interpolate_smooth(raw_track)
        self.racing_line = self.track_loader.optimize_racing_line(self.centerline, self.config)
        self.speed_profile, self.curvature = self.track_loader.analyze_track(self.racing_line, self.config)
        self.track_len = len(self.racing_line)
        self.sector_indices = [int(self.track_len / 3), int(2 * self.track_len / 3), self.track_len - 1]
        
        self.track_tangents = np.zeros((self.track_len, 2))
        for i in range(self.track_len):
            next_i = (i + 1) % self.track_len
            tangent = self.racing_line[next_i] - self.racing_line[i]
            self.track_tangents[i] = tangent / (np.linalg.norm(tangent) + 1e-6)
        
    def _build_model(self):
        xml = self._generate_xml()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        
    def _generate_xml(self) -> str:
        cx, cy = self.racing_line.mean(axis=0)
        dx = self.racing_line[5, 0] - self.racing_line[0, 0]
        dy = self.racing_line[5, 1] - self.racing_line[0, 1]
        heading = np.arctan2(dy, dx)
        sx, sy = self.racing_line[0]
        
        collision_geoms = []
        for i in range(0, len(self.centerline), 4):
            p1 = self.centerline[i]
            p2 = self.centerline[(i + 4) % len(self.centerline)]
            mx, my = (p1 + p2) / 2
            vec = p2 - p1
            angle = np.arctan2(vec[1], vec[0])
            length = np.linalg.norm(vec)
            collision_geoms.append(
                f'<geom type="box" size="{length/2+0.5} {self.config["mesh"]/2} 1.0" '
                f'pos="{mx:.2f} {my:.2f} -1.0" euler="0 0 {angle:.4f}" '
                f'rgba="0.2 0.2 0.2 1" friction="1.8 0.005 0.0001"/>'
            )
        collision_str = '\n'.join(collision_geoms)
        
        visual_dots = []
        for i in range(0, len(self.centerline), 4):
            prev_i = (i - 4) % len(self.centerline)
            accel = self.speed_profile[i] - self.speed_profile[prev_i]
            color = "1 0 0 1" if accel < -0.5 else ("0 1 0 1" if accel > 0.5 else "0 0.5 1 1")
            visual_dots.append(
                f'<geom type="sphere" size="0.3" pos="{self.centerline[i,0]:.2f} {self.centerline[i,1]:.2f} -0.04" '
                f'rgba="{color}" conaffinity="0" contype="0"/>'
            )
        visual_str = '\n'.join(visual_dots)
        
        friction = self.config['grip_d']
        
        if self.is_night:
            visual_settings = '<visual><rgba haze="0.05 0.05 0.1 1"/></visual>'
            light_obj = '<light directional="true" pos="0 0 50" dir="0 0 -1" diffuse="0.9 0.9 1.0" specular="0.5 0.5 0.5"/>'
        else:
            visual_settings = '<visual><rgba haze="0.15 0.25 0.35 1"/></visual>'
            light_obj = '<light directional="true" pos="0 0 1000" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>'
        
        xml = f'''<?xml version="1.0"?>
<mujoco model="f1_{self.track_name}_rl">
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
        {visual_str}
        {collision_str}
        <body name="car" pos="{sx} {sy} 0.3" euler="0 0 {heading}">
            <joint name="root" type="free"/>
            <inertial pos="0 0 0.0" mass="798" diaginertia="150 900 1000"/>
            <geom name="chassis" type="box" size="1.5 0.4 0.15" pos="0 0 0.1" rgba="0.15 0.15 0.15 1"/>
            <geom name="nose" type="box" size="1.0 0.12 0.08" pos="2.3 0 0.0" rgba="0.15 0.15 0.15 1"/>
            <geom name="wing_f" type="box" size="0.12 0.95 0.03" pos="3.4 0 -0.1" rgba="0 0.8 0.6 1"/>
            <geom name="wing_f_endplate_l" type="box" size="0.15 0.02 0.1" pos="3.4 0.95 -0.05" rgba="0 0.8 0.6 1"/>
            <geom name="wing_f_endplate_r" type="box" size="0.15 0.02 0.1" pos="3.4 -0.95 -0.05" rgba="0 0.8 0.6 1"/>
            <geom name="wing_r" type="box" size="0.08 0.5 0.015" pos="-2.2 0 0.55" rgba="0 0.8 0.6 1"/>
            <geom name="wing_r_endplate_l" type="box" size="0.18 0.015 0.12" pos="-2.2 0.5 0.5" rgba="0 0.8 0.6 1"/>
            <geom name="wing_r_endplate_r" type="box" size="0.18 0.015 0.12" pos="-2.2 -0.5 0.5" rgba="0 0.8 0.6 1"/>
            <geom name="wing_r_support" type="box" size="0.025 0.025 0.18" pos="-2.2 0 0.32" rgba="0.3 0.3 0.3 1"/>
            <geom name="sidepod_l" type="box" size="0.5 0.22 0.15" pos="0.3 0.55 0.1" rgba="0.15 0.15 0.15 1"/>
            <geom name="sidepod_r" type="box" size="0.5 0.22 0.15" pos="0.3 -0.55 0.1" rgba="0.15 0.15 0.15 1"/>
            <geom name="airbox" type="box" size="0.15 0.1 0.2" pos="-0.3 0 0.35" rgba="0.15 0.15 0.15 1"/>
            <geom name="engine_cover" type="box" size="0.6 0.25 0.1" pos="-1.0 0 0.2" rgba="0.15 0.15 0.15 1"/>
            <geom name="halo" type="capsule" size="0.03" fromto="0.6 0.3 0.25 0.6 -0.3 0.25" rgba="0.7 0.7 0.7 1"/>
            <geom name="halo_top" type="capsule" size="0.03" fromto="0.6 0.3 0.25 0.0 0 0.45" rgba="0.7 0.7 0.7 1"/>
            <geom name="halo_top2" type="capsule" size="0.03" fromto="0.6 -0.3 0.25 0.0 0 0.45" rgba="0.7 0.7 0.7 1"/>
            <camera name="t-cam" pos="0.4 0 1.2" xyaxes="0 -1 0 0 0 1" mode="fixed" fovy="60"/>
            <body name="fl_wheel" pos="2.2 0.95 0">
                <joint name="fl_steer" type="hinge" axis="0 0 1" range="-{self.config['steer']} {self.config['steer']}" damping="200"/>
                <joint name="fl_spin" type="hinge" axis="0 1 0" damping="1.0"/>
                <geom type="cylinder" size="0.33 0.18" euler="1.57 0 0" rgba="0.1 0.1 0.1 1" friction="{friction + 0.2}"/>
            </body>
            <body name="fr_wheel" pos="2.2 -0.95 0">
                <joint name="fr_steer" type="hinge" axis="0 0 1" range="-{self.config['steer']} {self.config['steer']}" damping="200"/>
                <joint name="fr_spin" type="hinge" axis="0 1 0" damping="1.0"/>
                <geom type="cylinder" size="0.33 0.18" euler="1.57 0 0" rgba="0.1 0.1 0.1 1" friction="{friction + 0.2}"/>
            </body>
            <body name="rl_wheel" pos="-1.6 0.95 0">
                <joint name="rl_spin" type="hinge" axis="0 1 0" damping="1.0"/>
                <geom type="cylinder" size="0.33 0.22" euler="1.57 0 0" rgba="0.1 0.1 0.1 1" friction="{friction + 0.4}"/>
            </body>
            <body name="rr_wheel" pos="-1.6 -0.95 0">
                <joint name="rr_spin" type="hinge" axis="0 1 0" damping="1.0"/>
                <geom type="cylinder" size="0.33 0.22" euler="1.57 0 0" rgba="0.1 0.1 0.1 1" friction="{friction + 0.4}"/>
            </body>
        </body>
    </worldbody>
    <actuator>
        <motor name="rl_drive" joint="rl_spin" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="rr_drive" joint="rr_spin" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="fl_brake" joint="fl_spin" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="fr_brake" joint="fr_spin" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <position name="fl_steer" joint="fl_steer" kp="15000" kv="1000" ctrlrange="-{self.config['steer']} {self.config['steer']}"/>
        <position name="fr_steer" joint="fr_steer" kp="15000" kv="1000" ctrlrange="-{self.config['steer']} {self.config['steer']}"/>
        <motor name="downforce" joint="root" gear="0 0 5.0 0 0 0" ctrllimited="true" ctrlrange="-30000 0"/>
        <motor name="yaw_damp" joint="root" gear="0 0 0 0 0 1" ctrllimited="true" ctrlrange="-6000 6000"/>
    </actuator>
</mujoco>'''
        return xml
    
    def _reset_state(self):
        self.step_count = 0
        self.last_idx = 0
        self.lap_count = 0
        self._prev_lap_count = 0
        self.best_lap_time = float('inf')
        self.lap_start_time = 0.0
        self.passed_mid = False
        self.current_sector = 1
        self.sector_times = [0.0, 0.0, 0.0]
        self.tire_temp = 90.0
        self.ers_soc = 4.0e6
        self.fuel = 100.0
        self.prev_idx = 0
        self.total_distance = 0.0
        self.crashed = False
        self.cross_track_error = 0.0
        self.heading_error = 0.0
        if hasattr(self, 'prev_action'): delattr(self, 'prev_action')
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._reset_state()
        self._update_state()
        return self._get_observation(), self._get_info()
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        self.step_count += 1
        
        # Revert to direct mapping so the pre-trained DAgger baseline can launch the car
        throttle = np.clip(action[0], 0.0, 1.0)
        brake = np.clip(action[1], 0.0, 1.0)
        steering = np.clip(action[2], -1.0, 1.0)
            
        self._apply_controls(throttle, brake, steering)
        mujoco.mj_step(self.model, self.data)
        self._update_state()
        
        reward = self._compute_reward(action)
        terminated = self._check_terminated()
        truncated = self.step_count >= self.max_episode_steps
        
        return self._get_observation(), reward, terminated, truncated, self._get_info()
    
    def _apply_controls(self, throttle: float, brake: float, steering: float):
        vel = self.data.qvel[:2]
        speed_ms = np.linalg.norm(vel)
        speed_kmh = speed_ms * 3.6
        yaw_rate = self.data.qvel[5]
        
        max_steer = np.interp(speed_kmh, [50, 200, 320], [self.config['steer'], 0.25, 0.10])
        steer_cmd = steering * max_steer
        
        thermal_grip = 0.95 if self.tire_temp > 120 or self.tire_temp < 80 else 1.0
        steer_usage = abs(steer_cmd) / (max_steer + 1e-6)
        grip_avail = np.sqrt(max(0.0, 1.0 - (steer_usage ** 2))) * thermal_grip
        
        if throttle > 0:
            launch_limit = speed_kmh / 150.0 + 0.2 if speed_kmh < 150 else 1.0
            final_throttle = throttle * launch_limit * grip_avail
            self.data.ctrl[0] = final_throttle
            self.data.ctrl[1] = final_throttle
            self.data.ctrl[2] = 0
            self.data.ctrl[3] = 0
        else:
            final_brake = brake * grip_avail
            bias = self.config['bias']
            rear = 1.0 - bias
            self.data.ctrl[0] = -final_brake * rear
            self.data.ctrl[1] = -final_brake * rear
            self.data.ctrl[2] = -final_brake * bias
            self.data.ctrl[3] = -final_brake * bias
        
        self.data.ctrl[4] = steer_cmd
        self.data.ctrl[5] = steer_cmd
        self.data.ctrl[7] = -yaw_rate * 25.0
        
        aero_coeff = self.config['aero']
        scrub_drag = abs(steer_cmd) * speed_ms * 2.0
        self.data.ctrl[6] = -((speed_ms ** 2) * aero_coeff + scrub_drag)
        
    def _update_state(self):
        pos = self.data.qpos[:2]
        speed_ms = np.linalg.norm(self.data.qvel[:2])
        
        search_range = np.arange(self.last_idx - 20, self.last_idx + 80) % self.track_len
        local_pts = self.racing_line[search_range]
        dists = np.linalg.norm(local_pts - pos, axis=1)
        best_idx = np.argmin(dists)
        current_idx = search_range[best_idx]
        
        if current_idx > self.prev_idx or (self.prev_idx > self.track_len * 0.9 and current_idx < self.track_len * 0.1):
            self.total_distance += np.linalg.norm(self.racing_line[current_idx] - self.racing_line[self.prev_idx])
        
        self.prev_idx = self.last_idx
        self.last_idx = current_idx
        self.cross_track_error = dists[best_idx]
        
        track_half_width = self.config['mesh'] / 2.0
        if self.cross_track_error > track_half_width:
            self.crashed = True
            
        curr_time = self.data.time - self.lap_start_time
        if current_idx > self.sector_indices[0] and self.current_sector == 1:
            self.current_sector = 2
            self.sector_times[0] = curr_time
        if current_idx > self.sector_indices[1] and self.current_sector == 2:
            self.current_sector = 3
            self.sector_times[1] = curr_time - self.sector_times[0]
            
        if current_idx < 100 and self.passed_mid:
            lap_time = self.data.time - self.lap_start_time
            if lap_time > 30:
                self.lap_count += 1
                self.best_lap_time = min(self.best_lap_time, lap_time)
                self.sector_times[2] = lap_time - self.sector_times[0] - self.sector_times[1]
                self.fuel -= 1.5
                self.lap_start_time = self.data.time
                self.passed_mid = False
                self.current_sector = 1
                
        if current_idx > self.track_len / 2: self.passed_mid = True
            
        heat_load = (speed_ms * 0.01) + (abs(self.data.ctrl[4]) * speed_ms * 0.1) + (1.0 if self.data.ctrl[2] < -0.5 else 0)
        cooling = (self.tire_temp - 20.0) * 0.005 + (speed_ms * 0.002)
        self.tire_temp = np.clip(self.tire_temp + (heat_load - cooling) * 0.1, 60.0, 130.0)
        
    def _get_observation(self) -> np.ndarray:
        pos = self.data.qpos[:2]
        vel = self.data.qvel[:2]
        speed_ms = np.linalg.norm(vel)
        yaw_rate = self.data.qvel[5]
        
        w, x, y, z = self.data.qpos[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        
        track_tangent = self.track_tangents[self.last_idx]
        track_heading = np.arctan2(track_tangent[1], track_tangent[0])
        heading_error = (track_heading - yaw + np.pi) % (2 * np.pi) - np.pi
        
        curvature_ahead = np.array([self.curvature[(self.last_idx + i * 10) % self.track_len] for i in range(5)])
        speed_limit_ahead = np.array([self.speed_profile[(self.last_idx + i * 10) % self.track_len] for i in range(5)])
        
        dist_edge = (self.config['mesh'] / 2.0) - self.cross_track_error
        
        return np.array([
            pos[0] / 1000.0, pos[1] / 1000.0,
            vel[0] / 100.0, vel[1] / 100.0,
            yaw, yaw_rate, speed_ms / 100.0,
            self.cross_track_error / 10.0,
            heading_error,
            *curvature_ahead, *(speed_limit_ahead / 100.0),
            self.tire_temp / 100.0, self.fuel / 100.0, self.ers_soc / 4.0e6,
            self.last_idx / self.track_len,
            dist_edge / 10.0, dist_edge / 10.0, self.current_sector / 3.0,
        ], dtype=np.float32)
    
    def _compute_reward(self, action: np.ndarray) -> float:
        """
        EXPONENTIAL MULTIPLICATIVE REWARD
        Forces agent to brake by linking Speed and Racing Line accuracy.
        Bounds the Value function natively, allowing stable learning.
        """
        speed_ms = np.linalg.norm(self.data.qvel[:2])
        target_speed_ms = self.speed_profile[self.last_idx]
        
        w, x, y, z = self.data.qpos[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        track_tangent = self.track_tangents[self.last_idx]
        track_heading = np.arctan2(track_tangent[1], track_tangent[0])
        heading_error = abs((track_heading - yaw + np.pi) % (2 * np.pi) - np.pi)
        
        # 1. Trajectory Adherence [0 to 1]
        max_cte = self.config['mesh'] / 2.0
        cte_norm = abs(self.cross_track_error) / max_cte
        r_cte = np.exp(-3.0 * (cte_norm ** 2))
        
        # 2. Speed Tracking [0 to 1] - Forces learning of braking points
        speed_error = abs(speed_ms - target_speed_ms) / max(target_speed_ms, 5.0)
        r_speed = np.exp(-5.0 * speed_error)
        
        # 3. Heading Alignment [0 to 1]
        r_heading = np.exp(-2.0 * heading_error)
        
        # Multiplicative Core: Agent ONLY gets points if doing ALL of them correctly
        reward = r_cte * r_speed * r_heading
        
        # 4. Action Jitter Penalty
        if hasattr(self, 'prev_action'):
            jitter = np.linalg.norm(action - self.prev_action)
            reward -= jitter * 0.05
        self.prev_action = action.copy()
        
        # 5. Natural Termination (No massive negative numbers needed)
        if self.crashed:
            reward -= 10.0  # Sharp enough to signal failure, low enough to preserve MSE
            
        return float(reward)
    
    def _check_terminated(self) -> bool:
        return self.crashed or self.fuel <= 0
    
    def _get_info(self) -> Dict[str, Any]:
        return {
            'lap_count': self.lap_count,
            'best_lap_time': self.best_lap_time,
            'speed_kmh': np.linalg.norm(self.data.qvel[:2]) * 3.6,
            'cross_track_error': self.cross_track_error,
            'crashed': self.crashed,
        }
    
    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self.viewer.cam.trackbodyid = self.model.body('car').id
                self.viewer.cam.distance = 15.0
                self.viewer.cam.elevation = -20
                self.viewer.cam.azimuth = 180
            self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

gym.register(id='F1Racing-v0', entry_point='src.core.f1_env:F1RacingEnv', max_episode_steps=60000)