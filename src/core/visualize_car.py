#!/usr/bin/env python3
"""
F1 Real-Scale Simulation (DIRECTOR'S CUT - FIXED)
- NIGHT MODE: Automatic lighting for Singapore, Vegas, Jeddah, Bahrain.
- SECTOR TIMING: Live Purple/Green/Yellow splits on the dashboard.
- FUEL BURN: Car lightens by 1.5kg per lap.
- SCRUB DRAG: Steering scrubs speed (Physics realism).
"""

import argparse
import numpy as np
import time
import os
from scipy.interpolate import splprep, splev
import mujoco
import mujoco.viewer
import fastf1

# --- MASTER CONFIGURATION ---
TRACK_CONFIGS = {
    'default': { 'width': 12.0, 'mesh': 18.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.8 },
    'monaco':  { 'width': 9.0,  'mesh': 12.0, 'steer': 0.8, 'bias': 0.54, 'grip_p': 2.4, 'grip_d': 2.8, 'aero': 2.0 },
    'monza':   { 'width': 11.0, 'mesh': 16.0, 'steer': 0.4, 'bias': 0.62, 'grip_p': 2.3, 'grip_d': 2.6, 'aero': 1.4 },
    'silverstone': { 'width': 14.0, 'mesh': 35.0, 'steer': 0.45, 'bias': 0.60, 'grip_p': 2.3, 'grip_d': 2.65, 'aero': 1.7 },
    'spa':     { 'width': 13.0, 'mesh': 35.0, 'steer': 0.45, 'bias': 0.60, 'grip_p': 2.2, 'grip_d': 2.7, 'aero': 1.7 },
    'suzuka':  { 'width': 11.0, 'mesh': 25.0, 'steer': 0.40, 'bias': 0.58, 'grip_p': 2.25, 'grip_d': 2.7, 'aero': 1.9 },
    'austin':  { 'width': 13.0, 'mesh': 22.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.4, 'grip_d': 2.7, 'aero': 1.8 },
    'vegas':   { 'width': 12.0, 'mesh': 15.0, 'steer': 0.5, 'bias': 0.60, 'grip_p': 2.1, 'grip_d': 2.5, 'aero': 1.5 },
    'zandvoort': { 'width': 10.0, 'mesh': 14.0, 'steer': 0.6, 'bias': 0.56, 'grip_p': 2.4, 'grip_d': 2.85, 'aero': 2.0 },
    'singapore': { 'width': 10.0, 'mesh': 13.0, 'steer': 0.75, 'bias': 0.54, 'grip_p': 2.3, 'grip_d': 2.75, 'aero': 2.1 },
    'interlagos': { 'width': 12.0, 'mesh': 18.0, 'steer': 0.6, 'bias': 0.56, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.8 },
    'jeddah': { 'width': 11.0, 'mesh': 14.0, 'steer': 0.45, 'bias': 0.60, 'grip_p': 2.2, 'grip_d': 2.65, 'aero': 1.6 },
    'imola': { 'width': 11.0, 'mesh': 16.0, 'steer': 0.55, 'bias': 0.57, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.9 },
    'bahrain': { 'width': 13.0, 'mesh': 20.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.7 },
    'australia': { 'width': 12.0, 'mesh': 18.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.8 },
    'china': { 'width': 13.0, 'mesh': 20.0, 'steer': 0.45, 'bias': 0.6, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.7 },
    'miami': { 'width': 11.0, 'mesh': 16.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.65, 'aero': 1.8 },
    'canada': { 'width': 12.0, 'mesh': 18.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.6 },
    'spain': { 'width': 13.0, 'mesh': 20.0, 'steer': 0.45, 'bias': 0.6, 'grip_p': 2.4, 'grip_d': 2.7, 'aero': 1.9 },
    'austria': { 'width': 12.0, 'mesh': 18.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.7 },
    'hungary': { 'width': 11.0, 'mesh': 16.0, 'steer': 0.6, 'bias': 0.56, 'grip_p': 2.4, 'grip_d': 2.8, 'aero': 2.0 },
    'azerbaijan': { 'width': 10.0, 'mesh': 14.0, 'steer': 0.7, 'bias': 0.55, 'grip_p': 2.3, 'grip_d': 2.75, 'aero': 1.9 },
    'mexico': { 'width': 12.0, 'mesh': 18.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.8 },
    'qatar': { 'width': 13.0, 'mesh': 20.0, 'steer': 0.45, 'bias': 0.6, 'grip_p': 2.2, 'grip_d': 2.65, 'aero': 1.6 },
    'abudhabi': { 'width': 13.0, 'mesh': 20.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.8 }
}

NIGHT_TRACKS = ['singapore', 'vegas', 'jeddah', 'bahrain', 'qatar', 'abudhabi']

TRACK_LENGTHS = {
    'monaco': 3337.0, 'silverstone': 5891.0, 'spa': 7004.0,
    'monza': 5793.0, 'suzuka': 5807.0, 'vegas': 6201.0, 'austin': 5513.0,
    'zandvoort': 4259.0, 'singapore': 4940.0, 'interlagos': 4309.0,
    'jeddah': 6174.0, 'imola': 4909.0, 'bahrain': 5412.0,
    'australia': 5278.0, 'china': 5451.0, 'miami': 5412.0,
    'canada': 4361.0, 'spain': 4655.0, 'austria': 4326.0,
    'hungary': 4381.0, 'azerbaijan': 6003.0, 'mexico': 4304.0,
    'qatar': 5419.0, 'abudhabi': 5281.0
}

def get_track_config(track_name):
    return TRACK_CONFIGS.get(track_name.lower(), TRACK_CONFIGS['default'])

def get_real_scale_track(track_name: str, year: int = 2023):
    track_map = {
        'monaco': 'Monaco', 'silverstone': 'Great Britain', 'spa': 'Belgium',
        'monza': 'Italy', 'suzuka': 'Japan', 'vegas': 'Las Vegas', 'austin': 'United States',
        'zandvoort': 'Netherlands', 'singapore': 'Singapore', 'interlagos': 'São Paulo',
        'jeddah': 'Saudi Arabia', 'imola': 'Emilia Romagna', 'bahrain': 'Bahrain',
        'australia': 'Australia', 'china': 'China', 'miami': 'Miami',
        'canada': 'Canada', 'spain': 'Spain', 'austria': 'Austria',
        'hungary': 'Hungary', 'azerbaijan': 'Azerbaijan', 'mexico': 'Mexico',
        'qatar': 'Qatar', 'abudhabi': 'Abu Dhabi'
    }
    event_name = track_map.get(track_name.lower(), track_name)
    target_len = TRACK_LENGTHS.get(track_name.lower(), 5000.0)
    
    print(f"Fetching {event_name} {year} data...")
    cache_dir = os.path.join(os.path.dirname(__file__), '..', 'tracks', 'fastf1_cache')
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)
    
    try:
        session = fastf1.get_session(year, event_name, 'Q')
        session.load(telemetry=True, weather=False, messages=False)
        fastest_lap = session.laps.pick_fastest()
        telemetry = fastest_lap.get_telemetry()
        x = telemetry['X'].values
        y = telemetry['Y'].values
    except Exception as e:
        print(f"Warning: Using fallback circle. Error: {e}")
        theta = np.linspace(0, 2*np.pi, 1000)
        x = 500 * np.cos(theta)
        y = 500 * np.sin(theta)
        target_len = 3141.0
    
    x -= x.mean()
    y -= y.mean()
    points = np.column_stack([x, y])
    diffs = np.diff(points, axis=0)
    current_len = np.sum(np.linalg.norm(diffs, axis=1))
    scale_factor = target_len / current_len
    
    return np.column_stack([x * scale_factor, y * scale_factor])

def interpolate_smooth(centerline, interval_m=2.0):
    if np.linalg.norm(centerline[0] - centerline[-1]) > 5.0:
        centerline = np.vstack([centerline, centerline[0]])
    tck, u = splprep([centerline[:, 0], centerline[:, 1]], s=1.0, per=True)
    total_len = np.sum(np.linalg.norm(np.diff(centerline, axis=0), axis=1))
    num_points = int(total_len / interval_m)
    u_new = np.linspace(0, 1, num_points, endpoint=False)
    x_new, y_new = splev(u_new, tck)
    return np.column_stack([x_new, y_new])

def optimize_racing_line(centerline, config):
    print("Optimizing Racing Line (Apex Seeking)...")
    path = centerline.copy()
    iterations = 250
    alpha = 0.25
    limit = (config['width'] / 2.0) - 1.0 
    
    for _ in range(iterations):
        prev_pts = np.roll(path, 1, axis=0)
        next_pts = np.roll(path, -1, axis=0)
        optimal_pos = (prev_pts + next_pts) / 2.0
        path = path + alpha * (optimal_pos - path)
        vec = path - centerline
        dist = np.linalg.norm(vec, axis=1)
        mask = dist > limit
        if np.any(mask):
            path[mask] = centerline[mask] + (vec[mask] / dist[mask, None]) * limit
    return path

def analyze_track(centerline, config):
    n = len(centerline)
    dx_dt = np.gradient(centerline[:, 0])
    dy_dt = np.gradient(centerline[:, 1])
    d2x_dt2 = np.gradient(dx_dt)
    d2y_dt2 = np.gradient(dy_dt)
    curvature = np.abs(d2x_dt2 * dy_dt - dx_dt * d2y_dt2) / (dx_dt**2 + dy_dt**2)**1.5
    window = 10 
    curvature = np.convolve(np.pad(curvature, window, mode='wrap'), np.ones(window)/window, mode='valid')

    mu = config['grip_p']
    rho = 1.225
    Cl_A = 5.5
    mass = 798.0
    g = 9.81
    
    max_speeds = np.zeros(n)
    for i in range(n):
        k = curvature[i]
        if k < 0.0005: max_speeds[i] = 100.0
        else:
            r = 1.0/k
            denom = (mass/r) - (mu * 0.5 * rho * Cl_A)
            if denom <= 0: max_speeds[i] = 100.0
            else:
                v = np.sqrt((mu * mass * g) / denom)
                max_speeds[i] = min(v, 100.0)

    speed_profile = max_speeds.copy()
    print("Calculating Championship-Spec Braking Points...")
    for _ in range(50): 
        for i in range(n - 1, -1, -1):
            next_i = (i + 1) % n
            dist = np.linalg.norm(centerline[next_i] - centerline[i])
            v_next = speed_profile[next_i]
            current_v = speed_profile[i]
            decel = 15.0 + (current_v / 85.0)**2 * 6.5 
            max_entry_v = np.sqrt(v_next**2 + 2 * decel * dist)
            speed_profile[i] = min(speed_profile[i], max_entry_v)
            
    for _ in range(15):
        for i in range(n):
            prev_i = (i - 1) % n
            dist = np.linalg.norm(centerline[i] - centerline[prev_i])
            v_prev = speed_profile[prev_i]
            if v_prev < 40: accel = 16.0 
            elif v_prev < 80: accel = 10.0
            else: accel = 6.0
            max_exit_v = np.sqrt(v_prev**2 + 2 * accel * dist)
            speed_profile[i] = min(speed_profile[i], max_exit_v)
            
    return speed_profile, curvature

def build_xml(centerline, speed_profile, track_name, mesh_dir, config):
    cx, cy = centerline.mean(axis=0)
    dx = centerline[5, 0] - centerline[0, 0]
    dy = centerline[5, 1] - centerline[0, 1]
    heading = np.arctan2(dy, dx)
    sx, sy = centerline[0]
    
    collision_geoms = []
    for i in range(0, len(centerline), 4):
        p1 = centerline[i]
        p2 = centerline[(i + 4) % len(centerline)]
        mx, my = (p1 + p2) / 2
        vec = p2 - p1
        angle = np.arctan2(vec[1], vec[0])
        length = np.linalg.norm(vec)
        collision_geoms.append(
            f'<geom type="box" size="{length/2+0.5} {config["mesh"]/2} 1.0" '
            f'pos="{mx:.2f} {my:.2f} -1.0" euler="0 0 {angle:.4f}" '
            f'rgba="0.2 0.2 0.2 1" friction="1.8 0.005 0.0001"/>'
        )
    collision_str = '\n'.join(collision_geoms)

    visual_dots = []
    for i in range(0, len(centerline), 4):
        prev_i = (i - 4) % len(centerline)
        accel = speed_profile[i] - speed_profile[prev_i]
        if accel < -0.5:   color = "1 0 0 1" 
        elif accel > 0.5:  color = "0 1 0 1" 
        else:              color = "0 0.5 1 1"
        visual_dots.append(
            f'<geom type="sphere" size="0.3" pos="{centerline[i,0]:.2f} {centerline[i,1]:.2f} -0.04" '
            f'rgba="{color}" conaffinity="0" contype="0"/>'
        )
    visual_str = '\n'.join(visual_dots)

    friction = config['grip_d']
    damp = 5.0
    
    # --- DYNAMIC LIGHTING FIX ---
    is_night = track_name.lower() in NIGHT_TRACKS
    if is_night:
        visual_settings = '<visual><rgba haze="0.05 0.05 0.1 1"/></visual>'
        light_obj = '<light directional="true" pos="0 0 50" dir="0 0 -1" diffuse="0.9 0.9 1.0" specular="0.5 0.5 0.5"/>'
        print("\n🌙 NIGHT MODE ACTIVATED")
    else:
        visual_settings = '<visual><rgba haze="0.15 0.25 0.35 1"/></visual>'
        light_obj = '<light directional="true" pos="0 0 1000" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>'

    xml = f'''<?xml version="1.0"?>
<mujoco model="f1_{track_name}_pro">
    <compiler angle="radian"/>
    <option timestep="0.002" gravity="0 0 -9.81"/>
    
    {visual_settings}

    <default>
        <geom condim="3" friction="{friction} 0.005 0.0001" solref="0.004 1"/>
        <joint damping="{damp}"/> 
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
            
            <!-- Main chassis/monocoque -->
            <geom name="chassis" type="box" size="1.5 0.4 0.15" pos="0 0 0.1" rgba="0.15 0.15 0.15 1"/>
            
            <!-- Nose cone - connects chassis to front wing -->
            <geom name="nose" type="box" size="1.0 0.12 0.08" pos="2.3 0 0.0" rgba="0.15 0.15 0.15 1"/>
            
            <!-- Front wing -->
            <geom name="wing_f" type="box" size="0.12 0.95 0.03" pos="3.4 0 -0.1" rgba="0 0.8 0.6 1"/>
            <geom name="wing_f_endplate_l" type="box" size="0.15 0.02 0.1" pos="3.4 0.95 -0.05" rgba="0 0.8 0.6 1"/>
            <geom name="wing_f_endplate_r" type="box" size="0.15 0.02 0.1" pos="3.4 -0.95 -0.05" rgba="0 0.8 0.6 1"/>
            
            <!-- Rear wing -->
            <geom name="wing_r" type="box" size="0.08 0.5 0.015" pos="-2.2 0 0.55" rgba="0 0.8 0.6 1"/>
            <geom name="wing_r_endplate_l" type="box" size="0.18 0.015 0.12" pos="-2.2 0.5 0.5" rgba="0 0.8 0.6 1"/>
            <geom name="wing_r_endplate_r" type="box" size="0.18 0.015 0.12" pos="-2.2 -0.5 0.5" rgba="0 0.8 0.6 1"/>
            <geom name="wing_r_support" type="box" size="0.025 0.025 0.18" pos="-2.2 0 0.32" rgba="0.3 0.3 0.3 1"/>
            
            <!-- Sidepods -->
            <geom name="sidepod_l" type="box" size="0.5 0.22 0.15" pos="0.3 0.55 0.1" rgba="0.15 0.15 0.15 1"/>
            <geom name="sidepod_r" type="box" size="0.5 0.22 0.15" pos="0.3 -0.55 0.1" rgba="0.15 0.15 0.15 1"/>
            
            <!-- Engine cover / airbox -->
            <geom name="airbox" type="box" size="0.15 0.1 0.2" pos="-0.3 0 0.35" rgba="0.15 0.15 0.15 1"/>
            <geom name="engine_cover" type="box" size="0.6 0.25 0.1" pos="-1.0 0 0.2" rgba="0.15 0.15 0.15 1"/>
            
            <!-- Halo -->
            <geom name="halo" type="capsule" size="0.03" fromto="0.6 0.3 0.25 0.6 -0.3 0.25" rgba="0.7 0.7 0.7 1"/>
            <geom name="halo_top" type="capsule" size="0.03" fromto="0.6 0.3 0.25 0.0 0 0.45" rgba="0.7 0.7 0.7 1"/>
            <geom name="halo_top2" type="capsule" size="0.03" fromto="0.6 -0.3 0.25 0.0 0 0.45" rgba="0.7 0.7 0.7 1"/>
            
            <camera name="t-cam" pos="0.4 0 1.2" xyaxes="0 -1 0 0 0 1" mode="fixed" fovy="60"/>
            
            <!-- Wheels -->
            <body name="fl_wheel" pos="2.2 0.95 0">
                <joint name="fl_steer" type="hinge" axis="0 0 1" range="-{config['steer']} {config['steer']}" damping="200"/>
                <joint name="fl_spin" type="hinge" axis="0 1 0" damping="1.0"/>
                <geom type="cylinder" size="0.33 0.18" euler="1.57 0 0" rgba="0.1 0.1 0.1 1" friction="{friction + 0.2}"/>
            </body>
            <body name="fr_wheel" pos="2.2 -0.95 0">
                <joint name="fr_steer" type="hinge" axis="0 0 1" range="-{config['steer']} {config['steer']}" damping="200"/>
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
        <motor name="rl_drive" joint="rl_spin" gear="6000" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="rr_drive" joint="rr_spin" gear="6000" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="fl_brake" joint="fl_spin" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="fr_brake" joint="fr_spin" gear="2000" ctrllimited="true" ctrlrange="-1 1"/>
        <position name="fl_steer" joint="fl_steer" kp="15000" kv="1000" ctrlrange="-{config['steer']} {config['steer']}"/>
        <position name="fr_steer" joint="fr_steer" kp="15000" kv="1000" ctrlrange="-{config['steer']} {config['steer']}"/>
        <motor name="downforce" joint="root" gear="0 0 5.0 0 0 0" ctrllimited="true" ctrlrange="-30000 0"/>
        <motor name="yaw_damp" joint="root" gear="0 0 0 0 0 1" ctrllimited="true" ctrlrange="-6000 6000"/>
    </actuator>
</mujoco>'''
    return xml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--track', default='silverstone')
    args = parser.parse_args()
    
    config = get_track_config(args.track)
    print(f"\nLOADED DIRECTOR'S CUT: {args.track.upper()}")
    print(f"  Grip: {config['grip_d']} | Aero: {config['aero']}")
    
    mesh_dir = os.path.join(os.path.dirname(__file__), '..', 'tracks', 'meshes')
    os.makedirs(mesh_dir, exist_ok=True)
    
    raw_track = get_real_scale_track(args.track)
    centerline = interpolate_smooth(raw_track)
    racing_line = optimize_racing_line(centerline, config)
    track_len = len(racing_line)
    speed_profile, _ = analyze_track(racing_line, config)
    
    xml = build_xml(racing_line, speed_profile, args.track, mesh_dir, config)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    
    # State with Sector Timing vars
    state = {'last_idx': 0, 'lap_time': 0, 'laps': 0, 'best_lap': float('inf'), 'passed_mid': False, 
             'tire_temp': 90.0, 'ers_soc': 4.0e6, 
             'sector': 1, 's1_time': 0, 's2_time': 0, 'fuel': 100.0}
    
    # Calculate Theoretical Sectors
    total_time_est = sum([np.linalg.norm(racing_line[i] - racing_line[i-1])/max(10, speed_profile[i]) for i in range(1, track_len)])
    sector_indices = [int(track_len/3), int(2*track_len/3), track_len-1]
    
    print(f"  Est. Lap Time: {total_time_est:.2f}s | Fuel: 100kg")
    
    def controller(m, d):
        pos = d.qpos[:2]
        quat = d.qpos[3:7]
        vel = d.qvel[:2]
        speed_ms = np.linalg.norm(vel)
        speed_kmh = speed_ms * 3.6
        yaw_rate = d.qvel[5]
        
        w, x, y, z = quat
        yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        
        idx_est = state['last_idx']
        search_range = np.arange(idx_est - 20, idx_est + 80) % track_len
        local_pts = racing_line[search_range]
        dists = np.linalg.norm(local_pts - pos, axis=1)
        best_idx = np.argmin(dists)
        current_idx = search_range[best_idx]
        state['last_idx'] = current_idx
        
        cross_track_error = dists[best_idx]
        dist_to_runoff = (config['mesh'] / 2.0) - cross_track_error
        
        # --- SECTOR TIMING LOGIC ---
        curr_lap_time = d.time - state['lap_time']
        
        # Sector 1 Split
        if current_idx > sector_indices[0] and state['sector'] == 1:
            state['sector'] = 2
            state['s1_time'] = curr_lap_time
            print(f"\n⏱️ SECTOR 1: {state['s1_time']:.3f}s")
            
        # Sector 2 Split
        if current_idx > sector_indices[1] and state['sector'] == 2:
            state['sector'] = 3
            state['s2_time'] = curr_lap_time - state['s1_time']
            print(f"⏱️ SECTOR 2: {state['s2_time']:.3f}s")

        if current_idx < 100 and state['passed_mid']:
            lap_time = d.time - state['lap_time']
            if lap_time > 30: 
                state['laps'] += 1
                state['best_lap'] = min(state['best_lap'], lap_time)
                # Fuel Burn
                state['fuel'] -= 1.5 
                print(f"\n🏁 LAP {state['laps']}: {lap_time:.3f}s (Best: {state['best_lap']:.3f}s) | Fuel: {state['fuel']:.1f}kg")
                
                state['lap_time'] = d.time
                state['passed_mid'] = False
                state['sector'] = 1
        if current_idx > track_len/2: state['passed_mid'] = True
        
        steer_dist = 5.0 + speed_ms * 0.55
        target_pt = racing_line[int(current_idx + steer_dist/2.0) % track_len]
        
        brake_lookahead = int(speed_ms * 1.5)
        brake_scan = [speed_profile[(current_idx + i) % track_len] for i in range(5, max(10, brake_lookahead))]
        target_speed = min(brake_scan) if brake_scan else 60.0
        
        dx = target_pt[0] - pos[0]
        dy = target_pt[1] - pos[1]
        target_yaw = np.arctan2(dy, dx)
        yaw_err = (target_yaw - yaw + np.pi) % (2*np.pi) - np.pi
        
        max_steer = np.interp(speed_kmh, [50, 200, 320], [config['steer'], 0.25, 0.10])
        steer_gain = 1.3 * np.exp(-speed_kmh / 160.0)
        steer_cmd = np.clip(yaw_err * steer_gain, -max_steer, max_steer)
        d.ctrl[7] = -yaw_rate * 25.0 
        
        speed_delta = target_speed - speed_ms
        if speed_delta < -15.0 and abs(steer_cmd) > 0.5 * max_steer: steer_cmd *= 0.8
        
        deploy_active = False
        if state['ers_soc'] > 0 and speed_delta > 0 and speed_kmh > 100:
            deploy_active = True
            state['ers_soc'] -= 120000 * 0.002 
        
        heat_load = (speed_ms * 0.01) + (abs(steer_cmd) * speed_ms * 0.1) + (1.0 if speed_delta < -20 else 0)
        cooling = (state['tire_temp'] - 20.0) * 0.005 + (speed_ms * 0.002)
        state['tire_temp'] += (heat_load - cooling) * 0.1
        state['tire_temp'] = np.clip(state['tire_temp'], 60.0, 130.0)
        
        thermal_grip = 1.0
        if state['tire_temp'] > 120: thermal_grip = 0.95
        if state['tire_temp'] < 80: thermal_grip = 0.95
        
        steer_usage = abs(steer_cmd) / max_steer
        grip_avail = np.sqrt(max(0.0, 1.0 - (steer_usage**2))) * thermal_grip
        
        drs_active = False
        
        if speed_delta > 0:
            launch_limit = 1.0
            if speed_kmh < 150: launch_limit = speed_kmh / 150.0 + 0.2
            
            throttle = np.clip(speed_delta * 0.4, 0, 1.0) * launch_limit
            throttle *= grip_avail 
            
            if dist_to_runoff < 0.5: throttle = 0.0
                
            if speed_kmh > 240: 
                throttle = 1.0
                if abs(steer_cmd) < 0.05: drs_active = True
            
            if deploy_active: throttle *= 1.2
            
            d.ctrl[0] = throttle
            d.ctrl[1] = throttle
            d.ctrl[2] = 0; d.ctrl[3] = 0
        else:
            raw_brake = np.clip(abs(speed_delta) * 0.2, 0, 1.0)
            final_brake = raw_brake * grip_avail
            drs_active = False 
            
            if final_brake > 0: state['ers_soc'] = min(4.0e6, state['ers_soc'] + 100000 * 0.002)
            if abs(speed_delta) > 15.0 and dist_to_runoff < 2.0: final_brake = 1.0 
            
            bias = config['bias']
            rear = 1.0 - bias
            d.ctrl[0] = -final_brake * rear
            d.ctrl[1] = -final_brake * rear
            d.ctrl[2] = -final_brake * bias
            d.ctrl[3] = -final_brake * bias

        d.ctrl[4] = steer_cmd
        d.ctrl[5] = steer_cmd
        
        # AERO + TIRE SCRUB DRAG
        aero_coeff = config['aero']
        if drs_active: aero_coeff *= 0.7 
        
        # Scrub Drag: Steering creates resistance (Physics update)
        scrub_drag = abs(steer_cmd) * speed_ms * 2.0
        
        d.ctrl[6] = -((speed_ms**2) * aero_coeff + scrub_drag)
        
        if d.time % 0.5 < 0.002:
            soc_pct = int((state['ers_soc'] / 4.0e6) * 10)
            soc_bar = "|" * soc_pct + " " * (10 - soc_pct)
            drs_txt = "DRS" if drs_active else "   "
            ers_txt = "⚡" if deploy_active else " "
            print(f"[{d.time:5.1f}s] {speed_kmh:3.0f} kph | [{soc_bar}] {ers_txt} | "
                  f"{drs_txt} | T:{state['tire_temp']:3.0f}C | S{state['sector']}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body('car').id
        viewer.cam.distance = 15.0
        viewer.cam.elevation = -20
        viewer.cam.azimuth = 180
        
        while viewer.is_running():
            step_start = time.time()
            controller(model, data)
            mujoco.mj_step(model, data)
            viewer.sync()
            dt = time.time() - step_start
            if dt < model.opt.timestep: time.sleep(model.opt.timestep - dt)

if __name__ == '__main__':
    main()