#!/usr/bin/env python3
"""
Track Loading and Processing Module
Handles loading real F1 track data via FastF1, interpolation, and racing line optimization.
Extracted from the working visualize_car.py implementation.
"""

import numpy as np
import os
from scipy.interpolate import splprep, splev
from typing import Dict, Tuple, Optional
import fastf1

# Master track configurations from the working implementation
TRACK_CONFIGS = {
    'default': {'width': 12.0, 'mesh': 18.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.8},
    'monaco': {'width': 9.0, 'mesh': 12.0, 'steer': 0.8, 'bias': 0.54, 'grip_p': 2.4, 'grip_d': 2.8, 'aero': 2.0},
    'monza': {'width': 11.0, 'mesh': 16.0, 'steer': 0.4, 'bias': 0.62, 'grip_p': 2.3, 'grip_d': 2.6, 'aero': 1.4},
    'silverstone': {'width': 14.0, 'mesh': 35.0, 'steer': 0.45, 'bias': 0.60, 'grip_p': 2.3, 'grip_d': 2.65, 'aero': 1.7},
    'spa': {'width': 13.0, 'mesh': 35.0, 'steer': 0.45, 'bias': 0.60, 'grip_p': 2.2, 'grip_d': 2.7, 'aero': 1.7},
    'suzuka': {'width': 11.0, 'mesh': 25.0, 'steer': 0.40, 'bias': 0.58, 'grip_p': 2.25, 'grip_d': 2.7, 'aero': 1.9},
    'austin': {'width': 13.0, 'mesh': 22.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.4, 'grip_d': 2.7, 'aero': 1.8},
    'vegas': {'width': 12.0, 'mesh': 15.0, 'steer': 0.5, 'bias': 0.60, 'grip_p': 2.1, 'grip_d': 2.5, 'aero': 1.5},
    'zandvoort': {'width': 10.0, 'mesh': 14.0, 'steer': 0.6, 'bias': 0.56, 'grip_p': 2.4, 'grip_d': 2.85, 'aero': 2.0},
    'singapore': {'width': 10.0, 'mesh': 13.0, 'steer': 0.75, 'bias': 0.54, 'grip_p': 2.3, 'grip_d': 2.75, 'aero': 2.1},
    'interlagos': {'width': 12.0, 'mesh': 18.0, 'steer': 0.6, 'bias': 0.56, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.8},
    'jeddah': {'width': 11.0, 'mesh': 14.0, 'steer': 0.45, 'bias': 0.60, 'grip_p': 2.2, 'grip_d': 2.65, 'aero': 1.6},
    'imola': {'width': 11.0, 'mesh': 16.0, 'steer': 0.55, 'bias': 0.57, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.9},
    'bahrain': {'width': 13.0, 'mesh': 20.0, 'steer': 0.5, 'bias': 0.58, 'grip_p': 2.3, 'grip_d': 2.7, 'aero': 1.7},
}

NIGHT_TRACKS = ['singapore', 'vegas', 'jeddah', 'bahrain', 'qatar', 'abudhabi']

TRACK_LENGTHS = {
    'monaco': 3337.0,
    'silverstone': 5891.0,
    'spa': 7004.0,
    'monza': 5793.0,
    'suzuka': 5807.0,
    'vegas': 6201.0,
    'austin': 5513.0,
    'zandvoort': 4259.0,
    'singapore': 4940.0,
    'interlagos': 4309.0,
    'jeddah': 6174.0,
    'imola': 4909.0,
    'bahrain': 5412.0,
}

TRACK_MAP = {
    'monaco': 'Monaco',
    'silverstone': 'Great Britain',
    'spa': 'Belgium',
    'monza': 'Italy',
    'suzuka': 'Japan',
    'vegas': 'Las Vegas',
    'austin': 'United States',
    'zandvoort': 'Netherlands',
    'singapore': 'Singapore',
    'interlagos': 'São Paulo',
    'jeddah': 'Saudi Arabia',
    'imola': 'Emilia Romagna',
    'bahrain': 'Bahrain',
}


class TrackLoader:
    """
    Handles loading and processing of F1 track data.
    Uses FastF1 for real telemetry data with fallback to generated tracks.
    """
    
    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize the track loader.
        
        Args:
            cache_dir: Directory for FastF1 cache. If None, uses default location.
        """
        if cache_dir is None:
            cache_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'tracks', 'fastf1_cache')
        
        os.makedirs(cache_dir, exist_ok=True)
        fastf1.Cache.enable_cache(cache_dir)
        self.cache_dir = cache_dir
        
    def get_real_scale_track(self, track_name: str, year: int = 2023) -> np.ndarray:
        """
        Get real-scale track centerline from FastF1 telemetry.
        
        Args:
            track_name: Name of the track (e.g., 'silverstone', 'monaco')
            year: Year of the race data to use
            
        Returns:
            np.ndarray: Track centerline points (N, 2)
        """
        track_name = track_name.lower()
        event_name = TRACK_MAP.get(track_name, track_name)
        target_len = TRACK_LENGTHS.get(track_name, 5000.0)
        
        print(f"Fetching {event_name} {year} data...")
        
        try:
            session = fastf1.get_session(year, event_name, 'Q')
            session.load(telemetry=True, weather=False, messages=False)
            fastest_lap = session.laps.pick_fastest()
            telemetry = fastest_lap.get_telemetry()
            x = telemetry['X'].values
            y = telemetry['Y'].values
        except Exception as e:
            print(f"Warning: Using fallback circle track. Error: {e}")
            # Fallback to a circular track
            theta = np.linspace(0, 2 * np.pi, 1000)
            x = 500 * np.cos(theta)
            y = 500 * np.sin(theta)
            target_len = 3141.0
        
        # Center the track
        x -= x.mean()
        y -= y.mean()
        
        # Scale to real-world dimensions
        points = np.column_stack([x, y])
        diffs = np.diff(points, axis=0)
        current_len = np.sum(np.linalg.norm(diffs, axis=1))
        scale_factor = target_len / current_len
        
        return np.column_stack([x * scale_factor, y * scale_factor])
    
    def interpolate_smooth(self, centerline: np.ndarray, interval_m: float = 2.0) -> np.ndarray:
        """
        Smooth interpolation of track centerline.
        
        Args:
            centerline: Raw centerline points (N, 2)
            interval_m: Target interval between points in meters
            
        Returns:
            np.ndarray: Smoothly interpolated centerline
        """
        # Ensure track is closed
        if np.linalg.norm(centerline[0] - centerline[-1]) > 5.0:
            centerline = np.vstack([centerline, centerline[0]])
        
        # Spline interpolation
        tck, u = splprep([centerline[:, 0], centerline[:, 1]], s=1.0, per=True)
        
        # Calculate number of points based on track length
        total_len = np.sum(np.linalg.norm(np.diff(centerline, axis=0), axis=1))
        num_points = int(total_len / interval_m)
        
        u_new = np.linspace(0, 1, num_points, endpoint=False)
        x_new, y_new = splev(u_new, tck)
        
        return np.column_stack([x_new, y_new])
    
    def optimize_racing_line(self, centerline: np.ndarray, config: Dict) -> np.ndarray:
        """
        Optimize racing line using apex-seeking algorithm.
        
        Args:
            centerline: Track centerline points
            config: Track configuration dictionary
            
        Returns:
            np.ndarray: Optimized racing line
        """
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
            
            # Constrain to track limits
            vec = path - centerline
            dist = np.linalg.norm(vec, axis=1)
            mask = dist > limit
            if np.any(mask):
                path[mask] = centerline[mask] + (vec[mask] / dist[mask, None]) * limit
        
        return path
    
    def analyze_track(self, centerline: np.ndarray, config: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Analyze track to compute speed profile and curvature.
        
        Args:
            centerline: Racing line points
            config: Track configuration
            
        Returns:
            Tuple of (speed_profile, curvature)
        """
        n = len(centerline)
        
        # Compute curvature
        dx_dt = np.gradient(centerline[:, 0])
        dy_dt = np.gradient(centerline[:, 1])
        d2x_dt2 = np.gradient(dx_dt)
        d2y_dt2 = np.gradient(dy_dt)
        
        curvature = np.abs(d2x_dt2 * dy_dt - dx_dt * d2y_dt2) / (dx_dt ** 2 + dy_dt ** 2) ** 1.5
        
        # Smooth curvature
        window = 10
        curvature = np.convolve(np.pad(curvature, window, mode='wrap'), np.ones(window) / window, mode='valid')
        
        # Physics parameters
        mu = config['grip_p']
        rho = 1.225  # Air density
        Cl_A = 5.5   # Downforce coefficient * area
        mass = 798.0  # Car mass (kg)
        g = 9.81
        
        # Compute max cornering speed from curvature
        max_speeds = np.zeros(n)
        for i in range(n):
            k = curvature[i]
            if k < 0.0005:
                max_speeds[i] = 100.0  # Straight - max speed
            else:
                r = 1.0 / k  # Corner radius
                denom = (mass / r) - (mu * 0.5 * rho * Cl_A)
                if denom <= 0:
                    max_speeds[i] = 100.0
                else:
                    v = np.sqrt((mu * mass * g) / denom)
                    max_speeds[i] = min(v, 100.0)
        
        # Apply braking constraints (backward pass)
        speed_profile = max_speeds.copy()
        print("Calculating Championship-Spec Braking Points...")
        for _ in range(50):
            for i in range(n - 1, -1, -1):
                next_i = (i + 1) % n
                dist = np.linalg.norm(centerline[next_i] - centerline[i])
                v_next = speed_profile[next_i]
                current_v = speed_profile[i]
                
                # Speed-dependent deceleration
                decel = 15.0 + (current_v / 85.0) ** 2 * 6.5
                max_entry_v = np.sqrt(v_next ** 2 + 2 * decel * dist)
                speed_profile[i] = min(speed_profile[i], max_entry_v)
        
        # Apply acceleration constraints (forward pass)
        for _ in range(15):
            for i in range(n):
                prev_i = (i - 1) % n
                dist = np.linalg.norm(centerline[i] - centerline[prev_i])
                v_prev = speed_profile[prev_i]
                
                # Speed-dependent acceleration
                if v_prev < 40:
                    accel = 16.0
                elif v_prev < 80:
                    accel = 10.0
                else:
                    accel = 6.0
                    
                max_exit_v = np.sqrt(v_prev ** 2 + 2 * accel * dist)
                speed_profile[i] = min(speed_profile[i], max_exit_v)
        
        return speed_profile, curvature
    
    def get_sector_indices(self, track_len: int) -> list:
        """Get sector boundary indices."""
        return [int(track_len / 3), int(2 * track_len / 3), track_len - 1]
    
    def estimate_lap_time(self, racing_line: np.ndarray, speed_profile: np.ndarray) -> float:
        """Estimate theoretical lap time from speed profile."""
        total_time = 0.0
        for i in range(1, len(racing_line)):
            dist = np.linalg.norm(racing_line[i] - racing_line[i - 1])
            speed = max(10.0, speed_profile[i])
            total_time += dist / speed
        return total_time


def get_track_config(track_name: str) -> Dict:
    """Get configuration for a specific track."""
    return TRACK_CONFIGS.get(track_name.lower(), TRACK_CONFIGS['default'])


def get_available_tracks() -> list:
    """Get list of available track names."""
    return list(TRACK_MAP.keys())
