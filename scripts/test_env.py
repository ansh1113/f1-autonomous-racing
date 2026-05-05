#!/usr/bin/env python3
"""
Diagnostic script to test the F1 environment.
Run this to see what's happening with the car.
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from src.core.f1_env import F1RacingEnv

def test_environment(track='silverstone', n_steps=500, render=True):
    """Test the environment with simple controls."""
    
    print(f"\n{'='*60}")
    print(f"TESTING F1 ENVIRONMENT - {track.upper()}")
    print(f"{'='*60}\n")
    
    # Create environment
    render_mode = 'human' if render else None
    env = F1RacingEnv(track_name=track, render_mode=render_mode)
    
    print(f"Observation space: {env.observation_space.shape}")
    print(f"Action space: {env.action_space.shape}")
    print(f"Track length: {env.track_len} points")
    print(f"Track config: {env.config}")
    
    # Reset
    obs, info = env.reset()
    print(f"\n--- Initial State ---")
    print(f"Car position: ({env.data.qpos[0]:.1f}, {env.data.qpos[1]:.1f})")
    print(f"Racing line start: ({env.racing_line[0, 0]:.1f}, {env.racing_line[0, 1]:.1f})")
    print(f"Cross-track error: {info['cross_track_error']:.2f}m")
    print(f"Speed: {info['speed_kmh']:.1f} km/h")
    
    total_reward = 0
    step = 0
    max_speed = 0
    
    print(f"\n--- Running {n_steps} steps ---")
    print("Action: FULL throttle + steering to follow track\n")
    
    for step in range(n_steps):
        # Use the EXACT same controller from visualize_car.py (lines 391-464)
        pos = env.data.qpos[:2]
        vel = env.data.qvel[:2]
        speed_ms = np.linalg.norm(vel)
        speed_kmh = speed_ms * 3.6
        
        # Get yaw from quaternion
        quat = env.data.qpos[3:7]
        w, x, y, z = quat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        
        current_idx = env.last_idx
        track_len = env.track_len
        
        # Pure pursuit: look ahead based on speed
        steer_dist = 5.0 + speed_ms * 0.55
        target_idx = int(current_idx + steer_dist / 2.0) % track_len
        target_pt = env.racing_line[target_idx]
        
        # Brake lookahead
        brake_lookahead = int(speed_ms * 1.5)
        brake_scan = [env.speed_profile[(current_idx + i) % track_len] 
                      for i in range(5, max(10, brake_lookahead))]
        target_speed = min(brake_scan) if brake_scan else 60.0
        
        # Steering: pure pursuit to target point
        dx = target_pt[0] - pos[0]
        dy = target_pt[1] - pos[1]
        target_yaw = np.arctan2(dy, dx)
        yaw_err = (target_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
        
        max_steer = np.interp(speed_kmh, [50, 200, 320], [env.config['steer'], 0.25, 0.10])
        steer_gain = 1.3 * np.exp(-speed_kmh / 160.0)
        steer_cmd = np.clip(yaw_err * steer_gain, -max_steer, max_steer)
        
        # Throttle/brake based on speed delta
        speed_delta = target_speed - speed_ms
        
        if speed_delta > 0:
            # Accelerate
            launch_limit = 1.0
            if speed_kmh < 150:
                launch_limit = speed_kmh / 150.0 + 0.2
            throttle_raw = np.clip(speed_delta * 0.4, 0, 1.0) * launch_limit
            if speed_kmh > 240:
                throttle_raw = 1.0
            throttle = throttle_raw
            brake = 0.0
        else:
            # Brake
            throttle = 0.0
            brake = np.clip(abs(speed_delta) * 0.2, 0, 1.0)
        
        # IMPORTANT: Pass raw steering command, normalized by the SAME max_steer used to compute it
        # _apply_controls will use speed-dependent max_steer to convert back
        # So we normalize by the speed-dependent max_steer here too
        steering = steer_cmd / max_steer  # This gives us [-1, 1]
        
        action = np.array([throttle, brake, steering], dtype=np.float32)
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        max_speed = max(max_speed, info['speed_kmh'])
        
        if step % 500 == 0:
            print(f"Step {step:5d} | "
                  f"Speed: {info['speed_kmh']:5.1f} km/h | "
                  f"CTE: {info['cross_track_error']:5.2f}m | "
                  f"Target: {target_speed*3.6:5.1f} km/h | "
                  f"Idx: {current_idx:4d}/{track_len} | "
                  f"Mid: {env.passed_mid} | "
                  f"Lap: {info['lap_count']}")
        
        if render:
            env.render()
        
        if terminated:
            print(f"\n*** TERMINATED at step {step} ***")
            print(f"Crashed: {info['crashed']}")
            print(f"Fuel: {env.fuel:.1f}")
            break
    
    print(f"\n--- Results ---")
    print(f"Total steps: {step + 1}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Max speed: {max_speed:.1f} km/h")
    print(f"Final speed: {info['speed_kmh']:.1f} km/h")
    print(f"Laps completed: {info['lap_count']}")
    print(f"Best lap time: {info['best_lap_time']:.2f}s")
    print(f"Distance traveled: {info['total_distance']:.1f}m")
    
    env.close()
    return total_reward


def test_random_actions(track='silverstone', n_steps=200, render=True):
    """Test with random actions to see how quickly it crashes."""
    
    print(f"\n{'='*60}")
    print(f"TESTING RANDOM ACTIONS - {track.upper()}")
    print(f"{'='*60}\n")
    
    render_mode = 'human' if render else None
    env = F1RacingEnv(track_name=track, render_mode=render_mode)
    
    obs, info = env.reset()
    
    for step in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        if step % 50 == 0:
            print(f"Step {step:4d} | Speed: {info['speed_kmh']:5.1f} km/h | "
                  f"CTE: {info['cross_track_error']:5.2f}m | Crashed: {info['crashed']}")
        
        if render:
            env.render()
            
        if terminated:
            print(f"\nCrashed at step {step}")
            break
    
    env.close()


def test_observation_values(track='silverstone'):
    """Check observation values are reasonable."""
    
    print(f"\n{'='*60}")
    print(f"OBSERVATION CHECK - {track.upper()}")
    print(f"{'='*60}\n")
    
    env = F1RacingEnv(track_name=track)
    obs, info = env.reset()
    
    obs_names = [
        'pos_x (normalized)', 'pos_y (normalized)',
        'vel_x (normalized)', 'vel_y (normalized)',
        'yaw', 'yaw_rate',
        'speed (normalized)', 'cross_track_error (normalized)',
        'heading_error',
        'curv_0', 'curv_1', 'curv_2', 'curv_3', 'curv_4',
        'speed_lim_0', 'speed_lim_1', 'speed_lim_2', 'speed_lim_3', 'speed_lim_4',
        'tire_temp (normalized)', 'fuel (normalized)', 'ers_soc (normalized)',
        'lap_progress', 'dist_left (normalized)', 'dist_right (normalized)',
        'sector (normalized)'
    ]
    
    print("Initial observation values:")
    for i, (name, val) in enumerate(zip(obs_names, obs)):
        print(f"  [{i:2d}] {name:30s}: {val:10.4f}")
    
    # Take a few steps
    print("\nAfter 100 steps with throttle=0.8:")
    for _ in range(100):
        action = np.array([0.8, 0.0, 0.0])
        obs, _, terminated, _, info = env.step(action)
        if terminated:
            print("  (terminated early)")
            break
    
    for i, (name, val) in enumerate(zip(obs_names, obs)):
        print(f"  [{i:2d}] {name:30s}: {val:10.4f}")
    
    env.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--track', default='silverstone')
    parser.add_argument('--steps', type=int, default=50000)  # ~100 seconds, should complete a lap
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--random', action='store_true', help='Test random actions')
    parser.add_argument('--obs', action='store_true', help='Check observation values')
    args = parser.parse_args()
    
    if args.obs:
        test_observation_values(args.track)
    elif args.random:
        test_random_actions(args.track, args.steps, not args.no_render)
    else:
        test_environment(args.track, args.steps, not args.no_render)