#!/usr/bin/env python3
"""
Evaluate a trained F1 racing agent.
"""

import argparse
import sys
import os
import json
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.core.f1_env import F1RacingEnv


def load_model(checkpoint_path: str, obs_dim: int = 26, act_dim: int = 3, hidden_sizes: tuple = (128, 128)):
    """Load trained model from checkpoint."""
    from src.rl.ppo import ActorCritic
    
    model = ActorCritic(obs_dim, act_dim, hidden_sizes=hidden_sizes)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['policy_state_dict'])
    model.eval()
    return model


def evaluate(
    checkpoint_path: str,
    track: str = 'silverstone',
    n_episodes: int = 1,
    max_steps: int = 60000,
    render: bool = True,
    deterministic: bool = True,
):
    """Evaluate trained agent."""
    
    print(f"\n{'='*60}")
    print(f"EVALUATING TRAINED AGENT")
    print(f"{'='*60}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Track: {track.upper()}")
    print(f"Episodes: {n_episodes}")
    print(f"Deterministic: {deterministic}")
    print(f"{'='*60}\n")
    
    # Create environment
    env = F1RacingEnv(
        track_name=track,
        render_mode='human' if render else None,
        max_episode_steps=max_steps,
    )
    
    # Load model
    model = load_model(checkpoint_path, obs_dim=26, act_dim=3)
    
    # Run episodes
    all_rewards = []
    all_laps = []
    all_lap_times = []
    all_max_speeds = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        max_speed = 0
        step = 0
        
        print(f"\n--- Episode {ep + 1}/{n_episodes} ---")
        
        while True:
            # Get action from model
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                action, _, _ = model.get_action(obs_tensor, deterministic=deterministic)
                action = action.squeeze().numpy()
            
            # Clip action to valid range
            action = np.clip(action, -1.0, 1.0)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            max_speed = max(max_speed, info['speed_kmh'])
            step += 1
            
            # Print progress every 5000 steps
            if step % 5000 == 0:
                print(f"  Step {step:5d} | Speed: {info['speed_kmh']:5.1f} km/h | "
                      f"CTE: {info['cross_track_error']:5.2f}m | Lap: {info['lap_count']}")
            
            if render:
                env.render()
            
            if terminated or truncated:
                break
        
        print(f"\n  Episode {ep + 1} Results:")
        print(f"    Total Steps: {step}")
        print(f"    Total Reward: {total_reward:.2f}")
        print(f"    Max Speed: {max_speed:.1f} km/h")
        print(f"    Laps Completed: {info['lap_count']}")
        print(f"    Best Lap Time: {info['best_lap_time']:.2f}s")
        print(f"    Crashed: {info['crashed']}")
        
        all_rewards.append(total_reward)
        all_laps.append(info['lap_count'])
        all_lap_times.append(info['best_lap_time'])
        all_max_speeds.append(max_speed)
    
    env.close()
    
    # Summary
    print(f"\n{'='*60}")
    print(f"EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Mean Reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"Mean Laps: {np.mean(all_laps):.2f}")
    print(f"Max Speed: {np.max(all_max_speeds):.1f} km/h")
    if any(t < float('inf') for t in all_lap_times):
        valid_times = [t for t in all_lap_times if t < float('inf')]
        print(f"Best Lap Time: {min(valid_times):.2f}s")
    print(f"{'='*60}\n")
    
    return {
        'mean_reward': np.mean(all_rewards),
        'mean_laps': np.mean(all_laps),
        'max_speed': np.max(all_max_speeds),
    }


def compare_with_baseline(
    checkpoint_path: str,
    track: str = 'silverstone',
    max_steps: int = 60000,
):
    """Compare trained agent with pure-pursuit baseline."""
    
    print(f"\n{'='*60}")
    print(f"COMPARING WITH BASELINE CONTROLLER")
    print(f"{'='*60}\n")
    
    # Create environment
    env = F1RacingEnv(
        track_name=track,
        render_mode=None,
        max_episode_steps=max_steps,
    )
    
    # Load model
    model = load_model(checkpoint_path, obs_dim=26, act_dim=3)
    
    # --- Run RL Agent ---
    print("Running RL Agent...")
    obs, info = env.reset()
    rl_reward = 0
    rl_max_speed = 0
    rl_steps = 0
    
    while True:
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action, _, _ = model.get_action(obs_tensor, deterministic=True)
            action = action.squeeze().numpy()
        action = np.clip(action, -1.0, 1.0)
        obs, reward, terminated, truncated, info = env.step(action)
        rl_reward += reward
        rl_max_speed = max(rl_max_speed, info['speed_kmh'])
        rl_steps += 1
        if terminated or truncated:
            break
    
    rl_laps = info['lap_count']
    rl_lap_time = info['best_lap_time']
    rl_crashed = info['crashed']
    
    # --- Run Baseline Controller (Pure Pursuit) ---
    print("Running Baseline Controller...")
    obs, info = env.reset()
    baseline_reward = 0
    baseline_max_speed = 0
    baseline_steps = 0
    
    while True:
        # Pure pursuit controller (same as test_env.py)
        pos = env.data.qpos[:2]
        vel = env.data.qvel[:2]
        speed_ms = np.linalg.norm(vel)
        speed_kmh = speed_ms * 3.6
        
        quat = env.data.qpos[3:7]
        w, x, y, z = quat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        
        current_idx = env.last_idx
        track_len = env.track_len
        
        steer_dist = 5.0 + speed_ms * 0.55
        target_idx = int(current_idx + steer_dist / 2.0) % track_len
        target_pt = env.racing_line[target_idx]
        
        brake_lookahead = int(speed_ms * 1.5)
        brake_scan = [env.speed_profile[(current_idx + i) % track_len] 
                      for i in range(5, max(10, brake_lookahead))]
        target_speed = min(brake_scan) if brake_scan else 60.0
        
        dx = target_pt[0] - pos[0]
        dy = target_pt[1] - pos[1]
        target_yaw = np.arctan2(dy, dx)
        yaw_err = (target_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
        
        max_steer = np.interp(speed_kmh, [50, 200, 320], [env.config['steer'], 0.25, 0.10])
        steer_gain = 1.3 * np.exp(-speed_kmh / 160.0)
        steer_cmd = np.clip(yaw_err * steer_gain, -max_steer, max_steer)
        
        speed_delta = target_speed - speed_ms
        
        if speed_delta > 0:
            launch_limit = 1.0
            if speed_kmh < 150:
                launch_limit = speed_kmh / 150.0 + 0.2
            throttle = np.clip(speed_delta * 0.4, 0, 1.0) * launch_limit
            if speed_kmh > 240:
                throttle = 1.0
            brake = 0.0
        else:
            throttle = 0.0
            brake = np.clip(abs(speed_delta) * 0.2, 0, 1.0)
        
        steering = steer_cmd / max_steer
        action = np.array([throttle, brake, steering], dtype=np.float32)
        
        obs, reward, terminated, truncated, info = env.step(action)
        baseline_reward += reward
        baseline_max_speed = max(baseline_max_speed, info['speed_kmh'])
        baseline_steps += 1
        if terminated or truncated:
            break
    
    baseline_laps = info['lap_count']
    baseline_lap_time = info['best_lap_time']
    baseline_crashed = info['crashed']
    
    env.close()
    
    # Print comparison
    print(f"\n{'='*60}")
    print(f"{'COMPARISON':^60}")
    print(f"{'='*60}")
    print(f"{'Metric':<20} {'RL Agent':>18} {'Baseline':>18}")
    print(f"{'-'*60}")
    print(f"{'Total Reward':<20} {rl_reward:>18.2f} {baseline_reward:>18.2f}")
    print(f"{'Steps Survived':<20} {rl_steps:>18d} {baseline_steps:>18d}")
    print(f"{'Max Speed (km/h)':<20} {rl_max_speed:>18.1f} {baseline_max_speed:>18.1f}")
    print(f"{'Laps Completed':<20} {rl_laps:>18d} {baseline_laps:>18d}")
    lap_time_str = f"{rl_lap_time:.2f}s" if rl_lap_time < float('inf') else "N/A"
    baseline_time_str = f"{baseline_lap_time:.2f}s" if baseline_lap_time < float('inf') else "N/A"
    print(f"{'Best Lap Time':<20} {lap_time_str:>18} {baseline_time_str:>18}")
    print(f"{'Crashed':<20} {str(rl_crashed):>18} {str(baseline_crashed):>18}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate trained F1 racing agent')
    parser.add_argument('checkpoint', type=str, help='Path to model checkpoint')
    parser.add_argument('--track', type=str, default='silverstone', help='Track name')
    parser.add_argument('--episodes', type=int, default=1, help='Number of evaluation episodes')
    parser.add_argument('--steps', type=int, default=60000, help='Max steps per episode')
    parser.add_argument('--no-render', action='store_true', help='Disable rendering')
    parser.add_argument('--stochastic', action='store_true', help='Use stochastic policy')
    parser.add_argument('--compare', action='store_true', help='Compare with baseline controller')
    args = parser.parse_args()
    
    if args.compare:
        compare_with_baseline(
            checkpoint_path=args.checkpoint,
            track=args.track,
            max_steps=args.steps,
        )
    else:
        evaluate(
            checkpoint_path=args.checkpoint,
            track=args.track,
            n_episodes=args.episodes,
            max_steps=args.steps,
            render=not args.no_render,
            deterministic=not args.stochastic,
        )