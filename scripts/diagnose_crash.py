#!/usr/bin/env python3
"""
Debug script to find exactly where the learned policy crashes.
"""

import sys
import os
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.f1_env import F1RacingEnv
from src.rl.ppo import ActorCritic


def diagnose_crash(checkpoint_path: str, track: str = 'silverstone'):
    """Find exactly where and why the policy crashes."""
    
    print(f"\n{'='*60}")
    print("CRASH DIAGNOSIS")
    print(f"{'='*60}\n")
    
    # Load environment and model
    env = F1RacingEnv(track_name=track, render_mode=None, max_episode_steps=60000)
    
    model = ActorCritic(obs_dim=26, action_dim=3, hidden_sizes=(128, 128))
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['policy_state_dict'])
    model.eval()
    
    # Run policy and track detailed state
    obs, info = env.reset()
    
    history = []
    
    for step in range(60000):
        # Get policy action
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action, _, _ = model.get_action(obs_tensor, deterministic=True)
            action = action.squeeze().numpy()
        
        action = np.clip(action, -1, 1)
        
        # Store state before step
        state = {
            'step': step,
            'pos_x': env.data.qpos[0],
            'pos_y': env.data.qpos[1],
            'speed_kmh': info['speed_kmh'],
            'track_idx': env.last_idx,
            'track_progress': env.last_idx / env.track_len,
            'cte': info['cross_track_error'],
            'heading_error': info.get('heading_error', 0),
            'action_throttle': action[0],
            'action_brake': action[1],
            'action_steer': action[2],
        }
        history.append(state)
        
        # Step
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Print progress every 5000 steps
        if step % 5000 == 0:
            print(f"Step {step:5d} | Idx: {env.last_idx:4d}/{env.track_len} ({100*env.last_idx/env.track_len:.1f}%) | "
                  f"Speed: {info['speed_kmh']:5.1f} km/h | CTE: {info['cross_track_error']:5.2f}m")
        
        if terminated:
            print(f"\n*** CRASHED at step {step} ***")
            break
    
    env.close()
    
    if not terminated:
        print("\nNo crash! Policy completed full episode.")
        return
    
    # Analyze crash
    print(f"\n{'='*60}")
    print("CRASH ANALYSIS")
    print(f"{'='*60}")
    
    crash_state = history[-1]
    print(f"\nCrash location:")
    print(f"  Position: ({crash_state['pos_x']:.1f}, {crash_state['pos_y']:.1f})")
    print(f"  Track index: {crash_state['track_idx']} / {env.track_len} ({crash_state['track_progress']*100:.1f}%)")
    print(f"  Speed at crash: {crash_state['speed_kmh']:.1f} km/h")
    print(f"  Cross-track error: {crash_state['cte']:.2f}m")
    
    # Look at last 20 steps before crash
    print(f"\n{'='*60}")
    print("LAST 20 STEPS BEFORE CRASH:")
    print(f"{'='*60}")
    print(f"{'Step':>6} {'Idx':>5} {'Speed':>7} {'CTE':>6} {'Throttle':>8} {'Brake':>6} {'Steer':>7}")
    print("-" * 60)
    
    for state in history[-20:]:
        print(f"{state['step']:6d} {state['track_idx']:5d} {state['speed_kmh']:7.1f} "
              f"{state['cte']:6.2f} {state['action_throttle']:8.3f} {state['action_brake']:6.3f} "
              f"{state['action_steer']:7.3f}")
    
    # Compare with expert at same location
    print(f"\n{'='*60}")
    print("EXPERT BEHAVIOR AT SAME LOCATION:")
    print(f"{'='*60}")
    
    # Reset and run expert to same track position
    env = F1RacingEnv(track_name=track, render_mode=None, max_episode_steps=60000)
    obs, info = env.reset()
    
    crash_idx = crash_state['track_idx']
    
    for step in range(60000):
        # Expert controller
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
        
        steering = steer_cmd / max_steer if max_steer > 0 else 0.0
        action = np.array([throttle, brake, steering], dtype=np.float32)
        
        # Print when near crash location
        if abs(current_idx - crash_idx) < 50:
            print(f"Idx {current_idx:5d} | Speed: {speed_kmh:5.1f} km/h | CTE: {info['cross_track_error']:5.2f}m | "
                  f"T: {throttle:.3f} B: {brake:.3f} S: {steering:.3f}")
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        if current_idx > crash_idx + 100:
            break
        
        if terminated:
            print("Expert also crashed!")
            break
    
    env.close()
    
    print(f"\n{'='*60}")
    print("DIAGNOSIS COMPLETE")
    print(f"{'='*60}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoints/f1_final.pt')
    parser.add_argument('--track', default='silverstone')
    args = parser.parse_args()
    
    diagnose_crash(args.checkpoint, args.track)