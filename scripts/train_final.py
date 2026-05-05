#!/usr/bin/env python3
"""
F1 AUTONOMOUS RACING - FINAL TRAINING SCRIPT
=============================================

This script trains an RL agent to drive an F1 car using:
1. IMITATION LEARNING: Learn from expert demonstrations
2. DAgger: Iteratively improve by correcting mistakes with expert guidance

NO PPO/RL fine-tuning - DAgger is more stable and effective for this task.

Usage:
    python3 train_final.py --track silverstone
    python3 train_final.py --track silverstone --eval-only --checkpoint checkpoints/f1_final.pt
"""

import argparse
import sys
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from collections import deque

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.f1_env import F1RacingEnv
from src.rl.ppo import ActorCritic


class ExpertController:
    """
    Pure pursuit expert controller.
    This is the EXACT same controller from visualize_car.py that works perfectly.
    """
    
    def __init__(self, env):
        self.env = env
    
    def get_action(self) -> np.ndarray:
        """Get expert action for current environment state."""
        env = self.env
        
        # Get current state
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
        
        # Brake lookahead - scan ahead for slowest required speed
        brake_lookahead = int(speed_ms * 1.5)
        brake_scan = [env.speed_profile[(current_idx + i) % track_len] 
                      for i in range(5, max(10, brake_lookahead))]
        target_speed = min(brake_scan) if brake_scan else 60.0
        
        # Calculate steering angle using pure pursuit
        dx = target_pt[0] - pos[0]
        dy = target_pt[1] - pos[1]
        target_yaw = np.arctan2(dy, dx)
        yaw_err = (target_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
        
        # Speed-dependent steering limits and gains
        max_steer = np.interp(speed_kmh, [50, 200, 320], [env.config['steer'], 0.25, 0.10])
        steer_gain = 1.3 * np.exp(-speed_kmh / 160.0)
        steer_cmd = np.clip(yaw_err * steer_gain, -max_steer, max_steer)
        
        # Calculate throttle/brake based on speed error
        speed_delta = target_speed - speed_ms
        
        if speed_delta > 0:
            # Need to accelerate
            launch_limit = 1.0
            if speed_kmh < 150:
                launch_limit = speed_kmh / 150.0 + 0.2  # Limit power at low speed
            throttle = np.clip(speed_delta * 0.4, 0, 1.0) * launch_limit
            if speed_kmh > 240:
                throttle = 1.0  # Full throttle on straights
            brake = 0.0
        else:
            # Need to brake
            throttle = 0.0
            brake = np.clip(abs(speed_delta) * 0.2, 0, 1.0)
        
        # Normalize steering to [-1, 1]
        steering = steer_cmd / max_steer if max_steer > 0 else 0.0
        
        return np.array([throttle, brake, steering], dtype=np.float32)


def collect_expert_demonstrations(env, n_episodes: int = 3, max_steps: int = 60000):
    """
    Collect demonstrations from expert controller.
    
    Returns:
        obs_array: Observations (N, 26)
        actions_array: Expert actions (N, 3)
    """
    print("\n" + "=" * 60)
    print("PHASE 1: COLLECTING EXPERT DEMONSTRATIONS")
    print("=" * 60)
    print(f"Episodes: {n_episodes}")
    print(f"Max steps per episode: {max_steps}")
    print("=" * 60 + "\n")
    
    expert = ExpertController(env)
    
    all_obs = []
    all_actions = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_max_speed = 0
        ep_steps = 0
        
        for step in range(max_steps):
            # Get expert action
            action = expert.get_action()
            
            # Store observation-action pair
            all_obs.append(obs.copy())
            all_actions.append(action.copy())
            
            # Execute action
            obs, reward, terminated, truncated, info = env.step(action)
            ep_max_speed = max(ep_max_speed, info['speed_kmh'])
            ep_steps += 1
            
            # Progress output
            if (step + 1) % 10000 == 0:
                print(f"  Episode {ep+1}: {step+1} steps, Speed: {info['speed_kmh']:.0f} km/h")
            
            if terminated or truncated:
                break
        
        print(f"Episode {ep+1} complete: {ep_steps} steps, Lap: {info['lap_count']}, "
              f"MaxSpeed: {ep_max_speed:.0f} km/h, Crashed: {info['crashed']}")
    
    obs_array = np.array(all_obs, dtype=np.float32)
    actions_array = np.array(all_actions, dtype=np.float32)
    
    print(f"\nCollected {len(obs_array)} demonstration samples")
    print(f"Observation shape: {obs_array.shape}")
    print(f"Action shape: {actions_array.shape}")
    
    return obs_array, actions_array


def train_imitation_learning(obs: np.ndarray, actions: np.ndarray, model: nn.Module,
                              epochs: int = 100, batch_size: int = 256, lr: float = 1e-3):
    """
    Train policy using behavioral cloning (supervised learning).
    
    This trains the neural network to predict expert actions from observations.
    """
    print("\n" + "=" * 60)
    print("PHASE 2: IMITATION LEARNING (Behavioral Cloning)")
    print("=" * 60)
    print(f"Training samples: {len(obs)}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {lr}")
    print("=" * 60 + "\n")
    
    # Create dataset
    obs_tensor = torch.FloatTensor(obs)
    actions_tensor = torch.FloatTensor(actions)
    
    # Also create rough value estimates for the value function
    # (helps if we ever want to do RL fine-tuning later)
    n_samples = len(obs)
    ep_len = 60000
    values = torch.FloatTensor([100.0 * (1.0 - (i % ep_len) / ep_len) for i in range(n_samples)]).unsqueeze(1)
    
    dataset = TensorDataset(obs_tensor, actions_tensor, values)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Loss functions
    action_loss_fn = nn.MSELoss()
    value_loss_fn = nn.MSELoss()
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        total_action_loss = 0
        total_value_loss = 0
        n_batches = 0
        
        for batch_obs, batch_actions, batch_values in dataloader:
            optimizer.zero_grad()
            
            # Forward pass through shared layers
            features = model.shared(batch_obs)
            pred_actions = model.policy_mean(features)
            pred_values = model.value(features)
            
            # Compute losses
            action_loss = action_loss_fn(pred_actions, batch_actions)
            value_loss = value_loss_fn(pred_values, batch_values) * 0.1
            
            total_loss = action_loss + value_loss
            
            # Backward pass
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            
            total_action_loss += action_loss.item()
            total_value_loss += value_loss.item()
            n_batches += 1
        
        avg_action_loss = total_action_loss / n_batches
        avg_value_loss = total_value_loss / n_batches
        
        if avg_action_loss < best_loss:
            best_loss = avg_action_loss
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | Action Loss: {avg_action_loss:.6f} | Value Loss: {avg_value_loss:.4f}")
    
    print(f"\nBest action loss: {best_loss:.6f}")
    return best_loss


def run_dagger(env, model: nn.Module, n_iterations: int = 5, steps_per_iter: int = 30000,
               bc_epochs: int = 30, batch_size: int = 256, lr: float = 3e-4):
    """
    DAgger (Dataset Aggregation) training.
    
    This iteratively improves the policy by:
    1. Running the current policy
    2. Querying the expert for what the correct action SHOULD have been
    3. Adding these corrections to the training dataset
    4. Retraining the policy
    
    This is much more stable than RL because we always have expert guidance.
    """
    print("\n" + "=" * 60)
    print("PHASE 3: DAgger (Dataset Aggregation)")
    print("=" * 60)
    print(f"Iterations: {n_iterations}")
    print(f"Steps per iteration: {steps_per_iter}")
    print("=" * 60 + "\n")
    
    expert = ExpertController(env)
    
    # Aggregated dataset
    all_obs = []
    all_actions = []
    
    for iteration in range(n_iterations):
        print(f"\n--- DAgger Iteration {iteration + 1}/{n_iterations} ---")
        
        # Collect data by running current policy, but label with EXPERT actions
        obs, info = env.reset()
        iter_obs = []
        iter_actions = []
        max_speed = 0
        crashes = 0
        good_samples = 0
        
        for step in range(steps_per_iter):
            # Get current speed
            speed_kmh = info.get('speed_kmh', 0)
            
            # Get policy's action (what the learned model would do)
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                policy_action, _, _ = model.get_action(obs_tensor, deterministic=False)
                policy_action = policy_action.squeeze().numpy()
            
            # Get expert's action (what SHOULD be done) - this is the key DAgger step!
            expert_action = expert.get_action()
            
            # ONLY store data when car is moving reasonably fast
            # This prevents corrupting dataset with "stuck" states
            if speed_kmh > 30 or step < 5000:  # Always collect early (acceleration phase)
                iter_obs.append(obs.copy())
                iter_actions.append(expert_action.copy())
                good_samples += 1
            
            # Use MORE expert guidance - policy isn't good enough yet
            # Keep beta high to ensure we collect good data
            beta = max(0.5, 1.0 - iteration * 0.1)  # 1.0 -> 0.9 -> 0.8 -> 0.7 -> 0.6 -> 0.5
            
            if np.random.random() < beta:
                action = expert_action
            else:
                action = np.clip(policy_action, -1, 1)
            
            # Execute action
            obs, reward, terminated, truncated, info = env.step(action)
            max_speed = max(max_speed, info['speed_kmh'])
            
            if terminated:
                crashes += 1
                obs, info = env.reset()
        
        print(f"  Collected {good_samples} good samples (of {steps_per_iter} steps)")
        print(f"  Max speed: {max_speed:.0f} km/h")
        print(f"  Crashes: {crashes}")
        print(f"  Expert mixing (beta): {beta:.1f}")
        
        # Only add if we got good data
        if good_samples > 10000:
            all_obs.extend(iter_obs)
            all_actions.extend(iter_actions)
        else:
            print("  WARNING: Not enough good samples, skipping this iteration's data")
        
        # Keep dataset size manageable
        max_dataset_size = 150000
        if len(all_obs) > max_dataset_size:
            all_obs = all_obs[-max_dataset_size:]
            all_actions = all_actions[-max_dataset_size:]
        
        # Retrain on aggregated dataset
        if len(all_obs) > 1000:
            print(f"  Training on {len(all_obs)} samples...")
            obs_array = np.array(all_obs, dtype=np.float32)
            actions_array = np.array(all_actions, dtype=np.float32)
            
            # Quick BC training
            dataset = TensorDataset(torch.FloatTensor(obs_array), torch.FloatTensor(actions_array))
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            loss_fn = nn.MSELoss()
            
            for epoch in range(bc_epochs):
                total_loss = 0
                n_batches = 0
                for batch_obs, batch_actions in dataloader:
                    optimizer.zero_grad()
                    features = model.shared(batch_obs)
                    pred_actions = model.policy_mean(features)
                    loss = loss_fn(pred_actions, batch_actions)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    total_loss += loss.item()
                    n_batches += 1
                
                if (epoch + 1) % 10 == 0:
                    print(f"    Epoch {epoch+1}/{bc_epochs} | Loss: {total_loss/n_batches:.6f}")
        
        # Evaluate current policy
        print("  Evaluating...")
        eval_reward, eval_laps, eval_speed, eval_crashed = evaluate_policy(env, model, n_episodes=1, verbose=False)
        print(f"  Eval: Reward={eval_reward:.0f}, Laps={eval_laps}, Speed={eval_speed:.0f} km/h, Crashed={eval_crashed}")


def evaluate_policy(env, model: nn.Module, n_episodes: int = 3, max_steps: int = 60000, verbose: bool = True):
    """Evaluate the learned policy."""
    model.eval()
    
    all_rewards = []
    all_laps = []
    all_speeds = []
    all_crashed = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        max_speed = 0
        
        for step in range(max_steps):
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                action, _, _ = model.get_action(obs_tensor, deterministic=True)
                action = action.squeeze().numpy()
            
            action = np.clip(action, -1, 1)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            max_speed = max(max_speed, info['speed_kmh'])
            
            if terminated or truncated:
                break
        
        all_rewards.append(total_reward)
        all_laps.append(info['lap_count'])
        all_speeds.append(max_speed)
        all_crashed.append(info['crashed'])
        
        if verbose:
            print(f"  Episode {ep+1}: Reward={total_reward:.0f}, Laps={info['lap_count']}, "
                  f"MaxSpeed={max_speed:.0f} km/h, Crashed={info['crashed']}")
    
    model.train()
    
    return np.mean(all_rewards), np.mean(all_laps), np.max(all_speeds), any(all_crashed)


def compare_with_expert(env, model: nn.Module, max_steps: int = 60000):
    """Compare learned policy with expert controller."""
    print("\n" + "=" * 60)
    print("COMPARISON: LEARNED POLICY vs EXPERT")
    print("=" * 60 + "\n")
    
    expert = ExpertController(env)
    
    # Run learned policy
    print("Running learned policy...")
    obs, info = env.reset()
    policy_reward = 0
    policy_max_speed = 0
    policy_steps = 0
    
    for step in range(max_steps):
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action, _, _ = model.get_action(obs_tensor, deterministic=True)
            action = action.squeeze().numpy()
        
        action = np.clip(action, -1, 1)
        obs, reward, terminated, truncated, info = env.step(action)
        policy_reward += reward
        policy_max_speed = max(policy_max_speed, info['speed_kmh'])
        policy_steps = step + 1
        
        if terminated or truncated:
            break
    
    policy_laps = info['lap_count']
    policy_crashed = info['crashed']
    policy_best_lap = info['best_lap_time']
    
    # Run expert
    print("Running expert controller...")
    obs, info = env.reset()
    expert_reward = 0
    expert_max_speed = 0
    expert_steps = 0
    
    for step in range(max_steps):
        action = expert.get_action()
        obs, reward, terminated, truncated, info = env.step(action)
        expert_reward += reward
        expert_max_speed = max(expert_max_speed, info['speed_kmh'])
        expert_steps = step + 1
        
        if terminated or truncated:
            break
    
    expert_laps = info['lap_count']
    expert_crashed = info['crashed']
    expert_best_lap = info['best_lap_time']
    
    # Print comparison table
    print("\n" + "=" * 60)
    print(f"{'METRIC':<25} {'LEARNED':>15} {'EXPERT':>15}")
    print("-" * 60)
    print(f"{'Total Reward':<25} {policy_reward:>15.0f} {expert_reward:>15.0f}")
    print(f"{'Steps Survived':<25} {policy_steps:>15} {expert_steps:>15}")
    print(f"{'Max Speed (km/h)':<25} {policy_max_speed:>15.1f} {expert_max_speed:>15.1f}")
    print(f"{'Laps Completed':<25} {policy_laps:>15} {expert_laps:>15}")
    
    policy_lap_str = f"{policy_best_lap:.2f}s" if policy_best_lap < float('inf') else "N/A"
    expert_lap_str = f"{expert_best_lap:.2f}s" if expert_best_lap < float('inf') else "N/A"
    print(f"{'Best Lap Time':<25} {policy_lap_str:>15} {expert_lap_str:>15}")
    print(f"{'Crashed':<25} {str(policy_crashed):>15} {str(expert_crashed):>15}")
    print("=" * 60)
    
    # Calculate performance ratio
    if expert_max_speed > 0:
        speed_ratio = policy_max_speed / expert_max_speed * 100
        print(f"\nSpeed Performance: {speed_ratio:.1f}% of expert")
    
    return {
        'policy_reward': policy_reward,
        'expert_reward': expert_reward,
        'policy_speed': policy_max_speed,
        'expert_speed': expert_max_speed,
        'policy_laps': policy_laps,
        'expert_laps': expert_laps,
    }


def main():
    parser = argparse.ArgumentParser(description='F1 Racing - Final Training Script')
    
    # Basic options
    parser.add_argument('--track', type=str, default='silverstone', help='Track name')
    parser.add_argument('--save-path', type=str, default='checkpoints/f1_final.pt', help='Save path')
    
    # Training options
    parser.add_argument('--demo-episodes', type=int, default=3, help='Expert demonstration episodes')
    parser.add_argument('--il-epochs', type=int, default=100, help='Imitation learning epochs')
    parser.add_argument('--dagger-iterations', type=int, default=5, help='DAgger iterations')
    parser.add_argument('--dagger-steps', type=int, default=30000, help='Steps per DAgger iteration')
    
    # Evaluation options
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate, no training')
    parser.add_argument('--checkpoint', type=str, help='Checkpoint to load')
    parser.add_argument('--skip-dagger', action='store_true', help='Skip DAgger phase')
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs('checkpoints', exist_ok=True)
    
    # Create environment
    print(f"\n{'=' * 60}")
    print(f"F1 AUTONOMOUS RACING - {args.track.upper()}")
    print(f"{'=' * 60}")
    
    env = F1RacingEnv(track_name=args.track, render_mode=None, max_episode_steps=60000)
    print(f"Track length: {env.track_len} points")
    print(f"Observation space: {env.observation_space.shape}")
    print(f"Action space: {env.action_space.shape}")
    
    # Create model
    model = ActorCritic(obs_dim=26, action_dim=3, hidden_sizes=(128, 128))
    
    # Load checkpoint if provided
    if args.checkpoint:
        print(f"\nLoading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['policy_state_dict'])
    
    if args.eval_only:
        # Evaluation only
        print("\n" + "=" * 60)
        print("EVALUATION MODE")
        print("=" * 60)
        
        print("\nEvaluating learned policy (3 episodes):")
        evaluate_policy(env, model, n_episodes=3)
        
        compare_with_expert(env, model)
        
    else:
        # Full training pipeline
        
        # Phase 1: Collect expert demonstrations
        obs, actions = collect_expert_demonstrations(env, n_episodes=args.demo_episodes)
        
        # Phase 2: Imitation learning
        train_imitation_learning(obs, actions, model, epochs=args.il_epochs)
        
        # Save imitation checkpoint
        il_path = args.save_path.replace('.pt', '_imitation.pt')
        torch.save({'policy_state_dict': model.state_dict()}, il_path)
        print(f"\nImitation learning checkpoint saved: {il_path}")
        
        # Evaluate after imitation learning
        print("\n--- Evaluating after Imitation Learning ---")
        il_reward, il_laps, il_speed, il_crashed = evaluate_policy(env, model, n_episodes=2)
        
        # Phase 3: DAgger (optional but recommended)
        if not args.skip_dagger:
            run_dagger(env, model, 
                      n_iterations=args.dagger_iterations,
                      steps_per_iter=args.dagger_steps)
        
        # Final evaluation
        print("\n" + "=" * 60)
        print("FINAL EVALUATION")
        print("=" * 60)
        
        print("\nEvaluating final policy (3 episodes):")
        evaluate_policy(env, model, n_episodes=3)
        
        compare_with_expert(env, model)
        
        # Save final model
        torch.save({'policy_state_dict': model.state_dict()}, args.save_path)
        print(f"\nFinal model saved: {args.save_path}")
    
    env.close()
    print("\nDone!")


if __name__ == '__main__':
    main()