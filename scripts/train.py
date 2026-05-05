#!/usr/bin/env python3
"""
F1 Autonomous Racing - Main Training Script

Train an RL agent to drive an F1 car around real tracks.
Optimized for CPU-only systems.

Usage:
    python train.py --track silverstone --timesteps 1000000
    python train.py --track monaco --eval-only --checkpoint checkpoints/best.pt
"""

import argparse
import os
import sys
import time
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.f1_env import F1RacingEnv
from src.core.track_loader import get_available_tracks
from src.rl.ppo import PPOTrainer, PPOConfig, make_ppo_config
from src.safety.cbf import CBFSafetyFilter, SafetyConfig, SafeRLWrapper


def parse_args():
    parser = argparse.ArgumentParser(description='Train F1 Racing Agent')
    
    # Environment
    parser.add_argument('--track', type=str, default='silverstone',
                        choices=get_available_tracks(),
                        help='Track to train on')
    parser.add_argument('--year', type=int, default=2023,
                        help='Year for track data')
    
    # Training
    parser.add_argument('--timesteps', type=int, default=500000,
                        help='Total training timesteps')
    parser.add_argument('--n-envs', type=int, default=4,
                        help='Number of parallel environments')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    # PPO hyperparameters
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--n-steps', type=int, default=1024,
                        help='Steps per rollout')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Minibatch size')
    parser.add_argument('--n-epochs', type=int, default=5,
                        help='PPO epochs per update')
    
    # Safety
    parser.add_argument('--use-cbf', action='store_true',
                        help='Enable CBF safety filter')
    
    # Checkpointing
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--save-dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--save-interval', type=int, default=50,
                        help='Save checkpoint every N updates')
    
    # Evaluation
    parser.add_argument('--eval-only', action='store_true',
                        help='Only evaluate, no training')
    parser.add_argument('--eval-episodes', type=int, default=10,
                        help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true',
                        help='Render during evaluation')
    
    # Logging
    parser.add_argument('--log-dir', type=str, default='logs',
                        help='Directory for logs')
    parser.add_argument('--log-interval', type=int, default=10,
                        help='Log every N updates')
    parser.add_argument('--verbose', type=int, default=1,
                        help='Verbosity level')
    
    return parser.parse_args()


def make_env(args, render_mode=None):
    """Create environment factory."""
    def _init():
        from gymnasium.wrappers import RecordEpisodeStatistics
        env = F1RacingEnv(
            track_name=args.track,
            render_mode=render_mode,
            year=args.year,
        )
        # Wrap to track episode stats (provides info['episode'] on done)
        env = RecordEpisodeStatistics(env)
        return env
    return _init


def train(args):
    """Main training loop."""
    print("=" * 60)
    print("F1 AUTONOMOUS RACING - TRAINING")
    print("=" * 60)
    print(f"Track: {args.track.upper()}")
    print(f"Timesteps: {args.timesteps:,}")
    print(f"Parallel Envs: {args.n_envs}")
    print(f"Device: CPU (optimized)")
    print("=" * 60)
    
    # Set random seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.track}_{timestamp}"
    run_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    
    # Save config
    config_path = os.path.join(run_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"Config saved to {config_path}")
    
    # Create PPO config
    ppo_config = PPOConfig(
        learning_rate=args.lr,
        n_steps=args.n_steps,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        n_envs=args.n_envs,
        hidden_sizes=(128, 128),  # Smaller for CPU
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    
    # Create trainer
    env_fn = make_env(args)
    trainer = PPOTrainer(
        env_fn=env_fn,
        config=ppo_config,
        device='cpu',
    )
    
    # Load checkpoint if provided
    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        trainer.load(args.checkpoint)
    
    # Training callback
    best_reward = float('-inf')
    
    def callback(trainer_instance, iteration, stats):
        nonlocal best_reward
        
        # Evaluate periodically
        if iteration % 50 == 0:
            eval_stats = trainer_instance.evaluate(n_episodes=3)
            print(f"\n[EVAL] Mean Reward: {eval_stats['mean_reward']:.2f} | "
                  f"Laps: {eval_stats['mean_laps']:.1f} | "
                  f"Best Lap: {eval_stats['best_lap_time']:.2f}s")
            
            # Save best model
            if eval_stats['mean_reward'] > best_reward:
                best_reward = eval_stats['mean_reward']
                best_path = os.path.join(run_dir, 'best.pt')
                trainer_instance.save(best_path)
                print(f"New best model saved!")
    
    # Train
    print("\nStarting training...")
    start_time = time.time()
    
    history = trainer.train(
        total_timesteps=args.timesteps,
        callback=callback,
        log_dir=run_dir,
    )
    
    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed/60:.1f} minutes")
    
    # Save final model
    final_path = os.path.join(run_dir, 'final.pt')
    trainer.save(final_path)
    print(f"Final model saved to {final_path}")
    
    # Save training history
    history_path = os.path.join(run_dir, 'history.json')
    with open(history_path, 'w') as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.items()}, f)
    print(f"Training history saved to {history_path}")
    
    # Final evaluation
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)
    eval_stats = trainer.evaluate(n_episodes=args.eval_episodes)
    print(f"Mean Reward: {eval_stats['mean_reward']:.2f} ± {eval_stats['std_reward']:.2f}")
    print(f"Mean Episode Length: {eval_stats['mean_length']:.0f}")
    print(f"Mean Laps Completed: {eval_stats['mean_laps']:.1f}")
    print(f"Best Lap Time: {eval_stats['best_lap_time']:.2f}s")
    
    return trainer


def evaluate(args):
    """Evaluate a trained model."""
    print("=" * 60)
    print("F1 AUTONOMOUS RACING - EVALUATION")
    print("=" * 60)
    
    if not args.checkpoint:
        print("Error: --checkpoint required for evaluation")
        return
    
    # Create environment
    render_mode = 'human' if args.render else None
    env = F1RacingEnv(
        track_name=args.track,
        render_mode=render_mode,
        year=args.year,
    )
    
    # Load model
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    
    # Recreate policy
    from src.rl.ppo import ActorCritic
    
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    policy = ActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=(128, 128),
    )
    policy.load_state_dict(checkpoint['policy_state_dict'])
    policy.eval()
    
    # Optional: wrap with safety filter
    if args.use_cbf:
        from src.core.track_loader import TrackLoader
        loader = TrackLoader()
        raw_track = loader.get_real_scale_track(args.track, args.year)
        centerline = loader.interpolate_smooth(raw_track)
        config = loader.TRACK_CONFIGS.get(args.track, loader.TRACK_CONFIGS['default'])
        racing_line = loader.optimize_racing_line(centerline, config)
        speed_profile, _ = loader.analyze_track(racing_line, config)
        
        safety_filter = CBFSafetyFilter(
            racing_line=racing_line,
            speed_profile=speed_profile,
            track_width=config['mesh'],
        )
    else:
        safety_filter = None
    
    # Run evaluation
    all_rewards = []
    all_laps = []
    all_best_laps = []
    
    for ep in range(args.eval_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        step = 0
        
        while not done:
            # Get action
            with torch.no_grad():
                obs_tensor = torch.tensor(obs).unsqueeze(0).float()
                action, _, _ = policy.get_action(obs_tensor, deterministic=True)
                action = action.cpu().numpy().squeeze()
            
            # Apply safety filter if enabled
            if safety_filter:
                state = np.concatenate([env.data.qpos[:7], env.data.qvel[:6]])
                action = safety_filter.filter_action(state, action)
            
            action = np.clip(action, env.action_space.low, env.action_space.high)
            
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            step += 1
            
            if args.render:
                env.render()
                time.sleep(0.002)
        
        all_rewards.append(episode_reward)
        all_laps.append(info.get('lap_count', 0))
        if info.get('best_lap_time', float('inf')) < float('inf'):
            all_best_laps.append(info['best_lap_time'])
        
        print(f"Episode {ep+1}: Reward={episode_reward:.2f}, "
              f"Laps={info.get('lap_count', 0)}, "
              f"Best Lap={info.get('best_lap_time', float('inf')):.2f}s")
    
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Mean Reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"Mean Laps: {np.mean(all_laps):.1f}")
    if all_best_laps:
        print(f"Best Lap Time: {min(all_best_laps):.2f}s")
    
    env.close()


def main():
    args = parse_args()
    
    if args.eval_only:
        evaluate(args)
    else:
        train(args)


if __name__ == '__main__':
    main()