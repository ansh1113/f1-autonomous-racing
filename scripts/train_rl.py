#!/usr/bin/env python3
"""
F1 AUTONOMOUS RACING - PPO FINE-TUNING
"""
import os
import sys
from pathlib import Path
from gymnasium.wrappers import RecordEpisodeStatistics

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.f1_env import F1RacingEnv
from src.rl.ppo import PPOTrainer, make_ppo_config

def main():
    print("\n" + "=" * 60)
    print("PHASE 4: RL FINE-TUNING (PPO)")
    print("=" * 60)

    def env_fn():
        env = F1RacingEnv(track_name='silverstone', render_mode=None, max_episode_steps=60000)
        return RecordEpisodeStatistics(env)

    config = make_ppo_config(cpu_optimized=True)
    config.learning_rate = 1e-4       # Lower LR — you're fine-tuning, not training from scratch
    config.n_steps = 2048             # More data per update
    config.batch_size = 128           
    config.n_epochs = 5               
    config.entropy_coef = 0.005       # Less exploration — imitation init is already good
    config.target_kl = 0.01           # Tighter KL to not destroy the imitation policy
    
    trainer = PPOTrainer(env_fn=env_fn, config=config, device='cpu')

    checkpoint_path = "checkpoints/f1_final.pt"
    if os.path.exists(checkpoint_path):
        print(f"Loading pre-trained baseline from {checkpoint_path}...")
        trainer.load(checkpoint_path)
    else:
        print(f"WARNING: Could not find {checkpoint_path}. Training from scratch!")

    print("\nStarting PPO Optimization...")
    os.makedirs('checkpoints/rl', exist_ok=True)
    
    trainer.train(
        total_timesteps=1_000_000,
        log_dir='checkpoints/rl'
    )

if __name__ == "__main__":
    main()