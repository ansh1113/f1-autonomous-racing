"""
RL module - PPO implementation optimized for CPU
"""

from .ppo import PPOTrainer, PPOConfig, ActorCritic, make_ppo_config

__all__ = [
    'PPOTrainer',
    'PPOConfig',
    'ActorCritic',
    'make_ppo_config',
]
