#!/usr/bin/env python3
"""
CPU-Optimized Proximal Policy Optimization (PPO) for F1 Racing
Designed for training without GPU acceleration.

Features:
- Vectorized environment support for parallel rollouts
- Generalized Advantage Estimation (GAE)
- Value function clipping
- Entropy bonus for exploration
- Learning rate scheduling
- Gradient clipping
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import time
from collections import deque


@dataclass
class PPOConfig:
    """Configuration for PPO training."""
    # Learning parameters
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    
    # Training parameters
    n_steps: int = 2048
    n_epochs: int = 10
    batch_size: int = 64
    n_envs: int = 4  # Parallel environments (CPU-friendly)
    
    # Network architecture
    hidden_sizes: Tuple[int, ...] = (256, 256)
    activation: str = 'tanh'
    
    # Scheduling
    lr_schedule: str = 'linear'  # 'linear', 'constant'
    target_kl: Optional[float] = 0.02  # Early stopping on KL divergence
    
    # Logging
    log_interval: int = 10
    save_interval: int = 100


class ActorCritic(nn.Module):
    """
    Actor-Critic network with separate policy and value heads.
    Optimized for continuous action spaces.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
        activation: str = 'tanh',
        log_std_init: float = -0.5,
    ):
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # Activation function
        if activation == 'tanh':
            act_fn = nn.Tanh
        elif activation == 'relu':
            act_fn = nn.ReLU
        else:
            act_fn = nn.Tanh
        
        # Build shared feature extractor
        layers = []
        in_dim = obs_dim
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(in_dim, hidden_size),
                act_fn(),
            ])
            in_dim = hidden_size
        self.shared = nn.Sequential(*layers)
        
        # Policy head (actor)
        self.policy_mean = nn.Linear(hidden_sizes[-1], action_dim)
        self.policy_log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)
        
        # Value head (critic)
        self.value = nn.Linear(hidden_sizes[-1], 1)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize network weights for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0)
        
        # Smaller initialization for policy output
        nn.init.orthogonal_(self.policy_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.value.weight, gain=1.0)
        
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Returns:
            action_mean: Mean of action distribution
            action_log_std: Log std of action distribution
            value: State value estimate
        """
        features = self.shared(obs)
        action_mean = self.policy_mean(features)
        value = self.value(features).squeeze(-1)
        return action_mean, self.policy_log_std, value
    
    def get_action(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.
        
        Returns:
            action: Sampled or deterministic action
            log_prob: Log probability of action
            value: State value estimate
        """
        action_mean, action_log_std, value = self(obs)
        action_std = action_log_std.exp()
        
        if deterministic:
            action = action_mean
            log_prob = torch.zeros_like(action_mean[:, 0])
        else:
            dist = Normal(action_mean, action_std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, log_prob, value
    
    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for PPO update.
        
        Returns:
            log_prob: Log probability of actions
            entropy: Policy entropy
            value: State value estimates
        """
        action_mean, action_log_std, value = self(obs)
        action_std = action_log_std.exp()
        
        dist = Normal(action_mean, action_std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        return log_prob, entropy, value


class RolloutBuffer:
    """
    Buffer for storing rollout data for PPO updates.
    Stores observations, actions, rewards, values, and log probs.
    """
    
    def __init__(self, buffer_size: int, obs_dim: int, action_dim: int, n_envs: int = 1):
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_envs = n_envs
        self.pos = 0
        self.full = False
        
        # Allocate buffers
        self.observations = np.zeros((buffer_size, n_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, n_envs, action_dim), dtype=np.float32)
        self.rewards = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.values = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.log_probs = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.dones = np.zeros((buffer_size, n_envs), dtype=np.float32)
        
        # Computed during finalization
        self.advantages = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.returns = np.zeros((buffer_size, n_envs), dtype=np.float32)
        
    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        value: np.ndarray,
        log_prob: np.ndarray,
        done: np.ndarray,
    ):
        """Add a transition to the buffer."""
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        self.dones[self.pos] = done
        
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            
    def compute_returns_and_advantages(
        self,
        last_values: np.ndarray,
        gamma: float,
        gae_lambda: float,
    ):
        """
        Compute returns and advantages using GAE.
        
        Args:
            last_values: Value estimates for final states
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
        """
        last_gae = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_values = last_values
                next_non_terminal = 1.0 - self.dones[step]
            else:
                next_values = self.values[step + 1]
                next_non_terminal = 1.0 - self.dones[step]
            
            delta = self.rewards[step] + gamma * next_values * next_non_terminal - self.values[step]
            self.advantages[step] = last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        
        self.returns = self.advantages + self.values
        
    def get_samples(self, batch_size: int):
        """
        Generate random minibatches for training.
        
        Yields:
            Batches of (obs, actions, old_values, old_log_probs, advantages, returns)
        """
        # Flatten across environments and timesteps
        total_size = self.buffer_size * self.n_envs
        indices = np.random.permutation(total_size)
        
        # Flatten arrays
        obs_flat = self.observations.reshape(total_size, self.obs_dim)
        actions_flat = self.actions.reshape(total_size, self.action_dim)
        values_flat = self.values.reshape(total_size)
        log_probs_flat = self.log_probs.reshape(total_size)
        advantages_flat = self.advantages.reshape(total_size)
        returns_flat = self.returns.reshape(total_size)
        
        # Normalize advantages
        advantages_flat = (advantages_flat - advantages_flat.mean()) / (advantages_flat.std() + 1e-8)
        
        for start in range(0, total_size, batch_size):
            end = start + batch_size
            batch_indices = indices[start:end]
            
            yield (
                torch.tensor(obs_flat[batch_indices]),
                torch.tensor(actions_flat[batch_indices]),
                torch.tensor(values_flat[batch_indices]),
                torch.tensor(log_probs_flat[batch_indices]),
                torch.tensor(advantages_flat[batch_indices]),
                torch.tensor(returns_flat[batch_indices]),
            )
            
    def reset(self):
        """Reset the buffer."""
        self.pos = 0
        self.full = False


class PPOTrainer:
    """
    PPO Trainer for F1 Racing Environment.
    Optimized for CPU-only training.
    """
    
    def __init__(
        self,
        env_fn: Callable,
        config: Optional[PPOConfig] = None,
        device: str = 'cpu',
    ):
        """
        Initialize PPO trainer.
        
        Args:
            env_fn: Function that creates a new environment instance
            config: PPO configuration
            device: Device to use ('cpu' for CPU-only)
        """
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        
        # Create environments
        self.envs = [env_fn() for _ in range(self.config.n_envs)]
        
        # Get observation and action dimensions
        sample_env = self.envs[0]
        self.obs_dim = sample_env.observation_space.shape[0]
        self.action_dim = sample_env.action_space.shape[0]
        
        # Create policy network
        self.policy = ActorCritic(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_sizes=self.config.hidden_sizes,
            activation=self.config.activation,
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=self.config.learning_rate,
            eps=1e-5,
        )
        
        # Rollout buffer
        self.buffer = RolloutBuffer(
            buffer_size=self.config.n_steps,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            n_envs=self.config.n_envs,
        )
        
        # Training state
        self.total_timesteps = 0
        self.num_updates = 0
        self.episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)
        
        # Current environment states
        self.obs = np.zeros((self.config.n_envs, self.obs_dim), dtype=np.float32)
        for i, env in enumerate(self.envs):
            self.obs[i], _ = env.reset()
            
    def collect_rollouts(self) -> Dict[str, float]:
        """
        Collect rollouts from all environments.
        
        Returns:
            Dictionary of rollout statistics
        """
        self.buffer.reset()
        episode_rewards_batch = []
        episode_lengths_batch = []
        
        for _ in range(self.config.n_steps):
            # Get actions from policy
            with torch.no_grad():
                obs_tensor = torch.tensor(self.obs, device=self.device)
                actions, log_probs, values = self.policy.get_action(obs_tensor)
                actions = actions.cpu().numpy()
                log_probs = log_probs.cpu().numpy()
                values = values.cpu().numpy()
            
            # Step environments
            new_obs = np.zeros_like(self.obs)
            rewards = np.zeros(self.config.n_envs)
            dones = np.zeros(self.config.n_envs)
            
            for i, env in enumerate(self.envs):
                # Clip actions to valid range
                clipped_action = np.clip(actions[i], env.action_space.low, env.action_space.high)
                
                obs, reward, terminated, truncated, info = env.step(clipped_action)
                new_obs[i] = obs
                rewards[i] = reward
                done = terminated or truncated
                dones[i] = float(done)
                
                if done:
                    if 'episode' in info:
                        episode_rewards_batch.append(info['episode']['r'])
                        episode_lengths_batch.append(info['episode']['l'])
                    obs, _ = env.reset()
                    new_obs[i] = obs
            
            # Store transition
            self.buffer.add(self.obs, actions, rewards, values, log_probs, dones)
            self.obs = new_obs
            self.total_timesteps += self.config.n_envs
        
        # Compute returns and advantages
        with torch.no_grad():
            obs_tensor = torch.tensor(self.obs, device=self.device)
            _, _, last_values = self.policy.get_action(obs_tensor)
            last_values = last_values.cpu().numpy()
        
        self.buffer.compute_returns_and_advantages(
            last_values,
            self.config.gamma,
            self.config.gae_lambda,
        )
        
        # Update episode statistics
        if episode_rewards_batch:
            self.episode_rewards.extend(episode_rewards_batch)
            self.episode_lengths.extend(episode_lengths_batch)
        
        return {
            'mean_reward': np.mean(episode_rewards_batch) if episode_rewards_batch else 0,
            'mean_length': np.mean(episode_lengths_batch) if episode_lengths_batch else 0,
        }
    
    def update_policy(self) -> Dict[str, float]:
        """
        Update policy using collected rollouts.
        
        Returns:
            Dictionary of training statistics
        """
        # Learning rate scheduling
        if self.config.lr_schedule == 'linear':
            # Will be set externally based on progress
            pass
        
        all_losses = []
        all_policy_losses = []
        all_value_losses = []
        all_entropy_losses = []
        all_kl_divs = []
        
        for epoch in range(self.config.n_epochs):
            approx_kl_divs = []
            
            for batch in self.buffer.get_samples(self.config.batch_size):
                obs, actions, old_values, old_log_probs, advantages, returns = [
                    x.to(self.device) for x in batch
                ]
                
                # Evaluate actions with current policy
                log_probs, entropy, values = self.policy.evaluate_actions(obs, actions)
                
                # Compute ratio
                ratio = torch.exp(log_probs - old_log_probs)
                
                # Clipped surrogate objective
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss with clipping
                values_clipped = old_values + torch.clamp(
                    values - old_values,
                    -self.config.clip_epsilon,
                    self.config.clip_epsilon,
                )
                value_loss_1 = (values - returns) ** 2
                value_loss_2 = (values_clipped - returns) ** 2
                value_loss = 0.5 * torch.max(value_loss_1, value_loss_2).mean()
                
                # Entropy bonus
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss
                    + self.config.value_loss_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                
                # Track statistics
                all_losses.append(loss.item())
                all_policy_losses.append(policy_loss.item())
                all_value_losses.append(value_loss.item())
                all_entropy_losses.append(entropy_loss.item())
                
                # Approximate KL divergence
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - torch.log(ratio)).mean().item()
                    approx_kl_divs.append(approx_kl)
            
            all_kl_divs.append(np.mean(approx_kl_divs))
            
            # Early stopping based on KL divergence
            if self.config.target_kl is not None and np.mean(approx_kl_divs) > self.config.target_kl:
                print(f"Early stopping at epoch {epoch} due to KL divergence")
                break
        
        self.num_updates += 1
        
        return {
            'loss': np.mean(all_losses),
            'policy_loss': np.mean(all_policy_losses),
            'value_loss': np.mean(all_value_losses),
            'entropy_loss': np.mean(all_entropy_losses),
            'approx_kl': np.mean(all_kl_divs),
        }
    
    def train(
        self,
        total_timesteps: int,
        callback: Optional[Callable] = None,
        log_dir: Optional[str] = None,
    ) -> Dict:
        """
        Train the policy for a given number of timesteps.
        
        Args:
            total_timesteps: Total number of environment steps
            callback: Optional callback function called after each update
            log_dir: Directory for saving checkpoints
            
        Returns:
            Training history
        """
        history = {
            'timesteps': [],
            'mean_reward': [],
            'mean_length': [],
            'loss': [],
            'policy_loss': [],
            'value_loss': [],
        }
        
        start_time = time.time()
        iteration = 0
        
        while self.total_timesteps < total_timesteps:
            # Linear learning rate decay
            if self.config.lr_schedule == 'linear':
                progress = 1.0 - self.total_timesteps / total_timesteps
                lr = self.config.learning_rate * progress
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = lr
            
            # Collect rollouts
            rollout_stats = self.collect_rollouts()
            
            # Update policy
            update_stats = self.update_policy()
            
            # Log progress
            iteration += 1
            if iteration % self.config.log_interval == 0:
                elapsed = time.time() - start_time
                fps = self.total_timesteps / elapsed
                
                mean_reward = np.mean(list(self.episode_rewards)) if self.episode_rewards else 0
                mean_length = np.mean(list(self.episode_lengths)) if self.episode_lengths else 0
                
                print(f"Timesteps: {self.total_timesteps}/{total_timesteps} | "
                      f"FPS: {fps:.0f} | "
                      f"Mean Reward: {mean_reward:.2f} | "
                      f"Mean Length: {mean_length:.0f} | "
                      f"Loss: {update_stats['loss']:.4f}")
                
                history['timesteps'].append(self.total_timesteps)
                history['mean_reward'].append(mean_reward)
                history['mean_length'].append(mean_length)
                history['loss'].append(update_stats['loss'])
                history['policy_loss'].append(update_stats['policy_loss'])
                history['value_loss'].append(update_stats['value_loss'])
            
            # Save checkpoint
            if log_dir and iteration % self.config.save_interval == 0:
                self.save(f"{log_dir}/checkpoint_{self.total_timesteps}.pt")
            
            # Callback
            if callback:
                callback(self, iteration, update_stats)
        
        return history
    
    def save(self, path: str):
        """Save policy checkpoint."""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'total_timesteps': self.total_timesteps,
            'num_updates': self.num_updates,
            'config': self.config,
        }, path)
        print(f"Saved checkpoint to {path}")
    
    def load(self, path: str):
        """Load policy checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        
        # Handle both full PPO checkpoints and imitation-only checkpoints
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.total_timesteps = checkpoint.get('total_timesteps', 0)
        self.num_updates = checkpoint.get('num_updates', 0)
        print(f"Loaded checkpoint from {path}")
    
    def evaluate(self, n_episodes: int = 10, deterministic: bool = True) -> Dict[str, float]:
        """
        Evaluate the current policy.
        
        Args:
            n_episodes: Number of episodes to evaluate
            deterministic: Whether to use deterministic actions
            
        Returns:
            Evaluation statistics
        """
        eval_rewards = []
        eval_lengths = []
        eval_laps = []
        eval_best_laps = []
        
        env = self.envs[0]
        
        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                with torch.no_grad():
                    obs_tensor = torch.tensor(obs, device=self.device).unsqueeze(0)
                    action, _, _ = self.policy.get_action(obs_tensor, deterministic=deterministic)
                    action = action.cpu().numpy().squeeze()
                
                action = np.clip(action, env.action_space.low, env.action_space.high)
                obs, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)
            eval_laps.append(info.get('lap_count', 0))
            if info.get('best_lap_time', float('inf')) < float('inf'):
                eval_best_laps.append(info['best_lap_time'])
        
        return {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'mean_length': np.mean(eval_lengths),
            'mean_laps': np.mean(eval_laps),
            'best_lap_time': min(eval_best_laps) if eval_best_laps else float('inf'),
        }


def make_ppo_config(cpu_optimized: bool = True) -> PPOConfig:
    """
    Create a PPO configuration optimized for the environment.
    
    Args:
        cpu_optimized: Whether to optimize for CPU-only training
        
    Returns:
        PPOConfig instance
    """
    if cpu_optimized:
        return PPOConfig(
            learning_rate=3e-4,
            n_steps=1024,  # Smaller buffer for faster iterations
            n_epochs=5,    # Fewer epochs
            batch_size=64,
            n_envs=4,      # Parallel envs (works well on CPU)
            hidden_sizes=(128, 128),  # Smaller network
        )
    else:
        return PPOConfig(
            learning_rate=3e-4,
            n_steps=2048,
            n_epochs=10,
            batch_size=64,
            n_envs=8,
            hidden_sizes=(256, 256),
        )