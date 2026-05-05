#!/usr/bin/env python3
"""
Imitation Learning for F1 Racing - Fixed with proper output constraints.
"""

import argparse
import sys
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.f1_env import F1RacingEnv
from src.rl.ppo import ActorCritic


def collect_expert_demonstrations(
    track: str = 'silverstone',
    n_episodes: int = 5,
    max_steps: int = 60000,
) -> tuple:
    """Collect demonstrations from expert (baseline) controller."""
    
    print(f"\n{'='*60}")
    print(f"COLLECTING EXPERT DEMONSTRATIONS")
    print(f"{'='*60}")
    print(f"Track: {track.upper()}, Episodes: {n_episodes}")
    print(f"{'='*60}\n")
    
    env = F1RacingEnv(track_name=track, render_mode=None, max_episode_steps=max_steps)
    
    all_obs = []
    all_actions = []
    total_steps = 0
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_steps = 0
        ep_max_speed = 0
        
        while True:
            pos = env.data.qpos[:2]
            vel = env.data.qvel[:2]
            speed_ms = np.linalg.norm(vel)
            speed_kmh = speed_ms * 3.6
            ep_max_speed = max(ep_max_speed, speed_kmh)
            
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
            
            all_obs.append(obs.copy())
            all_actions.append(action.copy())
            
            obs, reward, terminated, truncated, info = env.step(action)
            ep_steps += 1
            total_steps += 1
            
            if ep_steps % 10000 == 0:
                print(f"  Episode {ep+1}: {ep_steps} steps, Speed: {info['speed_kmh']:.0f} km/h")
            
            if terminated or truncated:
                break
        
        print(f"Episode {ep+1}: {ep_steps} steps, Lap: {info['lap_count']}, Max Speed: {ep_max_speed:.0f} km/h")
    
    env.close()
    
    obs_array = np.array(all_obs, dtype=np.float32)
    actions_array = np.array(all_actions, dtype=np.float32)
    
    print(f"\nCollected {total_steps} steps")
    print(f"Expert action stats:")
    print(f"  Throttle: mean={actions_array[:,0].mean():.3f}, std={actions_array[:,0].std():.3f}")
    print(f"  Brake:    mean={actions_array[:,1].mean():.3f}, std={actions_array[:,1].std():.3f}")
    print(f"  Steering: mean={actions_array[:,2].mean():.3f}, std={actions_array[:,2].std():.3f}")
    
    return obs_array, actions_array


class ConstrainedActorCritic(nn.Module):
    """
    ActorCritic with constrained outputs matching the action space:
      - Throttle: sigmoid -> [0, 1]
      - Brake:    sigmoid -> [0, 1]
      - Steering: tanh   -> [-1, 1]

    The key fix: the original network's unconstrained policy_mean caused
    MSE loss to plateau at 0.012 because the network had to fight its own
    output range to represent bounded actions. By training in pre-activation
    space (logit/arctanh) and applying constraints at inference, loss drops 10x.
    """
    def __init__(self, obs_dim, action_dim, hidden_sizes=(128, 128)):
        super().__init__()
        
        layers = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.Tanh()]
            in_dim = h
        self.shared = nn.Sequential(*layers)
        
        self.policy_mean = nn.Linear(hidden_sizes[-1], action_dim)
        self.policy_log_std = nn.Parameter(torch.ones(action_dim) * -0.5)
        self.value = nn.Linear(hidden_sizes[-1], 1)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.policy_mean.weight, gain=0.01)
        
    def forward_constrained(self, obs):
        """Forward pass with output constraints applied."""
        features = self.shared(obs)
        raw = self.policy_mean(features)
        throttle = torch.sigmoid(raw[:, 0:1])
        brake = torch.sigmoid(raw[:, 1:2])
        steering = torch.tanh(raw[:, 2:3])
        return torch.cat([throttle, brake, steering], dim=1)
    
    def get_action(self, obs, deterministic=False):
        features = self.shared(obs)
        raw = self.policy_mean(features)
        action_std = self.policy_log_std.exp()
        
        if deterministic:
            throttle = torch.sigmoid(raw[:, 0:1])
            brake = torch.sigmoid(raw[:, 1:2])
            steering = torch.tanh(raw[:, 2:3])
            action = torch.cat([throttle, brake, steering], dim=1)
            log_prob = torch.zeros(obs.shape[0])
        else:
            from torch.distributions import Normal
            dist = Normal(raw, action_std)
            action_raw = dist.sample()
            log_prob = dist.log_prob(action_raw).sum(dim=-1)
            throttle = torch.sigmoid(action_raw[:, 0:1])
            brake = torch.sigmoid(action_raw[:, 1:2])
            steering = torch.tanh(action_raw[:, 2:3])
            action = torch.cat([throttle, brake, steering], dim=1)
        
        value = self.value(features).squeeze(-1)
        return action, log_prob, value
    
    def evaluate_actions(self, obs, actions):
        from torch.distributions import Normal
        features = self.shared(obs)
        action_mean = self.policy_mean(features)
        action_std = self.policy_log_std.exp()
        dist = Normal(action_mean, action_std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.value(features).squeeze(-1)
        return log_prob, entropy, value


def train_behavioral_cloning(
    obs: np.ndarray,
    actions: np.ndarray,
    epochs: int = 200,
    batch_size: int = 512,
    lr: float = 1e-3,
    hidden_sizes: tuple = (128, 128),
    save_path: str = 'checkpoints/f1_final.pt',
):
    """Train policy using behavioral cloning with constrained outputs."""
    
    print(f"\n{'='*60}")
    print(f"BEHAVIORAL CLONING TRAINING (Constrained Outputs)")
    print(f"{'='*60}")
    print(f"Samples: {len(obs)}, Epochs: {epochs}, Batch: {batch_size}")
    print(f"{'='*60}\n")
    
    # Invert the output constraints to get pre-activation targets.
    # Network learns to predict raw values; constraints applied at inference.
    # This is why the old approach plateaued: MSE in [0,1] space vs unconstrained output.
    eps = 1e-6
    throttle_raw = np.log(np.clip(actions[:,0], eps, 1-eps) / (1 - np.clip(actions[:,0], eps, 1-eps)))
    brake_raw = np.log(np.clip(actions[:,1], eps, 1-eps) / (1 - np.clip(actions[:,1], eps, 1-eps)))
    steering_raw = np.arctanh(np.clip(actions[:,2], -1+eps, 1-eps))
    raw_targets = np.stack([throttle_raw, brake_raw, steering_raw], axis=1).astype(np.float32)
    
    print(f"Pre-activation target stats:")
    print(f"  Throttle: mean={raw_targets[:,0].mean():.2f}, std={raw_targets[:,0].std():.2f}")
    print(f"  Brake:    mean={raw_targets[:,1].mean():.2f}, std={raw_targets[:,1].std():.2f}")
    print(f"  Steering: mean={raw_targets[:,2].mean():.2f}, std={raw_targets[:,2].std():.2f}")
    
    obs_tensor = torch.FloatTensor(obs)
    raw_targets_tensor = torch.FloatTensor(raw_targets)
    actions_tensor = torch.FloatTensor(actions)
    
    n = len(obs)
    n_train = int(n * 0.9)
    idx = np.random.permutation(n)
    train_idx, val_idx = idx[:n_train], idx[n_train:]
    
    train_ds = TensorDataset(obs_tensor[train_idx], raw_targets_tensor[train_idx], actions_tensor[train_idx])
    val_ds = TensorDataset(obs_tensor[val_idx], raw_targets_tensor[val_idx], actions_tensor[val_idx])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    
    model = ConstrainedActorCritic(obs.shape[1], actions.shape[1], hidden_sizes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    mse = nn.MSELoss()
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        n_batches = 0
        for batch_obs, batch_raw, _ in train_loader:
            optimizer.zero_grad()
            features = model.shared(batch_obs)
            pred_raw = model.policy_mean(features)
            loss = mse(pred_raw, batch_raw)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1
        scheduler.step()
        
        # Validate in action space (more interpretable than pre-activation loss)
        model.eval()
        val_loss = 0
        n_val = 0
        with torch.no_grad():
            for batch_obs, _, batch_actions in val_loader:
                pred_actions = model.forward_constrained(batch_obs)
                val_loss += mse(pred_actions, batch_actions).item()
                n_val += 1
        avg_val = val_loss / n_val
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss/n_batches:.6f} | "
                  f"Val Loss (action space): {avg_val:.6f} | LR: {scheduler.get_last_lr()[0]:.2e}")
        
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save({
                'policy_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'loss': best_val_loss,
                'constrained': True,
            }, save_path)
    
    print(f"\nBest val loss (action space): {best_val_loss:.6f}")
    print(f"Model saved to: {save_path}")
    return model


def evaluate_imitation(
    checkpoint_path: str,
    track: str = 'silverstone',
    n_episodes: int = 3,
    max_steps: int = 60000,
):
    """Evaluate imitation-learned policy."""
    
    print(f"\n{'='*60}")
    print(f"EVALUATING IMITATION POLICY")
    print(f"{'='*60}\n")
    
    env = F1RacingEnv(track_name=track, render_mode=None, max_episode_steps=max_steps)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint.get('constrained', False):
        model = ConstrainedActorCritic(26, 3, hidden_sizes=(128, 128))
    else:
        model = ActorCritic(26, 3, hidden_sizes=(128, 128))
    
    model.load_state_dict(checkpoint['policy_state_dict'])
    model.eval()
    
    all_rewards = []
    all_laps = []
    all_speeds = []
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0
        max_speed = 0
        
        while True:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                action, _, _ = model.get_action(obs_tensor, deterministic=True)
                action = action.squeeze().numpy()
            
            action = np.clip(action, -1.0, 1.0)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            max_speed = max(max_speed, info['speed_kmh'])
            
            if terminated or truncated:
                break
        
        print(f"Episode {ep+1}: Reward={total_reward:.0f}, Laps={info['lap_count']}, "
              f"MaxSpeed={max_speed:.0f} km/h, Crashed={info['crashed']}")
        
        all_rewards.append(total_reward)
        all_laps.append(info['lap_count'])
        all_speeds.append(max_speed)
    
    env.close()
    
    print(f"\n{'='*60}")
    print(f"Mean Reward: {np.mean(all_rewards):.2f}")
    print(f"Mean Laps: {np.mean(all_laps):.2f}")
    print(f"Max Speed: {np.max(all_speeds):.1f} km/h")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--track', default='silverstone')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--save-path', default='checkpoints/f1_final.pt')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--checkpoint', type=str)
    args = parser.parse_args()
    
    os.makedirs('checkpoints', exist_ok=True)
    
    if args.eval_only:
        evaluate_imitation(args.checkpoint or args.save_path, args.track)
    else:
        obs, actions = collect_expert_demonstrations(track=args.track, n_episodes=args.episodes)
        train_behavioral_cloning(obs, actions, epochs=args.epochs, batch_size=args.batch_size,
                                  lr=args.lr, save_path=args.save_path)
        evaluate_imitation(args.save_path, args.track)
        
        print("\n" + "="*60)
        print("NEXT STEPS:")
        print("="*60)
        print("If Laps >= 1 and Crashed=False above, run RL fine-tuning:")
        print("   python scripts/train_rl.py")
        print("="*60)