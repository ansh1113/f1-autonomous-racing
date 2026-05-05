# F1 Autonomous Racing Simulator

A reinforcement learning framework for training autonomous F1 racing agents with safety guarantees. Features real F1 track data, physics-based simulation, Control Barrier Functions (CBF) for safety, and multi-agent racing support.

## Features

- **Real Track Data**: 13 F1 circuits loaded via FastF1 API (Monaco, Silverstone, Spa, Monza, etc.)
- **Realistic Physics**: Tire temperature, ERS/DRS systems, fuel consumption, aerodynamics
- **PPO Training**: CPU-optimized Proximal Policy Optimization
- **CBF Safety Layer**: Quadratic programming-based safety filters for track boundaries and speed limits
- **Multi-Agent Racing**: Up to 8 cars with slipstream effects and collision avoidance

## Project Structure

```
f1_autonomous_racing/
├── src/
│   ├── core/
│   │   ├── f1_env.py          # Gymnasium RL environment
│   │   ├── track_loader.py    # Track data loading & racing line optimization
│   │   └── visualize_car.py   # MuJoCo visualization (standalone demo)
│   ├── rl/
│   │   └── ppo.py             # PPO implementation
│   ├── safety/
│   │   └── cbf.py             # Control Barrier Functions
│   └── multi_agent/
│       └── multi_agent_env.py # Multi-car racing environment
├── scripts/
│   └── train.py               # Main training script
├── tracks/
│   └── fastf1_cache/          # Cached track data
├── checkpoints/               # Saved models
├── logs/                      # Training logs
└── requirements.txt
```

## Installation

```bash
# Clone/download the project
cd f1_autonomous_racing

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# For CPU-only PyTorch (smaller download):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Quick Start

### 1. Test the Visualization (No Training)

```bash
cd src/core
python visualize_car.py --track silverstone
```

Controls:
- Mouse drag: Rotate camera
- Scroll: Zoom
- Double-click: Reset view
- Close window to exit

Available tracks: `monaco`, `silverstone`, `spa`, `monza`, `suzuka`, `singapore`, `bahrain`, `jeddah`, `miami`, `vegas`, `melbourne`, `interlagos`, `zandvoort`

### 2. Train a Single-Car Agent

```bash
# Basic training (CPU-optimized, ~30 min for 500k steps)
python scripts/train.py --track silverstone --timesteps 500000

# With CBF safety filter
python scripts/train.py --track monaco --timesteps 1000000 --use-cbf

# Custom hyperparameters
python scripts/train.py --track spa --timesteps 1000000 \
    --lr 1e-4 --n-envs 8 --batch-size 128 --n-steps 2048
```

### 3. Evaluate a Trained Model

```bash
# Evaluate with rendering
python scripts/train.py --track silverstone --eval-only \
    --checkpoint checkpoints/silverstone_YYYYMMDD_HHMMSS/best.pt --render

# Evaluate with CBF safety
python scripts/train.py --track monaco --eval-only \
    --checkpoint checkpoints/monaco_run/best.pt --use-cbf --render
```

### 4. Multi-Agent Racing

```python
from src.multi_agent.multi_agent_env import MultiAgentF1Env, MultiAgentConfig

config = MultiAgentConfig(n_cars=4, enable_slipstream=True)
env = MultiAgentF1Env(track_name='monza', config=config)

obs = env.reset()
for _ in range(1000):
    # Random actions for all cars: [throttle, brake, steering] per car
    actions = {f'car_{i}': env.action_space.sample() for i in range(4)}
    obs, rewards, dones, truncated, infos = env.step(actions)
    env.render()
```

## Training Script Options

```
python scripts/train.py --help

Arguments:
  --track TRACK         Track name (default: silverstone)
  --timesteps N         Total training timesteps (default: 500000)
  --n-envs N            Parallel environments (default: 4)
  --lr RATE             Learning rate (default: 3e-4)
  --n-steps N           Steps per rollout (default: 1024)
  --batch-size N        Minibatch size (default: 64)
  --use-cbf             Enable CBF safety filter
  --checkpoint PATH     Resume from checkpoint
  --eval-only           Evaluation mode only
  --render              Render during evaluation
  --save-dir DIR        Checkpoint directory (default: checkpoints)
```

## Environment Details

### Observation Space (26D)
| Index | Description |
|-------|-------------|
| 0-2 | Position (x, y, z) |
| 3-5 | Velocity (vx, vy, vz) |
| 6 | Yaw angle |
| 7 | Speed (m/s) |
| 8 | Cross-track error |
| 9 | Heading error |
| 10-14 | Curvature ahead (5 points) |
| 15-19 | Speed limit ahead (5 points) |
| 20 | Tire temperature (normalized) |
| 21 | Fuel remaining (normalized) |
| 22 | ERS state of charge |
| 23 | Lap progress (0-1) |
| 24-25 | Distance to track edges |

### Action Space (3D Continuous)
| Index | Description | Range |
|-------|-------------|-------|
| 0 | Throttle | [0, 1] |
| 1 | Brake | [0, 1] |
| 2 | Steering | [-1, 1] |

### Reward Function
- **Speed bonus**: Reward for high speed on straights
- **Racing line tracking**: Penalty for deviation from optimal line
- **Lap completion**: Large bonus for completing laps
- **Crash penalty**: Large negative reward for leaving track
- **Tire management**: Penalty for overheating tires

## CBF Safety Layer

The Control Barrier Function safety filter modifies unsafe actions to guarantee:
- Stay within track boundaries (min 1m from edge)
- Respect cornering speed limits (90% of max safe speed)
- Collision avoidance in multi-agent mode (min 5m between cars)

```python
from src.safety.cbf import CBFSafetyFilter, SafetyConfig

config = SafetyConfig(
    min_edge_distance=1.0,    # meters from track edge
    speed_margin=0.9,         # 90% of max cornering speed
    min_car_distance=5.0,     # meters between cars
)

safety_filter = CBFSafetyFilter(
    racing_line=racing_line,
    speed_profile=speed_profile,
    track_width=12.0,
    config=config,
)

# Filter action before applying to environment
safe_action = safety_filter.filter_action(state, rl_action)
```

## Track Configuration

Each track has specific physics parameters:

| Track | Width (m) | Grip | Top Speed (km/h) |
|-------|-----------|------|------------------|
| Monaco | 9 | 2.80 | 290 |
| Silverstone | 14 | 2.65 | 340 |
| Spa | 12 | 2.70 | 345 |
| Monza | 14 | 2.60 | 360 |

## Performance Tips

**CPU Training:**
- Use 4 parallel environments (`--n-envs 4`)
- Smaller networks are fine (128x128 hidden layers)
- 500k-1M timesteps for basic lap completion
- 2-5M timesteps for competitive lap times

**GPU Training:**
- Increase to 16-32 parallel environments
- Use larger networks (256x256 or 512x512)
- Larger batch sizes (256-512)

## Extending the Project

### Add Pit Strategy
Extend observation space with tire wear, add pit stop action:
```python
# In f1_env.py, modify observation to include:
# - tire_wear (0-1)
# - competitor_positions
# - weather_condition

# Add discrete action for pit decision
```

### Formal Verification
Integrate with VERSE for safety proofs:
```python
# Define reachable set computations
# Verify CBF guarantees hold for all states
```

### Real Hardware
Bridge to RC cars via ROS2:
```python
# Publish actions to /cmd_vel
# Subscribe to /odom for state
```

## License

MIT License - feel free to use for research and learning.

## Acknowledgments

- FastF1 for real telemetry data
- MuJoCo for physics simulation
- Gymnasium for RL environment interface
