"""
F1 Autonomous Racing Simulator
==============================

A complete RL-based autonomous racing system with:
- Single-car PPO training with safety constraints
- Multi-agent racing with collision avoidance
- Control Barrier Functions for safety guarantees
- Real F1 track data from FastF1

Modules:
    core: Environment, track loading, simulation
    rl: PPO implementation and training
    safety: CBF safety filters
    multi_agent: Multi-car racing environment
    strategy: Pit strategy (coming soon)
    utils: Helper functions
"""

__version__ = "0.1.0"
__author__ = "Ansh"

from . import core
from . import rl
from . import safety
from . import multi_agent
