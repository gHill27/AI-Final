"""Reinforcement learning for RBE 595 (second half): needs PyTorch.

Kept apart from the rest of rbe595, so that the optimization lectures still
run without it. Use a clean venv from Assets/requirements.txt: on Homebrew,
torch plus --system-site-packages aborts on a duplicate OpenMP runtime.
"""

from .agents import DQN, SAC, ActorCritic, Replay, make_agent  # noqa: F401
from .envs import Chicane, Pendulum, check_pendulum  # noqa: F401
from .train import train_chicane, train_pendulum  # noqa: F401
