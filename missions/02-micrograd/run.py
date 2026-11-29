"""Train the Mission 2 MLP on Karpathy's 4 examples and print the loss going down.

Usage (from the repo root):
    uv run python missions/02-micrograd/run.py
"""

import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "src"))

from mlp import MLP
from train import train_step


def main(steps: int = 20, learning_rate: float = 0.05) -> None:
    """Train MLP(3, [4, 4, 1]) on Karpathy's 4 examples, starting from random.seed(42), for steps train_steps, and print the step number and the loss of each one, so you can watch it go down."""
    random.seed(42)
    mlp = MLP(3, [4, 4, 1])
    xs = [[2, 3, -1], [3, -1, 0.5], [0.5, 1, 1], [1, 1, -1]]
    ys = [1, -1, -1, 1]
    for step in range(steps):
        loss = train_step(mlp, xs, ys, learning_rate)
        print(f"Step {step}: loss = {loss.data:.4f}")


if __name__ == "__main__":
    main()
