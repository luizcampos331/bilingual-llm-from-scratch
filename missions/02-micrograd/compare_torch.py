"""Check the Mission 2 autograd against PyTorch on the same MLP, with the same starting weights.

Builds MLP(3, [4, 4, 1]) from random.seed(42), copies its 41 weights into float64 PyTorch
tensors, and compares the loss, the 41 grads and 20 training steps (learning rate 0.05).

Usage (from the repo root):
    uv run python missions/02-micrograd/compare_torch.py
"""

import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "src"))

from mlp import MLP  # noqa: E402
from train import train_step  # noqa: E402

SEED = 42
STEPS = 20
LEARNING_RATE = 0.05
XS = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
YS = [1.0, -1.0, -1.0, 1.0]

TorchLayer = tuple[torch.Tensor, torch.Tensor]


def build_mlp() -> MLP:
    """Return the same MLP(3, [4, 4, 1]) that run.py trains, starting from random.seed(42)."""
    random.seed(SEED)
    return MLP(3, [4, 4, 1])


def copy_to_torch(mlp: MLP) -> list[TorchLayer]:
    """Return one (W, b) pair of float64 tensors per layer, holding copies of the mlp weights (one row of W per neuron) and biases."""
    layers: list[TorchLayer] = []
    for layer in mlp.layers:
        weights = torch.tensor([[w.data for w in neuron.w] for neuron in layer.neurons], dtype=torch.float64,
                               requires_grad=True)
        biases = torch.tensor([neuron.b.data for neuron in layer.neurons], dtype=torch.float64, requires_grad=True)
        layers.append((weights, biases))
    return layers


def torch_loss(layers: list[TorchLayer]) -> torch.Tensor:
    """Run the 4 examples through the tensor layers (tanh after each one) and return the sum of squared errors."""
    h = torch.tensor(XS, dtype=torch.float64)
    for weights, biases in layers:
        h = torch.tanh(h @ weights.T + biases)
    targets = torch.tensor(YS, dtype=torch.float64)
    return ((h[:, 0] - targets) ** 2).sum()


def torch_grads(layers: list[TorchLayer]) -> list[float]:
    """Return the grads in the same order as MLP.parameters(): for each neuron, its weights and then its bias."""
    grads: list[float] = []
    for weights, biases in layers:
        assert weights.grad is not None and biases.grad is not None
        for i in range(weights.shape[0]):
            grads += [float(g) for g in weights.grad[i]] + [float(biases.grad[i])]
    return grads


def compare_one_step() -> None:
    """Compute the loss and the 41 grads once in each engine (learning rate 0, so nothing moves) and print the largest grad difference."""
    mlp = build_mlp()
    layers = copy_to_torch(mlp)
    mine = train_step(mlp, XS, YS, 0)
    theirs = torch_loss(layers)
    theirs.backward()
    differences = [abs(a.grad - b) for a, b in zip(mlp.parameters(), torch_grads(layers))]
    print(f"parameters:         {len(differences)}")
    print(f"loss (micrograd):   {mine.data!r}")
    print(f"loss (PyTorch):     {theirs.item()!r}")
    print(f"max grad diff:      {max(differences):.1e}")


def compare_training() -> None:
    """Train both engines for 20 steps from the same weights and print each step's loss and the largest loss difference."""
    mlp = build_mlp()
    layers = copy_to_torch(mlp)
    differences: list[float] = []
    print(f"\n{'step':>4}  {'micrograd':>9}  {'PyTorch':>9}")
    for step in range(STEPS):
        mine = train_step(mlp, XS, YS, LEARNING_RATE).data
        for weights, biases in layers:
            weights.grad = None
            biases.grad = None
        loss = torch_loss(layers)
        loss.backward()
        with torch.no_grad():
            for weights, biases in layers:
                assert weights.grad is not None and biases.grad is not None
                weights -= LEARNING_RATE * weights.grad
                biases -= LEARNING_RATE * biases.grad
        differences.append(abs(mine - loss.item()))
        print(f"{step:>4}  {mine:>9.4f}  {loss.item():>9.4f}")
    print(f"max loss diff:      {max(differences):.1e}")


if __name__ == "__main__":
    compare_one_step()
    compare_training()
