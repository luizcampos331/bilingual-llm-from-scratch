"""Training loop for the neural bigram (Mission 3, neural bigram in PyTorch)."""

import torch
from neural_bigram import NeuralBigram


def train_step(
    model: NeuralBigram, xs: torch.Tensor, ys: torch.Tensor, learning_rate: float
) -> torch.Tensor:
    """Return the loss of model on the pairs (xs[i], ys[i]), computed with the current W."""
    return model.loss(xs, ys)
