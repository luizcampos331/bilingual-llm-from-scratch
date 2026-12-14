"""Training loop for the neural bigram (Mission 3, neural bigram in PyTorch)."""

import torch
from neural_bigram import NeuralBigram


def train_step(
    model: NeuralBigram, xs: torch.Tensor, ys: torch.Tensor, learning_rate: float
) -> torch.Tensor:
    """Run one gradient descent step on model.W and return the loss computed before the update.

    The gradient of the previous step is cleared first, so W moves by minus learning_rate times the
    gradient of this step's loss only. Example: from a zero W on the
    pairs of "emma" with learning_rate 0.1, the gradient at W[0, 2] is -0.15, so W[0, 2] becomes 0.015.
    """
    loss = model.loss(xs, ys)
    model.W.grad = None
    loss.backward()
    grad = model.W.grad
    if grad is None:
        raise RuntimeError("loss.backward() did not fill W.grad")
    model.W.data += -learning_rate * grad
    return loss
