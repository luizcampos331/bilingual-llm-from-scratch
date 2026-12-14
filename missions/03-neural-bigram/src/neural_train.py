"""Training loop for the neural bigram (Mission 3, neural bigram in PyTorch)."""

import torch
from neural_bigram import NeuralBigram


def train_step(
    model: NeuralBigram,
    xs: torch.Tensor,
    ys: torch.Tensor,
    learning_rate: float,
    regularization_strength: float = 0.0,
) -> torch.Tensor:
    """Run one gradient descent step on model.W and return the loss computed before the update.

    The loss is model.loss with regularization_strength, so it includes the penalty. Example: with
    W all ones on the pairs of "emma" and regularization_strength 0.01, it returns about 1.3963.

    The gradient of the previous step is cleared first, so W moves by minus learning_rate times the
    gradient of this step's loss only. Example: with W all zeros on the pairs of "emma" and
    learning_rate 0.1, the gradient at W[0, 2] is -0.15, so W[0, 2] becomes 0.015.
    """
    loss = model.loss(xs, ys, regularization_strength)
    model.W.grad = None
    loss.backward()
    grad = model.W.grad
    if grad is None:
        raise RuntimeError("loss.backward() did not fill W.grad")
    model.W.data += -learning_rate * grad
    return loss


def train(
    model: NeuralBigram,
    xs: torch.Tensor,
    ys: torch.Tensor,
    steps: int,
    learning_rate: float,
    regularization_strength: float = 0.0,
) -> list[float]:
    """Call train_step steps times and return the loss of each step as a Python float, in order.

    Each step gets the same learning_rate and regularization_strength. Example: with W all zeros
    on the pairs of "emma", steps 3 and learning_rate 0.1, it returns about [1.3863, 1.3733, 1.3605].
    With W all ones, steps 1 and regularization_strength 0.01, it returns about [1.3963].
    """
    losses = []

    for _ in range(steps):
        loss = train_step(model, xs, ys, learning_rate, regularization_strength)
        losses.append(loss.item())

    return losses
