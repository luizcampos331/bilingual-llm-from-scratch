"""Training step for the MLP (Mission 2, micrograd)."""

from collections.abc import Sequence

from loss import squared_error_loss
from mlp import MLP
from value import Value


def train_step(
    mlp: MLP,
    xs: Sequence[Sequence[float]],
    ys: Sequence[float],
    learning_rate: float,
) -> Value:
    """Run one training step on mlp: forward, zero the grads, backward and update every parameter; return the loss computed before the update."""
    predictions: list[Value] = []

    for x in xs:
        output = mlp(x)
        predictions.append(output[0])

    for param in mlp.parameters():
        param.grad = 0

    loss = squared_error_loss(predictions, ys)
    loss.backward()

    for param in mlp.parameters():
        param.data -= learning_rate * param.grad
    return loss
