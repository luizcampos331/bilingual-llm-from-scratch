import random

from mlp import MLP
from train import train_step


class TestTrainStep:
    def test_loss_goes_down_after_one_step(self):
        """Given random.seed(42), MLP(3, [4, 4, 1]), the 4 examples xs = [[2, 3, -1], [3, -1, 0.5], [0.5, 1, 1], [1, 1, -1]] with targets ys = [1, -1, -1, 1] and learning_rate 0.05, expect the loss returned by a second train_step to be smaller than the loss returned by the first."""
        random.seed(42)
        mlp = MLP(3, [4, 4, 1])
        xs = [[2, 3, -1], [3, -1, 0.5], [0.5, 1, 1], [1, 1, -1]]
        ys = [1, -1, -1, 1]
        learning_rate = 0.05
        loss1 = train_step(mlp, xs, ys, learning_rate)
        loss2 = train_step(mlp, xs, ys, learning_rate)
        assert loss2.data < loss1.data
