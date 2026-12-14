import torch
from neural_bigram import NeuralBigram
from neural_train import train_step
from vocabulary import Vocabulary


class TestTrainStep:
    def test_returns_the_loss_before_the_update(self):
        """Given the vocabulary of ["emma"], a new NeuralBigram(vocabulary), whose W starts as a 4x4 matrix of zeros, xs = [0, 2, 3, 3, 1], ys = [2, 3, 3, 1, 0] and learning_rate 0.1, expect train_step to return ln 4 (about 1.3863), the loss before W is updated, within 0.001."""
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary)
        xs = torch.tensor([0, 2, 3, 3, 1])
        ys = torch.tensor([2, 3, 3, 1, 0])
        learning_rate = 0.1
        loss = train_step(model, xs, ys, learning_rate)
        assert torch.allclose(loss, torch.tensor(1.3863), atol=0.001)
