import pytest
import torch
from neural_bigram import NeuralBigram
from neural_train import train, train_step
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

    def test_moves_w_against_its_gradient(self):
        """Given the vocabulary of ["emma"], a new NeuralBigram(vocabulary), whose W starts as a 4x4 matrix of zeros, xs = [0, 2, 3, 3, 1], ys = [2, 3, 3, 1, 0] and learning_rate 0.1, expect W[0, 2] after one train_step to be 0.015, within 0.001.

        The gradient of the loss at W[0, 2] is -0.15, so the step gives 0 - 0.1 * (-0.15) = 0.015.
        """
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary)
        xs = torch.tensor([0, 2, 3, 3, 1])
        ys = torch.tensor([2, 3, 3, 1, 0])
        learning_rate = 0.1
        train_step(model, xs, ys, learning_rate)
        assert torch.allclose(model.W[0, 2], torch.tensor(0.015), atol=0.001)

    def test_second_step_uses_only_its_own_gradient(self):
        """Given the vocabulary of ["emma"], a new NeuralBigram(vocabulary), whose W starts as a 4x4 matrix of zeros, xs = [0, 2, 3, 3, 1], ys = [2, 3, 3, 1, 0] and learning_rate 0.1, expect W[0, 2] after two train_steps to be 0.0299, within 0.001.

        If train_step did not clear the gradient of the first step, the second step would add it again and W[0, 2] would be about 0.0449.
        """
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary)
        xs = torch.tensor([0, 2, 3, 3, 1])
        ys = torch.tensor([2, 3, 3, 1, 0])
        learning_rate = 0.1
        train_step(model, xs, ys, learning_rate)
        train_step(model, xs, ys, learning_rate)
        assert torch.allclose(model.W[0, 2], torch.tensor(0.0299), atol=0.001)

    def test_returned_loss_includes_the_regularization_penalty(self):
        """Given the vocabulary of ["emma"], a NeuralBigram(vocabulary) whose W is set to torch.ones(4, 4, requires_grad=True), xs = [0, 2, 3, 3, 1], ys = [2, 3, 3, 1, 0], learning_rate 0.1 and regularization_strength 0.01, expect train_step to return about 1.3963 (ln 4 plus the 0.01 penalty), within 0.001."""
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary)
        model.W = torch.ones(4, 4, requires_grad=True)
        xs = torch.tensor([0, 2, 3, 3, 1])
        ys = torch.tensor([2, 3, 3, 1, 0])
        learning_rate = 0.1
        regularization_strength = 0.01
        loss = train_step(model, xs, ys, learning_rate, regularization_strength)
        assert torch.allclose(loss, torch.tensor(1.3963), atol=0.001)


class TestTrain:
    def test_returns_the_loss_of_each_step_in_order(self):
        """Given the vocabulary of ["emma"], a new NeuralBigram(vocabulary), whose W starts as a 4x4 matrix of zeros, xs = [0, 2, 3, 3, 1], ys = [2, 3, 3, 1, 0], steps 3 and learning_rate 0.1, expect train to return the list [1.3863, 1.3733, 1.3605], each within 0.001.

        These are the losses that three calls to train_step return, one after the other.
        """
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary)
        xs = torch.tensor([0, 2, 3, 3, 1])
        ys = torch.tensor([2, 3, 3, 1, 0])
        steps = 3
        learning_rate = 0.1
        losses = train(model, xs, ys, steps, learning_rate)
        assert losses == pytest.approx([1.3863, 1.3733, 1.3605], abs=0.001)

    def test_passes_the_regularization_strength_to_each_step(self):
        """Given the vocabulary of ["emma"], a NeuralBigram(vocabulary) whose W is set to torch.ones(4, 4, requires_grad=True), xs = [0, 2, 3, 3, 1], ys = [2, 3, 3, 1, 0], steps 1, learning_rate 0.1 and regularization_strength 0.01, expect train to return the list [1.3963] (ln 4 plus the 0.01 penalty), within 0.001."""
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary)
        model.W = torch.ones(4, 4, requires_grad=True)
        xs = torch.tensor([0, 2, 3, 3, 1])
        ys = torch.tensor([2, 3, 3, 1, 0])
        steps = 1
        learning_rate = 0.1
        regularization_strength = 0.01
        losses = train(model, xs, ys, steps, learning_rate, regularization_strength)
        assert losses == pytest.approx([1.3963], abs=0.001)
