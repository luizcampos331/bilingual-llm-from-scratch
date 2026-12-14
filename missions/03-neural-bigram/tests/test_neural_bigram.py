import torch
from neural_bigram import (
    NeuralBigram,
    negative_log_likelihood,
    one_hot_encode,
    softmax,
)
from vocabulary import Vocabulary


class TestOneHotEncode:
    def test_emma_inputs_give_a_five_by_four_matrix(self):
        """Given xs = [0, 2, 3, 3, 1] and vocab_size 4, expect one_hot_encode(xs, 4).shape to be (5, 4)."""
        xs = torch.tensor([0, 2, 3, 3, 1])
        assert one_hot_encode(xs, 4).shape == (5, 4)

    def test_output_is_float32(self):
        """Given xs = [0, 2, 3, 3, 1] (int64) and vocab_size 4, expect one_hot_encode(xs, 4).dtype to be torch.float32."""
        xs = torch.tensor([0, 2, 3, 3, 1])
        assert one_hot_encode(xs, 4).dtype == torch.float32

    def test_each_row_has_a_single_one_at_the_index_of_its_input(self):
        """Given xs = [0, 2, 3, 3, 1] and vocab_size 4, expect the rows [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0, 1, 0, 0]] (torch.equal; the dtype is already covered by test_output_is_float32)."""
        xs = torch.tensor([0, 2, 3, 3, 1])
        assert torch.equal(
            one_hot_encode(xs, 4),
            torch.tensor(
                [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0, 1, 0, 0]]
            ),
        )


class TestSoftmax:
    def test_quiz_row_gives_the_expected_probabilities(self):
        """Given logits [[0, 1, 0, 0]], expect softmax to return about [[0.175, 0.475, 0.175, 0.175]], within 0.001 of each value."""
        logits = torch.tensor([[0, 1, 0, 0]])
        print(logits)
        assert torch.allclose(
            softmax(logits), torch.tensor([[0.175, 0.475, 0.175, 0.175]]), atol=0.001
        )

    def test_every_row_sums_to_one(self):
        """Given logits [[0.0, 1.0, 0.0, 0.0], [-0.3, 0.1, 0.0, 0.6], [2.0, 0.0, -1.0, 1.0]], expect each row of softmax(logits) to sum to 1, within 0.001."""
        logits = torch.tensor(
            [[0.0, 1.0, 0.0, 0.0], [-0.3, 0.1, 0.0, 0.6], [2.0, 0.0, -1.0, 1.0]]
        )
        assert torch.allclose(
            softmax(logits).sum(dim=1), torch.tensor([1.0, 1.0, 1.0]), atol=0.001
        )


class TestNegativeLogLikelihood:
    def test_single_row_gives_minus_the_log_of_the_target_probability(self):
        """Given probs [[0.175, 0.475, 0.175, 0.175]] and ys = [1], expect negative_log_likelihood to return about 0.744 (minus the log of 0.475), within 0.001."""
        probs = torch.tensor([[0.175, 0.475, 0.175, 0.175]])
        ys = torch.tensor([1])
        assert torch.allclose(
            negative_log_likelihood(probs, ys), torch.tensor(0.744), atol=0.001
        )

    def test_two_rows_give_the_mean_over_their_targets(self):
        """Given probs [[0.175, 0.475, 0.175, 0.175], [0.175, 0.475, 0.175, 0.175]] and ys = [1, 0], expect negative_log_likelihood to return about 1.244, the mean of -log(0.475) and -log(0.175), within 0.001."""
        probs = torch.tensor(
            [[0.175, 0.475, 0.175, 0.175], [0.175, 0.475, 0.175, 0.175]]
        )
        ys = torch.tensor([1, 0])
        assert torch.allclose(
            negative_log_likelihood(probs, ys), torch.tensor(1.244), atol=0.001
        )


class TestNeuralBigramWeights:
    def test_w_is_a_square_matrix_with_one_row_and_column_per_token(self):
        """Given the vocabulary of ["emma"] (size 4), expect NeuralBigram(vocabulary).W.shape to be (4, 4)."""
        vocabulary = Vocabulary(["emma"])
        assert NeuralBigram(vocabulary).W.shape == (4, 4)

    def test_w_starts_as_zeros(self):
        """Given the vocabulary of ["emma"], expect every entry of NeuralBigram(vocabulary).W to be 0."""
        vocabulary = Vocabulary(["emma"])
        assert torch.all(NeuralBigram(vocabulary).W == 0)

    def test_w_requires_grad(self):
        """Given the vocabulary of ["emma"], expect NeuralBigram(vocabulary).W.requires_grad to be True."""
        vocabulary = Vocabulary(["emma"])
        assert NeuralBigram(vocabulary).W.requires_grad is True


class TestLogits:
    def test_emma_inputs_give_a_five_by_four_matrix(self):
        """Given the vocabulary of ["emma"] and xs = [0, 2, 3, 3, 1], expect NeuralBigram(vocabulary).logits(xs).shape to be (5, 4)."""
        vocabulary = Vocabulary(["emma"])
        xs = torch.tensor([0, 2, 3, 3, 1])
        assert NeuralBigram(vocabulary).logits(xs).shape == (5, 4)

    def test_each_row_is_the_row_of_w_for_its_input(self):
        """Given the vocabulary of ["emma"], W set to [[0.1, 0.5, -0.2, 0.3], [0.0, 0.2, 0.4, -0.1], [-0.3, 0.1, 0.0, 0.6], [0.2, -0.4, 0.5, 0.1]] and xs = [0, 2, 3, 3, 1], expect logits(xs) to be the rows W[0], W[2], W[3], W[3], W[1], within 0.001."""
        vocabulary = Vocabulary(["emma"])
        W = torch.tensor(
            [
                [0.1, 0.5, -0.2, 0.3],
                [0.0, 0.2, 0.4, -0.1],
                [-0.3, 0.1, 0.0, 0.6],
                [0.2, -0.4, 0.5, 0.1],
            ]
        )
        xs = torch.tensor([0, 2, 3, 3, 1])
        model = NeuralBigram(vocabulary)
        model.W = W
        assert torch.allclose(model.logits(xs), W[xs], atol=0.001)


class TestLoss:
    def test_w_of_zeros_gives_ln_4_on_emma(self):
        """Given the vocabulary of ["emma"], a new NeuralBigram(vocabulary), whose W starts as a 4x4 matrix of zeros, xs = [0, 2, 3, 3, 1] and ys = [2, 3, 3, 1, 0], expect loss(xs, ys) to be ln 4 (about 1.3863), within 0.001."""
        vocabulary = Vocabulary(["emma"])
        xs = torch.tensor([0, 2, 3, 3, 1])
        ys = torch.tensor([2, 3, 3, 1, 0])
        model = NeuralBigram(vocabulary)
        assert torch.allclose(model.loss(xs, ys), torch.tensor(1.3863), atol=0.001)

    def test_w_of_ones_adds_the_regularization_strength(self):
        """Given the vocabulary of ["emma"], a NeuralBigram(vocabulary) with every entry of W set to 1, xs = [0, 2, 3, 3, 1], ys = [2, 3, 3, 1, 0] and regularization_strength 0.01, expect loss(xs, ys, regularization_strength) to be ln 4 + 0.01 (about 1.3963), within 0.001.

        With every logit equal to 1, the probabilities are still 1/4 each, so the part from the predictions is still ln 4.
        The penalty is 0.01 times the mean of the squares of W, which is 1, so it adds 0.01.
        """
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary)
        model.W = torch.ones(4, 4)
        xs = torch.tensor([0, 2, 3, 3, 1])
        ys = torch.tensor([2, 3, 3, 1, 0])
        regularization_strength = 0.01
        assert torch.allclose(
            model.loss(xs, ys, regularization_strength),
            torch.tensor(1.3963),
            atol=0.001,
        )


class TestSampleNext:
    def test_draws_the_index_that_has_almost_all_the_probability(self):
        """Given the vocabulary of ["emma"], a NeuralBigram(vocabulary) whose W is a 4x4 matrix of zeros except W[0, 2] = 10.0, and a torch.Generator seeded with 2147483647, expect more than 990 of 1000 calls to sample_next(0, generator) to return 2.

        After softmax, row 0 gives index 2 a probability of about 0.99986 and each other index about 0.00005.
        """
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary)
        model.W = torch.zeros(4, 4)
        model.W[0, 2] = 10.0
        generator = torch.Generator().manual_seed(2147483647)
        assert sum(model.sample_next(0, generator) == 2 for _ in range(1000)) > 990


class TestGenerate:
    def test_follows_the_most_likely_chain_until_start(self):
        """Given the vocabulary of ["emma"] (stoi = {".": 0, "a": 1, "e": 2, "m": 3}), a NeuralBigram(vocabulary) whose W is a 4x4 matrix of zeros except W[0, 2], W[2, 3], W[3, 1] and W[1, 0] = 10.0, and a torch.Generator seeded with 2147483647, expect generate(generator) to return "ema".

        Those four entries make "." -> "e" -> "m" -> "a" -> "." the most likely chain, each step with probability about 0.99986.
        """
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary)
        model.W = torch.zeros(4, 4)
        model.W[0, 2] = 10.0
        model.W[2, 3] = 10.0
        model.W[3, 1] = 10.0
        model.W[1, 0] = 10.0
        generator = torch.Generator().manual_seed(2147483647)
        assert model.generate(generator) == "ema"
