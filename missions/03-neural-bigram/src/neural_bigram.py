"""Neural bigram language model in PyTorch (Mission 3, makemore part 1, second half)."""

import torch
import torch.nn.functional as F
from vocabulary import START, Vocabulary


def one_hot_encode(xs: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Return the one-hot matrix of xs as float32, with shape (len(xs), vocab_size): one row per index, one column per token.

    Row i has a single 1, in column xs[i], and 0 everywhere else. Example: with vocab_size 4,
    xs = [0, 2, 3, 3, 1] (int64) gives the (5, 4) float32 matrix
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0, 1, 0, 0]].
    """
    return F.one_hot(xs, num_classes=vocab_size).float()


def softmax(logits: torch.Tensor) -> torch.Tensor:
    """Return every row of logits turned into probabilities, so that each row sums to 1.

    Example: logits [[0, 1, 0, 0]] give about [[0.175, 0.475, 0.175, 0.175]].
    """
    counts = logits.exp()
    row_sums = counts.sum(dim=1, keepdim=True)
    probs = counts / row_sums
    return probs


def negative_log_likelihood(probs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
    """Return the mean negative log likelihood of ys under probs.

    Row i of probs is scored against its target ys[i]: minus the log of the probability
    it gives to that target. The result is the mean of these scores over all rows.

    Example: probs [[0.175, 0.475, 0.175, 0.175]] and ys = [1] give about 0.744;
    two of those rows with ys = [1, 0] give about 1.244, the mean of 0.744 and 1.743.
    """
    target_prob = probs[torch.arange(len(ys)), ys]
    nll = -torch.log(target_prob)
    return nll.mean()


class NeuralBigram:
    """Bigram model whose parameters are one weight matrix W."""

    W: torch.Tensor
    vocabulary: Vocabulary

    def __init__(self, vocabulary: Vocabulary, device: str = "cpu") -> None:
        """Create W full of zeros on device ("cpu" by default), with one row and one column per token of
        vocabulary, and with requires_grad on. Example: device="mps" creates W on the GPU of a Mac.

        Also keep vocabulary, which generate uses to turn drawn indices back into characters.
        """
        self.W = torch.zeros(
            vocabulary.size, vocabulary.size, requires_grad=True, device=device
        )
        self.vocabulary = vocabulary

    def logits(self, xs: torch.Tensor) -> torch.Tensor:
        """Return the logits for every index in xs, one row per index and one column per token: row i is the row of W for xs[i]."""
        encoded = one_hot_encode(xs, self.W.shape[1])
        return encoded @ self.W

    def loss(
        self, xs: torch.Tensor, ys: torch.Tensor, regularization_strength: float = 0.0
    ) -> torch.Tensor:
        """Return the mean negative log likelihood of ys under softmax(logits(xs)),
        plus regularization_strength times the mean of W squared.

        Example: with W all zeros, the five pairs of "emma" give ln 4, about 1.3863.
        With W all ones and regularization_strength 0.01, the softmax is still uniform,
        so the likelihood part is ln 4 and the penalty adds 0.01, about 1.3963.
        """
        logits = self.logits(xs)
        probs = softmax(logits)
        nll = negative_log_likelihood(probs, ys)
        penalty = regularization_strength * (self.W**2).mean()
        return nll + penalty

    def sample_next(self, index: int, generator: torch.Generator) -> int:
        """Draw the index of the token that comes after the token at index, using generator.

        Each index is drawn with its probability in softmax of the row of W for index. Example: with
        W all zeros except W[0, 2] = 10.0, index 2 has probability about 0.99986 after index 0, so
        more than 990 of 1000 draws after 0 return 2.

        It works with W on "cpu" or on "mps", as long as generator is on the same device as W
        (for W on "mps", a torch.Generator(device="mps")).
        """
        probs = softmax(self.logits(torch.tensor([index], device=self.W.device)))
        next_index = torch.multinomial(probs, num_samples=1, generator=generator)
        return int(next_index)

    def generate(self, generator: torch.Generator) -> str:
        """Generate a name by drawing one token at a time with sample_next, starting after START ("."),
        until START is drawn again, and return the characters drawn in between.

        Example: with W all zeros except W[0, 2], W[2, 3], W[3, 1] and W[1, 0] = 10.0 on the vocabulary
        of ["emma"], the chain "." -> "e" -> "m" -> "a" -> "." is almost certain, so it returns "ema".
        """
        index = self.vocabulary.encode(START)
        name = ""

        while True:
            index = self.sample_next(index, generator)
            if index == self.vocabulary.encode(START):
                break
            char = self.vocabulary.decode(index)
            name += char
        return name
