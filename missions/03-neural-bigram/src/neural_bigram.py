"""Neural bigram language model in PyTorch (Mission 3, makemore part 1, second half)."""

import torch
import torch.nn.functional as F


def one_hot_encode(xs: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Return the one-hot matrix of xs as float32, with shape (len(xs), vocab_size): one row per index, one column per token.

    Example: with vocab_size 4, xs = [0, 2, 3, 3, 1] (int64) gives a (5, 4) float32 matrix.
    """
    return F.one_hot(xs, num_classes=vocab_size).float()
