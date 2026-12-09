"""Bigram dataset of index pairs (xs, ys) for the neural bigram (Mission 3, neural bigram in PyTorch)."""

import torch
from vocabulary import START, Vocabulary


def build_dataset(
    names: list[str], vocabulary: Vocabulary
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (xs, ys), two 1-D int64 tensors with one entry per bigram.

    Each name is wrapped with START (".") at both ends, like Mission 1. For every consecutive pair,
    xs gets the index of the current character and ys gets the index of the next one. The indices
    come from vocabulary.encode on the given vocabulary, never from a vocabulary rebuilt from the
    names, so case is ignored: "Emma" gives the same pairs as "emma". The pairs of all
    names go into the same xs and ys, so a name of n letters adds n + 1 pairs.

    Example: with the vocabulary of ["emma"] (stoi = {".": 0, "a": 1, "e": 2, "m": 3}),
    names ["emma"] give xs = [0, 2, 3, 3, 1] and ys = [2, 3, 3, 1, 0];
    names ["ama"] give xs = [0, 1, 3, 1] and ys = [1, 3, 1, 0] ("m" stays at 3).
    """
    xs = list[int]()
    ys = list[int]()
    for name in names:
        chars = [START] + list(name) + [START]
        for current, following in zip(chars, chars[1:]):
            xs.append(vocabulary.encode(current))
            ys.append(vocabulary.encode(following))
    return torch.tensor(xs), torch.tensor(ys)
