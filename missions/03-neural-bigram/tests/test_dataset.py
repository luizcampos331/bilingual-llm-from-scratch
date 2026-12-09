import torch
from dataset import build_dataset
from vocabulary import Vocabulary


class TestBuildDataset:
    def test_emma_gives_the_five_bigrams_of_the_video(self):
        """Given names ["emma"] and the vocabulary of ["emma"] (stoi = {".": 0, "a": 1, "e": 2, "m": 3}), expect xs == [0, 2, 3, 3, 1] and ys == [2, 3, 3, 1, 0] (compare with torch.equal against torch.tensor(...))."""
        vocabulary = Vocabulary(["emma"])
        xs, ys = build_dataset(["emma"], vocabulary)
        assert torch.equal(xs, torch.tensor([0, 2, 3, 3, 1]))
        assert torch.equal(ys, torch.tensor([2, 3, 3, 1, 0]))
