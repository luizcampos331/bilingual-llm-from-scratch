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

    def test_ama_with_the_emma_vocabulary_keeps_m_at_index_three(self):
        """Given names ["ama"] and the vocabulary of ["emma"] (so "e" still takes index 2 and "m" is 3), expect xs == [0, 1, 3, 1] and ys == [1, 3, 1, 0]."""
        vocabulary = Vocabulary(["emma"])
        xs, ys = build_dataset(["ama"], vocabulary)
        assert torch.equal(xs, torch.tensor([0, 1, 3, 1]))
        assert torch.equal(ys, torch.tensor([1, 3, 1, 0]))

    def test_each_name_gives_one_more_pair_than_its_length(self):
        """Given names ["emma", "ama"] (4 and 3 letters), expect len(xs) to be 5 + 4 = 9, because each name is wrapped with "." at both ends."""
        vocabulary = Vocabulary(["emma"])
        xs, _ = build_dataset(["emma", "ama"], vocabulary)
        assert len(xs) == 9

    def test_xs_and_ys_are_int64_vectors(self):
        """Given names ["emma"], expect xs and ys to have dtype torch.int64 and shape (5,)."""
        vocabulary = Vocabulary(["emma"])
        xs, ys = build_dataset(["emma"], vocabulary)
        assert xs.dtype == torch.int64
        assert ys.dtype == torch.int64
        assert xs.shape == (5,)
        assert ys.shape == (5,)

    def test_names_are_lowercased_like_in_mission_1(self):
        """Given names ["Emma"] and the vocabulary of ["emma"], expect the same xs and ys as for names ["emma"]: xs == [0, 2, 3, 3, 1], ys == [2, 3, 3, 1, 0]. This holds only while build_dataset maps characters through vocabulary.encode, which ignores case."""
        vocabulary = Vocabulary(["emma"])
        xs, ys = build_dataset(["Emma"], vocabulary)
        assert torch.equal(xs, torch.tensor([0, 2, 3, 3, 1]))
        assert torch.equal(ys, torch.tensor([2, 3, 3, 1, 0]))
