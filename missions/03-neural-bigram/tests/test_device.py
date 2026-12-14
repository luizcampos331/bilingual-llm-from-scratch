import pytest
import torch
from neural_bigram import NeuralBigram
from vocabulary import Vocabulary

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs a Mac with MPS"
)


class TestDevice:
    @requires_mps
    def test_w_is_created_on_the_requested_device(self):
        """Given the vocabulary of ["emma"], expect NeuralBigram(vocabulary, device="mps") to create W on the MPS device, so model.W.device.type is "mps"."""
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary, device="mps")
        assert model.W.device.type == "mps"

    @requires_mps
    def test_sample_next_works_with_w_on_mps(self):
        """Given the vocabulary of ["emma"], a NeuralBigram(vocabulary, device="mps") whose W is set to a 4x4 matrix of zeros on "mps" except W[0, 2] = 10.0, and a torch.Generator(device="mps") seeded with 2147483647, expect more than 990 of 1000 calls to sample_next(0, generator) to return 2.

        This is the same check as in TestSampleNext, now with W and the generator on the GPU of the Mac.
        """
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary, device="mps")
        model.W = torch.zeros(4, 4, device="mps")
        model.W[0, 2] = 10.0
        generator = torch.Generator(device="mps").manual_seed(2147483647)
        assert sum(model.sample_next(0, generator) == 2 for _ in range(1000)) > 990
