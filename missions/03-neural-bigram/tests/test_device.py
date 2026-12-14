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
