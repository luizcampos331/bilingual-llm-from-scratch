import torch
from neural_bigram import one_hot_encode


class TestOneHotEncode:
    def test_emma_inputs_give_a_five_by_four_matrix(self):
        """Given xs = [0, 2, 3, 3, 1] and vocab_size 4, expect one_hot_encode(xs, 4).shape to be (5, 4)."""
        xs = torch.tensor([0, 2, 3, 3, 1])
        assert one_hot_encode(xs, 4).shape == (5, 4)

    def test_output_is_float32(self):
        """Given xs = [0, 2, 3, 3, 1] (int64) and vocab_size 4, expect one_hot_encode(xs, 4).dtype to be torch.float32."""
        xs = torch.tensor([0, 2, 3, 3, 1])
        assert one_hot_encode(xs, 4).dtype == torch.float32
