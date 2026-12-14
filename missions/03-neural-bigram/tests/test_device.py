import pytest
import torch
from device import best_available_device
from neural_bigram import NeuralBigram
from vocabulary import Vocabulary

GPU_DEVICES = [
    device
    for device, available in (
        ("cuda", torch.cuda.is_available()),
        ("mps", torch.backends.mps.is_available()),
    )
    if available
]
"""The GPUs of this machine: "cuda" for an NVIDIA card, "mps" for a Mac with Apple silicon, none on CPU-only machines."""

on_each_gpu = pytest.mark.parametrize("device", GPU_DEVICES)
"""Run a test once for each GPU in GPU_DEVICES; with no GPU, pytest skips it."""


class TestDevice:
    @on_each_gpu
    def test_w_is_created_on_the_requested_device(self, device: str):
        """Given the vocabulary of ["emma"] and a GPU device of this machine ("cuda" or "mps"), expect NeuralBigram(vocabulary, device=device) to create W on that device, so model.W.device.type is device."""
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary, device=device)
        assert model.W.device.type == device

    @on_each_gpu
    def test_sample_next_works_with_w_on_the_gpu(self, device: str):
        """Given the vocabulary of ["emma"], a GPU device of this machine ("cuda" or "mps"), a NeuralBigram(vocabulary, device=device) whose W is set to a 4x4 matrix of zeros on device except W[0, 2] = 10.0, and a torch.Generator(device=device) seeded with 2147483647, expect more than 990 of 1000 calls to sample_next(0, generator) to return 2.

        This is the same check as in TestSampleNext, now with W and the generator on the GPU.
        """
        vocabulary = Vocabulary(["emma"])
        model = NeuralBigram(vocabulary, device=device)
        model.W = torch.zeros(4, 4, device=device)
        model.W[0, 2] = 10.0
        generator = torch.Generator(device=device).manual_seed(2147483647)
        assert sum(model.sample_next(0, generator) == 2 for _ in range(1000)) > 990


class TestBestAvailableDevice:
    def test_picks_mps_on_a_mac_without_cuda(self, monkeypatch: pytest.MonkeyPatch):
        """Given torch.cuda.is_available patched (with monkeypatch) to return False and torch.backends.mps.is_available patched to return True, expect best_available_device() to return "mps"."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert best_available_device() == "mps"

    def test_picks_cuda_on_a_machine_with_an_nvidia_card(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Given torch.cuda.is_available patched (with monkeypatch) to return True and torch.backends.mps.is_available patched to return False, expect best_available_device() to return "cuda"."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        assert best_available_device() == "cuda"

    def test_falls_back_to_cpu_on_a_machine_without_a_gpu(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Given torch.cuda.is_available patched (with monkeypatch) to return False and torch.backends.mps.is_available patched to return False, expect best_available_device() to return "cpu"."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        assert best_available_device() == "cpu"
