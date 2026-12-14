"""Device selection for the neural bigram (Mission 3, neural bigram in PyTorch)."""

import torch


def best_available_device() -> str:
    """Return the name of the best device of this machine.

    Examples: on a Mac with MPS and without CUDA, it returns "mps"; on a
    machine with an NVIDIA card (CUDA) and without MPS, it returns "cuda";
    on a machine without a GPU, it falls back to "cpu".
    """
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
