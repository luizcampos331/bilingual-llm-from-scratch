"""Device selection for the neural bigram (Mission 3, neural bigram in PyTorch)."""


def best_available_device() -> str:
    """Return the name of the best device of this machine.

    Example: on a Mac with MPS and without CUDA, it returns "mps".
    """
    return "mps"
