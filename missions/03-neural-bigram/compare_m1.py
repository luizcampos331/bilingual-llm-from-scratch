"""Compare the Mission 3 neural bigram with the Mission 1 counting bigram on all of names.txt.

Trains NeuralBigram (W starting at zeros) for 1000 steps with learning rate 50 on the best
device of this machine, and prints its loss next to the loss of the Mission 1 Bigram on the
same names.

Usage (from the repo root):
    uv run python missions/03-neural-bigram/compare_m1.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).parent
MISSIONS = HERE.parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(MISSIONS / "01-bigram" / "src"))

from bigram import Bigram  # noqa: E402
from dataset import build_dataset  # noqa: E402
from device import best_available_device  # noqa: E402
from neural_bigram import NeuralBigram  # noqa: E402
from neural_train import train  # noqa: E402
from vocabulary import Vocabulary  # noqa: E402

NAMES_PATH = MISSIONS / "01-bigram" / "data" / "names.txt"
STEPS = 1000
LEARNING_RATE = 50.0


def load_names(path: Path) -> list[str]:
    """Read one name per line from path, skipping blank lines (same as Mission 1 run.py)."""
    return path.read_text().split()


def main() -> None:
    """Print the device, the Mission 1 loss, the neural loss after training, and their difference."""
    names = load_names(NAMES_PATH)
    device = best_available_device()

    counting_loss = Bigram(names).loss(names)

    vocabulary = Vocabulary(names)
    xs, ys = build_dataset(names, vocabulary)
    xs, ys = xs.to(device), ys.to(device)
    model = NeuralBigram(vocabulary, device=device)
    losses = train(model, xs, ys, steps=STEPS, learning_rate=LEARNING_RATE)

    print(f"device:              {device}")
    print(f"names:               {len(names)}")
    print(f"pairs:               {len(xs)}")
    print(f"loss M1 (counting):  {counting_loss:.4f}")
    print(f"loss M3 (neural):    {losses[-1]:.4f}  (after {STEPS} steps, lr {LEARNING_RATE})")
    print(f"difference:          {losses[-1] - counting_loss:+.4f}")


if __name__ == "__main__":
    main()
