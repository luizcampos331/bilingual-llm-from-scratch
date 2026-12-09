"""Character vocabulary for the neural bigram (Mission 3, neural bigram in PyTorch)."""

START = "."


class Vocabulary:
    """Maps each character to an integer index and back, with START (".") fixed at index 0.

    The other characters are the distinct characters of the given names, lowercased and sorted,
    numbered 1, 2, 3, ... in that order. Example: names ["emma"] give stoi = {".": 0, "a": 1, "e": 2, "m": 3}.
    """

    stoi: dict[str, int]
    itos: dict[int, str]

    def __init__(self, names: list[str]) -> None:
        """Build stoi and itos from names: START at index 0, then the sorted distinct lowercased characters from index 1."""
        self.stoi = {START: 0}
        chars = set[str]()
        for name in names:
            for char in name.lower():
                chars.add(char)

        self.stoi.update({char: i for i, char in enumerate(sorted(chars), start=1)})
        self.itos = {i: char for char, i in self.stoi.items()}

    @property
    def size(self) -> int:
        """Return the number of tokens in the vocabulary, counting START (V in the makemore video)."""
        return len(self.stoi)

    def encode(self, char: str) -> int:
        """Return the index of char, ignoring case."""
        return self.stoi[char.lower()]

    def decode(self, index: int) -> str:
        """Return the character stored at index."""
        return self.itos[index]
