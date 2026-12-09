from vocabulary import START, Vocabulary


class TestVocabulary:
    def test_start_token_has_index_zero(self):
        """Given the names ["emma"], expect stoi["."] (START) to be 0."""
        vocabulary = Vocabulary(["emma"])
        assert vocabulary.stoi[START] == 0

    def test_emma_letters_get_indices_in_alphabetical_order(self):
        """Given the names ["emma"], expect stoi to be {".": 0, "a": 1, "e": 2, "m": 3}."""
        vocabulary = Vocabulary(["emma"])
        assert vocabulary.stoi == {START: 0, "a": 1, "e": 2, "m": 3}

    def test_size_counts_start_plus_distinct_letters(self):
        """Given the names ["emma"], expect size to be 4 (".", "a", "e", "m")."""
        vocabulary = Vocabulary(["emma"])
        assert vocabulary.size == 4
