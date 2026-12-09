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

    def test_itos_is_the_inverse_of_stoi(self):
        """Given the names ["emma"], expect itos to be {0: ".", 1: "a", 2: "e", 3: "m"}, so itos[stoi[c]] == c for every character."""
        vocabulary = Vocabulary(["emma"])
        assert vocabulary.itos == {0: START, 1: "a", 2: "e", 3: "m"}
        assert vocabulary.itos[vocabulary.stoi[START]] == START
        assert vocabulary.itos[vocabulary.stoi["a"]] == "a"
        assert vocabulary.itos[vocabulary.stoi["e"]] == "e"
        assert vocabulary.itos[vocabulary.stoi["m"]] == "m"

    def test_encode_ignores_case(self):
        """Given the names ["emma"], expect encode("M") and encode("m") to both be 3."""
        vocabulary = Vocabulary(["emma"])
        assert vocabulary.encode("M") == vocabulary.encode("m") == 3

    def test_decode_returns_the_character_of_an_index(self):
        """Given the names ["emma"], expect decode(2) to be "e" and decode(0) to be START (".")."""
        vocabulary = Vocabulary(["emma"])
        assert vocabulary.decode(2) == "e"
        assert vocabulary.decode(0) == START
