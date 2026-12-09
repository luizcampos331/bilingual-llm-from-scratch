from vocabulary import START, Vocabulary


class TestVocabulary:
    def test_start_token_has_index_zero(self):
        """Given the names ["emma"], expect stoi["."] (START) to be 0."""
        vocabulary = Vocabulary(["emma"])
        assert vocabulary.stoi[START] == 0
