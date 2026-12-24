import unittest

from tokenizer import ByteBPETokenizer


class TokenizerRoundTripTests(unittest.TestCase):
    def test_multilingual_round_trip(self):
        corpus = [
            "A cat walks slowly at sunset.",
            "A cat walks slowly at sunset.",
            "الكاميرا تقترب ببطء عند الغروب",
            "الكاميرا تقترب ببطء عند الغروب",
            "Un homme marche dans la rue.",
        ]
        tokenizer = ByteBPETokenizer.train(corpus, vocab_size=400)
        for text in corpus:
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_vocab_and_truncation(self):
        tokenizer = ByteBPETokenizer.train(["hello hello", "hello hello"], vocab_size=300)
        self.assertGreaterEqual(tokenizer.vocab_size, 259)
        ids = tokenizer.encode("hello " * 100, max_tokens=16)
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids[-1], 2)
        self.assertLessEqual(len(ids), 16)


if __name__ == "__main__":
    unittest.main()
