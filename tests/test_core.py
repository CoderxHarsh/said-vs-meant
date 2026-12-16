import unittest

from said_vs_meant.align import align
from said_vs_meant.checker import flag
from said_vs_meant.textnorm import normalize


class TextNorm(unittest.TestCase):
    def test_punctuation_and_case(self):
        self.assertEqual(normalize("Mark is going to see elephant."), ["MARK", "IS", "GOING", "TO", "SEE", "ELEPHANT"])

    def test_numbers(self):
        self.assertEqual(normalize("2 6 4 8"), ["TWO", "SIX", "FOUR", "EIGHT"])
        self.assertEqual(normalize("25"), ["TWENTY", "FIVE"])
        self.assertEqual(normalize("02648"), ["ZERO", "TWO", "SIX", "FOUR", "EIGHT"])


class Align(unittest.TestCase):
    def test_substitution(self):
        s = align(["WE", "CALL", "IT", "BEAR"], [("WE", 0.9), ("CALL", 0.9), ("IT", 0.9), ("BED", 0.8)])
        self.assertEqual([x.heard for x in s], ["WE", "CALL", "IT", "BED"])
        self.assertFalse(s[3].same)

    def test_deletion_and_insertion(self):
        s = align(["KATE", "LOVES", "CHINA"], [("UM", 0.2), ("KATE", 0.9), ("CHINA", 0.9)])
        self.assertEqual([x.heard for x in s], ["KATE", None, "CHINA"])


class Checker(unittest.TestCase):
    LEX = {"BEAR": {"B EH R"}, "BARE": {"B EH R"}, "BED": {"B EH D"}}

    def test_homophone_passes(self):
        s = align(["BEAR"], [("BARE", 0.99)])[0]
        self.assertFalse(flag(s, self.LEX, 0.5))

    def test_confident_substitution_flags(self):
        s = align(["BEAR"], [("BED", 0.9)])[0]
        self.assertTrue(flag(s, self.LEX, 0.5))

    def test_unsure_substitution_stays_quiet(self):
        s = align(["BEAR"], [("BED", 0.3)])[0]
        self.assertFalse(flag(s, self.LEX, 0.5))

    def test_missing_word_flags(self):
        s = align(["KATE", "LOVES"], [("KATE", 0.9)])[1]
        self.assertTrue(flag(s, self.LEX, 0.5))


class ReadWav(unittest.TestCase):
    def test_silence_clip_reads_as_float(self):
        import tempfile
        from pathlib import Path
        from said_vs_meant.asr import read_wav
        from said_vs_meant.data import silence_clips
        with tempfile.TemporaryDirectory() as d:
            clip = silence_clips(Path(d), n_each=1)[2]   # the hum clip
            x = read_wav(str(clip.path))
            self.assertEqual(str(x.dtype), "float32")
            self.assertGreater(len(x), 16000 * 2 - 1)
            self.assertLessEqual(float(abs(x).max()), 1.0)


if __name__ == "__main__":
    unittest.main()
