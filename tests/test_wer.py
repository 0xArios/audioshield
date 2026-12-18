import pytest

from audioshield.metrics.wer import align, bootstrap_ci, corpus_scores, counts_words, wer


def test_counts_basic():
    c = counts_words("the cat sat on the mat", "the cat sit on mat today")
    assert c.errors == 3 and c.n_ref == 6          # min edit distance (alignment not unique)
    c = counts_words("a b c d", "a x c d e")
    assert (c.sub, c.dele, c.ins, c.hit) == (1, 0, 1, 3)
    c = counts_words("a b c", "a c")
    assert (c.sub, c.dele, c.ins, c.hit) == (0, 1, 0, 2)


def test_wer_exact_and_total_miss():
    assert wer("a b c", "a b c") == 0.0
    assert wer("a b c", "x y z") == 1.0
    assert wer("a b c", "") == 1.0


def test_insertions_can_exceed_one():
    assert wer("a", "a b c d") == 3.0


def test_char_level_symmetry():
    assert align(list("kitten"), list("sitting")).errors == 3


def test_corpus_scores_and_ci():
    refs, hyps = ["a b", "c d"], ["a b", "x y z"]
    s = corpus_scores(refs, hyps, n_boot=200, seed=1)
    assert s["wer"] == pytest.approx(3 / 4)
    assert s["ins_rate"] == pytest.approx(1 / 4)
    assert s["wer_lo"] <= s["wer"] <= s["wer_hi"]
    assert corpus_scores(refs, hyps, n_boot=200, seed=1) == s  # deterministic


def test_empty_output_rate():
    assert corpus_scores(["a b"], [""], n_boot=10)["empty_rate"] == 1.0


def test_bootstrap_empty():
    lo, hi = bootstrap_ci([], [])
    import math
    assert math.isnan(lo) and math.isnan(hi)
