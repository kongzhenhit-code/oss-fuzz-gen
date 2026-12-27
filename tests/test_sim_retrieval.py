"""Tests for SIM retrieval upgrades: IDF weighting + MMR diversity."""

from __future__ import annotations

import pytest
from llm_toolkit.self_improvement_memory import Experience, SelfImprovementMemory


def _mem() -> SelfImprovementMemory:
    return SelfImprovementMemory()


def test_default_retrieval_unchanged_and_accepts_new_kwargs() -> None:
    mem = _mem()
    a = mem.record_attempt("widen seed corpus parser", "cov", "more", "ok",
                           outcome="success")
    b = mem.record_attempt("drop null check driver", "crash", "no crash",
                           "crash", outcome="failure")
    assert mem.retrieve("widen seed corpus parser", k=1) == [a]
    assert mem.retrieve("widen seed corpus parser", k=1,
                        weighting="overlap", diversity=0.0) == [a]
    assert mem.retrieve("drop null", k=1) == [b]


def test_unknown_weighting_raises() -> None:
    with pytest.raises(ValueError):
        _mem().retrieve("x", weighting="tfidf")


def test_empty_memory_returns_empty_for_both_weightings() -> None:
    mem = _mem()
    assert mem.retrieve("anything", weighting="overlap") == []
    assert mem.retrieve("anything", weighting="idf") == []


def test_idf_downweights_ubiquitous_tokens() -> None:
    mem = _mem()
    for i in range(10):
        mem.record_attempt(f"driver fix {i}", "routine", "ok", "ok",
                           outcome="success")
    short = mem.record_attempt("driver", "t", "e", "a", outcome="success")
    specific = mem.record_attempt(
        "driver libpng png overflow chunk allocation parser stream helper routine",
        "t", "e", "a", outcome="success")
    query = "driver png overflow"
    legacy = mem.retrieve(query, k=1, weighting="overlap")
    idf = mem.retrieve(query, k=1, weighting="idf")
    assert legacy == [short]
    assert idf == [specific]


def test_idf_is_deterministic() -> None:
    mem = _mem()
    mem.record_attempt("png chunk overflow fix", "r", "e", "a")
    mem.record_attempt("png crc read", "r", "e", "a")
    mem.record_attempt("zlib inflate loop", "r", "e", "a")
    first = mem.retrieve("png overflow", k=2, weighting="idf")
    second = mem.retrieve("png overflow", k=2, weighting="idf")
    assert [id(x) for x in first] == [id(x) for x in second]


def test_diversity_suppresses_near_duplicates() -> None:
    mem = _mem()
    a = mem.record_attempt("null pointer check malloc crash", "r", "e", "a",
                           outcome="failure")
    b = mem.record_attempt("null pointer check malloc crash again", "r", "e",
                           "a", outcome="failure")
    c = mem.record_attempt("pointer guard allocation pattern fallback", "r",
                           "e", "a", outcome="success")
    query = "null pointer check malloc crash"
    pure = mem.retrieve(query, k=2, diversity=0.0)
    diverse = mem.retrieve(query, k=2, diversity=0.8)
    assert pure[0] in (a, b) and pure[1] in (a, b)
    assert diverse[0] in (a, b)
    assert diverse[1] is c


def test_diversity_zero_is_identity_to_legacy() -> None:
    mem = _mem()
    for i in range(5):
        mem.record_attempt(f"heap buffer overflow parser {i}", "r", "e", "a")
    legacy = mem.retrieve("heap buffer overflow", k=3)
    same = mem.retrieve("heap buffer overflow", k=3, diversity=0.0)
    assert legacy == same


def test_diversity_clamped_and_combined_with_idf() -> None:
    mem = _mem()
    a = mem.record_attempt("png chunk overflow read", "r", "e", "a")
    b = mem.record_attempt("png chunk overflow read duplicate", "r", "e", "a")
    c = mem.record_attempt("png zlib inflate ring buffer", "r", "e", "a")
    out = mem.retrieve("png chunk overflow", k=2, weighting="idf",
                       diversity=5.0)
    assert len(out) == 2
    assert out[0] in (a, b)
    assert out[1] is c


def test_k_larger_than_candidates_returns_available() -> None:
    mem = _mem()
    a = mem.record_attempt("png overflow", "r", "e", "a")
    assert mem.retrieve("png overflow", k=10, diversity=0.5) == [a]


def test_filters_still_apply_with_idf_and_diversity() -> None:
    mem = _mem()
    ok = mem.record_attempt("png overflow fix", "r", "e", "a",
                            outcome="success", context={"project": "libpng"})
    mem.record_attempt("png overflow fix", "r", "e", "a", outcome="failure",
                       context={"project": "libpng"})
    mem.record_attempt("png overflow fix", "r", "e", "a", outcome="success",
                       context={"project": "zlib"})
    out = mem.retrieve("png overflow", k=3, weighting="idf", diversity=0.3,
                       context_filter={"project": "libpng"},
                       outcome_filter="success")
    assert out == [ok]


def test_single_entry_no_diversity_branch() -> None:
    mem = _mem()
    a = mem.record_attempt("png overflow", "r", "e", "a")
    assert mem.retrieve("png overflow", k=3, diversity=0.9) == [a]


def test_experience_dataclass_still_roundtrips() -> None:
    exp = Experience(modification="m", rationale="r", expected_result="e",
                     actual_result="a")
    assert Experience.from_dict(exp.to_dict()).modification == "m"


def test_bm25_weighting_ranks_matching_experience_first() -> None:
    mem = _mem()
    rel = mem.record_attempt("libpng png read chunk bounds overflow", "asan",
                             "crash fixed", "no crash", outcome="success")
    mem.record_attempt("openssl x509 asn1 parser null deref", "asan",
                       "crash fixed", "still crashes", outcome="failure")
    msgs = mem.retrieve("libpng png chunk overflow", k=1, weighting="bm25")
    assert msgs == [rel]


def test_bm25_prefers_short_exact_match_over_long_padded_match() -> None:
    mem = _mem()
    short = mem.record_attempt("heap buffer overflow memcpy", "asan", "fixed",
                               "ok", outcome="success")
    mem.record_attempt(
        "heap buffer overflow memcpy " + " ".join(f"filler{i}" for i in range(60)),
        "asan", "fixed", "ok", outcome="success")
    top = mem.retrieve("heap buffer overflow memcpy", k=1, weighting="bm25")
    assert top == [short]


def test_bm25_normalised_score_is_one_for_average_length_full_match() -> None:
    mem = _mem()
    a = mem.record_attempt("alpha beta", "r", "e", "a", outcome="success")
    scores = [
        mem._score({"alpha", "beta"}, a, weighting="bm25",
                   exp_tokens={"alpha", "beta"}, avgdl=2.0)
    ]
    # length_norm = 1 for an average-length doc -> normalised score is 1.0
    assert scores[0] == pytest.approx(1.0)


def test_bm25_requires_idf_and_handles_empty_store() -> None:
    mem = _mem()
    assert mem.retrieve("anything", weighting="bm25") == []
