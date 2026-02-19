"""Tests for complexity-based routing scoring and thresholds."""

from __future__ import annotations

import pytest

from thryve.routing.scorer import ComplexityScorer


class TestComplexityScorer:
    def _scorer(self) -> ComplexityScorer:
        return ComplexityScorer(low_threshold=0.25, high_threshold=0.60)

    def test_empty_text_is_low(self):
        s = self._scorer().score("")
        assert s.level == "low"

    def test_greeting_is_low(self):
        result = self._scorer().score("hello")
        assert result.level == "low"

    def test_long_text_increases_score(self):
        short = self._scorer().score("hello world")
        long = self._scorer().score("x " * 1500)
        assert long.score > short.score

    def test_code_block_increases_score(self):
        text_with_code = "Here is the code:\n```python\nprint('hello')\n```"
        text_plain = "Here is the code: print hello"
        cs = self._scorer()
        assert cs.score(text_with_code).score > cs.score(text_plain).score

    def test_high_complexity_keywords_boost_score(self):
        result = self._scorer().score("please debug and analyze and optimize this algorithm")
        assert result.level in ("medium", "high")

    def test_low_complexity_keywords_reduce_score(self):
        result = self._scorer().score("hello thanks")
        assert result.level == "low"

    def test_low_threshold_boundary(self):
        # With a very high low_threshold, even a "complex" text gets classified as low.
        cs = ComplexityScorer(low_threshold=1.0, high_threshold=1.1)
        result = cs.score("debug optimize analyze complex algorithm")
        assert result.level == "low"

    def test_high_threshold_boundary(self):
        # With a very low high_threshold (0), everything is high.
        cs = ComplexityScorer(low_threshold=-1.0, high_threshold=0.0)
        result = cs.score("hello")
        assert result.level == "high"

    def test_score_is_clamped_between_0_and_1(self):
        cs = self._scorer()
        for text in ["", "hello", "debug " * 100, "x " * 3000]:
            result = cs.score(text)
            assert 0.0 <= result.score <= 1.0, f"score {result.score} for text={text[:30]!r}"

    def test_reasons_populated_for_complex_text(self):
        text = (
            "Please debug the following code:\n```\nfor i in range(10):\n    print(i)\n```\n"
            "It must satisfy these constraints:\n1. Fast\n2. Memory efficient\n3. Readable"
        )
        result = self._scorer().score(text)
        assert result.reasons, "Expected at least one reason for a complex text"

    def test_multiple_code_blocks_add_more(self):
        one_block = "```\ncode\n```"
        two_blocks = "```\ncode\n```\n```\nmore\n```"
        cs = self._scorer()
        assert cs.score(two_blocks).score >= cs.score(one_block).score

    def test_constraint_keywords_increase_score(self):
        no_constraints = "write a function"
        with_constraints = "write a function that must be fast, should be readable, requires clean code"
        cs = self._scorer()
        assert cs.score(with_constraints).score > cs.score(no_constraints).score
