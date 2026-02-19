"""Tests for keyword-based routing rules."""

from __future__ import annotations

import pytest

from thryve.config.schema import Config, ProviderConfig, ModelConfig, RoutingConfig, RoutingRule
from thryve.context.models import Message
from thryve.routing.router import ModelRouter


def _msg(text: str) -> Message:
    return Message(role="user", content=text)


def _config_with_rules(rules: list[RoutingRule], models_by_level: dict[str, list[str]] | None = None) -> Config:
    """Build a minimal Config with the given routing rules and model declarations."""
    models_by_level = models_by_level or {
        "low": ["fast-model"],
        "medium": ["medium-model"],
        "high": ["smart-model"],
    }
    provider_models: list[str | ModelConfig] = []
    for level, model_ids in models_by_level.items():
        for mid in model_ids:
            provider_models.append(ModelConfig(id=mid, level=level))

    return Config(
        routing=RoutingConfig(auto=True, rules=rules),
        providers={"test": ProviderConfig(base_url="", models=provider_models)},
    )


class TestKeywordRuleMatching:
    def test_single_keyword_match(self):
        rules = [RoutingRule(keywords=["debug"], level="high", priority=10)]
        cfg = _config_with_rules(rules)
        router = ModelRouter(cfg)

        decision = router.select_model([_msg("help me debug this error")])
        assert decision.level == "high"
        assert "keyword" in decision.rule_hit

    def test_no_keyword_match_falls_through_to_complexity(self):
        rules = [RoutingRule(keywords=["debug"], level="high", priority=10)]
        cfg = _config_with_rules(rules)
        router = ModelRouter(cfg)

        decision = router.select_model([_msg("hello")])
        assert not (decision.rule_hit or "").startswith("keyword:")

    def test_keyword_is_case_insensitive(self):
        rules = [RoutingRule(keywords=["DEBUG"], level="high", priority=10)]
        cfg = _config_with_rules(rules)
        router = ModelRouter(cfg)

        decision = router.select_model([_msg("please Debug my code")])
        assert decision.level == "high"

    def test_first_matching_rule_by_priority(self):
        """Highest-priority rule wins when multiple rules match."""
        rules = [
            RoutingRule(keywords=["fix"], level="medium", priority=5),
            RoutingRule(keywords=["fix"], level="high", priority=10),
        ]
        cfg = _config_with_rules(rules)
        router = ModelRouter(cfg)

        decision = router.select_model([_msg("please fix this bug")])
        assert decision.level == "high"  # priority=10 wins

    def test_multi_keyword_any_match_sufficient(self):
        rules = [RoutingRule(keywords=["quick", "simple", "brief"], level="low", priority=5)]
        cfg = _config_with_rules(rules)
        router = ModelRouter(cfg)

        decision = router.select_model([_msg("quick answer please")])
        assert decision.level == "low"

    def test_no_rules_falls_through_to_complexity(self):
        cfg = _config_with_rules([])
        router = ModelRouter(cfg)

        decision = router.select_model([_msg("explain the concept")])
        assert (decision.rule_hit or "").startswith("complexity:")

    def test_length_constraint_min_not_met(self):
        """Rule with min_length is skipped when text is shorter."""
        rules = [RoutingRule(keywords=[], min_length=100, max_length=None, level="high", priority=10)]
        cfg = _config_with_rules(rules)
        router = ModelRouter(cfg)

        decision = router.select_model([_msg("short")])
        # Rule skipped; falls through to complexity (rule_hit starts with "complexity:" not "keyword:")
        assert not (decision.rule_hit or "").startswith("keyword:")

    def test_length_constraint_max_not_met(self):
        """Rule with max_length is skipped when text is longer."""
        rules = [RoutingRule(keywords=[], min_length=None, max_length=5, level="low", priority=10)]
        cfg = _config_with_rules(rules)
        router = ModelRouter(cfg)

        long_msg = "a" * 100
        decision = router.select_model([_msg(long_msg)])
        assert not (decision.rule_hit or "").startswith("keyword:")

    def test_model_selected_matches_level(self):
        """The resolved model should belong to the correct level."""
        rules = [RoutingRule(keywords=["debug"], level="high", priority=10)]
        cfg = _config_with_rules(rules)
        router = ModelRouter(cfg)

        decision = router.select_model([_msg("debug this")])
        assert decision.model_id == "smart-model"
        assert decision.provider == "test"

    def test_fallbacks_populated(self):
        """When multiple models share a level, they become fallbacks."""
        rules = [RoutingRule(keywords=["debug"], level="high", priority=10)]
        cfg = _config_with_rules(
            rules,
            models_by_level={"high": ["smart-1", "smart-2", "smart-3"]},
        )
        router = ModelRouter(cfg)

        decision = router.select_model([_msg("debug this")])
        assert len(decision.fallbacks) == 2
