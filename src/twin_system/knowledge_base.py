"""Declarative Knowledge Base manager for loading, validating, and editing production rules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .models import ActionCategory, ProductionRule, RuleConclusion, RuleCondition


DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "rules" / "building_rules.yaml"


class KnowledgeBase:
    """Stores and manages declarative IF-THEN production rules."""

    def __init__(self, rules_path: Path | str | None = None) -> None:
        self.rules_path = Path(rules_path) if rules_path else DEFAULT_RULES_PATH
        self.rules: list[ProductionRule] = []
        if self.rules_path.exists():
            self.load_from_yaml(self.rules_path)

    def load_from_yaml(self, path: Path | str) -> None:
        """Parse declarative production rules from a YAML file."""
        file_path = Path(path)
        raw_data = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
        raw_rules = raw_data.get("rules", [])
        self.rules = [self._parse_rule(item) for item in raw_rules]

    @staticmethod
    def _parse_rule(item: dict[str, Any]) -> ProductionRule:
        conditions = [
            RuleCondition(
                predicate=c["predicate"],
                subject=c["subject"],
                operator=c.get("operator", "eq"),
                value=c.get("value"),
            )
            for c in item.get("conditions", [])
        ]
        conclusions = [
            RuleConclusion(
                fact_predicate=conc.get("fact_predicate"),
                fact_subject=conc.get("fact_subject"),
                fact_value=conc.get("fact_value"),
                action_type=conc.get("action_type"),
                action_category=(
                    ActionCategory(conc["action_category"])
                    if conc.get("action_category")
                    else None
                ),
                action_target=conc.get("action_target"),
                action_summary=conc.get("action_summary"),
                action_params=dict(conc.get("action_params", {})),
            )
            for conc in item.get("conclusions", [])
        ]
        return ProductionRule(
            rule_id=item["rule_id"],
            name=item["name"],
            category=ActionCategory(item["category"]),
            priority=int(item["priority"]),
            description=item.get("description", ""),
            conditions=conditions,
            conclusions=conclusions,
            enabled=bool(item.get("enabled", True)),
        )

    def get_active_rules(self) -> list[ProductionRule]:
        """Return all enabled rules."""
        return [rule for rule in self.rules if rule.enabled]

    def get_rule(self, rule_id: str) -> ProductionRule | None:
        """Find a rule by ID."""
        return next((r for r in self.rules if r.rule_id == rule_id), None)

    def set_rule_enabled(self, rule_id: str, enabled: bool) -> bool:
        """Enable or disable a rule dynamically."""
        rule = self.get_rule(rule_id)
        if rule is None:
            return False
        rule.enabled = enabled
        return True

    def add_rule(self, rule: ProductionRule) -> None:
        """Add or replace a rule in the in-memory Knowledge Base."""
        self.rules = [r for r in self.rules if r.rule_id != rule.rule_id]
        self.rules.append(rule)
