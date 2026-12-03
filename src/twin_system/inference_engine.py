"""Forward-chaining and Backward-chaining Symbolic Inference Engine with Explainability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .knowledge_base import KnowledgeBase
from .models import (
    ActionCategory,
    DecisionAction,
    ExplanationStep,
    Fact,
    InferenceResult,
    ProductionRule,
    RuleCondition,
)


@dataclass
class _RuleActivation:
    """Candidate (rule, variable bindings, matched facts) in the conflict set."""

    rule: ProductionRule
    bindings: dict[str, str]
    matched_facts: list[Fact]

    def signature(self) -> tuple[str, tuple[tuple[str, str], ...]]:
        """Unique signature used for refraction so the same activation only fires once."""
        return (self.rule.rule_id, tuple(sorted(self.bindings.items())))


class InferenceEngine:
    """Implements the Recognize-Act Forward Chaining cycle and Backward Chaining Goal Proof."""

    def __init__(self, knowledge_base: KnowledgeBase, max_cycles: int = 50) -> None:
        self.kb = knowledge_base
        self.max_cycles = max_cycles

    def forward_chain(self, initial_facts: list[Fact], tick: int = 0) -> InferenceResult:
        """Execute forward chaining until quiescence (no new activations remain)."""
        working_memory: dict[tuple[str, str, Any], Fact] = {
            f.key(): f for f in initial_facts
        }
        fired_signatures: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        trace: list[ExplanationStep] = []
        actions: list[DecisionAction] = []
        action_counter = 0

        for cycle in range(1, self.max_cycles + 1):
            conflict_set = self._match_rules(working_memory, fired_signatures)
            if not conflict_set:
                break

            # Conflict resolution:
            # 1) Highest Priority -> 2) Highest Specificity (num conditions) -> 3) Deterministic Rule ID & subject
            conflict_set.sort(
                key=lambda act: (
                    -act.rule.priority,
                    -act.rule.specificity,
                    act.rule.rule_id,
                    tuple(sorted(act.bindings.items())),
                )
            )
            winner = conflict_set[0]
            fired_signatures.add(winner.signature())

            resolution_reason = self._format_resolution_reason(winner, conflict_set)
            derived_fact_strs: list[str] = []
            emitted_action_strs: list[str] = []

            for conc in winner.rule.conclusions:
                if conc.fact_predicate and conc.fact_subject:
                    resolved_subject = self._resolve_token(conc.fact_subject, winner.bindings)
                    new_fact = Fact(
                        predicate=conc.fact_predicate,
                        subject=resolved_subject,
                        value=conc.fact_value,
                        source=winner.rule.rule_id,
                        confidence=1.0,
                        tick=tick,
                    )
                    if new_fact.key() not in working_memory:
                        working_memory[new_fact.key()] = new_fact
                        derived_fact_strs.append(new_fact.to_symbolic_str())

                if conc.action_type and conc.action_target:
                    action_counter += 1
                    resolved_target = self._resolve_token(conc.action_target, winner.bindings)
                    action = DecisionAction(
                        action_id=f"ACT_{tick}_{action_counter:02d}",
                        action_type=conc.action_type,
                        category=conc.action_category or winner.rule.category,
                        target=resolved_target,
                        summary=conc.action_summary or winner.rule.description,
                        rule_id=winner.rule.rule_id,
                        rule_name=winner.rule.name,
                        priority=winner.rule.priority,
                        params=dict(conc.action_params),
                        supporting_facts=[f.to_symbolic_str() for f in winner.matched_facts],
                    )
                    actions.append(action)
                    emitted_action_strs.append(f"{action.action_type}({action.target})")

            trace.append(
                ExplanationStep(
                    cycle=cycle,
                    conflict_set=[
                        f"{a.rule.rule_id}({a.bindings or 'global'}) [P={a.rule.priority}, S={a.rule.specificity}]"
                        for a in conflict_set
                    ],
                    selected_rule_id=winner.rule.rule_id,
                    selected_rule_name=winner.rule.name,
                    resolution_reason=resolution_reason,
                    bindings=dict(winner.bindings),
                    matched_facts=[f.to_symbolic_str() for f in winner.matched_facts],
                    derived_facts=derived_fact_strs,
                    emitted_actions=emitted_action_strs,
                )
            )

        # Keep actions sorted by priority descending for presentation & execution
        actions.sort(key=lambda a: (-a.priority, a.action_id))
        return InferenceResult(
            tick=tick,
            initial_facts=list(initial_facts),
            final_facts=list(working_memory.values()),
            actions=actions,
            trace=trace,
            cycles_executed=len(trace),
        )

    def _match_rules(
        self,
        working_memory: dict[tuple[str, str, Any], Fact],
        fired_signatures: set[tuple[str, tuple[tuple[str, str], ...]]],
    ) -> list[_RuleActivation]:
        """Find all rule + binding combinations satisfied by Working Memory that have not fired."""
        facts = list(working_memory.values())
        activations: list[_RuleActivation] = []

        for rule in self.kb.get_active_rules():
            # Separate positive conditions (which can bind variables) from negative checks
            positive_conds = [c for c in rule.conditions if c.operator != "not_exists"]
            negative_conds = [c for c in rule.conditions if c.operator == "not_exists"]

            partial_matches: list[tuple[dict[str, str], list[Fact]]] = [({}, [])]
            for cond in positive_conds:
                next_matches: list[tuple[dict[str, str], list[Fact]]] = []
                for bindings, matched in partial_matches:
                    for fact in facts:
                        if fact.predicate != cond.predicate:
                            continue
                        new_bindings = self._unify_subject(cond.subject, fact.subject, bindings)
                        if new_bindings is None:
                            continue
                        if self._value_matches(cond, fact.value):
                            next_matches.append((new_bindings, [*matched, fact]))
                partial_matches = next_matches
                if not partial_matches:
                    break

            for bindings, matched in partial_matches:
                # Verify all negation-as-failure conditions with the bound variables
                if not all(self._check_negative(neg, bindings, facts) for neg in negative_conds):
                    continue
                activation = _RuleActivation(rule=rule, bindings=bindings, matched_facts=matched)
                if activation.signature() not in fired_signatures:
                    activations.append(activation)

        return activations

    @staticmethod
    def _unify_subject(
        pattern: str,
        fact_subject: str,
        bindings: dict[str, str],
    ) -> dict[str, str] | None:
        if pattern.startswith("?"):
            if pattern in bindings:
                return bindings if bindings[pattern] == fact_subject else None
            updated = dict(bindings)
            updated[pattern] = fact_subject
            return updated
        return bindings if pattern == fact_subject else None

    @staticmethod
    def _value_matches(cond: RuleCondition, fact_value: Any) -> bool:
        if cond.operator == "eq":
            return fact_value == cond.value
        if cond.operator == "neq":
            return fact_value != cond.value
        if cond.operator == "in":
            return isinstance(cond.value, list) and fact_value in cond.value
        return False

    @classmethod
    def _check_negative(
        cls,
        cond: RuleCondition,
        bindings: dict[str, str],
        facts: list[Fact],
    ) -> bool:
        target_subject = cls._resolve_token(cond.subject, bindings)
        for fact in facts:
            if fact.predicate == cond.predicate and fact.subject == target_subject:
                if cond.value is None or fact.value == cond.value:
                    return False
        return True

    @staticmethod
    def _resolve_token(token: str, bindings: dict[str, str]) -> str:
        return bindings.get(token, token)

    @staticmethod
    def _format_resolution_reason(
        winner: _RuleActivation,
        conflict_set: list[_RuleActivation],
    ) -> str:
        if len(conflict_set) == 1:
            return (
                f"Single eligible activation (Priority={winner.rule.priority}, "
                f"Specificity={winner.rule.specificity})."
            )
        runner_up = conflict_set[1]
        if winner.rule.priority > runner_up.rule.priority:
            return (
                f"Selected over {len(conflict_set) - 1} competing activation(s) by higher Priority "
                f"({winner.rule.priority} > {runner_up.rule.priority})."
            )
        if winner.rule.specificity > runner_up.rule.specificity:
            return (
                f"Priority tied at {winner.rule.priority}; selected by higher Specificity "
                f"({winner.rule.specificity} > {runner_up.rule.specificity} conditions)."
            )
        return (
            f"Priority ({winner.rule.priority}) and Specificity ({winner.rule.specificity}) tied; "
            f"resolved deterministically by rule order ({winner.rule.rule_id})."
        )

    def backward_chain(
        self,
        goal_predicate: str,
        goal_subject: str,
        goal_value: Any,
        working_memory_facts: list[Fact],
        visited: set[tuple[str, str, Any]] | None = None,
    ) -> tuple[bool, list[str]]:
        """Backward-chaining goal verifier & explanation generator.

        Answers: 'Can (goal_predicate, goal_subject, goal_value) be proved from current knowledge, and HOW?'
        """
        if visited is None:
            visited = set()

        goal_key = (goal_predicate, goal_subject, goal_value)
        if goal_key in visited:
            return False, [f"Cycle detected while checking {goal_predicate}({goal_subject}, {goal_value!r})"]
        visited = visited | {goal_key}

        # Check if goal is directly grounded from sensor abstraction
        for fact in working_memory_facts:
            if fact.key() == goal_key and fact.source == "sensor_abstraction":
                return True, [f"[GROUND FACT] {fact.to_symbolic_str()} (from Sensor Abstraction)"]

        # Try rules whose conclusions can establish this goal
        for rule in sorted(self.kb.get_active_rules(), key=lambda r: (-r.priority, r.rule_id)):
            for conc in rule.conclusions:
                if conc.fact_predicate != goal_predicate or conc.fact_value != goal_value:
                    continue
                if conc.fact_subject is None:
                    continue

                bindings: dict[str, str] = {}
                if conc.fact_subject.startswith("?"):
                    bindings[conc.fact_subject] = goal_subject
                elif conc.fact_subject != goal_subject:
                    continue

                subproof_lines: list[str] = []
                all_proved = True
                for cond in rule.conditions:
                    sub_subj = self._resolve_token(cond.subject, bindings)
                    if cond.operator == "not_exists":
                        exists = any(
                            f.predicate == cond.predicate
                            and f.subject == sub_subj
                            and (cond.value is None or f.value == cond.value)
                            for f in working_memory_facts
                        )
                        if exists:
                            all_proved = False
                            break
                        subproof_lines.append(
                            f"  |- [ABSENT] NOT {cond.predicate}({sub_subj}, {cond.value!r})"
                        )
                    elif cond.operator == "eq":
                        ok, child_trace = self.backward_chain(
                            cond.predicate, sub_subj, cond.value, working_memory_facts, visited
                        )
                        if not ok:
                            all_proved = False
                            break
                        subproof_lines.extend([f"  {line}" for line in child_trace])
                    else:
                        # For 'in' / 'neq', verify against working memory facts
                        matching = [
                            f
                            for f in working_memory_facts
                            if f.predicate == cond.predicate
                            and f.subject == sub_subj
                            and self._value_matches(cond, f.value)
                        ]
                        if not matching:
                            all_proved = False
                            break
                        f0 = matching[0]
                        if f0.source == "sensor_abstraction":
                            subproof_lines.append(
                                f"  |- [GROUND FACT] {f0.to_symbolic_str()} matches {cond.operator} {cond.value!r}"
                            )
                        else:
                            ok, child_trace = self.backward_chain(
                                f0.predicate, f0.subject, f0.value, working_memory_facts, visited
                            )
                            if not ok:
                                all_proved = False
                                break
                            subproof_lines.extend([f"  {line}" for line in child_trace])

                if all_proved:
                    header = (
                        f"[PROVED GOAL] {goal_predicate}({goal_subject}, {goal_value!r}) "
                        f"via {rule.rule_id} ({rule.name})"
                    )
                    return True, [header, *subproof_lines]

        # Fallback: check if fact exists in working memory from any source
        for fact in working_memory_facts:
            if fact.key() == goal_key:
                return True, [f"[FACT] {fact.to_symbolic_str()} (source={fact.source})"]

        return False, [f"[UNPROVED] {goal_predicate}({goal_subject}, {goal_value!r}) is not supported by current state."]

    def explain_action(self, action: DecisionAction, result: InferenceResult) -> list[str]:
        """Build a step-by-step HOW explanation from raw facts through rule firing for an action."""
        lines = [
            f"Decision: {action.action_type} on '{action.target}' ({action.category.value.upper()})",
            f"Rule Fired: {action.rule_id} - {action.rule_name} (Priority {action.priority})",
            f"Action Summary: {action.summary}",
            "Supporting Proof Chain:",
        ]
        step = next((s for s in result.trace if s.selected_rule_id == action.rule_id and (
            not s.bindings or action.target in s.bindings.values() or action.target in str(s.emitted_actions)
        )), None)
        if step:
            lines.append(f"  Cycle {step.cycle} Conflict Resolution: {step.resolution_reason}")
        for f_str in action.supporting_facts:
            # Parse predicate(subject, value) if possible to show backward proof
            lines.append(f"  - Premise: {f_str}")
        return lines
