"""Orchestrates the Digital Twin, Knowledge Abstraction, Inference Engine, and Actuation loop."""

from __future__ import annotations

from dataclasses import dataclass

from .digital_twin import SmartBuildingTwin
from .inference_engine import InferenceEngine
from .knowledge_base import KnowledgeBase
from .knowledge_layer import KnowledgeAbstractionLayer
from .models import BuildingTelemetry, InferenceResult, ZoneState


@dataclass
class DecisionCycleSnapshot:
    """Full observable snapshot of a single Digital Twin + Symbolic Decision cycle."""

    telemetry: BuildingTelemetry
    information: dict[str, ZoneState]
    inference: InferenceResult
    actuator_logs: list[str]


class TwinDecisionOrchestrator:
    """Coordinates sensing -> knowledge representation -> symbolic reasoning -> actuation."""

    def __init__(
        self,
        twin: SmartBuildingTwin | None = None,
        knowledge_base: KnowledgeBase | None = None,
    ) -> None:
        self.twin = twin or SmartBuildingTwin()
        self.kb = knowledge_base or KnowledgeBase()
        self.abstraction = KnowledgeAbstractionLayer()
        self.engine = InferenceEngine(self.kb)
        self.last_snapshot: DecisionCycleSnapshot | None = None

    def evaluate_current_state(self, apply_actuators: bool = True) -> DecisionCycleSnapshot:
        """Run Data -> Info -> Knowledge -> Inference -> Actuation on current twin state."""
        telemetry = self.twin.snapshot()
        info = self.abstraction.extract_information(telemetry)
        initial_facts = self.abstraction.extract_knowledge(telemetry, info)
        inference = self.engine.forward_chain(initial_facts, tick=telemetry.tick)

        actuator_logs: list[str] = []
        if apply_actuators and inference.actions:
            actuator_logs = self.twin.apply_actions(inference.actions)

        snapshot = DecisionCycleSnapshot(
            telemetry=self.twin.snapshot(),
            information=info,
            inference=inference,
            actuator_logs=actuator_logs,
        )
        self.last_snapshot = snapshot
        return snapshot

    def step_and_decide(self) -> DecisionCycleSnapshot:
        """Advance twin physics by 1 tick, then run symbolic reasoning and actuation."""
        self.twin.step()
        return self.evaluate_current_state(apply_actuators=True)

    def load_scenario(self, scenario_key: str) -> DecisionCycleSnapshot:
        """Load a scenario preset and immediately run symbolic evaluation."""
        self.twin.reset(scenario_key)
        return self.evaluate_current_state(apply_actuators=True)
