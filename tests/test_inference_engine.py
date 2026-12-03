"""Tests for Forward Chaining, Conflict Resolution, and Backward Chaining Explainability."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin_system import (  # noqa: E402
    InferenceEngine,
    KnowledgeAbstractionLayer,
    KnowledgeBase,
    SmartBuildingTwin,
)


class TestInferenceEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.kb = KnowledgeBase()
        self.engine = InferenceEngine(self.kb)
        self.layer = KnowledgeAbstractionLayer()

    def test_server_fire_multi_hop_and_priority_resolution(self) -> None:
        twin = SmartBuildingTwin()
        twin.reset("server_fire")
        facts = self.layer.extract_knowledge(twin.snapshot())
        result = self.engine.forward_chain(facts, tick=0)

        # Cycle 1 should pick highest-priority fire confirmation (R_SAF_01, P=100)
        self.assertGreaterEqual(result.cycles_executed, 3)
        self.assertEqual(result.trace[0].selected_rule_id, "R_SAF_01")
        self.assertEqual(result.trace[0].bindings.get("?zone"), "server_room")

        action_pairs = {(a.action_type, a.target) for a in result.actions}
        self.assertIn(("ISOLATE_CRITICAL_ZONE", "server_room"), action_pairs)
        self.assertIn(("EMERGENCY_EVACUATION", "server_room"), action_pairs)
        # Safety guard prevents non-emergency cooling boost on fire-confirmed server_room
        self.assertNotIn(("BOOST_COOLING", "server_room"), action_pairs)

    def test_hvac_degradation_multi_hop_diagnosis_and_backward_proof(self) -> None:
        twin = SmartBuildingTwin()
        twin.reset("hvac_degradation")
        facts = self.layer.extract_knowledge(twin.snapshot())
        result = self.engine.forward_chain(facts, tick=0)

        final_keys = {f.key() for f in result.final_facts}
        self.assertIn(("fault_diagnosis", "ahu_main", "bearing_wear"), final_keys)
        self.assertIn(("maintenance_needed", "ahu_main", "urgent"), final_keys)
        self.assertIn(("maintenance_needed", "ahu_main", "filter_replacement"), final_keys)

        # Verify Backward Chaining proves the multi-hop maintenance goal
        proved, proof_lines = self.engine.backward_chain(
            "maintenance_needed", "ahu_main", "urgent", result.final_facts
        )
        self.assertTrue(proved)
        proof_text = "\n".join(proof_lines)
        self.assertIn("R_MNT_02", proof_text)
        self.assertIn("R_MNT_01", proof_text)

        # Verify unproved goal returns False cleanly
        unproved, _ = self.engine.backward_chain(
            "fire_emergency", "lobby", "confirmed", result.final_facts
        )
        self.assertFalse(unproved)

    def test_after_hours_waste_and_co2_purge(self) -> None:
        twin = SmartBuildingTwin()
        twin.reset("after_hours_waste")
        facts = self.layer.extract_knowledge(twin.snapshot())
        result = self.engine.forward_chain(facts, tick=0)

        action_pairs = {(a.action_type, a.target) for a in result.actions}
        self.assertIn(("TURN_OFF_LIGHTS", "lobby"), action_pairs)
        self.assertIn(("TURN_OFF_LIGHTS", "office_1"), action_pairs)
        self.assertIn(("SET_HVAC_ECO", "office_1"), action_pairs)
        self.assertIn(("INCREASE_VENTILATION", "conference_a"), action_pairs)


if __name__ == "__main__":
    unittest.main()
