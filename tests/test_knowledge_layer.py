"""Tests for Data -> Information -> Symbolic Knowledge abstraction layer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin_system import KnowledgeAbstractionLayer, SmartBuildingTwin  # noqa: E402


class TestKnowledgeAbstractionLayer(unittest.TestCase):
    def setUp(self) -> None:
        self.twin = SmartBuildingTwin()
        self.layer = KnowledgeAbstractionLayer()

    def test_normal_day_extracts_information_and_grounded_facts(self) -> None:
        telemetry = self.twin.snapshot()
        info = self.layer.extract_information(telemetry)
        facts = self.layer.extract_knowledge(telemetry, info)

        self.assertIn("server_room", info)
        self.assertIn("building_grid", info)
        self.assertAlmostEqual(info["server_room"].metrics["temp_delta_c"], 0.5, places=2)

        fact_keys = {f.key() for f in facts}
        self.assertIn(("thermal_state", "server_room", "comfortable"), fact_keys)
        self.assertIn(("zone_role", "server_room", "critical"), fact_keys)
        self.assertIn(("occupancy_status", "office_1", "occupied"), fact_keys)
        self.assertIn(("occupancy_status", "server_room", "vacant"), fact_keys)

    def test_server_fire_abstraction_flags_critical_heat_and_high_smoke(self) -> None:
        self.twin.reset("server_fire")
        telemetry = self.twin.snapshot()
        facts = self.layer.extract_knowledge(telemetry)
        fact_keys = {f.key() for f in facts}

        self.assertIn(("smoke_level", "server_room", "high"), fact_keys)
        self.assertIn(("thermal_state", "server_room", "critical_high"), fact_keys)
        self.assertIn(("smoke_level", "office_1", "elevated"), fact_keys)


if __name__ == "__main__":
    unittest.main()
