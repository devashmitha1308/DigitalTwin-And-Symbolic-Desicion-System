"""End-to-end tests for Digital Twin physics stepping and orchestrator actuation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin_system import SCENARIOS, TwinDecisionOrchestrator  # noqa: E402


class TestDigitalTwinAndOrchestrator(unittest.TestCase):
    def test_all_scenarios_run_without_error(self) -> None:
        orch = TwinDecisionOrchestrator()
        for scenario_key in SCENARIOS:
            snap = orch.load_scenario(scenario_key)
            self.assertEqual(orch.twin.active_scenario, scenario_key)
            self.assertGreater(len(snap.inference.final_facts), 0)

    def test_after_hours_actuators_update_twin_state(self) -> None:
        orch = TwinDecisionOrchestrator()
        snap = orch.load_scenario("after_hours_waste")

        # Vacant office lights should be turned off and HVAC put in eco mode
        self.assertFalse(snap.telemetry.zones["office_1"].lights_on)
        self.assertEqual(snap.telemetry.zones["office_1"].hvac_mode, "eco")
        # Conference room with hazardous CO2 should boost ventilation
        self.assertEqual(snap.telemetry.zones["conference_a"].hvac_mode, "ventilation")
        self.assertGreaterEqual(snap.telemetry.zones["conference_a"].hvac_power_pct, 95)

        # Stepping forward should lower conference room CO2 over ticks
        initial_co2 = snap.telemetry.zones["conference_a"].co2_ppm
        next_snap = orch.step_and_decide()
        self.assertLess(next_snap.telemetry.zones["conference_a"].co2_ppm, initial_co2)

    def test_heatwave_peak_shaves_load_with_battery(self) -> None:
        orch = TwinDecisionOrchestrator()
        snap = orch.load_scenario("heatwave_peak")
        self.assertEqual(snap.telemetry.grid.battery_mode, "discharging")
        self.assertLess(snap.telemetry.zones["lobby"].light_level_pct, 70)


if __name__ == "__main__":
    unittest.main()
