"""CLI runner for demonstrating the Smart Building Digital Twin + Symbolic Decision System."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from twin_system import SCENARIOS, TwinDecisionOrchestrator  # noqa: E402


def run_cli(scenario_key: str, ticks: int) -> None:
    """Execute scenario and print full symbolic trace and decisions."""
    orch = TwinDecisionOrchestrator()
    snap = orch.load_scenario(scenario_key)

    print("=" * 72)
    print(f"SCENARIO: {SCENARIOS[scenario_key].label}")
    print(f"Description: {SCENARIOS[scenario_key].description}")
    print("=" * 72)

    for step_idx in range(ticks):
        if step_idx > 0:
            snap = orch.step_and_decide()

        print(f"\n--- Tick {snap.telemetry.tick} ({snap.telemetry.hour_of_day:02d}:00) ---")
        print(
            f"Grid Load: {snap.telemetry.grid.total_load_kw} kW / {snap.telemetry.grid.grid_limit_kw} kW | "
            f"Tariff: {snap.telemetry.grid.tariff_tier} | AHU: {snap.telemetry.hvac_unit.status}"
        )
        print(f"Initial Facts: {len(snap.inference.initial_facts)} | Final Facts: {len(snap.inference.final_facts)}")

        print("\nInference Trace:")
        if not snap.inference.trace:
            print("  (No rules fired)")
        for cycle in snap.inference.trace:
            print(
                f"  Cycle {cycle.cycle}: {cycle.selected_rule_id} [{cycle.selected_rule_name}] "
                f"bindings={cycle.bindings or 'global'}"
            )
            print(f"    Resolution: {cycle.resolution_reason}")
            if cycle.derived_facts:
                print(f"    Derived:    {', '.join(cycle.derived_facts)}")
            if cycle.emitted_actions:
                print(f"    Actions:    {', '.join(cycle.emitted_actions)}")

        print("\nGenerated Decisions:")
        if not snap.inference.actions:
            print("  (None)")
        for act in snap.inference.actions:
            print(f"  [{act.category.value.upper()}] {act.action_type} -> {act.target}: {act.summary}")

        if snap.actuator_logs:
            print("\nActuators Applied:")
            for log in snap.actuator_logs:
                print(f"  * {log}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Building Digital Twin + Symbolic Decision System CLI")
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        default="server_fire",
        help="Scenario preset to run",
    )
    parser.add_argument("--ticks", type=int, default=2, help="Number of simulation ticks to run")
    args = parser.parse_args()
    run_cli(args.scenario, args.ticks)


if __name__ == "__main__":
    main()
