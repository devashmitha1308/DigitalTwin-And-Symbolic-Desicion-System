"""Smart Building Digital Twin state model, physics-inspired simulator, and actuator layer."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from .models import (
    BuildingTelemetry,
    DecisionAction,
    EquipmentTelemetry,
    GridTelemetry,
    ZoneTelemetry,
)


@dataclass(frozen=True)
class ScenarioPreset:
    """Named simulation preset for demonstrations and testing."""

    key: str
    label: str
    description: str


SCENARIOS: dict[str, ScenarioPreset] = {
    "normal_day": ScenarioPreset(
        key="normal_day",
        label="Normal Business Day",
        description="Balanced occupancy, comfortable temperatures, standard grid tariff, healthy HVAC.",
    ),
    "heatwave_peak": ScenarioPreset(
        key="heatwave_peak",
        label="Heatwave + Peak Grid Tariff",
        description="High outdoor heat drives cooling demand during peak electricity pricing and grid strain.",
    ),
    "server_fire": ScenarioPreset(
        key="server_fire",
        label="Server Room Smoke & Thermal Emergency",
        description="Smoke spike and rapid overheating in the critical Server Room requiring immediate safety isolation.",
    ),
    "hvac_degradation": ScenarioPreset(
        key="hvac_degradation",
        label="HVAC Mechanical Degradation",
        description="Elevated vibration, motor overheating, and clogged filters triggering predictive maintenance.",
    ),
    "after_hours_waste": ScenarioPreset(
        key="after_hours_waste",
        label="After-Hours Energy Waste + High CO2",
        description="Vacant office with lights and cooling left on, while occupied conference room builds up CO2.",
    ),
}


class SmartBuildingTwin:
    """Digital Twin representing a 4-zone Smart Building with shared HVAC and Microgrid."""

    def __init__(self) -> None:
        self.telemetry: BuildingTelemetry = self._build_initial_telemetry()
        self.history: list[dict[str, float | int | str]] = []
        self.active_scenario: str = "normal_day"
        self.pending_maintenance_tickets: list[str] = []
        self._record_history()

    @staticmethod
    def _build_initial_telemetry() -> BuildingTelemetry:
        zones = {
            "lobby": ZoneTelemetry(
                zone_id="lobby",
                zone_name="Main Lobby",
                temperature_c=23.2,
                target_temp_c=23.0,
                humidity_pct=46.0,
                co2_ppm=520.0,
                smoke_index=0.1,
                occupancy=12,
                max_capacity=40,
                ambient_lux=420.0,
                lights_on=True,
                light_level_pct=70,
                hvac_power_pct=45,
                hvac_mode="cooling",
            ),
            "office_1": ZoneTelemetry(
                zone_id="office_1",
                zone_name="Office Floor 1",
                temperature_c=23.8,
                target_temp_c=23.5,
                humidity_pct=48.0,
                co2_ppm=680.0,
                smoke_index=0.1,
                occupancy=24,
                max_capacity=35,
                ambient_lux=340.0,
                lights_on=True,
                light_level_pct=85,
                hvac_power_pct=55,
                hvac_mode="cooling",
            ),
            "conference_a": ZoneTelemetry(
                zone_id="conference_a",
                zone_name="Conference Room A",
                temperature_c=24.1,
                target_temp_c=23.0,
                humidity_pct=50.0,
                co2_ppm=780.0,
                smoke_index=0.1,
                occupancy=10,
                max_capacity=16,
                ambient_lux=300.0,
                lights_on=True,
                light_level_pct=80,
                hvac_power_pct=50,
                hvac_mode="cooling",
            ),
            "server_room": ZoneTelemetry(
                zone_id="server_room",
                zone_name="Server Room",
                temperature_c=20.5,
                target_temp_c=20.0,
                humidity_pct=42.0,
                co2_ppm=450.0,
                smoke_index=0.1,
                occupancy=0,
                max_capacity=4,
                ambient_lux=180.0,
                lights_on=False,
                light_level_pct=0,
                hvac_power_pct=70,
                hvac_mode="cooling",
                is_critical_zone=True,
            ),
        }
        hvac_unit = EquipmentTelemetry(
            equipment_id="ahu_main",
            equipment_name="Central AHU & Chiller",
            vibration_mm_s=1.4,
            motor_temp_c=54.0,
            filter_clog_pct=22.0,
            runtime_hours=1120.0,
            power_draw_kw=18.5,
            status="running",
        )
        grid = GridTelemetry(
            total_load_kw=42.0,
            grid_limit_kw=70.0,
            solar_generation_kw=21.0,
            battery_soc_pct=68.0,
            tariff_tier="standard",
            battery_mode="standby",
        )
        return BuildingTelemetry(
            tick=0,
            hour_of_day=10,
            outdoor_temp_c=28.0,
            zones=zones,
            hvac_unit=hvac_unit,
            grid=grid,
        )

    def reset(self, scenario_key: str = "normal_day") -> None:
        """Reset twin to clean state and optionally apply a scenario preset."""
        self.telemetry = self._build_initial_telemetry()
        self.history.clear()
        self.pending_maintenance_tickets.clear()
        self.apply_scenario(scenario_key)

    def apply_scenario(self, scenario_key: str) -> None:
        """Apply a predefined physical scenario to the Digital Twin."""
        if scenario_key not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario_key}")

        self.telemetry = self._build_initial_telemetry()
        self.active_scenario = scenario_key
        t = self.telemetry

        if scenario_key == "normal_day":
            pass
        elif scenario_key == "heatwave_peak":
            t.hour_of_day = 15
            t.outdoor_temp_c = 40.5
            t.zones["lobby"].temperature_c = 28.4
            t.zones["lobby"].ambient_lux = 820.0
            t.zones["lobby"].hvac_power_pct = 95
            t.zones["office_1"].temperature_c = 28.8
            t.zones["office_1"].ambient_lux = 760.0
            t.zones["office_1"].hvac_power_pct = 95
            t.zones["conference_a"].temperature_c = 27.6
            t.zones["conference_a"].hvac_power_pct = 90
            t.zones["server_room"].temperature_c = 25.4
            t.zones["server_room"].hvac_power_pct = 95
            t.grid.grid_limit_kw = 50.0
            t.grid.solar_generation_kw = 24.0
            t.grid.battery_soc_pct = 74.0
            t.grid.tariff_tier = "peak"
        elif scenario_key == "server_fire":
            t.hour_of_day = 14
            t.zones["server_room"].temperature_c = 38.5
            t.zones["server_room"].smoke_index = 6.8
            t.zones["server_room"].occupancy = 1
            t.zones["office_1"].smoke_index = 1.8
            t.zones["office_1"].occupancy = 22
            t.grid.total_load_kw = 54.0
        elif scenario_key == "hvac_degradation":
            t.hour_of_day = 13
            t.outdoor_temp_c = 32.0
            t.hvac_unit.vibration_mm_s = 6.9
            t.hvac_unit.motor_temp_c = 84.5
            t.hvac_unit.filter_clog_pct = 86.0
            t.hvac_unit.runtime_hours = 3420.0
            t.hvac_unit.power_draw_kw = 31.0
            t.zones["office_1"].temperature_c = 27.2
            t.zones["office_1"].co2_ppm = 1120.0
        elif scenario_key == "after_hours_waste":
            t.hour_of_day = 21
            t.outdoor_temp_c = 24.0
            t.grid.solar_generation_kw = 0.0
            t.grid.tariff_tier = "off_peak"
            t.grid.battery_soc_pct = 26.0
            t.zones["lobby"].occupancy = 0
            t.zones["lobby"].lights_on = True
            t.zones["lobby"].light_level_pct = 90
            t.zones["lobby"].hvac_power_pct = 65
            t.zones["office_1"].occupancy = 0
            t.zones["office_1"].lights_on = True
            t.zones["office_1"].light_level_pct = 100
            t.zones["office_1"].hvac_power_pct = 75
            t.zones["office_1"].temperature_c = 21.5
            t.zones["conference_a"].occupancy = 14
            t.zones["conference_a"].co2_ppm = 1450.0
            t.zones["conference_a"].temperature_c = 26.4
            t.grid.total_load_kw = 46.0

        self._recompute_grid_load()
        self._record_history()

    def step(self) -> BuildingTelemetry:
        """Advance physical simulation by 1 tick (approx. 15 minutes) using simple thermal & air dynamics."""
        t = self.telemetry
        t.tick += 1
        if t.tick % 4 == 0:
            t.hour_of_day = (t.hour_of_day + 1) % 24

        # Outdoor solar curve (6am to 6pm)
        if 7 <= t.hour_of_day <= 18 and self.active_scenario != "server_fire":
            peak_factor = max(0.0, 1.0 - abs(t.hour_of_day - 13) / 6.0)
            t.grid.solar_generation_kw = round(6.0 + 22.0 * peak_factor, 2)
        else:
            t.grid.solar_generation_kw = 0.0

        for zone in t.zones.values():
            # Thermal drift toward outdoor temp + internal heat from occupancy & server racks
            ambient_pull = (t.outdoor_temp_c - zone.temperature_c) * 0.06
            internal_heat = zone.occupancy * 0.03 + (0.45 if zone.is_critical_zone else 0.0)
            cooling_effect = 0.0
            if zone.hvac_mode in {"cooling", "eco"} and t.hvac_unit.status != "shutdown":
                efficiency = max(0.25, 1.0 - (t.hvac_unit.filter_clog_pct / 150.0))
                cooling_effect = (zone.hvac_power_pct / 100.0) * 0.85 * efficiency
            zone.temperature_c = round(
                max(15.0, min(60.0, zone.temperature_c + ambient_pull + internal_heat - cooling_effect)),
                2,
            )

            # CO2 dynamics driven by occupancy vs ventilation
            vent_rate = 0.0
            if zone.damper_open and t.hvac_unit.status != "shutdown":
                vent_factor = 1.5 if zone.hvac_mode == "ventilation" else 0.7
                vent_rate = (zone.hvac_power_pct / 100.0) * 220.0 * vent_factor
            co2_delta = zone.occupancy * 18.0 - vent_rate - (zone.co2_ppm - 420.0) * 0.05
            zone.co2_ppm = round(max(400.0, min(3000.0, zone.co2_ppm + co2_delta)), 1)

            # Smoke clearing when damper is closed or emergency ventilation runs
            if zone.alarm_active and not zone.damper_open:
                zone.smoke_index = round(max(0.0, zone.smoke_index - 0.3), 2)

        # Equipment wear
        if t.hvac_unit.status != "shutdown":
            t.hvac_unit.runtime_hours = round(t.hvac_unit.runtime_hours + 0.25, 2)

        # Battery SoC evolution
        if t.grid.battery_mode == "charging":
            t.grid.battery_soc_pct = round(min(100.0, t.grid.battery_soc_pct + 4.5), 1)
        elif t.grid.battery_mode == "discharging":
            t.grid.battery_soc_pct = round(max(5.0, t.grid.battery_soc_pct - 5.0), 1)

        self._recompute_grid_load()
        self._record_history()
        return self.snapshot()

    def apply_actions(self, actions: list[DecisionAction]) -> list[str]:
        """Execute symbolic decision actions onto the Digital Twin actuators."""
        applied_logs: list[str] = []
        t = self.telemetry
        # Higher-priority actions (sorted first) lock zone HVAC mode for this cycle.
        hvac_locked_zones: set[str] = set()

        for action in actions:
            target = action.target
            params = action.params

            if action.action_type == "EMERGENCY_EVACUATION" and target in t.zones:
                zone = t.zones[target]
                zone.alarm_active = True
                zone.damper_open = False
                zone.hvac_mode = "emergency_shutdown"
                zone.hvac_power_pct = 0
                zone.lights_on = True
                zone.light_level_pct = 100
                hvac_locked_zones.add(target)
                applied_logs.append(f"[{zone.zone_name}] Alarm ON, damper CLOSED, emergency lighting 100%.")

            elif action.action_type == "ISOLATE_CRITICAL_ZONE" and target in t.zones:
                zone = t.zones[target]
                zone.alarm_active = True
                zone.damper_open = False
                zone.hvac_mode = "emergency_shutdown"
                zone.hvac_power_pct = 0
                hvac_locked_zones.add(target)
                applied_logs.append(f"[{zone.zone_name}] Critical zone isolated and fire suppression alerted.")

            elif action.action_type == "INCREASE_VENTILATION" and target in t.zones:
                zone = t.zones[target]
                if zone.hvac_mode != "emergency_shutdown" and target not in hvac_locked_zones:
                    zone.hvac_mode = "ventilation"
                    zone.damper_open = True
                    zone.hvac_power_pct = max(zone.hvac_power_pct, int(params.get("power_pct", 90)))
                    hvac_locked_zones.add(target)
                    applied_logs.append(f"[{zone.zone_name}] Ventilation boosted to {zone.hvac_power_pct}%.")

            elif action.action_type == "BOOST_COOLING" and target in t.zones:
                zone = t.zones[target]
                if (
                    zone.hvac_mode != "emergency_shutdown"
                    and t.hvac_unit.status != "shutdown"
                    and target not in hvac_locked_zones
                ):
                    zone.hvac_mode = "cooling"
                    zone.hvac_power_pct = max(zone.hvac_power_pct, int(params.get("power_pct", 85)))
                    hvac_locked_zones.add(target)
                    applied_logs.append(f"[{zone.zone_name}] Cooling boosted to {zone.hvac_power_pct}%.")

            elif action.action_type == "TURN_OFF_LIGHTS" and target in t.zones:
                zone = t.zones[target]
                if not zone.alarm_active:
                    zone.lights_on = False
                    zone.light_level_pct = 0
                    applied_logs.append(f"[{zone.zone_name}] Lights turned OFF (vacant zone).")

            elif action.action_type == "DIM_LIGHTS_DAYLIGHT" and target in t.zones:
                zone = t.zones[target]
                if zone.lights_on and not zone.alarm_active:
                    new_level = int(params.get("light_level_pct", 35))
                    zone.light_level_pct = min(zone.light_level_pct, new_level)
                    applied_logs.append(f"[{zone.zone_name}] Lights dimmed to {zone.light_level_pct}% (daylight harvesting).")

            elif action.action_type == "SET_HVAC_ECO" and target in t.zones:
                zone = t.zones[target]
                if (
                    zone.hvac_mode != "emergency_shutdown"
                    and not zone.is_critical_zone
                    and target not in hvac_locked_zones
                ):
                    zone.hvac_mode = "eco"
                    zone.hvac_power_pct = int(params.get("power_pct", 20))
                    hvac_locked_zones.add(target)
                    applied_logs.append(f"[{zone.zone_name}] HVAC switched to ECO ({zone.hvac_power_pct}%).")

            elif action.action_type == "DISCHARGE_BATTERY":
                if t.grid.battery_soc_pct > 15.0:
                    t.grid.battery_mode = "discharging"
                    applied_logs.append("Microgrid battery set to DISCHARGING to shave peak load.")

            elif action.action_type == "CHARGE_BATTERY":
                if t.grid.battery_soc_pct < 95.0:
                    t.grid.battery_mode = "charging"
                    applied_logs.append("Microgrid battery set to CHARGING using low-cost/surplus power.")

            elif action.action_type == "DISPATCH_MAINTENANCE":
                ticket = f"{action.target}: {action.summary}"
                if ticket not in self.pending_maintenance_tickets:
                    self.pending_maintenance_tickets.append(ticket)
                if params.get("derate_hvac"):
                    t.hvac_unit.status = "degraded"
                    for zone in t.zones.values():
                        if zone.hvac_mode not in {"emergency_shutdown", "off"}:
                            zone.hvac_power_pct = min(zone.hvac_power_pct, 50)
                applied_logs.append(f"Maintenance ticket created -> {ticket}")

            elif action.action_type == "PROTECTIVE_EQUIPMENT_SHUTDOWN":
                t.hvac_unit.status = "shutdown"
                t.hvac_unit.power_draw_kw = 0.0
                for zone in t.zones.values():
                    if not zone.is_critical_zone:
                        zone.hvac_power_pct = 0
                        zone.hvac_mode = "off"
                applied_logs.append(f"[{t.hvac_unit.equipment_name}] Protective shutdown activated.")

        self._recompute_grid_load()
        return applied_logs

    def _recompute_grid_load(self) -> None:
        """Compute building electrical demand from zones, HVAC, and battery state."""
        t = self.telemetry
        lighting_kw = sum(
            (z.light_level_pct / 100.0) * 2.4 if z.lights_on else 0.0
            for z in t.zones.values()
        )
        zone_hvac_kw = sum((z.hvac_power_pct / 100.0) * 6.5 for z in t.zones.values())
        base_plug_kw = 12.0 + sum(z.occupancy * 0.15 for z in t.zones.values())
        if t.hvac_unit.status == "shutdown":
            t.hvac_unit.power_draw_kw = 0.0
        else:
            clog_penalty = 1.0 + (t.hvac_unit.filter_clog_pct / 200.0)
            t.hvac_unit.power_draw_kw = round(zone_hvac_kw * clog_penalty, 2)

        battery_offset = 0.0
        if t.grid.battery_mode == "discharging":
            battery_offset = -10.0
        elif t.grid.battery_mode == "charging":
            battery_offset = 8.0

        gross = base_plug_kw + lighting_kw + t.hvac_unit.power_draw_kw + battery_offset
        net_grid = max(0.0, gross - (t.grid.solar_generation_kw * 0.5))
        t.grid.total_load_kw = round(net_grid, 2)

    def _record_history(self) -> None:
        t = self.telemetry
        avg_temp = sum(z.temperature_c for z in t.zones.values()) / len(t.zones)
        max_co2 = max(z.co2_ppm for z in t.zones.values())
        self.history.append(
            {
                "tick": t.tick,
                "hour": t.hour_of_day,
                "avg_temp_c": round(avg_temp, 2),
                "server_temp_c": t.zones["server_room"].temperature_c,
                "max_co2_ppm": round(max_co2, 1),
                "grid_load_kw": t.grid.total_load_kw,
                "solar_kw": t.grid.solar_generation_kw,
                "battery_soc_pct": t.grid.battery_soc_pct,
                "hvac_vibration": t.hvac_unit.vibration_mm_s,
            }
        )

    def snapshot(self) -> BuildingTelemetry:
        """Return a deep copy of current building telemetry."""
        return copy.deepcopy(self.telemetry)
