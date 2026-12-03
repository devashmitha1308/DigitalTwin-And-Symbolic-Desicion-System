"""Data -> Information -> Knowledge abstraction pipeline for the Smart Building Twin."""

from __future__ import annotations

from .models import BuildingTelemetry, Fact, ZoneState


class KnowledgeAbstractionLayer:
    """Transforms raw numerical telemetry (Data) into contextual metrics (Information)
    and symbolic predicates (Knowledge) stored in Working Memory.
    """

    def extract_information(self, telemetry: BuildingTelemetry) -> dict[str, ZoneState]:
        """Layer 1 (Data) -> Layer 2 (Information): compute contextual metrics and deviations."""
        info: dict[str, ZoneState] = {}

        for zone_id, z in telemetry.zones.items():
            temp_delta = round(z.temperature_c - z.target_temp_c, 2)
            occupancy_ratio = round(z.occupancy / max(1, z.max_capacity), 2)
            estimated_lighting_kw = round((z.light_level_pct / 100.0) * 2.4 if z.lights_on else 0.0, 2)
            estimated_hvac_kw = round((z.hvac_power_pct / 100.0) * 6.5, 2)
            info[zone_id] = ZoneState(
                entity_id=zone_id,
                entity_name=z.zone_name,
                metrics={
                    "temperature_c": z.temperature_c,
                    "target_temp_c": z.target_temp_c,
                    "temp_delta_c": temp_delta,
                    "humidity_pct": z.humidity_pct,
                    "co2_ppm": z.co2_ppm,
                    "smoke_index": z.smoke_index,
                    "occupancy": z.occupancy,
                    "occupancy_ratio": occupancy_ratio,
                    "ambient_lux": z.ambient_lux,
                    "lights_on": z.lights_on,
                    "light_level_pct": z.light_level_pct,
                    "hvac_power_pct": z.hvac_power_pct,
                    "hvac_mode": z.hvac_mode,
                    "is_critical_zone": z.is_critical_zone,
                    "estimated_lighting_kw": estimated_lighting_kw,
                    "estimated_hvac_kw": estimated_hvac_kw,
                },
            )

        eq = telemetry.hvac_unit
        filter_efficiency_loss_pct = round(eq.filter_clog_pct * 0.45, 1)
        info[eq.equipment_id] = ZoneState(
            entity_id=eq.equipment_id,
            entity_name=eq.equipment_name,
            metrics={
                "vibration_mm_s": eq.vibration_mm_s,
                "motor_temp_c": eq.motor_temp_c,
                "filter_clog_pct": eq.filter_clog_pct,
                "filter_efficiency_loss_pct": filter_efficiency_loss_pct,
                "runtime_hours": eq.runtime_hours,
                "power_draw_kw": eq.power_draw_kw,
                "status": eq.status,
            },
        )

        grid = telemetry.grid
        grid_headroom_kw = round(grid.grid_limit_kw - grid.total_load_kw, 2)
        grid_utilization_pct = round((grid.total_load_kw / max(1.0, grid.grid_limit_kw)) * 100.0, 1)
        time_period = "business_hours" if 8 <= telemetry.hour_of_day <= 18 else "after_hours"
        info["building_grid"] = ZoneState(
            entity_id="building_grid",
            entity_name="Building Microgrid",
            metrics={
                "total_load_kw": grid.total_load_kw,
                "grid_limit_kw": grid.grid_limit_kw,
                "grid_headroom_kw": grid_headroom_kw,
                "grid_utilization_pct": grid_utilization_pct,
                "solar_generation_kw": grid.solar_generation_kw,
                "battery_soc_pct": grid.battery_soc_pct,
                "tariff_tier": grid.tariff_tier,
                "battery_mode": grid.battery_mode,
                "hour_of_day": telemetry.hour_of_day,
                "time_period": time_period,
                "outdoor_temp_c": telemetry.outdoor_temp_c,
            },
        )
        return info

    def extract_knowledge(
        self,
        telemetry: BuildingTelemetry,
        info: dict[str, ZoneState] | None = None,
    ) -> list[Fact]:
        """Layer 2 (Information) -> Layer 3 (Knowledge): assert grounded symbolic facts."""
        if info is None:
            info = self.extract_information(telemetry)

        tick = telemetry.tick
        facts: list[Fact] = []

        def add(predicate: str, subject: str, value: object) -> None:
            facts.append(
                Fact(
                    predicate=predicate,
                    subject=subject,
                    value=value,
                    source="sensor_abstraction",
                    confidence=1.0,
                    tick=tick,
                )
            )

        # Zone-level symbolic facts
        for zone_id, z in telemetry.zones.items():
            m = info[zone_id].metrics
            delta = m["temp_delta_c"]

            # Thermal classification
            if z.temperature_c >= 34.0 or delta >= 10.0:
                add("thermal_state", zone_id, "critical_high")
            elif delta >= 2.5:
                add("thermal_state", zone_id, "overheating")
            elif delta <= -2.0:
                add("thermal_state", zone_id, "overcooled")
            else:
                add("thermal_state", zone_id, "comfortable")

            # Smoke classification
            if z.smoke_index >= 4.0:
                add("smoke_level", zone_id, "high")
            elif z.smoke_index >= 1.5:
                add("smoke_level", zone_id, "elevated")
            else:
                add("smoke_level", zone_id, "clear")

            # Air quality (CO2)
            if z.co2_ppm >= 1300.0:
                add("air_quality", zone_id, "hazardous")
            elif z.co2_ppm >= 1000.0:
                add("air_quality", zone_id, "poor")
            else:
                add("air_quality", zone_id, "good")

            # Occupancy
            add("occupancy_status", zone_id, "occupied" if z.occupancy > 0 else "vacant")

            # Criticality & Actuators
            if z.is_critical_zone:
                add("zone_role", zone_id, "critical")
            else:
                add("zone_role", zone_id, "standard")

            add("lighting_state", zone_id, "on" if z.lights_on else "off")
            if z.lights_on and z.light_level_pct > 50 and z.ambient_lux >= 600.0:
                add("daylight_availability", zone_id, "abundant")
            else:
                add("daylight_availability", zone_id, "normal")

            add("hvac_zone_mode", zone_id, z.hvac_mode)
            if z.hvac_power_pct > 30 and z.hvac_mode not in {"off", "emergency_shutdown"}:
                add("hvac_active", zone_id, "high")

        # Equipment-level symbolic facts
        eq = telemetry.hvac_unit
        add("equipment_status", eq.equipment_id, eq.status)

        if eq.vibration_mm_s >= 7.5:
            add("vibration_level", eq.equipment_id, "critical")
        elif eq.vibration_mm_s >= 4.5:
            add("vibration_level", eq.equipment_id, "high")
        elif eq.vibration_mm_s >= 2.5:
            add("vibration_level", eq.equipment_id, "moderate")
        else:
            add("vibration_level", eq.equipment_id, "normal")

        if eq.motor_temp_c >= 90.0:
            add("motor_temp_state", eq.equipment_id, "critical")
        elif eq.motor_temp_c >= 75.0:
            add("motor_temp_state", eq.equipment_id, "high")
        else:
            add("motor_temp_state", eq.equipment_id, "normal")

        if eq.filter_clog_pct >= 75.0:
            add("filter_condition", eq.equipment_id, "clogged")
        elif eq.filter_clog_pct >= 50.0:
            add("filter_condition", eq.equipment_id, "dirty")
        else:
            add("filter_condition", eq.equipment_id, "clean")

        if eq.runtime_hours >= 3000.0:
            add("service_interval", eq.equipment_id, "overdue")

        # Building & Microgrid symbolic facts
        grid_info = info["building_grid"].metrics
        add("building_schedule", "building_grid", grid_info["time_period"])
        add("grid_tariff", "building_grid", telemetry.grid.tariff_tier)
        add("battery_mode", "building_grid", telemetry.grid.battery_mode)

        if grid_info["grid_utilization_pct"] >= 85.0:
            add("grid_load_state", "building_grid", "strained")
        elif grid_info["grid_utilization_pct"] >= 65.0:
            add("grid_load_state", "building_grid", "moderate")
        else:
            add("grid_load_state", "building_grid", "normal")

        if telemetry.grid.battery_soc_pct >= 40.0:
            add("battery_reserve", "building_grid", "sufficient")
        elif telemetry.grid.battery_soc_pct <= 30.0:
            add("battery_reserve", "building_grid", "low")
        else:
            add("battery_reserve", "building_grid", "medium")

        if telemetry.grid.solar_generation_kw >= 15.0:
            add("solar_supply", "building_grid", "surplus")
        else:
            add("solar_supply", "building_grid", "limited")

        return facts
