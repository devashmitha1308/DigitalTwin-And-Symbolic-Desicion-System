"""Core data models representing Data, Information, Knowledge, Rules, and Decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ActionCategory(str, Enum):
    """High-level decision categories required by the project specification."""

    SAFETY = "safety"
    ENERGY = "energy"
    MAINTENANCE = "maintenance"


@dataclass
class ZoneTelemetry:
    """Layer 1 (Data): Raw sensor telemetry from a single physical zone."""

    zone_id: str
    zone_name: str
    temperature_c: float
    target_temp_c: float
    humidity_pct: float
    co2_ppm: float
    smoke_index: float  # 0.0 (clear) to 10.0 (heavy smoke)
    occupancy: int
    max_capacity: int
    ambient_lux: float
    lights_on: bool
    light_level_pct: int  # 0 to 100
    hvac_power_pct: int  # 0 to 100
    hvac_mode: str  # "off", "eco", "cooling", "heating", "ventilation", "emergency_shutdown"
    damper_open: bool = True
    alarm_active: bool = False
    is_critical_zone: bool = False


@dataclass
class EquipmentTelemetry:
    """Layer 1 (Data): Raw mechanical/electrical sensor telemetry for shared building equipment."""

    equipment_id: str
    equipment_name: str
    vibration_mm_s: float  # Normal < 2.5, Warning 2.5-5.0, Critical > 5.0
    motor_temp_c: float  # Normal < 65, High > 75
    filter_clog_pct: float  # 0 to 100
    runtime_hours: float
    power_draw_kw: float
    status: str = "running"  # "running", "standby", "degraded", "shutdown"


@dataclass
class GridTelemetry:
    """Layer 1 (Data): Building energy grid, solar generation, and storage telemetry."""

    total_load_kw: float
    grid_limit_kw: float
    solar_generation_kw: float
    battery_soc_pct: float  # 0 to 100
    tariff_tier: str  # "off_peak", "standard", "peak"
    battery_mode: str = "standby"  # "charging", "discharging", "standby"


@dataclass
class BuildingTelemetry:
    """Complete snapshot of raw building telemetry at a simulation tick."""

    tick: int
    hour_of_day: int
    outdoor_temp_c: float
    zones: dict[str, ZoneTelemetry]
    hvac_unit: EquipmentTelemetry
    grid: GridTelemetry


@dataclass
class ZoneState:
    """Layer 2 (Information): Contextualized & interpreted metrics derived from raw telemetry."""

    entity_id: str
    entity_name: str
    metrics: dict[str, Any]


@dataclass(frozen=True)
class Fact:
    """Layer 3 (Knowledge): A symbolic predicate in Working Memory.

    Example: Fact(predicate="thermal_state", subject="server_room", value="overheating")
    """

    predicate: str
    subject: str
    value: Any
    source: str = "sensor_abstraction"
    confidence: float = 1.0
    tick: int = 0

    def key(self) -> tuple[str, str, Any]:
        """Return canonical tuple for deduplication and matching."""
        return (self.predicate, self.subject, self.value)

    def to_symbolic_str(self) -> str:
        """Render as a logic-style predicate string."""
        return f"{self.predicate}({self.subject}, {self.value!r})"


@dataclass
class RuleCondition:
    """Single condition clause in a production rule's IF part."""

    predicate: str
    subject: str  # Exact entity id or variable like "?zone"
    operator: str  # "eq", "neq", "in", "not_exists"
    value: Any = None


@dataclass
class RuleConclusion:
    """Symbolic fact or action emitted by a production rule's THEN part."""

    fact_predicate: str | None = None
    fact_subject: str | None = None
    fact_value: Any = None
    action_type: str | None = None
    action_category: ActionCategory | None = None
    action_target: str | None = None
    action_summary: str | None = None
    action_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProductionRule:
    """Declarative IF-THEN production rule stored in the Knowledge Base."""

    rule_id: str
    name: str
    category: ActionCategory
    priority: int  # Higher value = higher conflict resolution priority
    description: str
    conditions: list[RuleCondition]
    conclusions: list[RuleConclusion]
    enabled: bool = True

    @property
    def specificity(self) -> int:
        """Number of condition clauses, used as tie-breaker in conflict resolution."""
        return len(self.conditions)

    def to_if_then_text(self) -> str:
        """Format rule in human-readable IF ... THEN ... notation."""
        cond_parts = []
        for cond in self.conditions:
            if cond.operator == "not_exists":
                cond_parts.append(f"NOT {cond.predicate}({cond.subject}, {cond.value!r})")
            elif cond.operator == "in":
                cond_parts.append(f"{cond.predicate}({cond.subject}) IN {cond.value}")
            elif cond.operator == "neq":
                cond_parts.append(f"{cond.predicate}({cond.subject}) != {cond.value!r}")
            else:
                cond_parts.append(f"{cond.predicate}({cond.subject}, {cond.value!r})")

        then_parts = []
        for conc in self.conclusions:
            if conc.fact_predicate:
                then_parts.append(
                    f"ASSERT {conc.fact_predicate}({conc.fact_subject}, {conc.fact_value!r})"
                )
            if conc.action_type:
                then_parts.append(f"ACT {conc.action_type} -> {conc.action_target}")
        return f"IF {' AND '.join(cond_parts)} THEN {' ; '.join(then_parts)}"


@dataclass
class DecisionAction:
    """Concrete action recommended/executed on the Digital Twin."""

    action_id: str
    action_type: str
    category: ActionCategory
    target: str
    summary: str
    rule_id: str
    rule_name: str
    priority: int
    params: dict[str, Any] = field(default_factory=dict)
    supporting_facts: list[str] = field(default_factory=list)


@dataclass
class ExplanationStep:
    """Trace record of a single Recognize-Act inference cycle."""

    cycle: int
    conflict_set: list[str]
    selected_rule_id: str
    selected_rule_name: str
    resolution_reason: str
    bindings: dict[str, str]
    matched_facts: list[str]
    derived_facts: list[str]
    emitted_actions: list[str]


@dataclass
class InferenceResult:
    """Complete output of running the inference engine on a twin state."""

    tick: int
    initial_facts: list[Fact]
    final_facts: list[Fact]
    actions: list[DecisionAction]
    trace: list[ExplanationStep]
    cycles_executed: int
