# Smart Building Digital Twin + Symbolic Decision System

**Project Title 8** — A modular Python Digital Twin and Symbolic AI Decision System for a 4-zone Smart Building (Main Lobby, Office Floor 1, Conference Room A, Server Room) with a shared Central AHU/Chiller and Solar + Battery Microgrid.

## Features & Syllabus Mapping

| Syllabus Topic | Implementation in This Project | File |
|---|---|---|
| **Digital Twin** | 4-zone thermal, CO₂, smoke, occupancy, lighting, HVAC, and microgrid physics simulator + actuator loop | [`src/twin_system/digital_twin.py`](src/twin_system/digital_twin.py) |
| **Data, Information & Knowledge** | Layer 1 (`BuildingTelemetry`) → Layer 2 (`ZoneState` contextual deltas/utilization) → Layer 3 (`Fact` symbolic predicates) | [`src/twin_system/knowledge_layer.py`](src/twin_system/knowledge_layer.py) |
| **Knowledge Representation Requirements** | Structured predicate triples `predicate(subject, value)` with source/confidence metadata and declarative rule schema | [`src/twin_system/models.py`](src/twin_system/models.py) |
| **Production Rule System & Knowledge Base** | Human-readable YAML `IF–THEN` rules covering Safety, Maintenance, and Energy decisions (editable live in UI) | [`rules/building_rules.yaml`](rules/building_rules.yaml), [`src/twin_system/knowledge_base.py`](src/twin_system/knowledge_base.py) |
| **Inference Engine** | Forward-chaining Recognize–Act loop with variable unification, conflict resolution (Priority → Specificity → Rule ID), refraction, plus Backward-chaining Goal Proof | [`src/twin_system/inference_engine.py`](src/twin_system/inference_engine.py) |
| **Explainability** | Step-by-step conflict resolution logs, `HOW` explanation chains for actions, and recursive `WHY/PROVE` backward proofs | [`src/twin_system/inference_engine.py`](src/twin_system/inference_engine.py), [`app.py`](app.py) |

## Quick Start

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Interactive Dashboard**:
   ```bash
   streamlit run app.py
   ```

3. **Run a CLI Scenario Demo**:
   ```bash
   python main.py --scenario server_fire --ticks 2
   python main.py --scenario heatwave_peak --ticks 2
   python main.py --scenario hvac_degradation --ticks 2
   python main.py --scenario after_hours_waste --ticks 2
   ```

4. **Run Unit Tests**:
   ```bash
   python -m unittest discover -s tests -v
   ```

## Built-in Demo Scenarios

- **Normal Business Day**: Baseline healthy building operation.
- **Heatwave + Peak Grid Tariff**: High outdoor temperature and grid strain trigger battery peak shaving, daylight harvesting, and cooling boosts.
- **Server Room Smoke & Thermal Emergency**: Demonstrates multi-hop chaining (`smoke_level` + `thermal_state` → `fire_emergency` → critical zone isolation + adjacent evacuation/smoke purge) overriding energy rules.
- **HVAC Mechanical Degradation**: High vibration + motor heat diagnoses `bearing_wear` and dispatches urgent maintenance with AHU capacity derating.
- **After-Hours Energy Waste + High CO₂**: Turns off lights and sets ECO HVAC in vacant rooms while boosting ventilation in an occupied high-CO₂ conference room.
