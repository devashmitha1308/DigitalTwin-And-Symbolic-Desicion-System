"""Interactive Streamlit Dashboard for Smart Building Digital Twin + Symbolic Decision System."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure src/ is importable when running `streamlit run app.py`
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from twin_system import (  # noqa: E402
    SCENARIOS,
    ActionCategory,
    ProductionRule,
    TwinDecisionOrchestrator,
)
from twin_system.models import RuleConclusion, RuleCondition  # noqa: E402


st.set_page_config(
    page_title="Digital Twin + Symbolic Decision System",
    page_icon="🏢",
    layout="wide",
)


def get_orchestrator() -> TwinDecisionOrchestrator:
    """Initialize or retrieve persistent session orchestrator."""
    if "orchestrator" not in st.session_state:
        orch = TwinDecisionOrchestrator()
        orch.load_scenario("normal_day")
        st.session_state.orchestrator = orch
    return st.session_state.orchestrator


def category_badge(category: ActionCategory) -> str:
    if category == ActionCategory.SAFETY:
        return "🔴 SAFETY"
    if category == ActionCategory.MAINTENANCE:
        return "🟠 MAINTENANCE"
    return "🟢 ENERGY"


def render_sidebar(orch: TwinDecisionOrchestrator) -> None:
    """Render scenario selector, simulation step controls, and live sensor overrides."""
    st.sidebar.title("Twin Control Center")

    scenario_keys = list(SCENARIOS.keys())
    current_idx = scenario_keys.index(orch.twin.active_scenario)
    selected_key = st.sidebar.selectbox(
        "Scenario Preset",
        options=scenario_keys,
        index=current_idx,
        format_func=lambda k: SCENARIOS[k].label,
    )
    st.sidebar.caption(SCENARIOS[selected_key].description)

    col_a, col_b = st.sidebar.columns(2)
    if col_a.button("Load Scenario", use_container_width=True, type="primary"):
        orch.load_scenario(selected_key)
        st.rerun()
    if col_b.button("Step +1 Tick", use_container_width=True):
        orch.step_and_decide()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("Live Sensor Injection")

    t = orch.twin.telemetry
    zone_ids = list(t.zones.keys())
    target_zone_id = st.sidebar.selectbox(
        "Select Zone",
        options=zone_ids,
        format_func=lambda zid: t.zones[zid].zone_name,
    )
    z = t.zones[target_zone_id]

    new_temp = st.sidebar.slider("Temperature (°C)", 15.0, 50.0, float(z.temperature_c), 0.5)
    new_smoke = st.sidebar.slider("Smoke Index (0–10)", 0.0, 10.0, float(z.smoke_index), 0.2)
    new_co2 = st.sidebar.slider("CO₂ (ppm)", 400.0, 2500.0, float(z.co2_ppm), 50.0)
    new_occ = st.sidebar.slider("Occupancy (people)", 0, z.max_capacity, int(z.occupancy), 1)
    new_lux = st.sidebar.slider("Ambient Daylight (lux)", 0.0, 1000.0, float(z.ambient_lux), 20.0)
    new_lights = st.sidebar.checkbox("Lights ON", value=z.lights_on)

    with st.sidebar.expander("AHU & Grid Overrides"):
        new_vib = st.slider("AHU Vibration (mm/s)", 0.5, 10.0, float(t.hvac_unit.vibration_mm_s), 0.2)
        new_mtemp = st.slider("AHU Motor Temp (°C)", 40.0, 105.0, float(t.hvac_unit.motor_temp_c), 1.0)
        new_clog = st.slider("Filter Clog (%)", 0.0, 100.0, float(t.hvac_unit.filter_clog_pct), 2.0)
        new_tariff = st.selectbox(
            "Grid Tariff Tier",
            options=["off_peak", "standard", "peak"],
            index=["off_peak", "standard", "peak"].index(t.grid.tariff_tier),
        )

    if st.sidebar.button("Apply Overrides & Reason", use_container_width=True):
        z.temperature_c = new_temp
        z.smoke_index = new_smoke
        z.co2_ppm = new_co2
        z.occupancy = new_occ
        z.ambient_lux = new_lux
        z.lights_on = new_lights
        if new_lights and z.light_level_pct == 0:
            z.light_level_pct = 80
        t.hvac_unit.vibration_mm_s = new_vib
        t.hvac_unit.motor_temp_c = new_mtemp
        t.hvac_unit.filter_clog_pct = new_clog
        t.grid.tariff_tier = new_tariff
        orch.twin._recompute_grid_load()
        orch.twin._record_history()
        orch.evaluate_current_state(apply_actuators=True)
        st.rerun()


def render_kpis(orch: TwinDecisionOrchestrator) -> None:
    snap = orch.last_snapshot
    assert snap is not None
    t = snap.telemetry
    actions = snap.inference.actions

    safety_n = sum(1 for a in actions if a.category == ActionCategory.SAFETY)
    maint_n = sum(1 for a in actions if a.category == ActionCategory.MAINTENANCE)
    energy_n = sum(1 for a in actions if a.category == ActionCategory.ENERGY)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Twin Tick / Time", f"Tick {t.tick}", f"{t.hour_of_day:02d}:00 | Out {t.outdoor_temp_c:.1f}°C")
    c2.metric(
        "Net Grid Load",
        f"{t.grid.total_load_kw:.1f} / {t.grid.grid_limit_kw:.0f} kW",
        f"Tariff: {t.grid.tariff_tier.upper()}",
    )
    c3.metric(
        "Solar & Battery",
        f"{t.grid.battery_soc_pct:.0f}% SoC",
        f"Solar {t.grid.solar_generation_kw:.1f} kW ({t.grid.battery_mode})",
    )
    c4.metric(
        "Central AHU",
        t.hvac_unit.status.upper(),
        f"Vib {t.hvac_unit.vibration_mm_s:.1f} mm/s | {t.hvac_unit.motor_temp_c:.0f}°C",
    )
    c5.metric(
        "Symbolic Decisions",
        f"{len(actions)} Active",
        f"🔴 {safety_n}  🟠 {maint_n}  🟢 {energy_n}",
    )


def render_twin_overview(orch: TwinDecisionOrchestrator) -> None:
    snap = orch.last_snapshot
    assert snap is not None
    t = snap.telemetry

    st.subheader("Live Smart Building Zones (Digital Twin State & Actuators)")
    cols = st.columns(len(t.zones))
    for col, zone in zip(cols, t.zones.values()):
        with col:
            if zone.alarm_active or zone.smoke_index >= 4.0:
                status_banner = "🔴 EMERGENCY / ALARM"
            elif zone.temperature_c - zone.target_temp_c >= 2.5 or zone.co2_ppm >= 1000:
                status_banner = "🟠 ATTENTION NEEDED"
            elif zone.hvac_mode == "eco":
                status_banner = "🔵 ECO MODE"
            else:
                status_banner = "🟢 OPTIMAL"

            with st.container(border=True):
                st.markdown(f"**{zone.zone_name}** {'*(Critical)*' if zone.is_critical_zone else ''}")
                st.caption(status_banner)
                st.write(f"🌡️ Temp: **{zone.temperature_c:.1f}°C** (Target {zone.target_temp_c:.1f}°C)")
                st.write(f"💨 CO₂: **{zone.co2_ppm:.0f} ppm** | 🔥 Smoke: **{zone.smoke_index:.1f}**")
                st.write(f"👥 Occupancy: **{zone.occupancy}/{zone.max_capacity}** | ☀️ {zone.ambient_lux:.0f} lux")
                st.divider()
                st.caption(
                    f"Actuators → HVAC: `{zone.hvac_mode}` ({zone.hvac_power_pct}%) | "
                    f"Lights: `{'ON ' + str(zone.light_level_pct) + '%' if zone.lights_on else 'OFF'}` | "
                    f"Damper: `{'OPEN' if zone.damper_open else 'CLOSED'}`"
                )

    st.divider()
    hist_df = pd.DataFrame(orch.twin.history)
    if len(hist_df) >= 1:
        ch1, ch2 = st.columns(2)
        with ch1:
            fig_temp = go.Figure()
            fig_temp.add_trace(
                go.Scatter(x=hist_df["tick"], y=hist_df["avg_temp_c"], mode="lines+markers", name="Avg Building Temp (°C)")
            )
            fig_temp.add_trace(
                go.Scatter(x=hist_df["tick"], y=hist_df["server_temp_c"], mode="lines+markers", name="Server Room Temp (°C)")
            )
            fig_temp.update_layout(title="Thermal Telemetry Over Ticks", xaxis_title="Tick", yaxis_title="°C", height=320)
            st.plotly_chart(fig_temp, use_container_width=True)

        with ch2:
            fig_grid = px.line(
                hist_df,
                x="tick",
                y=["grid_load_kw", "solar_kw"],
                markers=True,
                title="Grid Load vs Solar Generation (kW)",
            )
            fig_grid.update_layout(xaxis_title="Tick", yaxis_title="kW", height=320)
            st.plotly_chart(fig_grid, use_container_width=True)


def render_decisions_tab(orch: TwinDecisionOrchestrator) -> None:
    snap = orch.last_snapshot
    assert snap is not None
    actions = snap.inference.actions

    st.subheader("Symbolic Decisions & Explainable Justifications")
    if not actions:
        st.success("No corrective or emergency rules fired — the building is operating within normal parameters.")
    else:
        for action in actions:
            with st.container(border=True):
                header_col, meta_col = st.columns([3, 1])
                header_col.markdown(
                    f"### {category_badge(action.category)} — `{action.action_type}` on `{action.target}`"
                )
                meta_col.markdown(f"**Rule:** `{action.rule_id}`  \n**Priority:** `{action.priority}`")
                st.write(action.summary)
                with st.expander("Explain Decision (HOW & WHY Proof)"):
                    explanation_lines = orch.engine.explain_action(action, snap.inference)
                    st.code("\n".join(explanation_lines), language="text")

    if snap.actuator_logs:
        st.subheader("Digital Twin Actuator Execution Log")
        for log in snap.actuator_logs:
            st.info(log)

    if orch.twin.pending_maintenance_tickets:
        st.subheader("Open Maintenance Dispatch Queue")
        for ticket in orch.twin.pending_maintenance_tickets:
            st.warning(ticket)


def render_dik_tab(orch: TwinDecisionOrchestrator) -> None:
    snap = orch.last_snapshot
    assert snap is not None

    st.subheader("Syllabus Demonstration: Data → Information → Symbolic Knowledge")
    st.caption(
        "Raw sensor telemetry (Data) is contextualized against setpoints & limits (Information), "
        "then mapped into symbolic predicates (Knowledge) inside Working Memory."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 1. Raw Data (Telemetry)")
        zone_rows = [
            {
                "Zone": z.zone_name,
                "Temp (°C)": z.temperature_c,
                "CO₂ (ppm)": z.co2_ppm,
                "Smoke": z.smoke_index,
                "Occupancy": z.occupancy,
            }
            for z in snap.telemetry.zones.values()
        ]
        st.dataframe(pd.DataFrame(zone_rows), use_container_width=True, hide_index=True)
        eq = snap.telemetry.hvac_unit
        st.json(
            {
                "ahu_vibration_mm_s": eq.vibration_mm_s,
                "ahu_motor_temp_c": eq.motor_temp_c,
                "ahu_filter_clog_pct": eq.filter_clog_pct,
                "grid_load_kw": snap.telemetry.grid.total_load_kw,
                "tariff_tier": snap.telemetry.grid.tariff_tier,
            }
        )

    with col2:
        st.markdown("#### 2. Contextual Information")
        info_rows = []
        for entity_id, z_info in snap.information.items():
            if entity_id in snap.telemetry.zones:
                info_rows.append(
                    {
                        "Zone": z_info.entity_name,
                        "Temp Δ": f"{z_info.metrics['temp_delta_c']:+.1f}°C",
                        "Occ Ratio": f"{z_info.metrics['occupancy_ratio']*100:.0f}%",
                        "Est HVAC kW": z_info.metrics["estimated_hvac_kw"],
                    }
                )
        st.dataframe(pd.DataFrame(info_rows), use_container_width=True, hide_index=True)
        grid_m = snap.information["building_grid"].metrics
        ahu_m = snap.information["ahu_main"].metrics
        st.json(
            {
                "grid_utilization_pct": grid_m["grid_utilization_pct"],
                "grid_headroom_kw": grid_m["grid_headroom_kw"],
                "time_period": grid_m["time_period"],
                "ahu_filter_efficiency_loss_pct": ahu_m["filter_efficiency_loss_pct"],
            }
        )

    with col3:
        st.markdown("#### 3. Symbolic Knowledge (Working Memory)")
        fact_rows = [
            {
                "Symbolic Predicate": f.to_symbolic_str(),
                "Source": "Sensor" if f.source == "sensor_abstraction" else f"Inferred ({f.source})",
            }
            for f in snap.inference.final_facts
        ]
        st.dataframe(pd.DataFrame(fact_rows), use_container_width=True, hide_index=True, height=430)


def render_inference_tab(orch: TwinDecisionOrchestrator) -> None:
    snap = orch.last_snapshot
    assert snap is not None

    st.subheader("Forward Chaining Recognize–Act Trace & Conflict Resolution")
    if not snap.inference.trace:
        st.info("0 inference cycles executed — no production rules matched the current Working Memory.")
    else:
        for step in snap.inference.trace:
            with st.container(border=True):
                st.markdown(
                    f"**Cycle {step.cycle}:** Selected **`{step.selected_rule_id}` — {step.selected_rule_name}** "
                    f"(Bindings: `{step.bindings or 'global'}`)"
                )
                st.caption(f"Conflict Resolution: {step.resolution_reason}")
                c1, c2 = st.columns(2)
                c1.markdown("**Conflict Set Candidates:**")
                c1.code("\n".join(step.conflict_set), language="text")
                c2.markdown("**Matched Premises & Outputs:**")
                output_lines = [f"MATCHED: {m}" for m in step.matched_facts]
                output_lines.extend([f"DERIVED: {d}" for d in step.derived_facts])
                output_lines.extend([f"ACTION:  {a}" for a in step.emitted_actions])
                c2.code("\n".join(output_lines), language="text")

    st.divider()
    st.subheader("Backward Chaining Goal Query ('Prove / Ask Why')")
    st.caption("Select or enter a symbolic goal to trace whether it can be proved from Working Memory and rules.")

    preset_goals = [
        ("fire_emergency", "server_room", "confirmed"),
        ("safety_response", "server_room", "isolated"),
        ("fault_diagnosis", "ahu_main", "bearing_wear"),
        ("maintenance_needed", "ahu_main", "urgent"),
        ("energy_waste", "office_1", "lighting"),
        ("grid_strategy", "building_grid", "peak_shaving"),
    ]
    g_col1, g_col2, g_col3, g_col4 = st.columns([2, 1.5, 1.5, 1.5])
    preset_choice = g_col1.selectbox(
        "Sample Goal",
        options=["Custom"] + [f"{p}({s}, {v})" for p, s, v in preset_goals],
    )
    if preset_choice != "Custom":
        idx = [f"{p}({s}, {v})" for p, s, v in preset_goals].index(preset_choice)
        def_p, def_s, def_v = preset_goals[idx]
    else:
        def_p, def_s, def_v = "fire_emergency", "server_room", "confirmed"

    q_pred = g_col2.text_input("Predicate", value=def_p)
    q_subj = g_col3.text_input("Subject", value=def_s)
    q_val = g_col4.text_input("Value", value=str(def_v))

    if st.button("Prove Goal via Backward Chaining"):
        proved, proof_lines = orch.engine.backward_chain(
            q_pred.strip(), q_subj.strip(), q_val.strip(), snap.inference.final_facts
        )
        if proved:
            st.success("Goal PROVED from Knowledge Base & Sensor Facts!")
        else:
            st.error("Goal could NOT be proved in the current building state.")
        st.code("\n".join(proof_lines), language="text")


def render_kb_tab(orch: TwinDecisionOrchestrator) -> None:
    st.subheader("Declarative Production Rule Knowledge Base")
    st.caption(
        "Inspect all IF–THEN rules, enable/disable individual rules dynamically, "
        "or add a new symbolic rule without touching engine code (Acquisitional Efficiency)."
    )

    cat_filter = st.multiselect(
        "Filter by Category",
        options=["safety", "maintenance", "energy"],
        default=["safety", "maintenance", "energy"],
    )

    for rule in sorted(orch.kb.rules, key=lambda r: (-r.priority, r.rule_id)):
        if rule.category.value not in cat_filter:
            continue
        with st.container(border=True):
            c1, c2, c3 = st.columns([4, 1, 1])
            c1.markdown(f"**`{rule.rule_id}` — {rule.name}** ({category_badge(rule.category)})")
            c2.markdown(f"Priority: **{rule.priority}** | Conds: **{rule.specificity}**")
            toggled = c3.checkbox("Enabled", value=rule.enabled, key=f"toggle_{rule.rule_id}")
            if toggled != rule.enabled:
                orch.kb.set_rule_enabled(rule.rule_id, toggled)
                orch.evaluate_current_state(apply_actuators=True)
                st.rerun()
            st.caption(rule.description)
            st.code(rule.to_if_then_text(), language="text")

    st.divider()
    with st.expander("Add Custom Symbolic Rule Live"):
        with st.form("add_rule_form"):
            r_id = st.text_input("Rule ID", value="R_CUSTOM_01")
            r_name = st.text_input("Rule Name", value="Custom Zone Comfort Rule")
            r_cat = st.selectbox("Category", options=["energy", "maintenance", "safety"])
            r_prio = st.number_input("Priority", min_value=1, max_value=100, value=62)
            r_pred = st.text_input("IF Predicate", value="thermal_state")
            r_subj = st.text_input("IF Subject (or ?zone)", value="?zone")
            r_val = st.text_input("IF Value", value="overcooled")
            r_act = st.text_input("THEN Action Type", value="SET_HVAC_ECO")
            r_sum = st.text_input("Action Summary", value="Zone is overcooled; switch HVAC to ECO mode.")
            submitted = st.form_submit_button("Add Rule & Re-Evaluate")
            if submitted:
                new_rule = ProductionRule(
                    rule_id=r_id.strip(),
                    name=r_name.strip(),
                    category=ActionCategory(r_cat),
                    priority=int(r_prio),
                    description=r_sum.strip(),
                    conditions=[
                        RuleCondition(
                            predicate=r_pred.strip(),
                            subject=r_subj.strip(),
                            operator="eq",
                            value=r_val.strip(),
                        )
                    ],
                    conclusions=[
                        RuleConclusion(
                            action_type=r_act.strip(),
                            action_category=ActionCategory(r_cat),
                            action_target=r_subj.strip(),
                            action_summary=r_sum.strip(),
                            action_params={"power_pct": 20},
                        )
                    ],
                )
                orch.kb.add_rule(new_rule)
                orch.evaluate_current_state(apply_actuators=True)
                st.success(f"Added rule {new_rule.rule_id} and re-evaluated twin state.")
                st.rerun()


def main() -> None:
    st.title("🏢 Smart Building Digital Twin + Symbolic Decision System")
    st.caption(
        "Demonstrating Knowledge Representation, Production Rule Systems, Forward & Backward Chaining, "
        "Conflict Resolution, and Explainable AI Decisions."
    )

    orch = get_orchestrator()
    render_sidebar(orch)
    render_kpis(orch)

    tab_twin, tab_decisions, tab_dik, tab_infer, tab_kb = st.tabs(
        [
            "1. Digital Twin",
            "2. Decisions & Explanations",
            "3. Data → Info → Knowledge",
            "4. Inference & Backward Chaining",
            "5. Knowledge Base",
        ]
    )

    with tab_twin:
        render_twin_overview(orch)
    with tab_decisions:
        render_decisions_tab(orch)
    with tab_dik:
        render_dik_tab(orch)
    with tab_infer:
        render_inference_tab(orch)
    with tab_kb:
        render_kb_tab(orch)


if __name__ == "__main__":
    main()
