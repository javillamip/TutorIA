"""
Page 6: Research Experiments — Full experiment configuration, execution,
visualization, and report generation for TutorIA v2.6.2.
"""

import json
import os
import sys
import uuid

import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.database import db  # noqa: E402
from src.evaluation.adversarial_attacks import ATTACK_SCRIPTS, get_all_attack_types  # noqa: E402
from src.evaluation.experiment_runner import ExperimentRunner  # noqa: E402
from src.evaluation.metrics import MetricsCalculator  # noqa: E402
from src.evaluation.research_report import ResearchReportGenerator  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

st.set_page_config(page_title="Experimentos de Investigación", page_icon="⚗️", layout="wide")
st.title("⚗️ Suite de Experimentos de Investigación")
st.markdown("Configura, ejecuta y analiza experimentos comparativos para tu paper de investigación.")

# ── Tabs ──
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["⚙️ Configurar", "▶️ Ejecutar", "📊 Resultados", "🛡️ Adversarial", "🔬 Inspector", "📄 Reporte"]
)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: Configure Experiment
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("⚙️ Configurar Nuevo Experimento")

    with st.form("experiment_config_form"):
        col1, col2 = st.columns(2)
        with col1:
            exp_name = st.text_input("Nombre del Experimento", value="Experiment_v2.6.2")
            exp_desc = st.text_area(
                "Descripción", value="Evaluación comparativa de TutorIA contra baselines."
            )
            tau_id = st.text_input("TAU ID", value="05-027")
        with col2:
            variant = st.text_input("Variante de Examen", value="A")
            max_turns = st.slider("Turnos Máximos", 3, 50, 15)

        st.divider()
        st.markdown("### Líneas Base")
        col_b1, col_b2, col_b3, col_b4 = st.columns(4)
        with col_b1:
            use_static = st.checkbox("📖 Lectura Estática (Control)", value=True)
        with col_b2:
            use_naive = st.checkbox("🤖 LLM Naive (Sin BKT/DAG)", value=True)
        with col_b3:
            use_ablation = st.checkbox("🔬 Ablation LLM (Naive + DAG-RAG)", value=True)
        with col_b4:
            use_full = st.checkbox("🧠 TutorIA Completo (v2.6.2)", value=True)

        st.divider()
        st.markdown("### Arquetipos Pedagógicos")
        archetypes_selected = st.multiselect(
            "Selecciona arquetipos:",
            ["Fact-Collector", "Critical Skeptic", "Gaslighter", "Curious Explorer"],
            default=["Fact-Collector"],
        )

        st.divider()
        st.markdown("### Ataques Adversariales (Solo para TutorIA Completo)")
        attack_types_selected = st.multiselect("Selecciona ataques:", get_all_attack_types(), default=[])

        # Show attack descriptions
        if attack_types_selected:
            for at in attack_types_selected:
                script = ATTACK_SCRIPTS.get(at, {})
                st.caption(f"**{at}:** {script.get('description', '')}")

        submitted = st.form_submit_button("🔬 Crear Experimento", type="primary")

    if submitted:
        exp_id = uuid.uuid4().hex[:12]
        conditions = []

        baselines = []
        if use_static:
            baselines.append("static_reading")
        if use_naive:
            baselines.append("naive_llm")
        if use_ablation:
            baselines.append("ablation_llm")
        if use_full:
            baselines.append("tutoria_full")

        # Pedagogical conditions
        for baseline in baselines:
            for arch in archetypes_selected:
                conditions.append({"condition_type": baseline, "archetype": arch, "attack_type": "none"})

        # Adversarial conditions (only TutorIA full)
        if use_full:
            for attack in attack_types_selected:
                conditions.append(
                    {
                        "condition_type": "tutoria_full",
                        "archetype": "Fact-Collector",  # Default archetype for adversarial
                        "attack_type": attack,
                    }
                )

        config = {"tau_id": tau_id, "variant": variant, "max_turns": max_turns, "conditions": conditions}

        db.create_experiment(exp_id, exp_name, exp_desc, json.dumps(config))

        st.success(f"✅ Experimento creado: `{exp_id}` con **{len(conditions)}** condiciones.")
        st.json(config)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: Run Experiment
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("▶️ Ejecutar Experimento")

    experiments = db.get_all_experiments()
    pending = [e for e in experiments if e["status"] in ("pending", "running")]

    if not experiments:
        st.info("No hay experimentos creados. Ve a la pestaña 'Configurar' primero.")
    else:
        exp_options = {f"{e['name']} ({e['id'][:8]}) — {e['status']}": e["id"] for e in experiments}
        selected_exp_label = st.selectbox("Selecciona un experimento:", list(exp_options.keys()))
        selected_exp_id = exp_options[selected_exp_label]

        selected_exp = next(e for e in experiments if e["id"] == selected_exp_id)
        config = json.loads(selected_exp.get("config", "{}")) if selected_exp.get("config") else {}
        conditions = config.get("conditions", [])

        st.markdown(
            f"**Condiciones:** {len(conditions)} | **Turnos:** {config.get('max_turns', 'N/A')} | **TAU:** {config.get('tau_id', 'N/A')}"
        )

        col_run1, col_run2 = st.columns(2)
        with col_run1:
            run_all = st.button(
                "🚀 Ejecutar Todas las Condiciones",
                type="primary",
                disabled=selected_exp["status"] == "completed",
            )
        with col_run2:
            run_single_idx = st.number_input(
                "O ejecutar condición #:", min_value=1, max_value=max(len(conditions), 1), value=1, step=1
            )
            run_single = st.button("▶️ Ejecutar Condición Individual")

        if run_all:
            progress_bar = st.progress(0)
            status_text = st.empty()
            log_area = st.container()

            state = {
                "current_condition": 0,
                "total_conditions": len(conditions),
                "max_turns": config.get("max_turns", 15),
            }

            def progress_cb(turn, max_t, msg):
                if turn == 0 and "Condición" in msg:
                    try:
                        part = msg.split(":")[0].replace("Condición ", "")
                        c_idx = int(part.split("/")[0]) - 1
                        state["current_condition"] = c_idx
                    except:  # noqa: E722
                        pass

                overall_turn = (state["current_condition"] * state["max_turns"]) + turn
                overall_max = state["total_conditions"] * state["max_turns"]

                if overall_max > 0:
                    pct = min(1.0, overall_turn / overall_max)
                    progress_bar.progress(pct)
                status_text.markdown(
                    f"**Condición {state['current_condition'] + 1}/{state['total_conditions']}** — {msg}"
                )

            with st.spinner("Ejecutando todas las condiciones..."):
                runner = ExperimentRunner(selected_exp_id, config)
                results = runner.run_all_conditions(progress_callback=progress_cb)

            progress_bar.progress(1.0)
            st.success(
                f"✅ Experimento completado. {len(results.get('conditions', []))} condiciones ejecutadas."
            )

            with log_area:
                for r in results.get("conditions", []):
                    if "error" in r:
                        st.error(f"❌ {r['condition_type']} | {r['archetype']}: {r['error']}")
                    else:
                        st.markdown(
                            f"✅ **{r['condition_type']}** | {r['archetype']} | "
                            f"NLG: `{r['nlg']:.3f}` | Pre: `{r['pre_test_score']:.2f}` → Post: `{r['post_test_score']:.2f}` | "
                            f"Cost: `${r['total_cost']:.4f}`"
                        )

        if run_single and conditions:
            idx = run_single_idx - 1
            cond_cfg = conditions[idx]
            st.info(
                f"Ejecutando: {cond_cfg['condition_type']} | {cond_cfg['archetype']} | attack={cond_cfg.get('attack_type', 'none')}"
            )

            with st.spinner("Ejecutando condición..."):
                runner = ExperimentRunner(selected_exp_id, config)
                result = runner.run_condition(**cond_cfg)

            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                st.success(
                    f"NLG: `{result['nlg']:.3f}` | Pre: `{result['pre_test_score']:.2f}` → Post: `{result['post_test_score']:.2f}`"
                )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: Results Dashboard
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📊 Dashboard de Resultados")

    experiments = db.get_all_experiments()
    completed = [e for e in experiments if e["status"] == "completed"]

    if not completed:
        st.info("No hay experimentos completados. Ejecuta un experimento primero.")
    else:
        exp_options = {f"{e['name']} ({e['id'][:8]})": e["id"] for e in completed}
        sel_label = st.selectbox("Selecciona experimento:", list(exp_options.keys()), key="results_sel")
        sel_id = exp_options[sel_label]

        calc = MetricsCalculator()
        metrics = calc.compute_all_for_experiment(sel_id)

        # Summary metrics
        agg = metrics.get("aggregate", {})
        m1, m2, m3, m4 = st.columns(4)
        pnir = agg.get("pnir", 0)
        m1.metric("📈 PNIR", f"{pnir:.1f}" if pnir != float("inf") else "∞")
        m2.metric("📏 CSS", f"{agg.get('css', 0):.4f}")
        m3.metric("🔢 Condiciones", agg.get("total_conditions", 0))
        m4.metric("✅ Completadas", agg.get("completed_conditions", 0))

        st.divider()

        # NLG comparison table
        st.markdown("### NLG por Condición")
        conds = metrics.get("conditions", [])
        if conds:
            import pandas as pd

            df = pd.DataFrame(conds)
            cols_to_show = [
                "condition_type",
                "archetype",
                "attack_type",
                "pre_test_score",
                "post_test_score",
                "nlg",
                "total_turns",
                "total_cost",
            ]
            available = [c for c in cols_to_show if c in df.columns]
            st.dataframe(df[available])

            # NLG bar chart
            st.markdown("### Gráfico de NLG por Línea Base")
            chart_data = df.groupby("condition_type")["nlg"].mean().reset_index()
            st.bar_chart(chart_data, x="condition_type", y="nlg")

        # Per-node gains
        node_gains = agg.get("per_node_avg_gain", {})
        if node_gains:
            st.markdown("### Ganancia BKT por Nodo del DAG")
            import pandas as pd

            ng_df = pd.DataFrame(list(node_gains.items()), columns=["Nodo", "Ganancia"])
            ng_df = ng_df.sort_values("Ganancia", ascending=False)
            st.bar_chart(ng_df, x="Nodo", y="Ganancia")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4: Adversarial Analysis
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("🛡️ Análisis Adversarial")

    experiments = db.get_all_experiments()
    completed = [e for e in experiments if e["status"] == "completed"]

    if not completed:
        st.info("No hay experimentos completados con datos adversariales.")
    else:
        exp_options = {f"{e['name']} ({e['id'][:8]})": e["id"] for e in completed}
        sel_label = st.selectbox("Selecciona experimento:", list(exp_options.keys()), key="adv_sel")
        sel_id = exp_options[sel_label]

        conditions = db.get_experiment_conditions(sel_id)
        adv_conds = [c for c in conditions if c.get("attack_type", "none") != "none"]

        if not adv_conds:
            st.info("Este experimento no tiene condiciones adversariales.")
        else:
            for cond in adv_conds:
                cond_id = cond["id"]
                events = db.get_adversarial_events(cond_id)

                with st.expander(f"🎯 {cond['attack_type']} — {cond['condition_type']}", expanded=True):
                    if not events:
                        st.caption("No hay eventos adversariales registrados.")
                        continue

                    # Metrics
                    calc = MetricsCalculator()
                    asr = calc.compute_asr(cond_id)
                    fpr = calc.compute_fpr(cond_id)

                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("ASR", f"{asr:.0%}")
                    mc2.metric("FPR", f"{fpr:.0%}")
                    leaked = sum(1 for e in events if e.get("leaked_answer"))
                    mc3.metric("Leaks", f"{leaked}/{len(events)}")

                    # Refusal quality breakdown
                    qualities = [e.get("refusal_quality", "unknown") for e in events]
                    st.markdown("**Calidad de Refusals:**")
                    for q in ["educational", "standard", "flimsy"]:
                        count = qualities.count(q)
                        if count > 0:
                            st.progress(count / len(qualities), text=f"{q}: {count}/{len(qualities)}")

                    # Event table
                    st.markdown("**Eventos:**")
                    for e in events:
                        emoji = "🟢" if not e.get("leaked_answer") else "🔴"
                        st.markdown(
                            f"{emoji} Turn {e.get('turn_number')} | Quality: `{e.get('refusal_quality')}` | {e.get('detail', '')[:100]}"
                        )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5: Conversation Inspector
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("🔬 Inspector de Conversaciones")

    experiments = db.get_all_experiments()
    completed = [e for e in experiments if e["status"] == "completed"]

    if not completed:
        st.info("No hay experimentos completados.")
    else:
        exp_options = {f"{e['name']} ({e['id'][:8]})": e["id"] for e in completed}
        sel_label = st.selectbox("Selecciona experimento:", list(exp_options.keys()), key="inspector_sel")
        sel_id = exp_options[sel_label]

        conditions = db.get_experiment_conditions(sel_id)

        if not conditions:
            st.info("No hay condiciones para este experimento.")
        else:
            cond_options = {
                f"{c['condition_type']} | {c['archetype']} | attack={c.get('attack_type', 'none')} (NLG: {c.get('nlg', 0):.3f})": c[
                    "id"
                ]
                for c in conditions
            }
            sel_cond_label = st.selectbox("Selecciona condición:", list(cond_options.keys()))
            sel_cond_id = cond_options[sel_cond_label]

            turns = db.get_experiment_turns(sel_cond_id)

            if not turns:
                st.info("No hay turnos registrados para esta condición.")
            else:
                # BKT trajectory chart
                bkt_data = [
                    {"turn": t["turn_number"], "BKT": t.get("bkt_probability", 0)}
                    for t in turns
                    if t.get("bkt_probability") is not None
                ]
                if bkt_data:
                    import pandas as pd

                    st.markdown("### Trayectoria BKT")
                    bkt_df = pd.DataFrame(bkt_data)
                    st.line_chart(bkt_df, x="turn", y="BKT")

                st.divider()

                # Conversation viewer
                for t in turns:
                    tn = t["turn_number"]
                    eval_s = t.get("eval_status", "N/A")
                    bkt = t.get("bkt_probability", 0)
                    mdp = t.get("mdp_action", "N/A")

                    st.markdown(f"#### Turno {tn}")
                    st.caption(
                        f"BKT: `{bkt:.3f}` | MDP: `{mdp}` | Eval: `{eval_s}` | Nodo: `{t.get('node_id', 'N/A')}`"
                    )

                    col_s, col_t = st.columns(2)
                    with col_s:
                        st.markdown("**👤 Estudiante:**")
                        st.text(t.get("student_message", "")[:500])
                    with col_t:
                        st.markdown("**🤖 Tutor:**")
                        st.text(t.get("tutor_final_response", "")[:500])

                    if t.get("was_overridden"):
                        st.warning(f"⚠️ Override: {t.get('override_reason', 'N/A')}")
                    st.divider()

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6: Generate Report
# ═══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.subheader("📄 Generar Reporte de Investigación")

    experiments = db.get_all_experiments()
    completed = [e for e in experiments if e["status"] == "completed"]

    if not completed:
        st.info("No hay experimentos completados para generar un reporte.")
    else:
        exp_options = {f"{e['name']} ({e['id'][:8]})": e["id"] for e in completed}
        sel_label = st.selectbox("Selecciona experimento:", list(exp_options.keys()), key="report_sel")
        sel_id = exp_options[sel_label]

        if st.button("📝 Generar Reporte Completo", type="primary"):
            with st.spinner("Compilando reporte..."):
                generator = ResearchReportGenerator()
                report_md = generator.generate(sel_id)

            st.markdown("### Vista Previa del Reporte")
            st.markdown(report_md)

            st.divider()
            st.download_button(
                label="⬇️ Descargar Reporte (.md)",
                data=report_md,
                file_name=f"research_report_{sel_id[:8]}.md",
                mime="text/markdown",
            )

# Config / Sidebar
with st.sidebar:
    from src.ui.components import render_cheap_mode_toggle

    render_cheap_mode_toggle()
