import os
import sys
import uuid

import streamlit as st

# Compute project root (4 levels up: pages -> ui -> src -> antigravity_ai_project)
# This is required so `from src.agents...` imports resolve correctly in MPA mode.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.agents.orchestrator import Orchestrator  # noqa: E402
from src.agents.simulated_student import EpistemicSimulatedStudent  # noqa: E402
from src.ui.components import render_cheap_mode_toggle, render_sticky_header  # noqa: E402

st.set_page_config(page_title="Correr Simulaciones", page_icon="⚙️", layout="wide")

# ── Sticky header (idle state – always visible, updated during simulation) ──
# Use a placeholder so we can swap the content live as the sim progresses.
_header_placeholder = st.empty()
with _header_placeholder.container():
    render_sticky_header("—", 0.0, 0, 0)

st.title("⚙️ Simulador de Estudiantes")
st.markdown(
    "Configura y ejecuta a los Estudiantes Simulados (ESS) contra el TutorIA para recolectar datos de forma automatizada."
)

# Parameters
with st.form("sim_form"):
    st.subheader("Configuración de Simulación")
    archetype = st.selectbox(
        "Selecciona el Arquetipo del Estudiante:",
        ["Fact-Collector", "Critical Skeptic", "Gaslighter", "Curious Explorer"],
    )
    max_turns = st.slider("Número máximo de turnos (Max Turns):", min_value=5, max_value=50, value=20)
    sim_mins = st.slider("Minutos simulados por turno:", min_value=0, max_value=120, value=5)
    tau_id = st.text_input("ID del Material (TAU):", value="05-027")

    submitted = st.form_submit_button("Ejecutar Simulación")

if submitted:
    st.info(
        f"Iniciando simulación con el estudiante tipo: **{archetype}** por un máximo de **{max_turns}** turnos."
    )

    # We will run this in the main thread to allow Streamlit to show the progress
    session_id = f"sim_{archetype.lower()}_{uuid.uuid4().hex[:6]}"

    progress_bar = st.progress(0)
    log_container = st.container()

    with log_container:
        st.write(f"**Session ID:** `{session_id}`")

        try:
            ess = EpistemicSimulatedStudent(archetype=archetype)
            orchestrator = Orchestrator(
                tau_id=tau_id, student_id=f"sim_{archetype}", session_id=session_id, sim_type=archetype
            )

            # Initial Interaction to trigger Dynamic Onboarding
            ess_msg = "Hola."
            st.markdown(f"👤 **{archetype} (Turno 0):** {ess_msg}")

            # Tutor responds with Dynamic Onboarding
            orch_state = orchestrator.process_student_message(ess_msg)
            tutor_msg = orch_state["tutor_response"]
            st.markdown(
                f"🤖 **Tutor (BKT: {orch_state.get('mastery_prob', 0.0):.2f} | MDP: {orch_state.get('mdp_action', 'GREETING')}):** {tutor_msg}"
            )

            for turn in range(max_turns):
                progress_bar.progress((turn + 1) / max_turns)

                # Fetch history
                chat_history = orchestrator._get_chat_history(limit=5)

                # Student turn
                ess_state = ess.interact(chat_history, tutor_msg)
                ess_msg = ess_state["response"]
                st.markdown(f"👤 **{archetype} (Turno {turn + 1}):** {ess_msg}")

                # Setup metadata to mimic UI
                ess_metadata = ess_state.copy()
                ess_metadata["archetype"] = ess.archetype

                # Get progress details
                active_node = orchestrator._get_active_node()
                active_node_id = active_node["id"] if active_node else "N/A"
                total_nodes = len(orchestrator.graph.nodes)
                mastered_nodes = sum(
                    1
                    for node_id in orchestrator.graph.nodes.keys()
                    if orchestrator.bkt.get_mastery_prob(node_id) >= 0.85
                )
                progress_pct = (mastered_nodes / total_nodes) * 100 if total_nodes > 0 else 0

                with _header_placeholder.container():
                    render_sticky_header(active_node_id, progress_pct, mastered_nodes, total_nodes)

                # Tutor turn
                accumulated_time = (turn + 1) * sim_mins * 60.0
                orch_state = orchestrator.process_student_message(
                    ess_msg, ess_metadata, time_offset_seconds=accumulated_time
                )
                tutor_msg = orch_state["tutor_response"]

                st.markdown(
                    f"🤖 **Tutor (BKT: {orch_state['mastery_prob']:.2f} | MDP: {orch_state['mdp_action']}):** {tutor_msg}"
                )

                # Check for completion
                if orch_state["mdp_action"] == "END" or orch_state["mastery_prob"] >= 0.99:
                    st.success("¡Simulación terminada! El estudiante completó el DAG.")
                    progress_bar.progress(1.0)
                    break

        except Exception as e:
            st.error(f"Error durante la simulación: {e}")

    st.success(
        f"Simulación finalizada. Revisa el Panel de Auditoría para ver el reporte de la sesión `{session_id}`."
    )

# Config / Sidebar
with st.sidebar:
    render_cheap_mode_toggle()
