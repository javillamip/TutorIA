import streamlit as st
import os
import sys
import uuid
import json

st.set_page_config(page_title="Chat en Vivo", page_icon="💬", layout="wide")

# Compute project root (4 levels up: pages -> ui -> src -> antigravity_ai_project)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from src.agents.orchestrator import Orchestrator
    from src.database import db
    from src.ui.components import render_sticky_header, render_cheap_mode_toggle, render_simulated_time_slider
    from src.utils.logger import get_logger
except ModuleNotFoundError as e:
    st.error(f"Fallo de importación crítico: {e}. Path del proyecto calculado: {PROJECT_ROOT}")
    st.stop()

logger = get_logger(__name__)
# ── Helper ────────────────────────────────────────────────────────────────────

def _format_ts(ts_str: str) -> str:
    """Format a DB timestamp string to a friendly display."""
    if not ts_str:
        return ""
    try:
        from datetime import datetime
        dt = datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S")
        return dt.strftime("%-d %b %Y, %H:%M")
    except Exception:
        return ts_str[:16]


def _load_session(session_id: str, tau_id: str):
    """
    Restore an Orchestrator for an existing session and rebuild the in-memory
    message list from the DB.  Called when the user selects a past session.
    """
    # Rebuild Orchestrator (new instance, same session_id so it reads same DB rows)
    orch = Orchestrator(
        tau_id=tau_id,
        student_id="human",
        session_id=session_id,
    )
    # Replay BKT state from persisted mastery_prob values
    bkt_state = db.get_session_bkt_state(session_id)
    for node_id, prob in bkt_state.items():
        orch.bkt.mastery_states[node_id] = prob

    # Rebuild UI message list from DB
    rows = db.get_session_messages(session_id)
    messages = []
    for row in rows:
        meta = None
        if row.get("metadata"):
            try:
                meta = json.loads(row["metadata"])
            except Exception:
                pass
        ui_role = "assistant" if row["role"] == "tutor" else "user"
        messages.append({"role": ui_role, "content": row["content"], "metadata": meta})

    return orch, messages


def _render_message_details(msg_role: str, metadata: dict):
    if not metadata:
        return
    
    # Render basic caption if keys exist
    mdp = metadata.get("mdp_action") or ""
    bkt_val = metadata.get("mastery_prob")
    eval_val = metadata.get("eval_correct") or "Neutral"
    
    if mdp or bkt_val is not None:
        st.caption(
            f"🧠 **BKT:** `{bkt_val}` "
            f"| 🎯 **MDP:** `{mdp}` "
            f"| ✅ **Eval:** `{eval_val}`"
        )
    
    # Tutor details
    if msg_role == "assistant":
        if "bkt_states" in metadata:
            with st.expander("📊 Estados de Maestría BKT & Olvido"):
                bkt_str = ""
                for nid, prob in metadata["bkt_states"].items():
                    tracker = metadata.get("bkt_turn_trackers", {}).get(nid, 0)
                    bkt_str += f"- **{nid}**: Probabilidad `{prob:.3f}` (Turnos sin reforzar: `{tracker}`)\n"
                st.markdown(bkt_str)
                
        if "telemetry" in metadata and metadata["telemetry"]:
            with st.expander("🧠 Telemetría LLM (Prompts & Razonamiento)"):
                for llm_name, llm_data in metadata["telemetry"].items():
                    st.markdown(f"**🔍 {llm_name.upper()}**")
                    if isinstance(llm_data, list):
                        for idx, item in enumerate(llm_data):
                            st.markdown(f"**Elemento {idx + 1}:**")
                            st.code(item.get("prompt", "N/A"), language="markdown")
                            st.json(item.get("output", {}))
                            st.divider()
                    else:
                        st.code(llm_data.get("prompt", "N/A"), language="markdown")
                        st.json(llm_data.get("output", llm_data.get("response", {})))

    # Student/User details
    elif msg_role == "user":
        if "unlocked_kg_nodes" in metadata:
            with st.expander("🧠 Memoria Simulada (KG del Estudiante)"):
                kg_str = ""
                for concept, cdata in metadata["unlocked_kg_nodes"].items():
                    conf = cdata.get("confidence", 1.0)
                    last_t = cdata.get("last_turn", 0)
                    kg_str += f"- **{concept}**: Confianza `{conf:.3f}` (Último turno activo: `{last_t}`)\n"
                st.markdown(kg_str)
        if "draft" in metadata:
            with st.expander("📝 Borrador seleccionado (pre-refinamiento)"):
                st.markdown(f"> {metadata['draft']}")
        
        new_c = metadata.get("new_concepts_learned")
        leaked_c = metadata.get("leaked_concepts_pruned")
        if new_c:
            st.caption(f"🎓 **Nuevos conceptos aprendidos:** `{new_c}`")
        if leaked_c:
            st.caption(f"⚠️ **Conceptos expertos podados:** `{leaked_c}`")


# ── Sidebar: session history ──────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 💬 Conversaciones")

    if st.button("➕ Nueva sesión", width="stretch", key="new_chat_btn"):
        # Clear session state so the main block creates a fresh session
        for key in ["orchestrator", "live_session_id", "messages"]:
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()

    past_sessions = db.get_live_sessions()

    if not past_sessions:
        st.caption("Aún no hay sesiones guardadas.")
    else:
        for sess in past_sessions:
            sid = sess["session_id"]
            ts  = _format_ts(sess.get("last_ts", ""))
            turns = sess.get("turn_count", 0)
            preview = (sess.get("preview") or "")[:60]
            label = f"**{ts}**  \n{preview}…" if preview else f"**{ts}**"

            # Highlight the active session
            is_active = st.session_state.get("live_session_id") == sid
            btn_type = "primary" if is_active else "secondary"

            if st.button(
                label,
                key=f"sess_{sid}",
                width="stretch",
                type=btn_type,
                help=f"{turns} turnos · {sid}",
            ):
                if not is_active:
                    tau_id = sess.get("tau_id", "05-027")
                    orch, msgs = _load_session(sid, tau_id)
                    st.session_state.orchestrator      = orch
                    st.session_state.live_session_id   = sid
                    st.session_state.messages          = msgs
                    st.rerun()
    
    render_cheap_mode_toggle()
    
    time_offset_seconds = render_simulated_time_slider()
    
    # Store accumulated time offset in session state so it carries over
    if "accumulated_time_offset" not in st.session_state:
        st.session_state.accumulated_time_offset = 0.0


# ── Main page ─────────────────────────────────────────────────────────────────

st.title("💬 Chat en Vivo con TutorIA")
st.markdown(
    "Interactúa con el agente. "
    "Sus decisiones pedagógicas (Cerebro del Tutor) se mostrarán en tiempo real debajo de cada respuesta."
)

# Initialize session state for live chat.
# Guard on 'orchestrator' so a partial init never leaves the page broken.
if "orchestrator" not in st.session_state:
    st.session_state.live_session_id = f"live_human_{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []
    st.session_state.orchestrator = Orchestrator(
        tau_id="05-027",
        student_id="human",
        session_id=st.session_state.live_session_id,
    )

active_node = st.session_state.orchestrator._get_active_node()
active_node_id = active_node['id'] if active_node else "N/A"

dag_nodes = st.session_state.orchestrator.graph.nodes
bkt = st.session_state.orchestrator.bkt

total_nodes    = len(dag_nodes)
mastered_nodes = sum(1 for node_id in dag_nodes.keys() if bkt.get_mastery_prob(node_id) >= 0.85)
progress_pct   = (mastered_nodes / total_nodes) * 100 if total_nodes > 0 else 0

render_sticky_header(active_node_id, progress_pct, mastered_nodes, total_nodes)

st.markdown("[🕸️ Abrir Grafo de Conocimiento](./4_Curriculum_Graph)")
st.caption(f"🆔 Sesión activa: `{st.session_state.live_session_id}`")
st.divider()

# Display existing chat history
for msg in st.session_state.messages:
    avatar = "🤖" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        _render_message_details(msg["role"], msg.get("metadata"))

# Chat input
is_completed = active_node_id == "N/A"
if is_completed:
    st.success("🎉 ¡Felicidades! Has completado y dominado todo el currículo.")
    st.info("El flujo de aprendizaje ha finalizado. Puedes revisar el Grafo de Conocimiento para ver tu progreso.")
    st.stop()

if prompt := st.chat_input("Escribe tu respuesta o pregunta al Tutor..."):
    logger.info(f"User sent message: {prompt[:100]}")
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    with st.spinner("El Tutor está analizando tu estado cognitivo..."):
        try:
            # Accumulate the time offset for this turn
            st.session_state.accumulated_time_offset += time_offset_seconds
            
            orch_state = st.session_state.orchestrator.process_student_message(
                prompt,
                time_offset_seconds=st.session_state.accumulated_time_offset
            )
            tutor_msg  = orch_state['tutor_response']
            tutor_meta = orch_state.get('metadata') or {
                "mastery_prob": orch_state['mastery_prob'],
                "mdp_action":   orch_state['mdp_action'],
                "eval_correct": orch_state['eval_correct'],
            }
            logger.info(f"Tutor response generated. BKT: {orch_state['mastery_prob']}, MDP: {orch_state['mdp_action']}")
            st.session_state.messages.append({
                "role": "assistant",
                "content": tutor_msg,
                "metadata": tutor_meta,
            })
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(tutor_msg)
                _render_message_details("assistant", tutor_meta)
            # Rerun only if successful so the error doesn't disappear
            st.rerun()
        except Exception as e:
            logger.error(f"Error in Live Chat Orchestrator flow: {e}", exc_info=True)
            st.error(f"Ocurrió un error en el Orquestador: {e}")
