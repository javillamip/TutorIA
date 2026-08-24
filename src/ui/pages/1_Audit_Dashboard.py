import json
import os
import sqlite3

import streamlit as st

st.set_page_config(page_title="Panel de Auditoría", page_icon="🕵️", layout="wide")

# Correct path computation (3 levels up: pages -> ui -> src -> antigravity_ai_project)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DB_PATH = os.path.join(PROJECT_ROOT, "src", "database", "tutor_v2.db")
LOG_FILE = os.path.join(PROJECT_ROOT, "logs", "tutor_app.log")


def get_connection():
    return sqlite3.connect(DB_PATH)


def get_sessions():
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        "SELECT session_id, MAX(timestamp) as max_ts FROM chat_history GROUP BY session_id ORDER BY max_ts DESC"
    )
    sessions = c.fetchall()
    conn.close()
    return sessions


def get_chat_history(session_id):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute(
        """
        SELECT id, session_id, student_id, role, content, metadata, timestamp, agent_version, sim_type, total_cost
        FROM chat_history 
        WHERE session_id = ? 
        ORDER BY timestamp ASC
    """,
        (session_id,),
    )
    rows = c.fetchall()
    conn.close()
    return rows


def get_session_info(session_id):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute(
        "SELECT student_id, tau_id, agent_version, sim_type FROM chat_history WHERE session_id = ? LIMIT 1",
        (session_id,),
    )
    row = c.fetchone()
    conn.close()
    return row


def get_node_reports(session_id):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute(
        "SELECT node_id, report_content, timestamp, total_cost FROM node_reports WHERE session_id = ? ORDER BY timestamp ASC",
        (session_id,),
    )
    rows = c.fetchall()
    conn.close()
    return rows


def get_session_logs(session_id: str, log_path: str) -> list[str]:
    """
    Extract log lines relevant to the given session_id from the log file.
    Falls back to showing all lines if session_id cannot be filtered (older sessions).
    """
    if not os.path.exists(log_path):
        return []
    try:
        with open(log_path, encoding="utf-8") as f:
            all_lines = f.readlines()
    except Exception:
        return []

    # Filter: keep lines that mention the session_id OR are generic pipeline lines
    # (BKT, MDP, Orchestrator) that fall temporally within the session turns.
    # Since logs are chronological and session_id appears in process_student_message,
    # we collect lines that mention the session or key orchestrator events.
    session_lines = [l for l in all_lines if session_id in l]  # noqa: E741

    if session_lines:
        return session_lines

    # Fallback: no direct session_id hits (older format). Return last 200 lines.
    return all_lines[-200:]


# ── UI ─────────────────────────────────────────────────────────────────────────

st.title("🕵️ Panel de Auditoría Epistémica")
st.markdown("Visualiza las conversaciones almacenadas entre el TutorIA y los Estudiantes Simulados (ESS).")

sessions = get_sessions()

if not sessions:
    st.warning("No hay sesiones en la base de datos. Ejecuta las simulaciones primero.")
else:
    st.sidebar.header("Filtros de Auditoría")
    selected_session_tuple = st.sidebar.selectbox(
        "Selecciona una Sesión:", sessions, format_func=lambda x: f"{x[0]} ({x[1]})" if x[1] else x[0]
    )
    selected_session = selected_session_tuple[0]

    session_info = get_session_info(selected_session)
    chat_data = get_chat_history(selected_session)

    if session_info:
        st.markdown(
            f"**Estudiante ID:** `{session_info['student_id']}` | **TAU ID:** `{session_info['tau_id']}`"
        )
        st.markdown(
            f"**Sim Type:** `{session_info['sim_type']}` | **Tutor Version:** `{session_info['agent_version']}`"
        )

    total_session_cost = sum([float(row["total_cost"] or 0) for row in chat_data])
    st.markdown(f"**Costo Total de Interacción:** `${total_session_cost:.4f}`")

    raw_md = f"# Reporte de Simulación: {selected_session}\n\n"

    tab1, tab2, tab3, tab4 = st.tabs(
        ["💬 Visor de Chat", "📊 Reportes por Nodo", "📋 Reporte Copiable", "📜 Logs de Sesión"]
    )

    with tab1:
        st.subheader(f"Historial de Chat: {selected_session}")
        st.divider()

        for msg in chat_data:
            role = msg["role"]
            content = msg["content"]
            meta_str = msg["metadata"]

            avatar = "🤖" if role == "tutor" else "👤"
            with st.chat_message(role, avatar=avatar):
                st.markdown(content)

                if meta_str:
                    try:
                        meta = json.loads(meta_str)
                        raw_md += f"**{role.upper()}**:\n{content}\n\n"

                        # Show basic keys in columns
                        basic_keys = {
                            k: v
                            for k, v in meta.items()
                            if k not in ["telemetry", "bkt_states", "bkt_turn_trackers", "unlocked_kg_nodes"]
                            and v is not None
                            and v != []
                            and v != ""
                        }
                        if basic_keys:
                            cols = st.columns(min(len(basic_keys), 5))
                            for i, (k, v) in enumerate(basic_keys.items()):
                                cols[i % len(cols)].caption(f"**{k}:** `{v}`")
                                raw_md += f"> **{k}**: {v}\n"

                        # Extra detailed metrics / state displays
                        if role == "tutor":
                            if "bkt_states" in meta:
                                st.markdown("##### 📊 Estados de Maestría BKT & Olvido")
                                bkt_str = ""
                                for nid, prob in meta["bkt_states"].items():
                                    tracker = meta.get("bkt_turn_trackers", {}).get(nid, 0)
                                    bkt_str += f"- **{nid}**: Probabilidad `{prob:.3f}` (Turnos sin reforzar: `{tracker}`)\n"
                                st.markdown(bkt_str)
                                raw_md += f"\n**Estados de Maestría BKT & Olvido**:\n{bkt_str}\n"

                        if role == "student":
                            if "unlocked_kg_nodes" in meta:
                                st.markdown("##### 🧠 Memoria Simulada (KG del Estudiante)")
                                kg_str = ""
                                for concept, cdata in meta["unlocked_kg_nodes"].items():
                                    conf = cdata.get("confidence", 1.0)
                                    last_t = cdata.get("last_turn", 0)
                                    kg_str += f"- **{concept}**: Confianza `{conf:.3f}` (Último turno activo: `{last_t}`)\n"
                                st.markdown(kg_str)
                                raw_md += f"\n**Memoria Simulada (KG del Estudiante)**:\n{kg_str}\n"

                            if "draft" in meta:
                                st.markdown(
                                    f"📝 **Borrador seleccionado (pre-refinamiento):**\n> {meta['draft']}"
                                )
                                raw_md += (
                                    f"\n**Borrador seleccionado (pre-refinamiento)**:\n> {meta['draft']}\n"
                                )
                            if "leaked_concepts_pruned" in meta and meta["leaked_concepts_pruned"]:
                                st.markdown(
                                    f"⚠️ **Conceptos expertos podados:** `{meta['leaked_concepts_pruned']}`"
                                )
                                raw_md += (
                                    f"\n**Conceptos expertos podados**:\n`{meta['leaked_concepts_pruned']}`\n"
                                )
                            if "new_concepts_learned" in meta and meta["new_concepts_learned"]:
                                st.markdown(
                                    f"🎓 **Nuevos conceptos aprendidos:** `{meta['new_concepts_learned']}`"
                                )
                                raw_md += (
                                    f"\n**Nuevos conceptos aprendidos**:\n`{meta['new_concepts_learned']}`\n"
                                )

                        # Deep Telemetry
                        if "telemetry" in meta:
                            st.markdown("##### 🧠 Telemetría LLM")
                            raw_md += "\n<details><summary>🧠 Telemetría Exhaustiva (Prompts & Razonamientos)</summary>\n\n"

                            for llm_name, llm_data in meta["telemetry"].items():
                                with st.expander(f"🔍 {llm_name.upper()}"):
                                    if isinstance(llm_data, list):
                                        for idx, item in enumerate(llm_data):
                                            st.markdown(f"**Elemento {idx + 1}:**")
                                            st.code(item.get("prompt", "N/A"), language="markdown")
                                            st.json(item.get("output", {}))
                                            st.divider()
                                    else:
                                        st.code(llm_data.get("prompt", "N/A"), language="markdown")
                                        st.json(llm_data.get("output", llm_data.get("response", {})))

                                raw_md += f"### {llm_name.upper()}\n"
                                if isinstance(llm_data, list):
                                    for idx, item in enumerate(llm_data):
                                        raw_md += (
                                            f"**Elemento {idx + 1}:**\n**Prompt Enviado:**\n```markdown\n"
                                        )
                                        raw_md += str(item.get("prompt", "N/A"))
                                        raw_md += "\n```\n**Output Estructurado:**\n```json\n"
                                        raw_md += json.dumps(
                                            item.get("output", {}), indent=2, ensure_ascii=False
                                        )
                                        raw_md += "\n```\n\n"
                                else:
                                    raw_md += "**Prompt Enviado:**\n```markdown\n"
                                    raw_md += str(llm_data.get("prompt", "N/A"))
                                    raw_md += "\n```\n**Output Estructurado:**\n```json\n"
                                    raw_md += json.dumps(
                                        llm_data.get("output", llm_data.get("response", {})),
                                        indent=2,
                                        ensure_ascii=False,
                                    )
                                    raw_md += "\n```\n\n"

                            raw_md += "</details>\n"

                        raw_md += "\n---\n\n"
                    except Exception:
                        raw_md += f"**{role.upper()}**:\n{content}\n\n---\n\n"
                else:
                    raw_md += f"**{role.upper()}**:\n{content}\n\n---\n\n"

                st.caption(f"{msg['timestamp']} | Costo: ${float(msg['total_cost'] or 0):.4f}")

    with tab2:
        st.subheader("Reportes Generados por Nodo")
        reports = get_node_reports(selected_session)
        if not reports:
            st.info(
                "No se han generado reportes de nodos para esta sesión todavía. Los reportes se generan al dominar un concepto y avanzar de nodo."
            )
        else:
            total_report_cost = sum([float(r["total_cost"] or 0) for r in reports])
            st.markdown(f"**Costo Total de Reportes:** `${total_report_cost:.4f}`")
            for rep in reports:
                with st.expander(
                    f"Reporte: {rep['node_id']} ({rep['timestamp']}) - Costo: ${float(rep['total_cost'] or 0):.4f}",
                    expanded=True,
                ):
                    st.markdown(rep["report_content"])

    with tab3:
        st.markdown("Copia el siguiente texto para tu tesis o reporte de investigación:")
        st.code(raw_md, language="markdown")

    with tab4:
        st.subheader(f"📜 Logs de Orquestador — Sesión: `{selected_session}`")
        st.markdown(
            "Eventos internos del pipeline (Evaluator, BKT, MDP, Planner, Generator, CB-RAG) "
            "filtrados para esta sesión. Los logs con `session_id` en el mensaje aparecen primero; "
            "si no hay match directo, se muestran las últimas líneas del archivo global."
        )

        col_left, col_right = st.columns([3, 1])
        with col_right:
            if st.button("🔄 Refrescar", key="refresh_logs"):
                st.rerun()

        session_lines = get_session_logs(selected_session, LOG_FILE)

        if not session_lines:
            if not os.path.exists(LOG_FILE):
                st.warning(
                    f"Archivo de logs no encontrado en `{LOG_FILE}`. El archivo se crea cuando el tutor procesa su primer mensaje."
                )
            else:
                st.info(
                    f"No se encontraron entradas de log para la sesión `{selected_session}`. "
                    "Esto es normal para sesiones antiguas cuya ejecución no estuvo activa con esta instancia del logger."
                )
        else:
            # Color-code by log level using simple text replacement for display
            num_lines = st.slider(
                "Líneas a mostrar", min_value=10, max_value=500, value=100, step=10, key="log_slider"
            )
            display_lines = session_lines[-num_lines:]
            log_text = "".join(display_lines)

            # Show counts
            error_count = sum(1 for l in display_lines if " - ERROR - " in l)  # noqa: E741
            warn_count = sum(1 for l in display_lines if " - WARNING - " in l)  # noqa: E741
            info_count = sum(1 for l in display_lines if " - INFO - " in l)  # noqa: E741
            debug_count = sum(1 for l in display_lines if " - DEBUG - " in l)  # noqa: E741

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🔴 ERROR", error_count)
            m2.metric("🟡 WARNING", warn_count)
            m3.metric("🟢 INFO", info_count)
            m4.metric("⚪ DEBUG", debug_count)
            st.divider()

            st.code(log_text, language="log")

            # Download button
            st.download_button(
                label="⬇️ Descargar logs de esta sesión",
                data=log_text,
                file_name=f"logs_{selected_session[:20]}.txt",
                mime="text/plain",
                key="download_logs",
            )
