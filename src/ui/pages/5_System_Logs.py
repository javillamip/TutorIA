import streamlit as st
import os

st.set_page_config(page_title="System Logs", page_icon="📜", layout="wide")

st.title("📜 System Logs")
st.markdown("Monitor internal pedagogical orchestrator events and agent errors in real-time.")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LOG_FILE = os.path.join(PROJECT_ROOT, "logs", "tutor_app.log")

if not os.path.exists(LOG_FILE):
    st.warning(f"Aún no hay logs disponibles en `{LOG_FILE}`.")
else:
    # Read the last N lines
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
        # Optional: let user choose how many lines to view
        num_lines = st.slider("Líneas a mostrar", min_value=10, max_value=500, value=100, step=10)
        
        display_lines = lines[-num_lines:] if len(lines) > num_lines else lines
        log_content = "".join(display_lines)
        
        st.code(log_content, language="log")
        
        if st.button("🔄 Refrescar Logs"):
            st.rerun()
            
    except Exception as e:
        st.error(f"Error reading log file: {e}")
