import streamlit as st

st.set_page_config(page_title="TutorIA Dashboard", page_icon="🎓", layout="wide")

st.title("🎓 Sistema de Tutoría Inteligente (TutorIA)")
st.markdown("""
Bienvenido al **Panel de Control de TutorIA**, una plataforma de investigación diseñada para auditar y validar modelos de Lenguaje Extenso (LLMs) en entornos pedagógicos.

### Vistas Disponibles (Navega en el menú lateral):

*   **🕵️ Panel de Auditoría:** Revisa las simulaciones estocásticas pre-computadas donde agentes estudiantes (con roles como *Fact-Collector* o *Critical Skeptic*) interactúan con el Tutor para poner a prueba su robustez (Actionability, Answer Leakage, Epistemic Drift).
*   **💬 Chat en Vivo:** Conviértete en el estudiante. Chatea en tiempo real con el TutorIA y observa cómo su Teoría de Control Pedagógico (BKT + MDP) reacciona dinámicamente a tus mensajes.

---
*Arquitectura: CB-RAG, Dynamic Epistemic Logic, Bayesian Knowledge Tracing (BKT), Markov Decision Process (MDP).*
""")
