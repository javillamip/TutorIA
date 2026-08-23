import streamlit as st
import re


def _format_node_id(node_id: str) -> str:
    """
    Convert a snake_case node ID to a human-readable label.
    e.g.  'Contexto_Leccion_05_027'  →  'Contexto Lección 05 027'
    Strips trailing numeric TAU codes and title-cases each word.
    """
    if not node_id or node_id in ("—", "N/A"):
        return node_id

    # Replace underscores with spaces
    label = node_id.replace("_", " ")

    # Apply basic accent restoration for common Spanish words
    accents = {
        "Leccion":  "Lección",
        "Evaluacion": "Evaluación",
        "Introduccion": "Introducción",
        "Conclusion": "Conclusión",
        "Contexto": "Contexto",
        "Resumen": "Resumen",
        "Pregunta": "Pregunta",
        "Ejercicio": "Ejercicio",
    }
    for plain, accented in accents.items():
        label = re.sub(rf"\b{plain}\b", accented, label, flags=re.IGNORECASE)

    # Title-case (preserves already-accented chars)
    label = " ".join(w.capitalize() for w in label.split())
    return label


def _dynamic_font_size(text: str) -> str:
    """
    Return a CSS font-size value that scales down for longer node names
    so they fit without overflowing the header.
    """
    n = len(text)
    if n <= 20:
        return "0.82em"
    if n <= 35:
        return "0.72em"
    if n <= 50:
        return "0.62em"
    return "0.54em"


def render_sticky_header(active_node_id: str, progress_pct: float,
                         mastered_nodes: int, total_nodes: int) -> None:
    """
    Render a compact sticky progress bar fixed just below Streamlit's
    own top toolbar (top: 58px).

    Design decisions:
    - top: 58px  → sits below Streamlit's native 58px header, never hidden.
    - Compact height (44px) keeps it unobtrusive.
    - Progress bar is constrained to max-width: 260px so it doesn't
      stretch across the full panel — feels more like a pill indicator.
    - Topic text wraps up to 2 lines, font scales with length, and
      underscores are converted to readable words.
    - left: 0/right: 0 with CSS-var sidebar padding so it adapts to
      sidebar-open/collapsed states automatically.
    """
    display_node = _format_node_id(active_node_id)
    font_size    = _dynamic_font_size(display_node)

    html_str = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    /* ── Sticky progress header ────────────────────────────────────────── */
    .custom-sticky-header {{
        position: fixed;
        top: 58px;
        left: 0;
        right: 0;
        height: 44px;
        z-index: 99998;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 0 1rem 0 calc(var(--sidebar-width, 18rem) + 1rem);
        background: rgba(14, 17, 23, 0.88);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border-bottom: 1px solid rgba(255,255,255,0.07);
        box-shadow: 0 2px 10px rgba(0,0,0,0.4);
        pointer-events: none;
        font-family: 'Inter', system-ui, sans-serif;
    }}

    @media (max-width: 768px) {{
        .custom-sticky-header {{
            padding-left: 3.5rem;
        }}
    }}

    .header-content {{
        display: flex;
        width: 100%;
        max-width: 820px;
        align-items: center;
        gap: 1.4rem;
    }}

    /* ── Topic pill ── */
    .topic-block {{
        flex-shrink: 0;
        max-width: 200px;
        min-width: 80px;
    }}
    .topic-label {{
        font-size: 0.52em;
        color: #777;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        line-height: 1;
        margin-bottom: 2px;
    }}
    .topic-text {{
        font-size: {font_size};
        color: #c77dff;
        font-weight: 600;
        line-height: 1.25;
        word-break: break-word;
        white-space: normal;
        overflow-wrap: anywhere;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }}

    /* ── Progress bar ── */
    .progress-container {{
        display: flex;
        flex-direction: column;
        justify-content: center;
        width: 220px;        /* fixed, compact width */
        flex-shrink: 0;
    }}
    .progress-meta {{
        display: flex;
        justify-content: space-between;
        margin-bottom: 3px;
        line-height: 1;
    }}
    .progress-bar-bg {{
        background-color: #242424;
        border-radius: 6px;
        height: 5px;
        width: 100%;
        overflow: hidden;
    }}
    .progress-bar-fill {{
        background: linear-gradient(90deg, #00e676, #00bcd4);
        height: 5px;
        border-radius: 6px;
        width: {progress_pct:.1f}%;
        transition: width 0.65s cubic-bezier(.4,0,.2,1);
        min-width: {2 if progress_pct > 0 else 0}px;
    }}
    .pct-text {{
        font-size: 0.6em;
        color: #999;
    }}
    .prog-label {{
        font-size: 0.52em;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }}

    /* Push page content below our header */
    section.main > div:first-child {{
        padding-top: 52px !important;
    }}
    </style>
    <div class="custom-sticky-header">
        <div class="header-content">
            <div class="topic-block">
                <div class="topic-label">Tema activo</div>
                <div class="topic-text">🎯 {display_node}</div>
            </div>
            <div class="progress-container">
                <div class="progress-meta">
                    <span class="prog-label">Progreso</span>
                    <span class="pct-text">{progress_pct:.1f}% · {mastered_nodes}/{total_nodes}</span>
                </div>
                <div class="progress-bar-bg">
                    <div class="progress-bar-fill"></div>
                </div>
            </div>
        </div>
    </div>
    """
    st.markdown(html_str, unsafe_allow_html=True)


def render_cheap_mode_toggle():
    """
    Renders a clean and visually premium toggle for Cheap Mode in the Streamlit sidebar.
    Persists the selection to disk using the cheap_mode utility.
    """
    from src.utils.cheap_mode import is_cheap_mode, set_cheap_mode
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Configuración del Tutor")
    
    # Check current state
    current_state = is_cheap_mode()
    
    # Render toggle
    cheap_mode_enabled = st.sidebar.toggle(
        "Cheap Mode 🪙",
        value=current_state,
        help="Activa el uso de modelos más económicos (gpt-5.4-mini/nano) para reducir costos durante pruebas y depuración."
    )
    
    # If state changed, update
    if cheap_mode_enabled != current_state:
        set_cheap_mode(cheap_mode_enabled)
        st.sidebar.success(
            f"Cheap Mode {'activado' if cheap_mode_enabled else 'desactivado'}. Recarga para aplicar."
        )
        st.rerun()

def render_simulated_time_slider():
    """
    Renders a slider in the sidebar to simulate time passing (in minutes) per turn
    for decay testing purposes.
    Returns the time offset in seconds.
    """
    st.sidebar.markdown("---")
    st.sidebar.subheader("⏳ Simulación de Tiempo")
    
    if "simulated_time_minutes" not in st.session_state:
        st.session_state.simulated_time_minutes = 0.0
        
    minutes = st.sidebar.number_input(
        "Minutos transcurridos por turno:",
        min_value=0.0,
        max_value=100000.0,
        value=st.session_state.simulated_time_minutes,
        step=5.0,
        help="Añade este tiempo (en minutos) al reloj interno en cada turno para probar la decadencia BKT."
    )
    
    st.session_state.simulated_time_minutes = minutes
    return minutes * 60.0
