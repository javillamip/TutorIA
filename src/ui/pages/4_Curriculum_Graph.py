import os
import sys

import streamlit as st
from streamlit_agraph import Config, Edge, Node, agraph

st.set_page_config(page_title="Curriculum Graph", page_icon="🕸️", layout="wide")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

st.title("🕸️ Educational Knowledge Graph (EKG)")

if "orchestrator" not in st.session_state:
    st.warning(
        "No hay una sesión activa de TutorIA. Por favor, ve al Chat en Vivo primero para iniciar una sesión."
    )
    st.stop()

dag_nodes = st.session_state.orchestrator.graph.nodes
bkt = st.session_state.orchestrator.bkt
active_node = st.session_state.orchestrator._get_active_node()
active_node_id = active_node["id"] if active_node else None

nodes = []
edges = []

for node_id, node_data in dag_nodes.items():
    p_l = bkt.get_mastery_prob(node_id)

    prereqs_mastered = all(bkt.get_mastery_prob(req) >= 0.85 for req in node_data.get("prereqs", []))

    if node_id == active_node_id:
        color = "#FF00FF"
        label = f"{node_id}\n🎯 ACTIVE: {p_l:.2f}"
        size = 40
        shape = "star"
    elif p_l >= 0.85:
        color = "#00E676"
        label = f"{node_id}\nMastered: {p_l:.2f}"
        size = 25
        shape = "dot"
    elif prereqs_mastered:
        color = "#FF9100"
        label = f"{node_id}\nIn-Progress: {p_l:.2f}"
        size = 25
        shape = "diamond"
    else:
        color = "#555555"
        label = f"{node_id}\nLocked"
        size = 15
        shape = "dot"

    nodes.append(Node(id=node_id, label=label, size=size, color=color, shape=shape))

    for req in node_data.get("prereqs", []):
        edges.append(Edge(source=req, target=node_id, color="#666666"))

config = Config(width="100%", height=800, directed=True, physics=False, hierarchical=True, direction="UD")
agraph(nodes=nodes, edges=edges, config=config)
