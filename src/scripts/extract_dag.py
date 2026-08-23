import os
import sys
import json
import sqlite3
import argparse
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.callbacks import get_openai_callback
from pydantic import BaseModel, Field
from typing import List

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.database import db
from src.utils.pricing import calculate_cost
from src.prompts.registry import get_prompt

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

class Assignment(BaseModel):
    id: str = Field(description="Un identificador único y corto para este assignment. Ej: 'ASSG_1'")
    text: str = Field(description="La descripción literal de la tarea.")

class DAGNode(BaseModel):
    id: str = Field(description="Un identificador único y corto para este nodo. Ej: 'Surgimiento_Ciudades'")
    summary: str = Field(description="Explicación fundamental del concepto.")
    deep_explanation: str = Field(description="Explicación histórica profunda, contexto sociopolítico o detalles avanzados.")
    local_context: str = Field(description="Texto verbatim exacto del documento original.")
    worked_examples: str = Field(description="Ejemplos concretos, históricos o casos de estudio resueltos que ilustren el concepto.")
    prereqs: List[str] = Field(description="Lista de IDs de nodos que DEBEN dominarse ANTES de aprender este nodo.")
    assignments: List[Assignment] = Field(description="Lista de tareas asignadas.")

class EducationalDAG(BaseModel):
    nodes: List[DAGNode] = Field(description="Lista de nodos del Grafo Acíclico Dirigido.")

def build_adjacency_list(nodes: List[DAGNode]) -> dict:
    """
    Builds an adjacency list (outgoing edges) from the nodes' prerequisites (incoming edges).
    Also runs cycle detection to guarantee a strict Directed Acyclic Graph (DAG).
    """
    graph = {node.id: [] for node in nodes}
    for node in nodes:
        for prereq in node.prereqs:
            if prereq in graph:
                graph[prereq].append(node.id)
            else:
                # If LLM hallucinates a prereq not in the list, create an empty entry for it
                graph[prereq] = [node.id]
                
    # Cycle detection using DFS
    visited = set()
    rec_stack = set()
    
    def is_cyclic(curr_node):
        visited.add(curr_node)
        rec_stack.add(curr_node)
        
        for neighbor in graph.get(curr_node, []):
            if neighbor not in visited:
                if is_cyclic(neighbor):
                    return True
            elif neighbor in rec_stack:
                return True
                
        rec_stack.remove(curr_node)
        return False
        
    for node_id in list(graph.keys()):
        if node_id not in visited:
            if is_cyclic(node_id):
                raise ValueError(f"CRITICAL ERROR: Cycle detected in DAG starting from or involving node: {node_id}")
                
    return graph

def extract_dag(tau_id: str):
    conn = db.get_connection()
    c = conn.cursor()
    c.execute('SELECT display_name FROM taus WHERE id = ?', (tau_id,))
    row = c.fetchone()
    
    if not row:
        print(f"Error: TAU {tau_id} no encontrado en 'taus'.")
        conn.close()
        return
        
    title = row[0]
    
    c.execute('SELECT content FROM taus WHERE id = ?', (tau_id,))
    row_content = c.fetchone()
    conn.close()
    
    if not row_content or not row_content[0]:
        print(f"Error: No hay contenido (content) para TAU {tau_id}.")
        return
        
    content = row_content[0]
    
    print(f"Extrayendo DAG para TAU: {title}")
    
    # Usar gpt-5.5
    from src.utils.cheap_mode import get_model_name
    llm = ChatOpenAI(model=get_model_name("gpt-5.5-pro")).with_structured_output(EducationalDAG)
    
    extract_def = get_prompt("extract_dag")
    prompt = extract_def.human_message_template.format(
        content=content
    )
    
    with get_openai_callback() as cb:
        dag = llm.invoke([
            SystemMessage(content=extract_def.system_message),
            HumanMessage(content=prompt)
        ])
        total_cost = calculate_cost(get_model_name("gpt-5.5"), cb)
    
    print(f"Extracción completada. Costo estimado: ${total_cost:.4f}")
    
    # 1. Build Adjacency List and Validate Cycles
    graph_adj = build_adjacency_list(dag.nodes)
    
    all_dependents = set()
    for deps in graph_adj.values():
        all_dependents.update(deps)
        
    root_children = [n.id for n in dag.nodes if n.id not in all_dependents]
    
    if "ROOT" not in graph_adj:
        graph_adj["ROOT"] = root_children
    
    # 2. Transform List of Nodes to Node Map
    nodes_map = {}
    nodes_map["ROOT"] = {
        "summary": "Punto de inicio del currículo.",
        "deep_explanation": "Nodo artificial para conectar el DAG.",
        "local_context": "Inicio",
        "worked_examples": "",
        "prereqs": [],
        "assignments": []
    }
    
    for n in dag.nodes:
        node_data = n.dict()
        node_id = node_data.pop("id")
        nodes_map[node_id] = node_data
        
    # 3. Add previous and next context summaries
    for node_id, node_data in nodes_map.items():
        if node_id == "ROOT": continue
        
        prereqs = node_data.get("prereqs", [])
        prev_summaries = [f"[{p}]: {nodes_map[p]['summary']}" for p in prereqs if p in nodes_map]
        
        next_nodes = graph_adj.get(node_id, [])
        next_summaries = [f"[{n_id}]: {nodes_map[n_id]['summary']}" for n_id in next_nodes if n_id in nodes_map]
                
        node_data["previous_nodes_context"] = "\n".join(prev_summaries)
        node_data["next_nodes_context"] = "\n".join(next_summaries)
        
    output = {
        "metadata": {
            "tau_id": tau_id,
            "version": "2.0",
            "extraction_cost": total_cost
        },
        "graph": graph_adj,
        "nodes": nodes_map
    }
    
    db_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'database')
    os.makedirs(db_dir, exist_ok=True)
    out_path = os.path.join(db_dir, f'dag_{tau_id}.json')
    
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
        
    print(f"DAG guardado exitosamente en: {out_path}")
    for n in dag.nodes:
        print(f" - [{n.id}] Prereqs: {n.prereqs}")

if __name__ == "__main__":
    extract_dag("05-027")
