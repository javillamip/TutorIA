import json
import os
import networkx as nx
import matplotlib.pyplot as plt

def generate_plot():
    dag_path = 'src/database/dag_05-027.json'
    with open(dag_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    graph_data = data.get('graph', {})
    nodes_data = data.get('nodes', [])
    
    # Map node id to a shorter label or just use the id if it's already short
    labels = {}
    if isinstance(nodes_data, list):
        for n in nodes_data:
            labels[n['id']] = n['id']
    else:
        for node_id in nodes_data:
            labels[node_id] = node_id

    G = nx.DiGraph()
    
    for node, children in graph_data.items():
        G.add_node(node)
        for child in children:
            G.add_edge(node, child)
            
    # Try using graphviz layout if available, otherwise fallback to spring layout or something else
    try:
        from networkx.drawing.nx_pydot import graphviz_layout
        pos = graphviz_layout(G, prog='dot')
    except ImportError:
        # fallback to a basic layered layout or spring layout
        pos = nx.spring_layout(G, seed=42)
        
    plt.figure(figsize=(16, 12))
    
    nx.draw(G, pos, 
            labels=labels, 
            with_labels=True, 
            node_size=3000, 
            node_color='lightblue', 
            font_size=10, 
            font_weight='bold', 
            arrows=True, 
            arrowsize=20, 
            edge_color='gray')
            
    plt.title('Curriculum DAG: 05-027', fontsize=20)
    plt.tight_layout()
    
    out_path = 'docs/curriculum_dag.png'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved DAG plot to {out_path}")

if __name__ == '__main__':
    generate_plot()
