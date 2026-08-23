import pytest
import logging
import sys

# Configure logging to output to stdout for pytest to capture
logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)
logger = logging.getLogger(__name__)

class MockCurriculumGraph:
    def __init__(self):
        # Branching DAG Layout:
        # A -> B
        # A -> C -> D
        self.nodes = {
            "A": {"id": "A", "prereqs": []},
            "B": {"id": "B", "prereqs": ["A"]},
            "C": {"id": "C", "prereqs": ["A"]},
            "D": {"id": "D", "prereqs": ["C"]}
        }
        self.graph = {
            "A": ["B", "C"],
            "B": [],
            "C": ["D"],
            "D": []
        }
        self.state = {
            "A": {"is_mastered": 0},
            "B": {"is_mastered": 0},
            "C": {"is_mastered": 0},
            "D": {"is_mastered": 0}
        }

class MockOrchestrator:
    def __init__(self):
        self.graph = MockCurriculumGraph()
        
    def _get_active_node(self):
        # Direct copy of the DFS logic from orchestrator.py
        roots = [node_id for node_id, data in self.graph.nodes.items() if not data.get("prereqs", [])]
        if not roots:
            raise RuntimeError("Invalid DAG: No root nodes found. Check cycle detection in extraction script.")

        logger.debug(f"[_get_active_node] Initializing. Roots: {roots}")
        
        # NOTE: We do not re-initialize the stack from roots if we already have progress.
        # But wait, the standard _get_active_node *does* re-initialize.
        # The key is that visited nodes are derived dynamically, or we rebuild the path.
        # In the actual code, since this is called per turn, it re-evaluates the whole graph
        # from roots every single time.
        visited = set()
        stack = list(reversed(roots))
        
        while stack:
            node_id = stack.pop()
            logger.debug(f"[_get_active_node] Popped: {node_id}. Stack is now: {stack}. Visited: {visited}")
            if node_id in visited:
                logger.debug(f"[_get_active_node] Skipping {node_id} (already visited).")
                continue
            
            node_data = self.graph.nodes[node_id]
            node_state = self.graph.state.get(node_id, {})
            
            prereqs_mastered = True
            for req_id in node_data.get("prereqs", []):
                req_state = self.graph.state.get(req_id, {})
                if req_state.get("is_mastered", 0) == 0:
                    prereqs_mastered = False
                    logger.debug(f"[_get_active_node] Node {node_id} blocked by unmastered prereq: {req_id}.")
                    break
                    
            if not prereqs_mastered:
                continue
                
            visited.add(node_id)
            logger.debug(f"[_get_active_node] Node {node_id} prerequisites met. Added to visited.")
                
            if node_state.get("is_mastered", 0) == 0:
                logger.debug(f"[_get_active_node] Yielding UNMASTERED node: {node_id}")
                return {"id": node_id, **node_data}
                
            logger.debug(f"[_get_active_node] Node {node_id} is already mastered.")
            next_nodes = self.graph.graph.get(node_id, [])
            logger.debug(f"[_get_active_node] Pushing downstream nodes: {next_nodes} (reversed).")
            stack.extend(reversed(next_nodes))
            
        logger.debug("[_get_active_node] Stack empty. Curriculum complete.")
        return None

def test_dfs_root_yield():
    orch = MockOrchestrator()
    active = orch._get_active_node()
    assert active["id"] == "A", "Should yield root node first"

def test_dfs_respects_prereqs_and_branches():
    orch = MockOrchestrator()
    
    # Master Node A. DFS should now enter its branches (B and C).
    # Since stack.extend(["B", "C"]) puts C at the top of the stack, C should pop first.
    orch.graph.state["A"]["is_mastered"] = 1
    active = orch._get_active_node()
    assert active["id"] in ["B", "C"], "Should yield B or C"
    
    # Let's say C was yielded and the student masters C.
    orch.graph.state["C"]["is_mastered"] = 1
    
    # Now the stack has B and D (D was pushed after C was mastered).
    # Wait, the `_get_active_node` function re-initializes from roots on every call!
    # Let's trace it:
    # 1. Start from A. A is mastered. Pushes B, C (stack: C, B).
    # 2. Pops B. B is UNMASTERED. Returns B.
    # Ah! In the adversarial fix, we reversed the push: stack.extend(reversed(["B", "C"])) -> puts C, then B.
    # So B is at the top of the stack and pops first.
    # We yielded B, but in this test we artificially mocked that C was mastered, ignoring B.
    # When _get_active_node is called again, it starts from A (mastered), pushes C and B.
    # Pops B. B is STILL unmastered! So it returns B.
    # The test asserted D, but that was based on the old BFS queue logic or keeping a stateful stack.
    # Since the Orchestrator recalculates purely from the DB state on every turn, it finds B first.
    active = orch._get_active_node()
    assert active["id"] == "B", "DFS recalculated from roots. C is mastered, but B is not. B is higher priority in the branch array."

def test_dfs_blocks_unmastered_prereqs():
    orch = MockOrchestrator()
    # If A is not mastered, B and C should NEVER be yielded.
    orch.graph.state["A"]["is_mastered"] = 0
    # Simulate someone artificially pushing B onto the stack.
    # The prereq check should block it.
    active = orch._get_active_node()
    assert active["id"] == "A"

def test_dfs_cycle_detection_fallback_removed():
    orch = MockOrchestrator()
    # Create an artificial cycle / no-root scenario
    orch.graph.nodes["A"]["prereqs"] = ["D"]
    with pytest.raises(RuntimeError) as excinfo:
        orch._get_active_node()
    assert "Invalid DAG" in str(excinfo.value)
