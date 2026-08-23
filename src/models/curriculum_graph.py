import os
import json
from src.database import db

class CurriculumGraph:
    """
    Write-Through Eager Repository for the TutorIA Curriculum Directed Acyclic Graph (DAG).
    
    Objective / Intention:
        Acts as a single source of truth for both structural (static) curriculum data and session-specific (dynamic) student state.
        Implements the Repository Pattern with a Write-Through Cache to provide O(1) in-memory lookups while guaranteeing strict SQLite persistence on every state mutation.

    Callers & Callees:
        - Called by: Orchestrator `_process_turn` (for hydration), `_node_evaluator` (for assignment checks and state commits), `_node_mdp_router` (for prereq checks).
        - Calls: `src.database.db` module for fetching and upserting state.

    Expected Behavior:
        On instantiation, loads the static DAG structure from JSON. 
        Before any turn processing, `hydrate()` must be called to merge the SQLite dynamic state into memory.
        All state mutations must go through `commit_node_update()` to ensure the DB and memory stay synchronized.
    """

    def __init__(self, tau_id: str):
        """
        Initializes the CurriculumGraph for a specific study guide (TAU).

        Args:
            tau_id (str): The identifier for the study guide (e.g., "05-027").

        Expected Behavior:
            Creates empty dictionaries for graph structure, node definitions, and session state.
            Automatically invokes `_load_blueprint()` to populate the static graph and nodes.
        """
        self.tau_id = tau_id
        self.graph: dict[str, list[str]] = {}
        self.nodes: dict[str, dict] = {}
        self.state: dict[str, dict] = {}
        
        self._load_blueprint()

    def _load_blueprint(self):
        """
        Loads the static Adjacency List and Node Map from the JSON blueprint file.

        Objective:
            To populate `self.graph` and `self.nodes` from the pre-extracted DAG JSON file.

        Expected Behavior:
            Constructs the absolute path to `database/dag_{tau_id}.json`.
            Reads and parses the JSON.
            Fails fast with FileNotFoundError if the blueprint does not exist.
        """
        dag_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
            'database', 
            f'dag_{self.tau_id}.json'
        )
        
        if not os.path.exists(dag_path):
            raise FileNotFoundError(f"Curriculum blueprint not found: {dag_path}")
            
        with open(dag_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        self.graph = data.get("graph", {})
        raw_nodes = data.get("nodes", [])
        if isinstance(raw_nodes, list):
            self.nodes = {n["id"]: n for n in raw_nodes}
        else:
            self.nodes = raw_nodes

    def hydrate(self, session_id: str):
        """
        Loads the live session state from SQLite into memory for O(1) traversal.

        Objective:
            To hydrate the in-memory `self.state` dictionary with the latest BKT probabilities, failure counts, and interaction timestamps from the database.

        Args:
            session_id (str): The unique identifier for the current tutoring session.

        Expected Behavior:
            - Calls `db.get_session_states` to fetch all existing DB records for this session.
            - Iterates over all known nodes in the static blueprint.
            - If a DB record exists, it parses the JSON `fulfilled_assignment_ids` into a native Python list and merges it.
            - If no DB record exists, it initializes a default state with `bkt_prob` = `true_prior` (usually 0.15), and zeroes out all counters.
            - Hardcodes the "ROOT" sentinel node to be fully mastered (`bkt_prob` = 1.0, `is_mastered` = 1) to prevent the pedagogical engine from trying to teach the entry point.
        """
        db_states = db.get_session_states(session_id)
        self.state = {}
        
        for node_id in self.nodes.keys():
            if node_id in db_states:
                # db_states[node_id] is a dict (sqlite3.Row casted to dict)
                # Parse the JSON string into a native Python list
                row_state = db_states[node_id]
                try:
                    row_state['fulfilled_assignment_ids'] = json.loads(row_state['fulfilled_assignment_ids'])
                except (TypeError, json.JSONDecodeError, KeyError):
                    row_state['fulfilled_assignment_ids'] = []
                
                # Auto-master ROOT node to prevent it from leaking into the UI
                if node_id == "ROOT":
                    row_state['bkt_prob'] = 1.0
                    row_state['is_mastered'] = 1
                    row_state['has_been_mastered'] = 1
                    
                self.state[node_id] = row_state
            else:
                true_prior = self.nodes[node_id].get('true_prior', 0.15)
                # Auto-master ROOT node to prevent it from leaking into the UI
                if node_id == "ROOT":
                    true_prior = 1.0
                    is_mastered = 1
                    has_been_mastered = 1
                else:
                    is_mastered = 0
                    has_been_mastered = 0
                
                self.state[node_id] = {
                    "session_id": session_id,
                    "node_id": node_id,
                    "bkt_prob": true_prior, # Pulled from static blueprint or default
                    "first_visited_turn": -1,
                    "consecutive_failures": 0,
                    "fulfilled_assignments": [], # Native Python List
                    "is_mastered": is_mastered,
                    "last_interacted_timestamp": 0.0,
                    "has_been_mastered": has_been_mastered
                }

    def commit_node_update(self, session_id: str, node_id: str, bkt_prob: float, first_visited_turn: int, consecutive_failures: int, fulfilled_assignment_ids: list[str], is_mastered: int, last_interacted_timestamp: float = 0.0, has_been_mastered: int = 0):
        """
        Updates the in-memory state AND instantly persists it to SQLite (Write-Through Cache).

        Objective:
            To guarantee that any state mutation in the LangGraph pipeline is safely written to disk before the next step, preventing desync in case of agent failure.

        Args:
            session_id (str): The session identifier.
            node_id (str): The DAG node identifier.
            bkt_prob (float): The updated probability of mastery.
            first_visited_turn (int): The turn number when this node was first introduced.
            consecutive_failures (int): The streak of incorrect answers.
            fulfilled_assignment_ids (list[str]): The list of completed assignments.
            is_mastered (int): 1 if mastered (BKT >= 0.85 + all assignments done), else 0.
            last_interacted_timestamp (float, optional): The timestamp of this update. Defaults to 0.0.
            has_been_mastered (int, optional): 1 if the node was EVER mastered historically (used for Ebbinghaus savings). Defaults to 0.

        Expected Behavior:
            - Updates the `self.state[node_id]` dictionary directly for O(1) subsequent access in the same turn.
            - JSON stringifies the `fulfilled_assignment_ids`.
            - Calls `db.upsert_node_state` to perform an atomic INSERT ON CONFLICT DO UPDATE operation in SQLite.
            - Raises KeyError if the node_id doesn't exist in the loaded blueprint.
        """
        if node_id not in self.state:
            raise KeyError(f"Cannot commit update for unknown node: {node_id}")
            
        # Update Memory (O(1) Access)
        self.state[node_id].update({
            "bkt_prob": bkt_prob,
            "first_visited_turn": first_visited_turn,
            "consecutive_failures": consecutive_failures,
            "fulfilled_assignment_ids": fulfilled_assignment_ids, # Keep native list in memory
            "is_mastered": is_mastered,
            "last_interacted_timestamp": last_interacted_timestamp,
            "has_been_mastered": has_been_mastered
        })
        
        # Write-Through to SQLite Persistence
        fulfilled_assignment_ids_json = json.dumps(fulfilled_assignment_ids)
        db.upsert_node_state(
            session_id=session_id,
            node_id=node_id,
            bkt_prob=bkt_prob,
            first_visited_turn=first_visited_turn,
            consecutive_failures=consecutive_failures,
            fulfilled_assignments_json=fulfilled_assignment_ids_json,
            is_mastered=is_mastered,
            last_interacted_timestamp=last_interacted_timestamp,
            has_been_mastered=has_been_mastered
        )
