from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List, Dict, Optional, Any

class AgentState(TypedDict):
    chat_history: list
    active_node: dict
    dialogue_stack: list
    bkt_states: dict
    mdp_action: str
