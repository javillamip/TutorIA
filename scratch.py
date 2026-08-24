from typing import TypedDict


class AgentState(TypedDict):
    chat_history: list
    active_node: dict
    dialogue_stack: list
    bkt_states: dict
    mdp_action: str
