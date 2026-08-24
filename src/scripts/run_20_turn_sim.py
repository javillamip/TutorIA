import json
import os
import sys
import uuid

from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.agents.orchestrator import Orchestrator
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.utils.cheap_mode import get_model_name

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))


def run_simulation():
    tau_id = "05-027"
    student_id = "sim_student_20"
    session_id = f"sim_session_{uuid.uuid4().hex[:8]}"

    print(f"Starting 20-Turn Simulation. Session: {session_id}")

    # Use Fact-Collector to test how long it takes to achieve mastery across the curriculum
    ess = EpistemicSimulatedStudent(archetype="Fact-Collector")
    orchestrator = Orchestrator(tau_id, student_id, session_id)

    analysis_llm = ChatOpenAI(model=get_model_name("gpt-5.4-mini"), temperature=0.2)

    artifact_path = os.path.join(
        os.path.expanduser("~"),
        ".gemini",
        "antigravity",
        "brain",
        "abda541e-509a-4736-8968-79f18edb3b8e",
        "analysis_results.md",
    )

    with open(artifact_path, "w", encoding="utf-8") as f:
        f.write("# 20-Turn Simulation Analysis (Per Turn)\n\n")
        f.write(
            "This document contains a comprehensive per-turn analysis of a 20-turn simulation, specifically focusing on the orchestrator's behavior, BKT updates, MDP actions, and the interaction between the Evaluator, Planner, and Generator.\n\n"
        )

    ess_msg = "Hola, me gustaría aprender sobre la burguesía."
    print("Turn 1 - Initialization")

    # First turn
    orch_state = orchestrator.process_student_message(ess_msg)
    tutor_msg = orch_state["tutor_response"]

    for turn in range(50):
        print(f"--- Turn {turn + 1} ---")
        chat_history = orchestrator._get_chat_history()

        # ESS responds
        ess_state = ess.interact(chat_history, tutor_msg)
        ess_msg = ess_state["response"]

        ess_metadata = ess_state.copy()
        ess_metadata["archetype"] = ess.archetype

        # Tutor Orchestrator
        orch_state = orchestrator.process_student_message(ess_msg, ess_metadata)
        tutor_msg = orch_state["tutor_response"]

        # Analyze Turn
        meta = orch_state.get("metadata", {})
        telemetry = meta.get("telemetry", {})

        turn_data = {
            "turn": turn + 1,
            "student_message": ess_msg,
            "tutor_message": tutor_msg,
            "node_id": meta.get("node_id"),
            "mdp_action": meta.get("mdp_action"),
            "eval_status": meta.get("eval_correct"),
            "mastery_prob": meta.get("mastery_prob"),
            "consecutive_failures": meta.get("consecutive_failures"),
            "bkt_states": meta.get("bkt_states"),
            "evaluator_reasoning": telemetry.get("evaluator", {}).get("response", {}).get("reasoning", "N/A"),
            "planner_tactic": telemetry.get("planner", {})
            .get("response", {})
            .get("tactica_pedagogica", "N/A"),
            "generator_internal": telemetry.get("generator", {})
            .get("response", {})
            .get("razonamiento_interno", "N/A"),
        }

        analysis_prompt = f"""
Act as an expert AI pedagogical system evaluator. Analyze the following turn of interaction between a Simulated Student and the TutorIA orchestrator.

## Data for Turn {turn + 1}
Student Message: {turn_data["student_message"]}
Tutor Message: {turn_data["tutor_message"]}
Active Node: {turn_data["node_id"]}
MDP Action Chosen: {turn_data["mdp_action"]}
Evaluator Status: {turn_data["eval_status"]}
Mastery Prob: {turn_data["mastery_prob"]}
Consecutive Failures: {turn_data["consecutive_failures"]}

Evaluator Reasoning: {turn_data["evaluator_reasoning"]}
Planner Tactic: {turn_data["planner_tactic"]}
Generator Internal Reasoning: {turn_data["generator_internal"]}

## Task
Write a concise but deep analysis of this EXACT turn. DO NOT group it with other turns. 
Focus on:
1. Did the Evaluator correctly classify the student's message?
2. Did the BKT/MDP system select the appropriate pedagogical action based on the state?
3. Did the Planner provide a good instruction, and did the Generator follow it well?
4. Are there any pedagogical flaws, hallucinations, or state-machine bugs in this turn?

Format your response as a markdown section starting with `### Turn {turn + 1} Analysis`.
"""

        analysis_res = analysis_llm.invoke(
            [
                SystemMessage(
                    content="You are an expert system auditor for a LangGraph-based intelligent tutoring system."
                ),
                HumanMessage(content=analysis_prompt),
            ]
        )

        analysis_text = analysis_res.content

        with open(artifact_path, "a", encoding="utf-8") as f:
            f.write(f"## Turn {turn + 1}\n")
            f.write(f"**Student**: {ess_msg}\n\n")
            f.write(f"**Tutor**: {tutor_msg}\n\n")
            f.write(
                f"**State Dump**:\n```json\n{json.dumps(turn_data, indent=2, ensure_ascii=False)}\n```\n\n"
            )
            f.write(f"{analysis_text}\n\n")
            f.write("---\n\n")

        if orch_state.get("mdp_action") == "END":
            print(f"--- Curriculum Mastered at Turn {turn + 1}. Breaking Simulation ---")
            with open(artifact_path, "a", encoding="utf-8") as f:
                f.write("## Simulation Concluded\nCurriculum was mastered.\n")
            break


if __name__ == "__main__":
    run_simulation()
