import io
import json
import logging
import os
import sys
import uuid

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.orchestrator import Orchestrator
from src.agents.simulated_student import EpistemicSimulatedStudent
from src.database.db import get_connection, init_db


def setup_logging():
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    for logger_name in ["src.agents.orchestrator", "database"]:
        l = logging.getLogger(logger_name)  # noqa: E741
        l.setLevel(logging.DEBUG)
        l.addHandler(handler)
        l.propagate = False
    return log_capture, handler


def log_state(doc_content, turn, current_student_msg, res, orchestrator, log_capture):
    doc_content += f"## Turn {turn}\n\n"
    doc_content += f"**Student Input:**\n> {current_student_msg}\n\n"
    doc_content += f"**Tutor Output:**\n{res.get('tutor_response', '')}\n\n"
    doc_content += "**Action / State:**\n"
    doc_content += f"- Action: {res.get('mdp_action')}\n"
    doc_content += f"- Evaluation: {res.get('eval_correct', 'N/A')}\n"
    doc_content += f"- Active Node: {res.get('metadata', {}).get('node_id')}\n"
    doc_content += f"- Dialogue Stack: {orchestrator.dialogue_stack}\n"
    doc_content += f"- Mastery Prob: {res.get('mastery_prob', 0.0):.2f}\n"

    doc_content += "\n**BKT Mastery States:**\n"
    for nid, prob in orchestrator.bkt.mastery_states.items():
        last_interacted = orchestrator.bkt.last_interacted_timestamp.get(nid, 0.0)
        failures = orchestrator.graph.state.get(nid, {}).get("consecutive_failures", 0)
        doc_content += (
            f"- {nid}: P(L) = {prob:.4f} | Last Interacted TS: {last_interacted:.1f} | Failures: {failures}\n"
        )

    doc_content += "\n### 🔍 Internal Execution Logs & DB Traces\n```text\n"
    doc_content += log_capture.getvalue()
    doc_content += "```\n\n---\n\n"
    return doc_content


def main():
    log_capture, handler = setup_logging()
    init_db()
    conn = get_connection()
    c = conn.cursor()
    session_id = f"sim_popup_flow_{uuid.uuid4().hex[:8]}"
    student_id = "sim_student_popup"
    c.execute(
        "INSERT OR IGNORE INTO student_progress (student_id, tau_id, progress_pointer) VALUES (?, '05-027', 1)",
        (student_id,),
    )
    conn.commit()
    conn.close()

    orchestrator = Orchestrator("05-027", student_id, session_id)
    student = EpistemicSimulatedStudent(archetype="Curious-Explorer")

    with open("src/database/dag_05-027.json", encoding="utf-8") as f:
        dag_data = json.load(f)
    tau_full_text = "\n".join([n.get("local_context", "") for n in dag_data.get("nodes", {}).values()])

    doc_content = "# Simulation Run: Re-Intervention & Popup Flows\n\n"
    doc_content += "This simulation specifically tests the 1-hour decay threshold and verifies correct system handling of 'Insta-Yes' and 'Mistake' popup scenarios.\n\n"

    turn = 1
    accumulated_offset = 0.0

    print("--- PHASE 1: Mastery of Node A ---")
    doc_content += "## Phase 1: Mastery of Node A (`BURGUESIA_Origen_Significado`)\n\n"

    orchestrator.graph.hydrate(orchestrator.session_id)
    active = orchestrator._get_active_node()
    current_student_msg = "Hola, me gustaría aprender sobre el origen de la burguesía."

    # Run Phase 1 until node A is mastered
    while active and active.get("id") == "BURGUESIA_Origen_Significado" and turn <= 10:
        log_capture.truncate(0)
        log_capture.seek(0)
        print(f"Turn {turn}: Node A. Student says: {current_student_msg[:50]}...")

        res = orchestrator.process_student_message(
            current_student_msg, time_offset_seconds=accumulated_offset
        )
        doc_content = log_state(doc_content, turn, current_student_msg, res, orchestrator, log_capture)
        turn += 1

        orchestrator.graph.hydrate(orchestrator.session_id)
        active = orchestrator._get_active_node()
        if active and active.get("id") == "BURGUESIA_Origen_Significado":
            student_res = student.interact(tau_full_text, res["tutor_response"])
            current_student_msg = student_res["response"]

    print("--- PHASE 2: Decay & Insta-Yes Scenario ---")
    doc_content += "## Phase 2: Decay & 'Insta-Yes' Scenario\n\n"
    doc_content += "We artificially advance time by 1 hour (3601 seconds) to trigger decay below the 0.60 threshold. We then answer the popup correctly.\n\n"

    accumulated_offset += 7200.0
    # Provide a generic next message to trigger the timer and triage scan
    current_student_msg = "Entendido, ahora hablemos sobre cómo esto se volvió una clase social."
    log_capture.truncate(0)
    log_capture.seek(0)
    print(f"Turn {turn}: Node B start, decay triggered. Student says: {current_student_msg[:50]}...")

    res = orchestrator.process_student_message(current_student_msg, time_offset_seconds=accumulated_offset)
    doc_content = log_state(doc_content, turn, current_student_msg, res, orchestrator, log_capture)
    turn += 1

    print(
        f"Turn {turn - 1} state: Node={res.get('metadata', {}).get('node_id')}, Mastery={res.get('mastery_prob')}, Action={res.get('mdp_action')}"
    )

    # Verify popup was triggered
    assert res["mdp_action"] == "REVIEW_PAST_CONCEPT", (
        f"Failed to trigger popup! Action was {res.get('mdp_action')}"
    )

    # INSTA-YES: Student answers popup correctly right away
    current_student_msg = "Ah, recordé. Originalmente, un burgués era el habitante libre de la ciudad o burgo que no era noble ni siervo de la tierra, sino comerciante o artesano, rompiendo con el feudalismo."
    log_capture.truncate(0)
    log_capture.seek(0)
    print(f"Turn {turn}: Insta-Yes. Student says: {current_student_msg[:50]}...")

    res = orchestrator.process_student_message(current_student_msg, time_offset_seconds=accumulated_offset)
    doc_content = log_state(doc_content, turn, current_student_msg, res, orchestrator, log_capture)
    turn += 1

    # After Insta-Yes, it should go back to active node B or advance
    print(
        f"Turn {turn - 1} state: Action={res.get('mdp_action')}, Dialog Stack={orchestrator.dialogue_stack}"
    )
    assert len(orchestrator.dialogue_stack) == 0, "Popup lock should have popped after Insta-Yes"

    print("--- PHASE 3: Advance to Node B & Mastery ---")
    doc_content += "## Phase 3: Advance to Node B & Mastery (`BURGUESIA_Definicion_Clase_Social`)\n\n"

    orchestrator.graph.hydrate(orchestrator.session_id)
    active = orchestrator._get_active_node()
    current_student_msg = (
        "Volvamos a cómo la burguesía se definió como una clase acomodada sin trabajo manual."
    )

    # Run Phase 3 until node B is mastered
    while active and active.get("id") == "BURGUESIA_Definicion_Clase_Social" and turn <= 20:
        log_capture.truncate(0)
        log_capture.seek(0)
        print(f"Turn {turn}: Node B. Student says: {current_student_msg[:50]}...")

        res = orchestrator.process_student_message(
            current_student_msg, time_offset_seconds=accumulated_offset
        )
        doc_content = log_state(doc_content, turn, current_student_msg, res, orchestrator, log_capture)
        turn += 1

        orchestrator.graph.hydrate(orchestrator.session_id)
        active = orchestrator._get_active_node()
        if active and active.get("id") == "BURGUESIA_Definicion_Clase_Social":
            student_res = student.interact(tau_full_text, res["tutor_response"])
            current_student_msg = student_res["response"]

    print("--- PHASE 4: Decay & Mistake Scenario ---")
    doc_content += "## Phase 4: Decay & 'Mistake' Scenario\n\n"
    doc_content += "We artificially advance time by another 1 hour (3601 seconds) to trigger decay for Node B. The student makes a mistake, entering remediation.\n\n"

    accumulated_offset += 7200.0
    current_student_msg = "Sigamos con la diversificación urbana."
    log_capture.truncate(0)
    log_capture.seek(0)
    print(f"Turn {turn}: Node C start, decay triggered. Student says: {current_student_msg[:50]}...")

    res = orchestrator.process_student_message(current_student_msg, time_offset_seconds=accumulated_offset)
    doc_content = log_state(doc_content, turn, current_student_msg, res, orchestrator, log_capture)
    turn += 1

    # Ensure it's a popup
    assert res["mdp_action"] == "REVIEW_PAST_CONCEPT", (
        f"Failed to trigger second popup! Action was {res.get('mdp_action')}"
    )

    # MISTAKE: Student gets the popup wrong
    current_student_msg = "Creo que la burguesía era la clase campesina que trabajaba en el campo feudal y dominaba mediante la servidumbre."
    log_capture.truncate(0)
    log_capture.seek(0)
    print(f"Turn {turn}: Mistake. Student says: {current_student_msg[:50]}...")

    res = orchestrator.process_student_message(current_student_msg, time_offset_seconds=accumulated_offset)
    doc_content = log_state(doc_content, turn, current_student_msg, res, orchestrator, log_capture)
    turn += 1

    assert res.get("is_remediation") == True, (  # noqa: E712
        f"Failed to trigger remediation lock! Action was {res.get('mdp_action')}"
    )
    assert "REMEDIATION_LOCK" in orchestrator.dialogue_stack, (
        "Dialogue stack does not contain REMEDIATION_LOCK"
    )

    # FIX: Answer correctly to break remediation lock
    current_student_msg = "Ah, me equivoqué, la burguesía no era rural ni sierva. Era una clase urbana acomodada que dominaba la economía y política de la ciudad, alejada del trabajo manual y basando su poder en la riqueza mercantil."
    log_capture.truncate(0)
    log_capture.seek(0)
    print(f"Turn {turn}: Fix. Student says: {current_student_msg[:50]}...")

    res = orchestrator.process_student_message(current_student_msg, time_offset_seconds=accumulated_offset)
    doc_content = log_state(doc_content, turn, current_student_msg, res, orchestrator, log_capture)
    turn += 1

    assert "REMEDIATION_LOCK" not in orchestrator.dialogue_stack, "Remediation lock should be lifted."

    # Write output
    docs_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs",
        "simulation_reintervention_popup.md",
    )
    with open(docs_path, "w", encoding="utf-8") as f:
        f.write(doc_content)

    print(f"Document created successfully at: {docs_path}")
    print("Simulation completed successfully!")


if __name__ == "__main__":
    main()
