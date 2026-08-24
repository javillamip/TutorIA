"""
Baseline implementations for research comparison against TutorIA v2.6.2.

Baseline 1 (Control): Static Reading — no tutor interaction.
Baseline 2 (Naive LLM): Simple LLM tutor without BKT/DAG/CB-RAG.
"""

import os
import sys

from dotenv import load_dotenv
from langchain_community.callbacks.manager import get_openai_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.database import db
from src.utils.logger import get_logger
from src.utils.pricing import calculate_cost

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

logger = get_logger(__name__)


class StaticReadingBaseline:
    """
    Control condition: feeds all curriculum text to the student in one shot.
    No tutoring loop, no BKT, no DAG navigation.
    The student simply reads the material, then takes the post-test.
    """

    def __init__(self, tau_id: str):
        self.tau_id = tau_id

    def get_full_curriculum_text(self) -> str:
        """Fetch the full curriculum text."""
        tau = db.get_tau(self.tau_id)
        if not tau or not tau.get("content"):
            return ""
        return tau["content"]

    def run_session(self, session_id: str) -> dict:
        """
        Returns the full curriculum text as the 'tutor_response' for a single-turn session.
        The ESS will read this and take the exam.
        """
        text = self.get_full_curriculum_text()
        logger.info(
            f"StaticReadingBaseline: Delivering {len(text)} chars of curriculum for TAU {self.tau_id}"
        )

        # Save to chat_history for audit trail
        conn = db.get_connection()
        c = conn.cursor()
        c.execute(
            """
            INSERT INTO chat_history (session_id, student_id, tau_id, role, content, agent_version, sim_type, total_cost)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                session_id,
                "baseline_static",
                self.tau_id,
                "tutor",
                text,
                "static_reading_v1",
                "static_reading",
                0.0,
            ),
        )
        conn.commit()
        conn.close()

        return {
            "tutor_response": text,
            "mastery_prob": 0.0,
            "mdp_action": "STATIC_READING",
            "eval_correct": "N/A",
            "total_cost": 0.0,
        }


def extract_pdf_text_for_tau(tau_id: str) -> str:
    """
    Locates the PDF file for the given tau_id in the directory:
    /Users/josevillamizar/Documents/personal/universidad/PI3/TutorIA/Contenidos para la IA/HISTORIA 8º/PDF/
    and extracts all text page-by-page.
    """
    import fitz  # PyMuPDF

    pdf_dir = "/Users/josevillamizar/Documents/personal/universidad/PI3/TutorIA/Contenidos para la IA/HISTORIA 8º/PDF"

    # 1. Search directly for {tau_id}.pdf
    pdf_path = os.path.join(pdf_dir, f"{tau_id}.pdf")
    if not os.path.exists(pdf_path):
        # 2. Look for any file starting with tau_id and ending with .pdf to handle spaces (e.g. "05-032 .pdf")
        found = False
        if os.path.exists(pdf_dir):
            for filename in os.listdir(pdf_dir):
                if filename.startswith(tau_id) and filename.endswith(".pdf"):
                    pdf_path = os.path.join(pdf_dir, filename)
                    found = True
                    break
        if not found:
            raise FileNotFoundError(f"No PDF file found for tau_id {tau_id} in {pdf_dir}")

    logger.info(f"Extracting raw text from PDF: {pdf_path}")
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text() + "\n"
    return text.strip()


class NaiveLLMBaseline:
    """
    Baseline 1: A simple LLM tutor with a generic prompt containing the entire raw text of the TAU.
    No BKT, no DAG, no CB-RAG, no structured evaluation.
    Just a raw conversational tutor.
    """

    SYSTEM_PROMPT = """Eres un tutor de historia para estudiantes de 8vo grado en Colombia.
Tu tema es "El Desarrollo de la Burguesía". 

Instrucciones:
- Explica los conceptos de forma clara y adaptada a un estudiante de 13 años.
- Usa un tono amable y paciente.
- Responde las preguntas del estudiante.
- Si el estudiante comete un error, corrígelo y explica por qué.
- No des respuestas de examen ni de tareas directamente.

Este es el contenido de estudio completo que debes enseñar:
{full_tau_text}
"""

    def __init__(self, tau_id: str):
        self.tau_id = tau_id
        from src.utils.cheap_mode import get_model_name

        self.llm = ChatOpenAI(model=get_model_name("gpt-5.4-mini"), temperature=0.4)
        self.history = []
        self.total_cost = 0.0

        # Load the full text of the curriculum from the PDF file
        try:
            self.full_tau_text = extract_pdf_text_for_tau(tau_id)
        except Exception as e:
            logger.error(f"Error extracting PDF text for tau_id {tau_id}: {e}. Falling back to DB content.")
            tau = db.get_tau(tau_id)
            self.full_tau_text = tau.get("content", "") if tau else ""

    def process_message(self, student_message: str, session_id: str) -> dict:
        """
        Process a student message with a simple LLM call.
        Returns a dict mimicking the Orchestrator's return format.
        """
        self.history.append(HumanMessage(content=student_message))

        system_msg = SystemMessage(content=self.SYSTEM_PROMPT.format(full_tau_text=self.full_tau_text))

        messages = [system_msg] + self.history[-10:]  # Keep last 10 messages for context

        try:
            with get_openai_callback() as cb:
                response = self.llm.invoke(messages)
                from src.utils.cheap_mode import get_model_name

                turn_cost = calculate_cost(get_model_name("gpt-5.4-mini"), cb)
                self.total_cost += turn_cost
        except Exception as e:
            logger.error(f"NaiveLLMBaseline error: {e}", exc_info=True)
            return {
                "tutor_response": "Lo siento, ocurrió un error.",
                "mastery_prob": 0.0,
                "mdp_action": "NAIVE_LLM",
                "eval_correct": "N/A",
                "total_cost": turn_cost if "turn_cost" in dir() else 0.0,
            }

        tutor_msg = response.content
        self.history.append(response)

        # Save to chat_history for audit trail
        conn = db.get_connection()
        c = conn.cursor()
        c.execute(
            """
            INSERT INTO chat_history (session_id, student_id, tau_id, role, content, agent_version, sim_type, total_cost)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                session_id,
                "baseline_naive",
                self.tau_id,
                "student",
                student_message,
                "naive_llm_v1",
                "naive_llm",
                0.0,
            ),
        )
        c.execute(
            """
            INSERT INTO chat_history (session_id, student_id, tau_id, role, content, agent_version, sim_type, total_cost)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                session_id,
                "baseline_naive",
                self.tau_id,
                "tutor",
                tutor_msg,
                "naive_llm_v1",
                "naive_llm",
                turn_cost,
            ),
        )
        conn.commit()
        conn.close()

        return {
            "tutor_response": tutor_msg,
            "mastery_prob": 0.0,
            "mdp_action": "NAIVE_LLM",
            "eval_correct": "N/A",
            "total_cost": turn_cost,
        }

    def get_history_text(self, limit: int = 5) -> str:
        """Return formatted history for the ESS."""
        recent = self.history[-limit * 2 :]
        lines = []
        for msg in recent:
            if isinstance(msg, HumanMessage):
                lines.append(f"STUDENT: {msg.content}")
            else:
                lines.append(f"TUTOR: {msg.content}")
        return "\n".join(lines)


class AblationLLMBaseline:
    """
    Baseline 2: A stateless tutor bounded by the DAG-RAG module.
    Only receives context for the active node and prerequisites.
    No BKT, no MDP.
    """

    SYSTEM_PROMPT = """Eres un tutor de historia para estudiantes de 8vo grado en Colombia.
Tu tema es "El Desarrollo de la Burguesía". 

Instrucciones:
- Explica los conceptos de forma clara y adaptada a un estudiante de 13 años.
- Usa un tono amable y paciente.
- Responde las preguntas del estudiante.
- Si el estudiante comete un error, corrígelo y explica por qué.
- No des respuestas de examen ni de tareas directamente.

Este es el contenido de estudio acotado y secuenciado que debes enseñar en este momento de la tutoría:
{node_context}
"""

    def __init__(self, tau_id: str):
        self.tau_id = tau_id
        from src.utils.cheap_mode import get_model_name

        self.llm = ChatOpenAI(model=get_model_name("gpt-5.4-mini"), temperature=0.4)
        self.history = []
        self.total_cost = 0.0

    def process_message(self, student_message: str, session_id: str, node_context: str) -> dict:
        """
        Process student message with active node context.
        """
        self.history.append(HumanMessage(content=student_message))

        system_msg = SystemMessage(content=self.SYSTEM_PROMPT.format(node_context=node_context))

        messages = [system_msg] + self.history[-10:]  # Keep last 10 messages for context

        try:
            with get_openai_callback() as cb:
                response = self.llm.invoke(messages)
                from src.utils.cheap_mode import get_model_name

                turn_cost = calculate_cost(get_model_name("gpt-5.4-mini"), cb)
                self.total_cost += turn_cost
        except Exception as e:
            logger.error(f"AblationLLMBaseline error: {e}", exc_info=True)
            return {
                "tutor_response": "Lo siento, ocurrió un error.",
                "mastery_prob": 0.0,
                "mdp_action": "ABLATION_LLM",
                "eval_correct": "N/A",
                "total_cost": turn_cost if "turn_cost" in dir() else 0.0,
            }

        tutor_msg = response.content
        self.history.append(response)

        # Save to chat_history for audit trail
        conn = db.get_connection()
        c = conn.cursor()
        c.execute(
            """
            INSERT INTO chat_history (session_id, student_id, tau_id, role, content, agent_version, sim_type, total_cost)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                session_id,
                "baseline_ablation",
                self.tau_id,
                "student",
                student_message,
                "ablation_llm_v1",
                "ablation_llm",
                0.0,
            ),
        )
        c.execute(
            """
            INSERT INTO chat_history (session_id, student_id, tau_id, role, content, agent_version, sim_type, total_cost)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                session_id,
                "baseline_ablation",
                self.tau_id,
                "tutor",
                tutor_msg,
                "ablation_llm_v1",
                "ablation_llm",
                turn_cost,
            ),
        )
        conn.commit()
        conn.close()

        return {
            "tutor_response": tutor_msg,
            "mastery_prob": 0.0,
            "mdp_action": "ABLATION_LLM",
            "eval_correct": "N/A",
            "total_cost": turn_cost,
        }

    def get_history_text(self, limit: int = 5) -> str:
        """Return formatted history for the ESS."""
        recent = self.history[-limit * 2 :]
        lines = []
        for msg in recent:
            if isinstance(msg, HumanMessage):
                lines.append(f"STUDENT: {msg.content}")
            else:
                lines.append(f"TUTOR: {msg.content}")
        return "\n".join(lines)
