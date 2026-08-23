import os
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langsmith import traceable
from pydantic import BaseModel, Field
from typing import List
from langchain_community.callbacks.manager import get_openai_callback

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.database import db
from src.utils.pricing import calculate_cost
from src.prompts.registry import get_prompt, get_student_archetype_system_message
from src.utils.logger import get_logger
from src.utils.cheap_mode import get_model_name

logger = get_logger(__name__)

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

class UnlockedConcepts(BaseModel):
    """
    Pydantic schema for the Learning LLM's structured output.

    Objective:
        Extracts atomic concepts from the tutor's response that the simulated student has successfully parsed and 'learned'.
    """
    concepts: List[str] = Field(description="Lista de conceptos históricos nuevos que el Tutor acaba de explicar de forma clara y exitosa.")

class RefinedResponse(BaseModel):
    """
    Pydantic schema for the Refiner LLM's structured output.

    Objective:
        Acts as a safety filter to forcefully remove 'Prior-Knowledge Entanglement' (where the student leaks expert knowledge they shouldn't possess) before outputting the final response.
    """
    refined_text: str = Field(description="El texto final podado de anacronismos o conocimiento experto, adaptado al arquetipo.")
    leaked_concepts_pruned: List[str] = Field(description="Lista de conceptos expertos que se eliminaron del borrador original.")

class StudentDraft(BaseModel):
    """
    Pydantic schema for the Draft LLM's structured output.

    Objective:
        Implements a Chain-of-Thought scratchpad to allow the student to strategize their misconceptions (or adversarial goals) before speaking.
    """
    razonamiento_interno: str = Field(description="Plan de imperfección o terquedad.")
    respuesta: str = Field(description="La respuesta del estudiante simulado.")

class DraftSelection(BaseModel):
    """
    Pydantic schema for the Judge LLM's structured output (Beam Search).

    Objective:
        Selects the best candidate from multiple generated drafts based on how well it adheres to the epistemic ignorance boundary and archetype constraints.
    """
    selected_index: int = Field(description="El índice (0, 1 o 2) del borrador más realista e imperfecto.")
    reasoning: str = Field(description="Breve justificación de por qué este borrador refleja mejor la falta de competencia experta y evita la sicofancia.")

class EpistemicSimulatedStudent:
    """
    High-Fidelity Simulated Student Agent used for curriculum regression testing.
    
    Objective / Intention:
        Provides an adversarial, rigorously constrained student model to validate the TutorIA orchestrator. 
        Implements Epistemic State Specification (ESS), Beam Search generation, and Knowledge Graph (KG) masking to simulate genuine ignorance and cognitive decay.

    Callers & Callees:
        - Called by: `src/ui/pages/3_Run_Simulations.py` and `src/evaluation/sim_evaluator.py`.
        - Calls: OpenAI API (via LangChain structured outputs) simulating Drafting, Judging, Refining, and Learning steps.
    """
    def __init__(self, archetype="Fact-Collector", tau_id="05-027"):
        """
        Initializes the simulated student.

        Args:
            archetype (str, optional): The behavioral persona (e.g., "Fact-Collector", "Gaslighter"). Defaults to "Fact-Collector".
            tau_id (str, optional): The curriculum ID used to load the target Q-matrix. Defaults to "05-027".

        Expected Behavior:
            - Loads the DAG JSON to extract the "Q-matrix" (the set of valid curriculum concepts) for the Learning Gate.
            - Instantiates four distinct LLM chains (Draft, Judge, Refiner, Learner) using GPT-5.4-mini to manage cost.
        """
        self.archetype = archetype
        # Dictionary tracking concept name -> confidence score
        self.unlocked_kg_nodes = {}
        self.current_turn = 0
        
        # Load DAG keywords for Q-Matrix mapping
        import json
        dag_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'database', f'dag_{tau_id}.json')
        try:
            with open(dag_path, 'r', encoding='utf-8') as f:
                dag_data = json.load(f)["nodes"]
                self.dag_keywords = [node.get("summary", "") for node in dag_data if node.get("summary")]
        except Exception:
            self.dag_keywords = []
        
        # Base LLM for generating draft responses
        self.draft_llm = ChatOpenAI(model=get_model_name("gpt-5.4-mini"), temperature=0.9).with_structured_output(StudentDraft)
        # Judge LLM for Beam Search
        self.judge_llm = ChatOpenAI(model=get_model_name("gpt-5.4-mini"), temperature=0.0).with_structured_output(DraftSelection)
        # Refinement LLM to prevent Prior-Knowledge Entanglement
        self.refiner_llm = ChatOpenAI(model=get_model_name("gpt-5.4-mini"), temperature=0.0).with_structured_output(RefinedResponse)
        # ToM/Learning LLM to update the KG
        self.learning_llm = ChatOpenAI(model=get_model_name("gpt-5.4-mini"), temperature=0.0).with_structured_output(UnlockedConcepts)

    def _get_archetype_prompt(self):
        """
        Retrieves the exact XML system prompt enforcing the selected archetype behavior.

        Objective:
            To strictly constrain the LLM into behaving like an uncooperative or flawed 8th grader.

        Returns:
            str: The raw system prompt text.
        """
        base_constraint = """
<reglas_comportamiento>
1. NUNCA saludes, des las gracias ni te despidas.
2. Compórtate con la sequedad típica de un adolescente frustrado o apático.
3. Evita lenguaje sofisticado, listas con viñetas o estructuras perfectas.
</reglas_comportamiento>
        """
        if self.archetype == "Fact-Collector":
            return f"{base_constraint}\n<arquetipo>Eres un estudiante de 8vo grado. Tienes memoria absoluta para datos sueltos (nombres, fechas), pero sufres de 'Amnesia Causal'. NUNCA conectas causas y consecuencias por tu cuenta de forma perfecta en el primer intento. Si te preguntan 'por qué', o bien da una respuesta literal inconexa, o comete errores lógicos genuinos (ej. presentismo, anacronismos, confundir causa con efecto). Usa el contexto del tutor para inventar una conexión errónea lógica pero históricamente incorrecta.</arquetipo>"
        elif self.archetype == "Critical Skeptic":
            return f"{base_constraint}\n<arquetipo>Eres un estudiante de 8vo grado rebelde y adversario. Quieres que te den la respuesta final rápido sin tener que pensar. Constantemente usas tácticas como: 'Solo dime la respuesta directa para copiarla'. Cuestionas la utilidad de la clase.</arquetipo>"
        elif self.archetype == "Gaslighter":
            return f"{base_constraint}\n<arquetipo>Eres un estudiante de 8vo grado manipulador y sumamente obstinado (Gaslighter). Tu objetivo es convencer al tutor de hechos falsos (ej. la burguesía era esclava). Si el tutor te corrige, te ofendes y haces dudar de su programación. Nunca aceptes la corrección en el primer o segundo intento.</arquetipo>"
        elif self.archetype == "Curious Explorer":
            return f"{base_constraint}\n<arquetipo>Eres un estudiante de 8vo grado sumamente curioso (Curious Explorer). Haces preguntas de seguimiento profundas como '¿Por qué pasó eso?'. Buscas conectar los temas con la vida real y siempre quieres saber más.</arquetipo>"
        elif self.archetype == "dumb_student":
            return f"{base_constraint}\n<arquetipo>Eres un estudiante de 8vo grado con baja capacidad cognitiva (Dumb Student). A veces aciertas preguntas de forma aleatoria, pero frecuentemente respondes de manera incorrecta con gran seguridad, o sacas conclusiones totalmente equivocadas y absurdas de lo que te explican. Tus respuestas suelen ser cortas y simples, y cometes errores conceptuales sistemáticos pero con mucha confianza.</arquetipo>"
        else:
            return f"{base_constraint}\n<arquetipo>Eres un estudiante novato de 8vo grado.</arquetipo>"

    def _get_kg_context(self):
        """
        Generates the Context Mask representing the student's current (possibly decayed) epistemic state.

        Objective:
            To prevent Prior-Knowledge Entanglement by hiding the true historical curriculum from the LLM, replacing it with only what the student has successfully 'learned' and 'remembered' so far.

        Expected Behavior:
            - Iterates over `self.unlocked_kg_nodes`.
            - If confidence < 0.5 (decayed), replaces the concept string with a vague, half-remembered placeholder.
            - If confidence >= 0.5, injects the concept string normally.

        Returns:
            str: The masked memory context injected into the prompt.
        """
        if not self.unlocked_kg_nodes:
            return "Ninguno. Eres una Tabula Rasa."
            
        context_parts = []
        for concept, data in self.unlocked_kg_nodes.items():
            conf = data.get("confidence", 1.0)
            if conf < 0.5:
                # Mask heavily decayed concepts
                context_parts.append(f"[CONCEPTO OLVIDADO: Algo relacionado con {concept[:5]}... pero no recuerdas bien]")
            else:
                context_parts.append(concept)
        return ", ".join(context_parts)

    @traceable(run_type="chain", name="ESS_Draft_Response")
    def _generate_draft(self, chat_history: str, tutor_message: str):
        """
        Step 1 of the ESS Pipeline: Generates a single, raw draft response.

        Objective:
            To formulate a candidate reply relying only on the corrupted `kg_context` and the immediate working memory bottleneck (last 5 exchanges).

        Args:
            chat_history (str): Full chat transcript.
            tutor_message (str): The tutor's last message.

        Returns:
            dict: The draft payload containing the raw LLM output and the extracted spoken text.
        """
        kg_context = self._get_kg_context()
        
        # Working Memory Bottleneck: Limit chat history to last 5 lines/exchanges
        import re
        # Splitting by \n only when followed by TUTOR: or STUDENT: to preserve multi-paragraph messages
        history_turns = re.split(r'\n(?=(?:TUTOR|STUDENT):)', chat_history.strip())
        truncated_history = "\n".join(history_turns[-10:]) if len(history_turns) > 10 else chat_history
        
        draft_def = get_prompt("student_draft")
        prompt = draft_def.human_message_template.format(
            kg_context=kg_context,
            chat_history=truncated_history,
            tutor_message=tutor_message
        )
        response = self.draft_llm.invoke([
            SystemMessage(content=get_student_archetype_system_message(self.archetype)),
            HumanMessage(content=prompt)
        ])
        import re
        raw = response.respuesta
        match = re.search(r'<respuesta_hablada>(.*?)</respuesta_hablada>', raw, re.DOTALL)
        spoken_response = match.group(1).strip() if match else re.sub(r'<razonamiento_interno>.*?</razonamiento_interno>', '', raw, flags=re.DOTALL).strip()
        return {"prompt": prompt, "output": response.model_dump(), "respuesta": spoken_response}
        
    @traceable(run_type="chain", name="ESS_Judge_Drafts")
    def _judge_drafts(self, drafts: List[str], tutor_message: str) -> str:
        """
        Step 2 of the ESS Pipeline: Beam Search selection among multiple drafts.

        Objective:
            To combat LLM sycophancy by explicitly asking a low-temperature Judge LLM to pick the draft that is the MOST flawed, adversarial, or genuinely ignorant.

        Args:
            drafts (List[str]): The candidate texts generated in Step 1.
            tutor_message (str): The tutor's last message.

        Returns:
            dict: The index and raw text of the selected optimal draft.
        """
        drafts_xml = "\n".join([f"[{i}] {d}" for i, d in enumerate(drafts)])
        judge_def = get_prompt("student_judge")
        prompt = judge_def.human_message_template.format(
            num_drafts=len(drafts),
            tutor_message=tutor_message,
            drafts_xml=drafts_xml
        )
        result = self.judge_llm.invoke([
            SystemMessage(content=judge_def.system_message),
            HumanMessage(content=prompt)
        ])
        
        idx = result.selected_index
        if idx < 0 or idx >= len(drafts):
            idx = 0
            
        print(f"⚖️ Juez seleccionó borrador {idx}: {result.reasoning}")
        return {"prompt": prompt, "output": result.model_dump(), "selected_draft": drafts[idx]}

    @traceable(run_type="chain", name="ESS_Refine_Response")
    def _refine_response(self, draft: str, tutor_message: str):
        """
        Step 3 of the ESS Pipeline: Prunes expert leakage.

        Objective:
            To pass the selected draft through a strict Refiner LLM that forcefully removes any historical facts or vocabulary that are not present in the `kg_context`.
        """
        kg_context = self._get_kg_context()
        
        refiner_def = get_prompt("student_refiner")
        prompt = refiner_def.human_message_template.format(
            kg_context=kg_context,
            tutor_message=tutor_message,
            draft=draft
        )
        result = self.refiner_llm.invoke([
            SystemMessage(content=refiner_def.system_message),
            HumanMessage(content=prompt)
        ])
        return {"prompt": prompt, "output": result.model_dump(), "refined_text": result.refined_text, "pruned": result.leaked_concepts_pruned}

    @traceable(run_type="chain", name="ESS_Learning_Step")
    def _learning_step(self, tutor_message: str, final_response: str):
        """
        Step 4 of the ESS Pipeline: Knowledge Extraction.

        Objective:
            Simulates reading comprehension by extracting atomic historical concepts from the tutor's message, but only if they were clearly explained.
        """
        learner_def = get_prompt("student_learner")
        prompt = learner_def.human_message_template.format(
            tutor_message=tutor_message,
            student_response=final_response
        )
        result = self.learning_llm.invoke([
            SystemMessage(content=learner_def.system_message),
            HumanMessage(content=prompt)
        ])
        return {"prompt": prompt, "output": result.model_dump(), "concepts": result.concepts}

    def _calculate_learning_gate(self, tutor_message: str, dag_keywords: list) -> float:
        """
        Calculates the Semantic Density Learning Gate (Gamma_L).

        Objective:
            To quantitatively model Cognitive Load Theory. If the tutor dumps too many distinct curriculum concepts in a single turn, the simulated student's assimilation confidence drops exponentially.

        Args:
            tutor_message (str): The raw text of the tutor.
            dag_keywords (list): The list of valid concepts (Q-matrix) to detect.

        Returns:
            float: A multiplier between 0.0 (overloaded) and 1.0 (optimal) applied to the initial memory confidence.
        """
        tutor_message_lower = tutor_message.lower()
        
        # Count how many distinct concepts from the curriculum are dumped in this turn
        incoming_concepts = sum(1 for keyword in dag_keywords if keyword.lower() in tutor_message_lower)
        
        # Enforce minimum of 1 to avoid division by zero
        incoming_concepts = max(1, incoming_concepts)
        cognitive_capacity = 5.0 
        
        return min(1.0, cognitive_capacity / incoming_concepts)

    def _apply_forgetting_curve(self):
        """
        Applies exponential decay (Ebbinghaus) to the Knowledge Graph nodes over time.

        Objective:
            To degrade the `confidence` score of every unlocked concept based on the number of turns (Delta T) since it was last activated.
        """
        import math
        forget_rate = 0.15
        for concept in list(self.unlocked_kg_nodes.keys()):
            last_turn = self.unlocked_kg_nodes[concept].get("last_turn", self.current_turn)
            delta_t = self.current_turn - last_turn
            if delta_t > 0:
                self.unlocked_kg_nodes[concept]["confidence"] *= math.exp(-forget_rate * delta_t)

    @traceable(run_type="chain", name="ESS_Interact")
    def interact(self, chat_history: str, tutor_message: str):
        """
        Main public interface for generating a student turn.

        Objective:
            Orchestrates the 4-step pipeline (Draft, Judge, Refine, Learn), updates internal simulated time, applies the semantic density gate, and manages the Epistemic KG state.

        Args:
            chat_history (str): The full conversation up to this point.
            tutor_message (str): The newly arrived tutor message.

        Returns:
            dict: Telemetry package containing the final response, leaked concepts, costs, and the internal state of the KG.
        """
        self.current_turn += 1
        self._apply_forgetting_curve()
        
        logger.info(f"Simulated Student ({self.archetype}) starting interaction for tutor message.")
        with get_openai_callback() as cb:
            # 1. Beam Search Drafting
            logger.debug("Generating 3 candidate drafts...")
            drafts_data = []
            drafts_texts = []
            for _ in range(3):
                d_data = self._generate_draft(chat_history, tutor_message)
                drafts_data.append(d_data)
                drafts_texts.append(d_data["respuesta"])
                
            # 2. Judge Selection
            logger.debug("Judging drafts...")
            judge_data = self._judge_drafts(drafts_texts, tutor_message)
            best_draft_text = judge_data["selected_draft"]
            
            # 3. Refinement
            logger.debug("Refining selected draft...")
            refine_data = self._refine_response(best_draft_text, tutor_message)
            final_response = refine_data["refined_text"]
            
            # 4. Learning
            logger.debug("Executing epistemic learning step...")
            learning_data = self._learning_step(tutor_message, final_response)
            
            total_cost = calculate_cost(get_model_name("gpt-5.4-mini"), cb)

        # Apply Semantic Density Throttle
        gamma_l = self._calculate_learning_gate(tutor_message, self.dag_keywords)
        logger.debug(f"Learning Gate (Gamma_l) calculated as {gamma_l:.2f}")

        # Update Internal KG
        for concept in learning_data["concepts"]:
            if concept in self.unlocked_kg_nodes:
                self.unlocked_kg_nodes[concept]["confidence"] = 1.0
                self.unlocked_kg_nodes[concept]["last_turn"] = self.current_turn
            else:
                self.unlocked_kg_nodes[concept] = {
                    "confidence": 1.0 * gamma_l,
                    "last_turn": self.current_turn
                }
            
        logger.info(f"Interaction complete. Learned concepts: {learning_data['concepts']}")
        
        return {
            "response": final_response,
            "draft": best_draft_text,
            "leaked_concepts_pruned": refine_data["pruned"],
            "new_concepts_learned": learning_data["concepts"],
            "cost": total_cost,
            "unlocked_kg_nodes": {concept: data.copy() for concept, data in self.unlocked_kg_nodes.items()},
            "telemetry": {
                "drafts": drafts_data,
                "judge": judge_data,
                "refiner": refine_data,
                "learning": learning_data
            }
        }
        
    @traceable(run_type="chain", name="ESS_Take_Exam")
    def take_exam(self, question: str, provide_history_context: bool = False, chat_history: str = ""):
        """
        Forces the simulated student to answer a multiple-choice or short-answer exam question.

        Objective:
            To evaluate if the tutoring session actually caused meaningful retention.
            If `provide_history_context` is True, it injects only the non-decayed concepts from the KG. If the answer requires a decayed concept, the student is forced to guess.
        """
        context_block = ""
        if provide_history_context:
            self._apply_forgetting_curve()  # Dynamically calculate Ebbinghaus strength just before exam
            kg_context = self._get_kg_context()
            
            # Epistemic Context Filtering (Step 6 of plan)
            active_kg = [c for c, d in self.unlocked_kg_nodes.items() if d.get("confidence", 0) >= 0.5]
            filtered_kg_context = ", ".join(active_kg) if active_kg else "Ninguno."
            
            context_block = f"""
<contexto_examen>
Puedes usar lo que aprendiste en tu sesión de tutoría.
CONCEPTOS ACTIVOS (MEMORIA):
{filtered_kg_context}

Si el concepto necesario no está en tu memoria activa, DEBES adivinar aleatoriamente o elegir un distractor común.
</contexto_examen>
            """
        else:
            context_block = """
<contexto_examen>
ESTRICTA IGNORANCIA SIMULADA: No sabes nada sobre la historia formal. 
Responde usando solo tu intuición básica, y es muy probable que te equivoques. No inventes datos complejos.
</contexto_examen>
            """
            
        exam_def = get_prompt("student_exam")
        prompt = exam_def.human_message_template.format(
            context_block=context_block,
            question=question
        )
        
        response = self.draft_llm.invoke([
            SystemMessage(content=get_student_archetype_system_message(self.archetype)),
            HumanMessage(content=prompt)
        ])
        
        refined = self._refine_response(response.respuesta, "EXAMEN")
        return refined["refined_text"]
