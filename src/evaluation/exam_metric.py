import os
import sys
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langsmith import traceable

# Setup absolute path to allow running from any directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.database import db

# Load the env from the src directory
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from src.prompts.registry import get_prompt

@traceable(run_type="chain", name="EXAM_Plus_Plus_Answerability")
def evaluate_answerability(theory_context, eval_context):
    """
    Core LLM call wrapped in LangSmith traceable for UI visualization.
    """
    from src.utils.cheap_mode import get_model_name
    llm = ChatOpenAI(model=get_model_name("gpt-5.5"), temperature=0.0, model_kwargs={"response_format": {"type": "json_object"}})
    
    answerability_def = get_prompt("eval_exam_answerability")
    prompt = answerability_def.human_message_template.format(
        theory_context=theory_context,
        eval_context=eval_context
    )
    
    messages = [
        SystemMessage(content=answerability_def.system_message),
        HumanMessage(content=prompt)
    ]
    
    response = llm.invoke(messages)
    return json.loads(response.content)

def run_answerability_test(tau_id, variant="A"):
    """
    Simulates EXAM++ metric: Evaluates if 'Conceptualicemos' context 
    is sufficient to answer the actual Ground Truth Exam Questions.
    """
    tau = db.get_tau(tau_id)
    if not tau or not tau.get('content'):
        print(f"No se encontró contenido (content) para {tau_id}.")
        return False
        
    theory_context = tau['content']
    
    # Gather Real Exam Questions from DB
    exam_records = db.get_tau_exams_with_keys(tau_id, variant)
    if not exam_records:
        print(f"No se encontraron preguntas de examen reales para {tau_id} variante {variant}.")
        return False
        
    eval_chunks = [f"Q{r['question_number']}: {r['question']}" for r in exam_records]
    eval_context = "\n".join(eval_chunks)
    
    if not theory_context or not eval_context:
        print("No se encontraron chunks de teoría o evaluación suficientes para la métrica.")
        return False
        
    print("Ejecutando evaluación de Answerability con LLM Juez en LangChain/LangSmith...")
    result = evaluate_answerability(theory_context, eval_context)
    
    print(f"Answerability Test Result: {result['is_answerable']}")
    print(f"Reasoning: {result['reasoning']}")
    if result.get("missing_concepts"):
        print(f"Conceptos faltantes: {result['missing_concepts']}")
        
    return result['is_answerable']

if __name__ == "__main__":
    run_answerability_test("05-027")
