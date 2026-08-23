import os
import sys
import glob
from docx import Document

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.database import db

def extract_exam_questions(docx_path):
    doc = Document(docx_path)
    questions = []
    in_preguntas_section = False
    
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
            
        if "PREGUNTAS" in text.upper():
            in_preguntas_section = True
            continue
            
        if in_preguntas_section:
            if text.upper() == "DESARROLLO" or text.upper() == "CRITERIOS":
                break
            # Check if it starts with bullet or number or if the paragraph style indicates a list
            if text.startswith('•') or text.startswith('-') or (len(text) > 2 and text[1] == '.' and text[0].isdigit()):
                clean_q = text.lstrip('•- ').strip()
                if clean_q:
                    questions.append(clean_q)
            elif para.style.name.startswith('List'):
                if text:
                    questions.append(text)
    return questions

def extract_exam_keys(docx_path):
    doc = Document(docx_path)
    keys = []
    in_preguntas_section = False
    current_q_idx = -1
    answers_buffer = {}
    
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
            
        if "PREGUNTAS" in text.upper():
            in_preguntas_section = True
            continue
            
        if in_preguntas_section:
            if text.upper() == "DESARROLLO" or text.upper() == "CRITERIOS":
                break
                
            # If it's a new question bullet
            is_bullet = text.startswith('•') or text.startswith('-') or (len(text) > 2 and text[1] == '.' and text[0].isdigit())
            if is_bullet or para.style.name.startswith('List'):
                # Heuristic: sometimes answers have bullet points too. 
                # If it's the very first bullet, it's Q0. 
                # If we expect the next question, maybe we compare against the known exam questions?
                # For now, let's just treat main bullets as questions and subsequent non-bullets as answers
                # Actually, some answers use bullets. To be safe, let's just group by the exact questions.
                # A simpler approach for the Key: Just use a sliding index.
                pass
    
    # Better approach for keys: We will just read all text after PREGUNTAS, and split by the exact question strings we got from the exam.
    return answers_buffer

def process_exam_and_key(tau_id, variant, exam_path, key_path):
    """
    Extracts exam questions and official answer keys from Word documents and inserts them into the database.

    Objective:
        Automates the ingestion of standard historical evaluation instruments, creating the Ground Truth
        used by the SimulationEvaluator to score the Simulated Student's performance.

    Args:
        tau_id (str): The ID of the study guide.
        variant (str): The exam variant (e.g., 'A', 'B').
        exam_path (str): File path to the exam docx.
        key_path (str): File path to the answer key docx.
    """
    print(f"Procesando {tau_id} variante {variant}")
    questions = extract_exam_questions(exam_path)
    if not questions:
        print("  - No se encontraron preguntas en el examen.")
        return
        
    print(f"  - Encontradas {len(questions)} preguntas.")
    
    for i, q in enumerate(questions):
        db.insert_tau_exam(tau_id, variant, i+1, q)
        
    # Process key using string matching to split answers
    if os.path.exists(key_path):
        doc = Document(key_path)
        full_text = "\n".join([p.text.strip() for p in doc.paragraphs if p.text.strip()])
        
        # Try to locate the questions in the key to slice the text
        # We find the start index of each question
        indices = []
        for q in questions:
            # The bullet might differ, so we search for a chunk of the question
            search_str = q[:30] if len(q) > 30 else q
            idx = full_text.find(search_str)
            indices.append(idx)
            
        for i in range(len(questions)):
            if indices[i] == -1:
                print(f"  - Advertencia: Pregunta {i+1} no encontrada en la clave.")
                continue
                
            start_idx = indices[i] + len(questions[i]) # roughly after the question
            end_idx = indices[i+1] if i + 1 < len(questions) and indices[i+1] != -1 else len(full_text)
            
            answer_text = full_text[start_idx:end_idx].strip()
            # Clean up leading/trailing symbols
            answer_text = answer_text.strip("•- \n")
            db.insert_tau_exam_key(tau_id, variant, i+1, answer_text)
            
        print("  - Clave procesada e insertada.")
    else:
        print("  - No se encontró archivo de clave.")

if __name__ == "__main__":
    exam_path = "/Users/josevillamizar/Documents/personal/universidad/PI3/TutorIA/Contenidos para la IA/HISTORIA 8º/EXAMENES OCTAVO/05-027 A.docx"
    key_path = "/Users/josevillamizar/Documents/personal/universidad/PI3/TutorIA/Contenidos para la IA/HISTORIA 8º/CLAVES OCTAVO/05-027 A.docx"
    process_exam_and_key("05-027", "A", exam_path, key_path)
    
    # Verify
    records = db.get_tau_exams_with_keys("05-027", "A")
    for r in records:
        print(f"Q{r['question_number']}: {r['question']}")
        print(f"A: {r['answer']}\n")
