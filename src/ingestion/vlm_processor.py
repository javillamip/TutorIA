import os
import fitz  # PyMuPDF
import base64
import json
from openai import OpenAI

# Assuming db.py is available in the Python path, we might need to adjust imports 
# depending on how the application runs, but for now we'll import relatively or explicitly.
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.database import db
from src.utils.cheap_mode import get_model_name

from dotenv import load_dotenv

def encode_image(pix):
    """Encode a PyMuPDF pixmap to base64 string directly."""
    img_data = pix.tobytes("png")
    return base64.b64encode(img_data).decode('utf-8')

def process_pdf_with_vlm(tau_id, pdf_path, progress_callback=None):
    """
    Processes a PDF study guide (TAU) using a Vision-Language Model (VLM) to extract hierarchical markdown.

    Objective:
        Converts raw PDF pages into structured text and generates 'Semantic Textual Proxies' for images/maps.
        Ensures the text-based tutor has full epistemic access to visual context, avoiding "blind spots."

    Args:
        tau_id (str): The ID of the study guide (e.g., '05-027').
        pdf_path (str): The file path to the PDF.
        progress_callback (callable, optional): Callback for progress updates.

    Returns:
        bool: True if successful, False otherwise.
    """
    # Load the env from the src directory
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Error opening PDF: {e}")
        db.update_tau_status(tau_id, "error")
        return False
        
    total_pages = len(doc)
    
    full_tau_content = ""
    domain_map_entries = []
    
    for page_num in range(total_pages):
        page = doc.load_page(page_num)
        
        # High resolution matrix to ensure the VLM can see maps and charts clearly
        zoom = 2.5
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        
        base64_image = encode_image(pix)
        
        # PROMPT OPTIMIZED FOR SEMANTIC TEXTUAL PROXIES AND DOMAIN MAP EXTRACTION
        system_prompt = """
        You are a highly analytical data extraction assistant parsing a Middle School History Study Guide (TAU) in Spanish.
        The guide follows a structured sequence divided into 4 pedagogical 'moments' (momentos): 
        1. Indaguemos
        2. Conceptualicemos
        3. Practiquemos
        4. Evaluemos
        
        Your task is to extract the text completely into Hierarchical Markdown AND generate 'Semantic Textual Proxies' for any visual element.
        
        CRITICAL INSTRUCTION FOR SEMANTIC TEXTUAL PROXIES:
        Whenever there is an image, map, diagram, or chart, you MUST NOT just describe its appearance. 
        You must write a highly detailed 'Pedagogical Description' inside the markdown (as if it were text) that explains its HISTORICAL SIGNIFICANCE and PEDAGOGICAL PURPOSE within the context of the lesson. 
        For example, if it's a 19th-century map of Colombia, describe the specific borders, what conflict it illustrates, and why it is placed there. Do this so the text-based AI Tutor has full epistemic knowledge of what the student is looking at.
        
        Return a JSON object containing the full extracted text for this page.
        
        JSON Format strict schema:
        {
          "content": "String (the full markdown text for this page)",
          "skills": ["String"]
        }
        """

        try:
            response = client.chat.completions.create(
                model=get_model_name("gpt-5.5"),
                response_format={ "type": "json_object" },
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Extract the chunks for this page and generate the Semantic Textual Proxies and historical skills. Maintain the exact Spanish text and structure."},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}",
                                    "detail": "high"
                                }
                            }
                        ]
                    }
                ],
                temperature=0.0
            )
            
            response_text = response.choices[0].message.content
            parsed_data = json.loads(response_text)
            
            content = parsed_data.get('content', '').strip()
            skills = parsed_data.get('skills', [])
            
            if content:
                full_tau_content += content + "\n\n"
                domain_map_entries.append({
                    "page": page_num + 1,
                    "skills": skills
                })
                    
        except Exception as e:
            print(f"Error processing page {page_num}: {e}")
            db.update_tau_status(tau_id, f"error_page_{page_num}")
            return False
            
        if progress_callback:
            progress_callback(page_num + 1, total_pages)
            
    doc.close()
    
    # Generate and save the Domain Map
    domain_map_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"domain_map_{tau_id}.json")
    with open(domain_map_path, 'w', encoding='utf-8') as f:
        json.dump({"tau_id": tau_id, "plan_de_estudio": domain_map_entries}, f, indent=4, ensure_ascii=False)
    
    # Save the full content to the taus table
    conn = db.get_connection()
    c = conn.cursor()
    c.execute('UPDATE taus SET status = ?, content = ? WHERE id = ?', ("ready", full_tau_content.strip(), tau_id))
    conn.commit()
    conn.close()
    
    return True
