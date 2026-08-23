import os
import sys
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.callbacks.manager import get_openai_callback

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.database import db
from src.utils.pricing import calculate_cost
from src.prompts.registry import get_prompt

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

class ReportGenerator:
    def __init__(self):
        from src.utils.cheap_mode import get_model_name
        self.llm = ChatOpenAI(model=get_model_name("gpt-5.5"), temperature=0.2)
        
    def generate_node_report(self, session_id: str, tau_id: str, node_id: str, node_summary: str, assignments: list):
        """Generates a summary report for a specific node in a session."""
        conn = db.get_connection()
        conn.row_factory = db.sqlite3.Row
        c = conn.cursor()
        
        # Get chat history for this session
        c.execute('''
            SELECT role, content, metadata FROM chat_history 
            WHERE session_id = ? ORDER BY timestamp ASC
        ''', (session_id,))
        rows = c.fetchall()
        
        # Filter chat for this node only
        node_chat = []
        for row in rows:
            meta = {}
            if row['metadata']:
                try:
                    meta = json.loads(row['metadata'])
                except:
                    pass
            # To be safe, if we don't have explicit node tracking in old messages,
            # we include everything, but ideally we just want the interaction for this node.
            # In our v2.1, tutor explicitly sets node_id, and student gets it updated.
            if meta.get('node_id') == node_id:
                node_chat.append(f"{row['role'].upper()}: {row['content']}")
                
        if not node_chat:
            return "No hay interacciones registradas específicamente para este nodo bajo el sistema de tracking v2.1."
            
        chat_text = "\n".join(node_chat)
        assignments_text = "\n".join([f"- {a}" for a in assignments])
        
        report_def = get_prompt("node_report")
        prompt = report_def.human_message_template.format(
            node_summary=node_summary,
            assignments_text=assignments_text,
            chat_text=chat_text
        )
        
        with get_openai_callback() as cb:
            report_content = self.llm.invoke([
                SystemMessage(content=report_def.system_message),
                HumanMessage(content=prompt)
            ]).content
            
            from src.utils.cheap_mode import get_model_name
            total_cost = calculate_cost(get_model_name("gpt-5.5"), cb)
        
        # Save to DB
        c.execute('''
            INSERT INTO node_reports (session_id, tau_id, node_id, report_content, total_cost)
            VALUES (?, ?, ?, ?, ?)
        ''', (session_id, tau_id, node_id, report_content, total_cost))
        conn.commit()
        conn.close()
        
        return report_content

if __name__ == "__main__":
    generator = ReportGenerator()
    # Test stub
    # generator.generate_node_report("test_session", "05-027", "Feudalismo", "Summary", ["Pregunta 1"])
