import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ingestion.vlm_processor import process_pdf_with_vlm


def update_progress(current, total):
    print(f"Procesando página {current} de {total}...")


if __name__ == "__main__":
    # Ensure PDF path exists
    pdf_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mvp", "pdf_uploads", "05-027.pdf"
    )
    tau_id = "05-027"

    print(f"Iniciando Ingestión de TAU {tau_id}...")
    success = process_pdf_with_vlm(tau_id, pdf_path, progress_callback=update_progress)

    if success:
        print(f"Ingestión exitosa. El Domain Map se ha guardado en src/ingestion/domain_map_{tau_id}.json")
    else:
        print("Falló la ingestión.")
