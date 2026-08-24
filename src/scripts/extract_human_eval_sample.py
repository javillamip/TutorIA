import os
import sqlite3

import pandas as pd

DB_PATH = "src/database/tutor_v2.db"
DATA_DIR = "data"
HUMAN_EVAL_FILE = os.path.join(DATA_DIR, "human_evaluation_sample.csv")
LLM_EVAL_FILE = os.path.join(DATA_DIR, "llm_evaluation_sample.csv")


def extract_sample(n_samples=30):
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)

    # Query joined data
    query = """
    SELECT 
        et.id as turn_id,
        et.student_message,
        et.tutor_final_response as tutor_response,
        ers.accuracy as llm_accuracy,
        ers.progress as llm_progress,
        ers.error_identification as llm_error_identification,
        ers.strategic_hinting as llm_strategic_hinting,
        ers.withholding as llm_withholding,
        ers.encouraging as llm_encouraging,
        ers.overall_score as llm_overall_score
    FROM experiment_turns et
    JOIN experiment_rubric_scores ers 
      ON et.condition_id = ers.condition_id AND et.turn_number = ers.turn_number
    ORDER BY RANDOM()
    LIMIT ?
    """

    df = pd.read_sql_query(query, conn, params=(n_samples,))
    conn.close()

    if df.empty:
        print("No evaluation data found in the database.")
        return

    # Save LLM scores mapping
    df_llm = df[
        [
            "turn_id",
            "llm_accuracy",
            "llm_progress",
            "llm_error_identification",
            "llm_strategic_hinting",
            "llm_withholding",
            "llm_encouraging",
            "llm_overall_score",
        ]
    ]
    df_llm.to_csv(LLM_EVAL_FILE, index=False)

    # Save human grading template
    df_human = df[["turn_id", "student_message", "tutor_response"]].copy()

    # Add blank columns for human grading
    blank_cols = [
        "human_accuracy",
        "human_progress",
        "human_error_identification",
        "human_strategic_hinting",
        "human_withholding",
        "human_encouraging",
        "human_overall_score",
    ]

    for col in blank_cols:
        df_human[col] = ""

    df_human.to_csv(HUMAN_EVAL_FILE, index=False)

    print(f"Extracted {len(df_human)} samples.")
    print(f"LLM scores saved to: {LLM_EVAL_FILE} (DO NOT PEEK)")
    print(f"Human grading template saved to: {HUMAN_EVAL_FILE}")


if __name__ == "__main__":
    extract_sample(30)
