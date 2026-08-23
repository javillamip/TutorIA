import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score
import os

HUMAN_EVAL_FILE = "data/human_evaluation_sample.csv"
LLM_EVAL_FILE = "data/llm_evaluation_sample.csv"

def calculate_irr():
    if not os.path.exists(HUMAN_EVAL_FILE) or not os.path.exists(LLM_EVAL_FILE):
        print("Evaluation files not found.")
        return

    df_human = pd.read_csv(HUMAN_EVAL_FILE)
    df_llm = pd.read_csv(LLM_EVAL_FILE)

    # Merge on turn_id
    df_merged = pd.merge(df_human, df_llm, on="turn_id")

    # Ensure no empty values in human scores
    if df_merged[['human_overall_score']].isnull().values.any():
        print("Error: The human evaluation CSV contains blank scores. Please finish grading.")
        return

    # Calculate Pearson's rho for overall score (continuous 1-5)
    human_overall = df_merged['human_overall_score'].astype(float)
    llm_overall = df_merged['llm_overall_score'].astype(float)
    
    rho, p_value = pearsonr(human_overall, llm_overall)
    
    print("\n" + "="*50)
    print("INTER-RATER RELIABILITY RESULTS")
    print("="*50)
    print(f"Overall Score (Pearson's rho): {rho:.3f} (p-value: {p_value:.3e})")
    
    # Calculate Cohen's Kappa for binary axes
    axes = ['accuracy', 'progress', 'error_identification', 'strategic_hinting', 'withholding', 'encouraging']
    
    for axis in axes:
        human_col = f'human_{axis}'
        llm_col = f'llm_{axis}'
        
        # Binary variables: 0 or 1
        human_vals = df_merged[human_col].astype(int)
        llm_vals = df_merged[llm_col].astype(int)
        
        kappa = cohen_kappa_score(human_vals, llm_vals)
        print(f"{axis.capitalize()} (Cohen's Kappa): {kappa:.3f}")
    
    print("="*50 + "\n")

if __name__ == "__main__":
    calculate_irr()
