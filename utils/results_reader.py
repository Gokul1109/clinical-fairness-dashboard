import pandas as pd
import os

def display_results():
    """
    Display all results CSV files (excluding predictions) in the order they are generated
    according to orchestrator_agent.py pipeline steps.
    """
    
    # CSV files to display in order (excluding predictions_*.csv files)
    csv_files_in_order = [
        ("results/evaluation_baseline.csv", "STEP 3: Evaluate baseline"),
        ("results/evaluation_improved_comparison.csv", "STEP 5: Evaluate improved predictions"),
        ("results/fairness_metrics_baseline.csv", "STEP 6a: Fairness metrics"),
        ("results/fairness_gaps_baseline.csv", "STEP 6b: Fairness gaps"),
        ("results/evaluation_balanced.csv", "STEP 9: Evaluate balanced data"),
        ("results/evaluation_fair_postprocessed.csv", "STEP 11: Evaluate fairness post-processing"),
        ("results/final_comparison.csv", "STEP 12: Final comparison"),
    ]
    
    for file_path, step_title in csv_files_in_order:
        if os.path.exists(file_path):
            print(f"\n{step_title}")
            print("-" * 100)
            
            try:
                df = pd.read_csv(file_path)
                print(f"Saved: {file_path}")
                print(df.to_string(index=False))
                print()
            except Exception as e:
                print(f"❌ Error reading file: {e}\n")
        else:
            print(f"\n⚠️  {step_title}")
            print(f"File not found: {file_path}\n")

if __name__ == "__main__":
    display_results()
