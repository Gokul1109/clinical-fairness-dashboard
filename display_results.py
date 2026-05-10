import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def display_all_results():
    """
    Read and display all evaluation CSV files in the order they are generated
    according to orchestrator_agent.py pipeline steps.
    Excludes: predictions_*.csv files
    """
    
    # CSV files in the exact order they are generated in orchestrator_agent.py
    csv_files_in_order = [
        # STEP 4: Baseline evaluation
        ("results/evaluation_baseline.csv", "STEP 4: Evaluate baseline"),
        
        # STEP 6: Safety recheck evaluation
        ("results/evaluation_improved.csv", "STEP 6: Evaluate improved predictions"),
        
        # STEP 7: Fairness metrics (baseline)
        ("results/fairness_metrics_baseline.csv", "STEP 7: Fairness metrics (baseline)"),
        ("results/fairness_gaps_baseline.csv", "STEP 7: Fairness gaps (baseline)"),
        
        # STEP 10: Balanced data evaluation
        ("results/evaluation_balanced.csv", "STEP 10: Evaluate balanced predictions"),
        
        # STEP 12: Fairness post-processed evaluation
        ("results/evaluation_fair_postprocessed.csv", "STEP 12: Evaluate fairness post-processed predictions"),
        
        # STEP 13: Final comparison
        ("results/final_comparison.csv", "STEP 13: Final comparison"),
    ]
    
    print("\n" + "=" * 120)
    print("PIPELINE RESULTS - ALL CSV FILES (Excluding Predictions)")
    print("=" * 120)
    
    file_count = 0
    missing_files = []
    
    for file_path, step_title in csv_files_in_order:
        if os.path.exists(file_path):
            file_count += 1
            print(f"\n{step_title}")
            print("-" * 120)
            
            try:
                df = pd.read_csv(file_path)
                print(f"📄 File: {file_path}")
                print(f"📊 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
                print(f"📋 Columns: {list(df.columns)}\n")
                print(df.to_string(index=False))
                print()
            except Exception as e:
                print(f"❌ Error reading file: {e}\n")
        else:
            missing_files.append((file_path, step_title))
            print(f"\n⚠️  {step_title}")
            print(f"   File not found: {file_path}\n")
    
    # Summary
    print("\n" + "=" * 120)
    print("SUMMARY")
    print("=" * 120)
    print(f"✅ Total files found: {file_count}")
    print(f"❌ Missing files: {len(missing_files)}")
    
    if missing_files:
        print("\nMissing files:")
        for file_path, step_title in missing_files:
            print(f"  - {step_title}: {file_path}")
    
    print("=" * 120 + "\n")

if __name__ == "__main__":
    display_all_results()
