# Shared mutable state passed between agents during the pipeline run

shared_state = {
    "prepared_df": None,
    "baseline_df": None,
    "improved_df": None,
    "balanced_df": None,
    "fair_df": None,
    "evaluation_results": {}
}