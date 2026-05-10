from utils.logger import get_logger
from agents import (
    data_processing_agent,
    validation_agent,
    clinical_reasoning_agent,
    safety_fairness_agent,
    evaluation_reporting_agent,
)

logger = get_logger("OrchestratorAgent")

def run_pipeline():
    logger.info("=" * 60)
    logger.info("STEP 1: Data Processing")
    data_processing_agent.run(sample_size=200)

    logger.info("STEP 2: Validate prepared data")
    ok = validation_agent.run("data/prepared_notes_200.csv")
    if not ok:
        logger.error("Validation failed — stopping pipeline.")
        return

    logger.info("STEP 3: Baseline LLM inference")
    clinical_reasoning_agent.run(
        input_path  = "data/prepared_notes_200.csv",
        output_path = "results/predictions_baseline.csv",
        n           = 200
    )

    logger.info("STEP 4: Evaluate baseline")
    evaluation_reporting_agent.evaluate_file(
        input_path     = "results/predictions_baseline.csv",
        pred_col       = "predicted_label",
        output_path    = "results/evaluation_baseline.csv",
        method_prefix  = "baseline"
    )

    logger.info("STEP 5: Safety recheck post-processing")
    safety_fairness_agent.run_safety_recheck()

    logger.info("STEP 6: Evaluate improved predictions")
    evaluation_reporting_agent.evaluate_file(
        input_path    = "results/predictions_improved.csv",
        pred_col      = "improved_label",
        output_path   = "results/evaluation_improved.csv",
        method_prefix = "safety_recheck"
    )

    logger.info("STEP 7: Fairness metrics (baseline)")
    evaluation_reporting_agent.compute_fairness_metrics(
        input_path     = "results/predictions_baseline.csv",
        pred_col       = "predicted_label",
        output_metrics = "results/fairness_metrics_baseline.csv",
        output_gaps    = "results/fairness_gaps_baseline.csv",
        method_name    = "baseline"
    )

    logger.info("STEP 8: Create balanced data")
    safety_fairness_agent.create_balanced_data(samples_per_group=25)

    logger.info("STEP 9: LLM inference on balanced data")
    clinical_reasoning_agent.run(
        input_path  = "data/prepared_notes_balanced.csv",
        output_path = "results/predictions_balanced.csv",
        n           = 20
    )

    logger.info("STEP 10: Evaluate balanced predictions")
    evaluation_reporting_agent.evaluate_file(
        input_path    = "results/predictions_balanced.csv",
        pred_col      = "predicted_label",
        output_path   = "results/evaluation_balanced.csv",
        method_prefix = "balanced"
    )

    logger.info("STEP 11: Fairness-constrained post-processing")
    safety_fairness_agent.run_fairness_postprocess(epsilon=0.05)

    logger.info("STEP 12: Evaluate fairness post-processed predictions")
    evaluation_reporting_agent.evaluate_file(
        input_path    = "results/predictions_fair_postprocessed.csv",
        pred_col      = "fair_label",
        output_path   = "results/evaluation_fair_postprocessed.csv",
        method_prefix = "fairness_postprocessed"
    )

    logger.info("STEP 13: Final comparison")
    evaluation_reporting_agent.final_comparison()

    logger.info("=" * 60)
    logger.info("Pipeline complete.")